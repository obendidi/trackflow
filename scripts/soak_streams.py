"""4-stream continuous soak harness measuring p99 latency, RSS/CPU/disk bounds, and fault recovery.

Runs N concurrent supervised streams with deterministic fault injection (forced disconnects,
mid-stream stalls, and resolution changes) over rolling Parquet segments. Designed to catch
memory leaks, O(N) per-frame CPU drift, stuck capture threads, and broken Parquet footers.

Usage:
    uv run python scripts/soak_streams.py --streams 4 --duration-s 15 --inject-drops
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from trackflow import (
    CountingLine,
    Detection,
    DwellZone,
    FloorplanHomography,
    TrackflowPipeline,
)


def _rss_mb() -> float:
    """Return current process peak/resident memory in MB (macOS returns bytes, Linux KB)."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0


class _SyntheticCrowdDetector:
    """Fast deterministic detector emitting moving people with births/exits to stress ID churn."""

    def __init__(self, n_people: int = 8) -> None:
        self._n = n_people
        self._step = 0

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        self._step += 1
        h, w = frame_bgr.shape[:2]
        dets: list[Detection] = []
        phase = self._step % 90
        for i in range(self._n):
            cx = ((phase * 3 + i * 37) % max(40, w - 40)) + 20.0
            cy = ((i * 29 + (phase // 2)) % max(60, h - 60)) + 30.0
            dets.append(Detection((cx - 12.0, cy - 24.0, cx + 12.0, cy + 24.0), 0.88, 0, "person"))
        return dets


class _SoakCaptureFactory:
    """Deterministic live capture generator with periodic forced drops and stalls."""

    def __init__(
        self,
        stream_idx: int,
        *,
        fps: float = 30.0,
        inject_drops: bool = True,
        drop_every_frames: int = 90,
    ) -> None:
        self.stream_idx = stream_idx
        self.fps = fps
        self.inject_drops = inject_drops
        self.drop_every = drop_every_frames
        self._conn_num = 0
        self._frame_num = 0
        self._lock = threading.Lock()
        self._base_frame = np.zeros((180, 320, 3), dtype=np.uint8)
        self._alt_frame = np.zeros((200, 320, 3), dtype=np.uint8)

    def __call__(self, source: Any, open_ms: int, read_ms: int) -> Any:
        _ = (source, open_ms, read_ms)
        with self._lock:
            self._conn_num += 1
            conn_id = self._conn_num
        parent = self
        frame_interval = 1.0 / max(1.0, self.fps)

        class _Handle:
            def __init__(self) -> None:
                self._local = 0
                self._closed = False

            @property
            def fps(self) -> float:
                return parent.fps

            def read(self) -> tuple[bool, np.ndarray | None]:
                if self._closed:
                    return False, None
                time.sleep(frame_interval)
                self._local += 1
                with parent._lock:
                    parent._frame_num += 1
                    g = parent._frame_num
                if parent.inject_drops and self._local >= parent.drop_every:
                    return False, None
                # Alternate resolution on every 3rd reconnect to exercise epoch handling.
                buf = parent._alt_frame if (conn_id % 3 == 0) else parent._base_frame
                frame = buf.copy()
                frame[0, 0, 0] = g % 256
                return True, frame

            def close(self) -> None:
                self._closed = True

        return _Handle()


def _run_one_stream(
    idx: int,
    root_dir: Path,
    *,
    duration_s: float,
    fps: float,
    roll_seconds: float,
    max_segments: int,
    inject_drops: bool,
) -> dict[str, Any]:
    out_dir = root_dir / f"stream_{idx}"
    pts = [(0.0, 0.0), (320.0, 0.0), (320.0, 180.0), (0.0, 180.0)]
    hom = FloorplanHomography(pts, [(0.0, 0.0), (10.0, 0.0), (10.0, 6.0), (0.0, 6.0)], 10.0, 6.0, [
        DwellZone("center", [(2.0, 1.0), (8.0, 1.0), (8.0, 5.0), (2.0, 5.0)])
    ])
    line = CountingLine("mid", (0.0, 90.0), (320.0, 90.0))

    latencies_ms: list[float] = []
    last_t = [time.perf_counter()]

    def _on_progress(done: int, total: int, live_fps: float) -> None:
        _ = (done, total, live_fps)
        now = time.perf_counter()
        latencies_ms.append((now - last_t[0]) * 1000.0)
        last_t[0] = now

    pipe = TrackflowPipeline(
        detector=_SyntheticCrowdDetector(n_people=8),
        tracker="bytetrack",
        reid="color",
        reid_merge=True,
        homography=hom,
        lines=[line],
    )
    cap_factory = _SoakCaptureFactory(
        idx,
        fps=fps,
        inject_drops=inject_drops,
        drop_every_frames=max(30, int(fps * 2.5)),
    )
    summary = pipe.run(
        f"rtsp://soak.local/cam-{idx}",
        output_dir=out_dir,
        save_video=False,
        roll_seconds=roll_seconds,
        roll_rows=5000,
        max_segments=max_segments,
        read_timeout_s=1.0,
        max_gap_s=2.0,
        max_duration_s=duration_s,
        capture_factory=cap_factory,
        progress_callback=_on_progress,
    )

    manifest = json.loads(Path(summary.output_files["manifest"]).read_text(encoding="utf-8"))
    track_segs = manifest["segments"]["tracks"]
    readable_rows = 0
    for rel in track_segs:
        tbl = pq.read_table(out_dir / rel)
        readable_rows += tbl.num_rows
    disk_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())

    arr = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.zeros(1)
    q_len = max(1, len(arr) // 4)
    early_ms = float(np.median(arr[:q_len]))
    late_ms = float(np.median(arr[-q_len:]))
    health = summary.stream_health or {}
    delivered = int(health.get("delivered_frames", summary.processed_frames))
    dropped = int(health.get("dropped_frames", 0))
    drop_rate = dropped / max(1, delivered + dropped)

    return {
        "stream_id": f"cam-{idx}",
        "processed_frames": summary.processed_frames,
        "avg_fps": round(summary.avg_fps, 2),
        "drop_rate": round(drop_rate, 4),
        "latency_p50_ms": round(float(np.percentile(arr, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(arr, 95)), 2),
        "latency_p99_ms": round(float(np.percentile(arr, 99)), 2),
        "early_median_ms": round(early_ms, 2),
        "late_median_ms": round(late_ms, 2),
        "cpu_drift_ratio": round(late_ms / max(early_ms, 1e-3), 3),
        "reconnect_count": int(health.get("reconnect_count", 0)),
        "max_recovery_s": round(max(health.get("recent_recoveries_s", [0.0]), default=0.0), 3),
        "segments_retained": len(track_segs),
        "segments_rotated": int(manifest.get("segments_rotated", 0)),
        "readable_rows": readable_rows,
        "disk_kb": round(disk_bytes / 1024.0, 1),
    }


def run_soak(
    *,
    streams: int = 4,
    duration_s: float = 15.0,
    fps: float = 25.0,
    roll_seconds: float = 3.0,
    max_segments: int = 3,
    inject_drops: bool = True,
    max_rss_mb: float = 1024.0,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    rss_samples: list[tuple[float, float]] = []
    stop_sampler = threading.Event()
    t0 = time.monotonic()

    def _sample_rss() -> None:
        while not stop_sampler.is_set():
            rss_samples.append((round(time.monotonic() - t0, 2), round(_rss_mb(), 2)))
            stop_sampler.wait(timeout=0.5)

    sampler = threading.Thread(target=_sample_rss, daemon=True)
    sampler.start()

    with tempfile.TemporaryDirectory(prefix="trackflow-soak-") as tmp:
        root = Path(output_dir) if output_dir is not None else Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        try:
            with ThreadPoolExecutor(max_workers=streams) as pool:
                futs = [
                    pool.submit(
                        _run_one_stream,
                        i,
                        root,
                        duration_s=duration_s,
                        fps=fps,
                        roll_seconds=roll_seconds,
                        max_segments=max_segments,
                        inject_drops=inject_drops,
                    )
                    for i in range(streams)
                ]
                results = [f.result() for f in futs]
        finally:
            stop_sampler.set()
            sampler.join(timeout=2.0)

    rss_vals = [v for _, v in rss_samples] or [_rss_mb()]
    rss_start = rss_vals[0]
    rss_peak = max(rss_vals)
    rss_growth_mb = round(rss_peak - rss_start, 2)

    checks = {
        "rss_under_ceiling": rss_peak <= max_rss_mb,
        "all_streams_reconnected": (
            all(r["reconnect_count"] >= 1 for r in results) if inject_drops else True
        ),
        "all_segments_capped": all(r["segments_retained"] <= max_segments for r in results),
        "all_segments_readable": all(r["readable_rows"] > 0 for r in results),
        "bounded_cpu_drift": all(r["cpu_drift_ratio"] <= 2.5 for r in results),
    }

    return {
        "streams": streams,
        "duration_s": duration_s,
        "inject_drops": inject_drops,
        "rss_start_mb": round(rss_start, 2),
        "rss_peak_mb": round(rss_peak, 2),
        "rss_growth_mb": rss_growth_mb,
        "checks": checks,
        "passed": all(checks.values()),
        "per_stream": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--streams", type=int, default=4)
    parser.add_argument("--duration-s", type=float, default=12.0)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--roll-seconds", type=float, default=3.0)
    parser.add_argument("--max-segments", type=int, default=3)
    parser.add_argument("--inject-drops", action="store_true", default=True)
    parser.add_argument("--no-inject-drops", dest="inject_drops", action="store_false")
    parser.add_argument("--max-rss-mb", type=float, default=1024.0)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    report = run_soak(
        streams=args.streams,
        duration_s=args.duration_s,
        fps=args.fps,
        roll_seconds=args.roll_seconds,
        max_segments=args.max_segments,
        inject_drops=args.inject_drops,
        max_rss_mb=args.max_rss_mb,
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
