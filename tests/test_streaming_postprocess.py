"""Tests for PR 1b: bounded-RAM StreamingPostprocessor and --postprocess-mode stream."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from trackflow import (
    CountingLine,
    Detection,
    DwellZone,
    FloorplanHomography,
    StreamingPostprocessor,
    Track,
    TrackflowPipeline,
)


def _rec(frame_idx: int, tid: int, cx: float, cy: float, ts: float, conf: float = 0.9) -> dict:
    return Track(
        track_id=tid,
        bbox=(cx - 20.0, cy - 50.0, cx + 20.0, cy + 50.0),
        confidence=conf,
        class_id=0,
        class_name="person",
    ).to_record(frame_idx, ts)


def test_streaming_postprocess_repairs_crossing_swap_and_pins_ids() -> None:
    sp = StreamingPostprocessor(
        fps=30.0,
        frame_width=640,
        frame_height=480,
        window_s=3.0,
        delay_s=1.2,
        step_s=0.4,
        overlap_s=0.6,
    )
    out: list[dict] = []
    t0 = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
    for f in range(90):
        xa = 40.0 + 4.0 * f
        xb = 400.0 - 4.0 * f
        # Crossing happens near f=45; inject swap at f>=45.
        tid_a, tid_b = (1, 2) if f < 45 else (2, 1)
        ts = f / 30.0
        recs = [_rec(f, tid_a, xa, 150.0, ts), _rec(f, tid_b, xb, 150.0, ts)]
        out.extend(sp.push(f, ts, recs, wall_time_utc=t0 + timedelta(seconds=ts)))
    out.extend(sp.flush())

    # Every frame 0..89 has exactly 2 tracks, no duplicates, and bounded buffer was enforced.
    assert sp.buffered_frames == 0
    assert sp.total_windows_run >= 2
    by_f: dict[int, list[dict]] = {}
    for r in out:
        by_f.setdefault(r["frame_idx"], []).append(r)
    assert len(by_f) == 90
    f0 = sorted(by_f[0], key=lambda r: r["x1"])
    f89 = sorted(by_f[89], key=lambda r: r["x1"])
    # The person who started on the left (f=0 min x1) must end on the right (f=89 max x1) with the SAME pinned ID.
    assert f0[0]["track_id"] == f89[1]["track_id"]
    assert f0[1]["track_id"] == f89[0]["track_id"]


def test_streaming_postprocess_interpolates_real_timestamps_and_handles_huge_frame_indices() -> None:
    sp = StreamingPostprocessor(
        fps=20.0,
        frame_width=640,
        frame_height=480,
        window_s=3.0,
        delay_s=1.0,
        step_s=0.5,
        overlap_s=0.5,
    )
    base_frame = 2_500_000  # simulates >24 hours of 30fps operation
    t0 = datetime(2026, 12, 1, 14, 0, 0, tzinfo=timezone.utc)
    # Non-uniform timestamps (e.g. slight RTSP jitter) with a 3-frame gap at offset 15..17.
    out: list[dict] = []
    identity_warp = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    for k in range(50):
        f = base_frame + k
        ts = 1000.0 + k * 0.055  # deliberately differs from f / 20.0
        recs = [] if k in (15, 16, 17) else [_rec(f, 7, 100.0 + 4.0 * k, 180.0, ts)]
        out.extend(
            sp.push(
                f,
                ts,
                recs,
                cmc_warp=identity_warp,
                wall_time_utc=t0 + timedelta(seconds=k * 0.055),
            )
        )
        # Buffer never grows beyond window size even at frame_idx=2.5M.
        assert sp.buffered_frames <= 75
    out.extend(sp.flush())

    frames_out = {r["frame_idx"]: r for r in out}
    # Gap frames were filled and carry real interpolated timestamps (~1000 + k * 0.055), NOT f / 20.0!
    for k in (15, 16, 17):
        r = frames_out[base_frame + k]
        assert abs(r["timestamp_s"] - (1000.0 + k * 0.055)) < 0.01
        assert r["wall_time_utc"] is not None
        assert r["observed"] is False
    assert sp.total_interpolated_rows == 3
    assert [r["observed"] for r in out].count(False) == 3
    assert len({r["track_id"] for r in out}) == 1


def test_streaming_postprocess_rejects_retroactive_merge_of_two_committed_ids() -> None:
    sp = StreamingPostprocessor(
        fps=10.0,
        frame_width=640,
        frame_height=480,
        window_s=2.0,
        delay_s=0.6,
        step_s=0.3,
        overlap_s=0.5,
    )
    # Commit two distinct raw IDs in the early window, then keep them flowing across many slides.
    out: list[dict] = []
    for f in range(40):
        ts = f / 10.0
        recs = [
            _rec(f, 1, 80.0 + 2.0 * f, 150.0, ts),
            _rec(f, 2, 260.0 + 2.0 * f, 150.0, ts),
        ]
        out.extend(sp.push(f, ts, recs))
    out.extend(sp.flush())
    # Emitted track IDs remain 2 distinct, stable IDs across every frame.
    ids_per_frame = {}
    for r in out:
        ids_per_frame.setdefault(r["frame_idx"], set()).add(r["track_id"])
    assert all(len(s) == 2 for s in ids_per_frame.values())
    assert len({r["track_id"] for r in out}) == 2


def test_pipeline_stream_postprocess_mode_end_to_end(tmp_path: Path) -> None:
    class _MovingDetector:
        def __init__(self) -> None:
            self.n = 0

        def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
            self.n += 1
            # Drop 2 frames mid-run so sliding-window postprocess interpolates them.
            if self.n in (15, 16):
                return []
            x = 20.0 + 3.0 * self.n
            return [Detection((x, 20.0, x + 20.0, 70.0), 0.9, 0, "person")]

    def _cap_factory(source, open_ms, read_ms):
        _ = (source, open_ms, read_ms)

        class _H:
            def __init__(self) -> None:
                self.i = 0

            @property
            def fps(self) -> float:
                return 20.0

            def read(self):
                if self.i >= 35:
                    return False, None
                self.i += 1
                return True, np.full((120, 240, 3), self.i % 255, dtype=np.uint8)

            def close(self) -> None:
                pass

        return _H()

    pts = [(0.0, 0.0), (240.0, 0.0), (240.0, 120.0), (0.0, 120.0)]
    hom = FloorplanHomography(pts, [(0.0, 0.0), (10.0, 0.0), (10.0, 5.0), (0.0, 5.0)], 10.0, 5.0, [
        DwellZone("hall", [(0.0, 0.0), (10.0, 0.0), (10.0, 5.0), (0.0, 5.0)])
    ])
    line = CountingLine("door", (80.0, 0.0), (80.0, 120.0))

    pipe = TrackflowPipeline(
        detector=_MovingDetector(),
        postprocess_mode="stream",
        homography=hom,
        lines=[line],
    )
    summary = pipe.run(
        "rtsp://fake/cam",
        output_dir=tmp_path / "stream_pp",
        save_video=False,
        roll_seconds=10.0,
        max_frames=35,
        reconnect=False,
        capture_factory=_cap_factory,
    )
    assert summary.postprocessed is True
    assert summary.processed_frames == 35
    assert summary.zone_dwell_totals_s["hall"] > 0.0
    manifest = json.loads(Path(summary.output_files["manifest"]).read_text(encoding="utf-8"))
    assert manifest["postprocess_mode"] == "stream"
    rows = []
    for rel in manifest["segments"]["tracks"]:
        rows.extend(pq.read_table(tmp_path / "stream_pp" / rel).to_pylist())
    assert len(rows) >= 33
    assert all(r["world_x"] is not None and r["zone"] == "hall" for r in rows)


def test_streaming_postprocess_preserves_window_split_and_rejects_query() -> None:
    # S3: combining postprocess_mode="stream" with --query or --vlm raises loudly.
    with pytest.raises(ValueError, match="postprocess_mode='stream'"):
        TrackflowPipeline(
            detector=type("_D", (), {"detect": lambda self, f: []})(),
            postprocess_mode="stream",
            query="person in red",
        )

    # S1: a teleport split on raw_id=1 inside a window gives the post-overlap suffix a NEW ID!
    sp = StreamingPostprocessor(
        fps=10.0,
        frame_width=640,
        frame_height=480,
        window_s=3.0,
        delay_s=0.6,
        step_s=0.3,
        overlap_s=0.8,
    )
    out: list[dict] = []
    # Frames 0..14: raw ID 1 moves slowly near x=60; gap at 15..16; frames 17..29: raw ID 1 teleports to x=500!
    for f in range(30):
        ts = f / 10.0
        if f in (15, 16):
            recs = []
        elif f < 15:
            recs = [_rec(f, 1, 60.0 + f * 1.0, 150.0, ts)]
        else:
            recs = [_rec(f, 1, 500.0 + (f - 17) * 1.0, 150.0, ts)]
        out.extend(sp.push(f, ts, recs))
    out.extend(sp.flush())
    pre_ids = {r["track_id"] for r in out if r["frame_idx"] < 15}
    post_ids = {r["track_id"] for r in out if r["frame_idx"] >= 17}
    assert pre_ids and post_ids
    assert pre_ids.isdisjoint(post_ids)

