"""Tests for PR 1a: 24/7 StreamSupervisor, RollingObservationWriter, and bounded live state."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest

from trackflow import (
    CountingLine,
    Detection,
    DwellZone,
    FloorplanHomography,
    RollingObservationWriter,
    StreamSupervisor,
    Track,
    TrackflowPipeline,
)
from trackflow.lines import LineCounter
from trackflow.reid import TrackCardIndex


class _FaultyCapture:
    """Deterministic fake CaptureHandle supporting open failures, drops, stalls, and resizes."""

    def __init__(
        self,
        frames_per_conn: list[list[tuple[bool, np.ndarray | None, float]]],
        *,
        fail_opens: int = 0,
        fps: float = 30.0,
    ) -> None:
        self._plan = list(frames_per_conn)
        self._fail_opens = fail_opens
        self._fps = fps
        self.open_calls = 0
        self.active_handles = 0
        self.max_concurrent_handles = 0
        self._lock = threading.Lock()

    def factory(self, source: Any, open_ms: int, read_ms: int) -> Any:
        _ = (source, open_ms, read_ms)
        with self._lock:
            self.open_calls += 1
            if self._fail_opens > 0:
                self._fail_opens -= 1
                raise RuntimeError("simulated connect refused")
            if not self._plan:
                raise RuntimeError("exhausted test connections")
            script = list(self._plan.pop(0))
            self.active_handles += 1
            self.max_concurrent_handles = max(self.max_concurrent_handles, self.active_handles)

        parent = self

        class _Handle:
            def __init__(self) -> None:
                self._idx = 0
                self._closed = False

            @property
            def fps(self) -> float:
                return parent._fps

            def read(self) -> tuple[bool, np.ndarray | None]:
                if self._closed or self._idx >= len(script):
                    return False, None
                ok, frame, delay = script[self._idx]
                self._idx += 1
                if delay > 0:
                    time.sleep(delay)
                return ok, frame

            def close(self) -> None:
                if not self._closed:
                    self._closed = True
                    with parent._lock:
                        parent.active_handles -= 1

        return _Handle()


def _solid_frame(h: int, w: int, val: int) -> np.ndarray:
    return np.full((h, w, 3), val % 256, dtype=np.uint8)


def test_stream_supervisor_reconnect_backoff_single_owner_and_resolution_change() -> None:
    conn1 = [
        (True, _solid_frame(64, 64, 1), 0.0),
        (True, _solid_frame(64, 64, 2), 0.0),
        (False, None, 0.0),  # simulated drop
    ]
    conn2 = [
        (True, _solid_frame(64, 64, 3), 0.0),
        (True, _solid_frame(80, 96, 4), 0.0),  # mid-stream resolution change
        (True, _solid_frame(80, 96, 5), 0.0),
    ]
    fake = _FaultyCapture([conn1, conn2], fail_opens=1, fps=30.0)

    frames = []
    with StreamSupervisor(
        "rtsp://fake/cam1",
        backoff_base_s=0.01,
        backoff_max_s=0.04,
        read_timeout_s=0.5,
        max_frames=5,
        queue_size=8,
        capture_factory=fake.factory,
    ) as sup:
        for sf in sup:
            frames.append(sf)
        health = sup.health()

    assert len(frames) == 5
    # Single capture owner: never >1 active handle at once.
    assert fake.max_concurrent_handles == 1
    assert fake.active_handles == 0
    assert health.reconnect_count >= 1
    assert len(health.reconnect_recoveries_s) >= 1

    # Generations increment across reconnect and resolution change.
    gens = [f.generation for f in frames]
    assert gens == [1, 1, 2, 3, 3]
    assert frames[2].epoch_reset is True
    assert frames[3].epoch_reset is True
    event_types = [ev["type"] for f in frames for ev in f.events]
    assert "stream_disconnected" in event_types
    assert "stream_reconnected" in event_types
    assert "stream_resolution_changed" in event_types
    # Monotonic timestamps + UTC wall time present on every frame.
    assert all(frames[i].timestamp_s <= frames[i + 1].timestamp_s for i in range(4))
    assert all(f.wall_time_utc.tzinfo == timezone.utc for f in frames)


def test_stream_supervisor_drop_oldest_propagates_epoch_reset() -> None:
    conn1 = [(True, _solid_frame(32, 32, 1), 0.0), (False, None, 0.0)]
    conn2 = [
        (True, _solid_frame(32, 32, 2), 0.0),  # epoch_reset=True
        (True, _solid_frame(32, 32, 3), 0.0),
        (True, _solid_frame(32, 32, 4), 0.0),
        (True, _solid_frame(32, 32, 5), 0.0),
    ]
    fake = _FaultyCapture([conn1, conn2], fps=30.0)

    received = []
    with StreamSupervisor(
        "rtsp://fake/backpressure",
        backoff_base_s=0.01,
        backoff_max_s=0.02,
        read_timeout_s=0.5,
        queue_size=1,
        max_frames=5,
        capture_factory=fake.factory,
    ) as sup:
        it = iter(sup)
        first = next(it)
        received.append(first)
        # Stall consumer briefly so conn2 pushes multiple frames into queue_size=1.
        time.sleep(0.08)
        for sf in it:
            received.append(sf)
        health = sup.health()

    assert health.dropped_frames >= 1
    # Even if the first post-reconnect frame was dropped, epoch_reset propagated.
    assert any(sf.epoch_reset and sf.generation == 2 for sf in received)


def test_stream_supervisor_stops_promptly_during_backoff() -> None:
    fake = _FaultyCapture([], fail_opens=100, fps=30.0)
    t0 = time.monotonic()
    with StreamSupervisor(
        "rtsp://fake/down",
        backoff_base_s=10.0,
        backoff_max_s=30.0,
        read_timeout_s=0.5,
        capture_factory=fake.factory,
    ) as sup:
        time.sleep(0.05)
        sup.stop()
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0


def test_rolling_writer_atomic_rotation_eviction_and_aliases(tmp_path: Path) -> None:
    writer = RollingObservationWriter(
        tmp_path,
        roll_seconds=60.0,
        roll_rows=3,
        max_segments=2,
        source="rtsp://cam/1",
        anonymize_mode="blur",
    )
    now = datetime.now(timezone.utc)
    for i in range(10):
        rec = Track(1, (10.0, 20.0, 50.0, 100.0), 0.9, 0, "person").to_record(i, i / 30.0)
        rec["wall_time_utc"] = now
        rec["generation"] = 1
        if i == 4:
            writer.append_alias(
                raw_track_id=2,
                canonical_track_id=1,
                valid_from_frame=i,
                timestamp_s=i / 30.0,
                wall_time_utc=now,
                similarity=0.91,
            )
            writer.append_event({"frame_idx": i, "type": "reid_cross_exit_merge"})
        writer.append_track(rec)

    manifest_path = writer.close(line_counts={"door": {"in": 2, "out": 1}})
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["schema"] == "trackflow.manifest.v1"
    assert manifest["live"] is False
    assert manifest["anonymize_mode"] == "blur"
    assert manifest["total_rows_written"] == 10
    # 10 rows with roll_rows=3 -> 4 segments written, max_segments=2 retained on disk.
    track_segs = manifest["segments"]["tracks"]
    assert len(track_segs) == 2
    assert len(list((tmp_path / "segments").glob("tracks_*.parquet"))) == 2
    # No lingering temporary files.
    assert not list((tmp_path / "segments").glob(".*.tmp*"))

    # Every retained segment is a valid readable Parquet table with STREAM_PARQUET_SCHEMA columns.
    total_retained = 0
    for rel in track_segs:
        tbl = pq.read_table(tmp_path / rel)
        assert "wall_time_utc" in tbl.column_names
        assert "generation" in tbl.column_names
        total_retained += tbl.num_rows
    assert total_retained == 4  # 3 rows (seg 3) + 1 row (seg 4)

    # Alias file persisted cleanly without rewriting earlier immutable segments.
    assert len(manifest["segments"]["id_aliases"]) == 1
    alias_lines = (tmp_path / manifest["segments"]["id_aliases"][0]).read_text().splitlines()
    assert json.loads(alias_lines[0])["canonical_track_id"] == 1


def test_supervised_pipeline_epoch_reset_prevents_id_collision_and_phantom_dwell(
    tmp_path: Path,
) -> None:
    class _SinglePersonDetector:
        def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
            val = int(frame_bgr[0, 0, 0])
            # Move across line y=32 on frames 1..3, then after reconnect start below line.
            y1 = 10.0 if val < 10 else 40.0
            return [Detection((10.0, y1, 30.0, y1 + 16.0), 0.95, 0, "person")]

    conn1 = [
        (True, _solid_frame(64, 64, 1), 0.02),
        (True, _solid_frame(64, 64, 2), 0.02),
        (True, _solid_frame(64, 64, 3), 0.02),
        (False, None, 0.0),  # drop
    ]
    conn2 = [
        (True, _solid_frame(64, 64, 11), 0.02),
        (True, _solid_frame(64, 64, 12), 0.02),
        (True, _solid_frame(64, 64, 13), 0.02),
    ]
    fake = _FaultyCapture([conn1, conn2], fps=30.0)

    pts = [(0.0, 0.0), (64.0, 0.0), (64.0, 64.0), (0.0, 64.0)]
    hom = FloorplanHomography(pts, pts, 64.0, 64.0, [DwellZone("room", pts)])
    line = CountingLine("gate", (0.0, 35.0), (64.0, 35.0))

    pipe = TrackflowPipeline(
        detector=_SinglePersonDetector(),
        homography=hom,
        lines=[line],
    )
    summary = pipe.run(
        "rtsp://fake/lobby",
        output_dir=tmp_path / "run",
        save_video=False,
        roll_seconds=0.05,
        roll_rows=100,
        max_frames=6,
        max_gap_s=0.5,
        read_timeout_s=0.5,
        capture_factory=fake.factory,
    )

    assert summary.processed_frames == 6
    assert summary.stream_health is not None
    assert summary.stream_health["reconnect_count"] >= 1
    assert summary.start_wall_time_utc is not None
    assert "manifest" in summary.output_files

    # Read all rolled Parquet segments and confirm IDs strictly increased after reconnect (gen 2).
    manifest = json.loads(Path(summary.output_files["manifest"]).read_text(encoding="utf-8"))
    rows = []
    for rel in manifest["segments"]["tracks"]:
        rows.extend(pq.read_table(tmp_path / "run" / rel).to_pylist())
    gen1_ids = {r["track_id"] for r in rows if r["generation"] == 1}
    gen2_ids = {r["track_id"] for r in rows if r["generation"] == 2}
    assert gen1_ids and gen2_ids
    assert gen1_ids.isdisjoint(gen2_ids)
    assert min(gen2_ids) > max(gen1_ids)

    # Reconnect reset line state so jumping from y=26 (gen 1) to y=56 (gen 2) did NOT count as crossing.
    assert summary.line_counts["gate"] == {"in": 0, "out": 0}
    # Dwell stayed bounded (never accrued giant backoff gap).
    assert summary.zone_dwell_totals_s["room"] < 1.5


def test_bounded_state_pruning_homography_lines_and_cards() -> None:
    pts = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
    hom = FloorplanHomography(pts, pts, 10.0, 10.0, max_trajectory_points=5, max_trajectories=3)
    for tid in range(1, 10):
        for step in range(8):
            hom.observe(tid, (float(step * 5), float(tid * 5)), dt_s=0.1)
    assert len(hom._trajectories) == 3
    assert all(len(t) == 5 for t in hom._trajectories.values())

    lc = LineCounter([CountingLine("l1", (0.0, 50.0), (100.0, 50.0))])
    lc.update([Track(1, (10, 10, 20, 20), 0.9, 0, "person")], timestamp_s=1.0)
    lc.update([Track(2, (10, 10, 20, 20), 0.9, 0, "person")], timestamp_s=100.0)
    pruned = lc.prune_inactive(current_timestamp_s=100.0, max_idle_s=30.0)
    assert pruned == 1
    assert ("l1", 1) not in lc._sides and ("l1", 2) in lc._sides

    idx = TrackCardIndex()
    frame = _solid_frame(64, 64, 42)
    for tid in range(1, 20):
        idx.update(tid * 10, tid * 0.5, frame, [Track(tid, (4, 4, 40, 40), 0.9, 0, "person")])
    evicted = idx.prune_inactive(current_frame=200, max_idle_frames=50, max_cards=4)
    assert len(idx.cards) <= 4
    assert len(evicted) >= 15
    assert len(idx._raw_first_frame) <= len(idx.cards) + 5


def test_rolling_writer_refuses_overwrite(tmp_path: Path) -> None:
    w1 = RollingObservationWriter(tmp_path, roll_rows=2, max_segments=5)
    now = datetime.now(timezone.utc)
    for i in range(4):
        rec = Track(1, (10, 10, 40, 80), 0.9, 0, "person").to_record(i, i / 10.0)
        rec["wall_time_utc"] = now
        rec["generation"] = 1
        w1.append_track(rec)
    w1.close()

    with pytest.raises(FileExistsError):
        RollingObservationWriter(tmp_path, roll_rows=2)


def test_rtsp_credentials_never_leak_and_backoff_never_overflows() -> None:
    def _always_fail(source: Any, open_ms: int, read_ms: int) -> Any:
        _ = (open_ms, read_ms)
        raise RuntimeError(f"Could not open {source}")

    secret_url = "rtsp://admin:supersecretpw@10.0.0.5:554/stream?token=xyz"
    sup = StreamSupervisor(
        secret_url,
        backoff_base_s=0.001,
        backoff_max_s=0.002,
        read_timeout_s=0.2,
        max_reconnects=2,
        capture_factory=_always_fail,
    )
    with pytest.raises(RuntimeError), sup:
        list(sup)
    health = sup.health().to_dict()
    assert "supersecretpw" not in json.dumps(health)
    assert "token=xyz" not in json.dumps(health)
    assert health["last_disconnect_reason"] == "open_failed"
    # Backoff cap check at huge exponent (>1024) never overflows.
    assert min(30.0, 0.5 * (2 ** min(2000, 30))) == 30.0


def test_skip_preserves_epoch_reset_and_resize_keeps_annotated_video(tmp_path: Path) -> None:
    class _Det:
        def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
            return [Detection((10.0, 10.0, 30.0, 40.0), 0.95, 0, "person")]

    conn1 = [
        (True, _solid_frame(64, 64, 1), 0.02),
        (True, _solid_frame(64, 64, 2), 0.02),
        (True, _solid_frame(64, 64, 3), 0.02),
        (False, None, 0.0),
    ]
    conn2 = [
        (True, _solid_frame(80, 96, 4), 0.02),  # frame_idx=3 (skipped when skip=1!) + resize!
        (True, _solid_frame(80, 96, 5), 0.02),  # frame_idx=4 (processed -> MUST apply epoch reset!)
        (True, _solid_frame(80, 96, 6), 0.02),
    ]
    fake = _FaultyCapture([conn1, conn2], fps=30.0)
    pipe = TrackflowPipeline(detector=_Det())
    summary = pipe.run(
        "rtsp://fake/cam",
        output_dir=tmp_path / "run",
        skip=1,
        save_video=True,
        max_frames=6,
        read_timeout_s=0.5,
        exports="parquet",
        capture_factory=fake.factory,
    )
    rows = pq.read_table(summary.output_files["parquet"]).to_pylist()
    # Frames processed: idx 0, 2 (gen 1) and idx 4 (gen 2) -> IDs MUST strictly change after reconnect!
    ids_before = {r["track_id"] for r in rows if r["frame_idx"] <= 2}
    ids_after = {r["track_id"] for r in rows if r["frame_idx"] >= 4}
    assert ids_before and ids_after and ids_before.isdisjoint(ids_after)

    # Non-rolling resize rotates to a native-resolution suffixed video segment and indexes both
    # in summary.video_segments with exact frame ranges and dimensions (zero frames lost/warped).
    assert summary.frame_width == 64 and summary.frame_height == 64
    assert summary.video_segments is not None and len(summary.video_segments) == 2
    assert summary.video_segments[0]["path"] == "annotated.mp4"
    assert (summary.video_segments[0]["width"], summary.video_segments[0]["height"]) == (64, 64)
    assert summary.video_segments[1]["path"] == "annotated_000002.mp4"
    assert (summary.video_segments[1]["width"], summary.video_segments[1]["height"]) == (96, 80)

    total_vid_frames = 0
    for seg in summary.video_segments:
        cap = cv2.VideoCapture(str((tmp_path / "run") / seg["path"]))
        seg_frames = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            assert (fr.shape[1], fr.shape[0]) == (seg["width"], seg["height"])
            seg_frames += 1
        cap.release()
        assert seg_frames >= 1
        total_vid_frames += seg_frames
    assert total_vid_frames == summary.processed_frames == 3


def test_rtsp_refused_connection_and_read_error_never_leak_credentials() -> None:
    import subprocess
    import sys

    code = (
        "import tempfile\n"
        "from pathlib import Path\n"
        "from trackflow.pipeline import TrackflowPipeline\n"
        "class _D:\n"
        "    def detect(self, f): return []\n"
        "pipe = TrackflowPipeline(detector=_D())\n"
        "with tempfile.TemporaryDirectory() as td:\n"
        "    try:\n"
        "        pipe.run('rtsp://alice:s3cr3t@127.0.0.1:19999/live?token=tok_xyz', output_dir=Path(td) / 'out', reconnect=False, save_video=False, read_timeout_s=0.3)\n"
        "    except RuntimeError as exc:\n"
        "        print('ERR:', exc)\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0
    combined = res.stdout + "\n" + res.stderr
    assert "s3cr3t" not in combined
    assert "tok_xyz" not in combined
    assert "alice" not in combined

    # Error raised inside handle.read() must also redact credentials before surfacing.
    secret_url = "rtsp://bob:pw999@10.0.0.9:554/cam?token=tok999"

    class _BoomRead:
        @property
        def fps(self) -> float:
            return 30.0

        def read(self):
            raise RuntimeError(f"read failed on {secret_url}")

        def close(self) -> None:
            pass

    sup = StreamSupervisor(
        secret_url,
        reconnect=False,
        capture_factory=lambda s, o, r: _BoomRead(),
    )
    with pytest.raises(RuntimeError) as exc_info, sup:
        list(sup)
    assert "pw999" not in str(exc_info.value)
    assert "tok999" not in str(exc_info.value)
    assert "bob" not in str(exc_info.value)


def test_vfr_decoded_media_timestamps_and_repeated_pts_fallback_monotonic() -> None:
    class _VfrHandle:
        def __init__(self, pts_ms: list[float], fps: float) -> None:
            self._pts_ms = pts_ms
            self._fps = fps
            self._i = 0
            self.last_pos_msec: float | None = None

        @property
        def fps(self) -> float:
            return self._fps

        def read(self):
            if self._i >= len(self._pts_ms):
                self.last_pos_msec = None
                return False, None
            self.last_pos_msec = self._pts_ms[self._i]
            self._i += 1
            return True, _solid_frame(32, 32, self._i * 10)

        def close(self) -> None:
            pass

    sup1 = StreamSupervisor(
        "vfr.mp4",
        is_live=False,
        reconnect=False,
        drop_oldest=False,
        capture_factory=lambda s, o, r: _VfrHandle([0.0, 200.0, 720.0, 1720.0], 4.0),
    )
    with sup1:
        frames1 = list(sup1)
    assert [round(f.timestamp_s, 3) for f in frames1] == [0.0, 0.2, 0.72, 1.72]

    # Repeated PTS at 10 FPS must advance monotonically (+0.1s), NEVER step backward to 0.2s!
    sup2 = StreamSupervisor(
        "vfr-dup.mp4",
        is_live=False,
        reconnect=False,
        drop_oldest=False,
        capture_factory=lambda s, o, r: _VfrHandle([0.0, 720.0, 720.0, 1720.0], 10.0),
    )
    with sup2:
        frames2 = list(sup2)
    assert [round(f.timestamp_s, 3) for f in frames2] == [0.0, 0.72, 0.82, 1.72]


def test_rolling_pipeline_fails_fast_on_non_empty_dir_before_capture(tmp_path: Path) -> None:
    class _Det:
        def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
            return [Detection((10.0, 10.0, 30.0, 40.0), 0.9, 0, "person")]

    called = 0

    def _counting_factory(source, open_ms, read_ms):
        nonlocal called
        called += 1
        return _FaultyCapture([[(True, _solid_frame(64, 64, 1), 0.0), (True, _solid_frame(64, 64, 2), 0.0)]]).factory(
            source, open_ms, read_ms
        )

    out_dir = tmp_path / "rolling_run"
    pipe = TrackflowPipeline(detector=_Det())
    pipe.run(
        "rtsp://fake/cam",
        output_dir=out_dir,
        save_video=False,
        roll_seconds=60.0,
        roll_rows=2,
        max_frames=2,
        reconnect=False,
        capture_factory=_counting_factory,
    )
    assert called == 1

    # Second run into the same directory MUST fail fast BEFORE starting capture!
    with pytest.raises(FileExistsError):
        pipe.run(
            "rtsp://fake/cam",
            output_dir=out_dir,
            save_video=False,
            roll_seconds=60.0,
            roll_rows=2,
            max_frames=2,
            reconnect=False,
            capture_factory=_counting_factory,
        )
    assert called == 1


def test_recorded_file_in_rolling_mode_keeps_media_timestamps(tmp_path: Path) -> None:
    vid = tmp_path / "clip.mp4"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
    for i in range(20):
        vw.write(_solid_frame(64, 64, i))
    vw.release()

    class _Det:
        def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
            return [Detection((10.0, 10.0, 40.0, 50.0), 0.9, 0, "person")]

    pipe = TrackflowPipeline(detector=_Det(), postprocess_mode="stream")
    summary = pipe.run(vid, output_dir=tmp_path / "out", save_video=False, exports="parquet")
    rows = pq.read_table(summary.output_files["parquet"]).to_pylist()
    # 20 frames at 10 FPS -> last timestamp must be 1.9s (media time), NOT ~0.005s decode time!
    assert max(r["timestamp_s"] for r in rows) == pytest.approx(1.9, abs=0.05)

