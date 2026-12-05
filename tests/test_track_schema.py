"""One observation schema for files and live runs, the observed column, and segment time ranges."""

from __future__ import annotations

import csv
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest

from trackflow import Detection, TrackflowPipeline
from trackflow.inspector import load_run_payload
from trackflow.sinks import PARQUET_SCHEMA
from trackflow.streaming import RollingObservationWriter
from trackflow.tracker import TRACKER_NAMES, create_tracker


def _frame(i: int) -> np.ndarray:
    frame = np.zeros((100, 100, 3), np.uint8)
    frame[0, 0, 0], frame[0, 0, 1] = i % 256, i // 256
    return frame


class _Walker:
    """One person walking down the frame; the frame index is encoded in the top-left pixel."""

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        i = int(frame_bgr[0, 0, 0]) + 256 * int(frame_bgr[0, 0, 1])
        return [Detection((40.0, 10.0 + i, 50.0, 30.0 + i), 0.9, 0, "person")]


class _Capture:
    def __init__(self, n: int, delay_s: float = 0.0) -> None:
        self.n, self.delay_s = n, delay_s

    def __call__(self, source: Any, open_ms: int, read_ms: int) -> _Capture:
        self.i = 0
        return self

    @property
    def fps(self) -> float:
        return 30.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.i >= self.n:
            return False, None
        time.sleep(self.delay_s)
        self.i += 1
        return True, _frame(self.i - 1)

    def close(self) -> None:
        pass


def test_file_stream_and_rolling_runs_write_the_same_columns(tmp_path: Path) -> None:
    frames = tmp_path / "frames"
    frames.mkdir()
    for i in range(30):
        cv2.imwrite(str(frames / f"{i:03d}.png"), _frame(i))
    exports = ["parquet", "jsonl", "csv"]
    TrackflowPipeline(detector=_Walker()).run(
        frames, output_dir=tmp_path / "file", save_video=False, exports=exports
    )
    TrackflowPipeline(detector=_Walker()).run(
        "rtsp://fake/door",
        output_dir=tmp_path / "stream",
        save_video=False,
        exports=exports,
        reconnect=False,
        capture_factory=_Capture(30),
    )
    TrackflowPipeline(detector=_Walker(), postprocess_mode="stream").run(
        "rtsp://fake/door",
        output_dir=tmp_path / "stream-pp",
        save_video=False,
        exports=["parquet"],
        reconnect=False,
        capture_factory=_Capture(30),
    )
    TrackflowPipeline(detector=_Walker()).run(
        "rtsp://fake/door",
        output_dir=tmp_path / "rolling",
        roll_seconds=0.05,
        reconnect=False,
        capture_factory=_Capture(30, delay_s=0.01),
    )

    file_rows = pq.read_table(tmp_path / "file" / "tracks.parquet")
    stream_rows = pq.read_table(tmp_path / "stream" / "tracks.parquet")
    stream_pp_rows = pq.read_table(tmp_path / "stream-pp" / "tracks.parquet")
    manifest = json.loads((tmp_path / "rolling" / "manifest.json").read_text())
    segments = [pq.read_table(tmp_path / "rolling" / rel) for rel in manifest["segments"]["tracks"]]
    assert len(segments) > 1
    for table in (file_rows, stream_rows, stream_pp_rows, *segments):
        assert table.schema.equals(PARQUET_SCHEMA)
        assert table.num_rows > 0
        assert set(table["observed"].to_pylist()) == {True}

    # Recorded files have no clock time or stream connection; live runs stamp every row with its
    # frame's read time and connection number.
    assert set(file_rows["generation"].to_pylist()) == {0}
    assert set(stream_rows["generation"].to_pylist()) == {1}
    assert set(file_rows["wall_time_utc"].to_pylist()) == {None}
    assert None not in stream_rows["wall_time_utc"].to_pylist()
    assert None not in stream_pp_rows["wall_time_utc"].to_pylist()
    assert None not in [t for s in segments for t in s["wall_time_utc"].to_pylist()]

    # JSONL and CSV carry the same columns, with clock time as ISO 8601 text.
    for run in ("file", "stream"):
        jsonl = [json.loads(ln) for ln in (tmp_path / run / "tracks.jsonl").read_text().splitlines()]
        assert list(jsonl[0]) == PARQUET_SCHEMA.names
        with (tmp_path / run / "tracks.csv").open(newline="") as fh:
            assert next(csv.reader(fh)) == PARQUET_SCHEMA.names
    stream_jsonl = (tmp_path / "stream" / "tracks.jsonl").read_text().splitlines()
    first_wall = json.loads(stream_jsonl[0])["wall_time_utc"]
    assert first_wall.endswith("Z")
    assert first_wall == stream_rows["wall_time_utc"][0].as_py().isoformat().replace("+00:00", "Z")


@pytest.mark.parametrize("fmt", ["parquet", "csv"])
def test_inspector_serves_wall_time_as_text(tmp_path: Path, fmt: str) -> None:
    run = tmp_path / "run"
    TrackflowPipeline(detector=_Walker()).run(
        "rtsp://fake/door",
        output_dir=run,
        save_video=False,
        exports=[fmt],
        reconnect=False,
        capture_factory=_Capture(10),
    )
    payload = load_run_payload(run)
    walls = [t["wall_time_utc"] for f in payload["frames"] for t in f["tracks"]]
    assert walls and all(isinstance(w, str) and w.endswith("Z") for w in walls)
    json.dumps(payload)


@pytest.mark.parametrize("backend", ["native", "python"])
@pytest.mark.parametrize("name", TRACKER_NAMES)
def test_trackers_only_output_boxes_detected_in_that_frame(
    monkeypatch: pytest.MonkeyPatch, name: str, backend: str
) -> None:
    """``observed`` is true on every tracker row, so no tracker may emit a predicted box."""
    if backend == "python":
        monkeypatch.setenv("TRACKFLOW_BACKEND", "python")
    else:
        monkeypatch.delenv("TRACKFLOW_BACKEND", raising=False)
    tracker = create_tracker(name, use_cmc=False)
    emitted_during_gap = 0
    for f in range(30):
        dets = [Detection((10.0 + 3 * f, 10.0, 50.0 + 3 * f, 110.0), 0.9, 0, "person")]
        if not 10 <= f < 14:  # the second person is missed for 4 frames
            dets.append(Detection((400.0 - 3 * f, 10.0, 440.0 - 3 * f, 110.0), 0.9, 0, "person"))
        tracks = tracker.update(dets)
        for tr in tracks:
            assert max(_iou(tr.bbox, d.bbox) for d in dets) >= 0.5, (f, tr)
        if 10 <= f < 14:
            emitted_during_gap += len(tracks)
    assert emitted_during_gap == 4  # only the first person, once per gap frame


def _iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def test_manifest_records_each_segments_time_range_until_it_is_evicted(tmp_path: Path) -> None:
    t0 = datetime(2026, 12, 5, 9, 0, tzinfo=timezone.utc)
    writer = RollingObservationWriter(tmp_path, roll_seconds=3600, roll_rows=4, max_segments=2)
    for i in range(10):
        wall = t0 + timedelta(seconds=i)
        writer.append_event({"type": "tick", "wall_time_utc": (wall + timedelta(milliseconds=500)).isoformat()})
        row = {name: None for name in PARQUET_SCHEMA.names}
        row.update(frame_idx=i, timestamp_s=float(i), track_id=1, wall_time_utc=wall, generation=0)
        writer.append_track(row)
    writer.append_retired_cards([{"track_id": 1}])
    writer.close()

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    times = manifest["segment_times"]
    retained = [*manifest["segments"]["tracks"], *manifest["segments"]["events"]]
    # Evicted segments drop out, and card segments carry no clock time.
    assert sorted(times) == sorted(retained)
    for rel in manifest["segments"]["tracks"]:
        walls = pq.read_table(tmp_path / rel)["wall_time_utc"].to_pylist()
        first, last = (datetime.fromisoformat(t.replace("Z", "+00:00")) for t in times[rel])
        assert (first, last) == (min(walls), max(walls))
    assert times["segments/tracks_000003.parquet"] == ["2026-12-05T09:00:08Z", "2026-12-05T09:00:09Z"]
    assert times["segments/events_000003.jsonl"] == [
        "2026-12-05T09:00:08.500000Z",
        "2026-12-05T09:00:09.500000Z",
    ]
