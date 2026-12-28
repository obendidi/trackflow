"""MCP queries by camera across runs, (run_id, track_id) keys, coverage, and describe_schema."""

from __future__ import annotations

import json
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("duckdb")

import trackflow.mcp_server as mcp_server
import trackflow.streaming as streaming
from trackflow import Detection, TrackflowPipeline
from trackflow.homography import FloorplanHomography
from trackflow.lines import CountingLine
from trackflow.mcp_server import TrackflowQueryService
from trackflow.multicam import CameraSpec, MultiCameraPipeline
from trackflow.sinks import PARQUET_SCHEMA, TRACK_COLUMN_DOCS
from trackflow.streaming import RollingObservationWriter
from trackflow.types import Track

# Recorded with `uvx --from trackflow-python==0.8.0` (fake detector, --roll-seconds): no
# camera_id, no observed column, and events without wall_time_utc.
V080_RUNS = Path(__file__).parent / "fixtures" / "v0_8_0_runs"
T0 = datetime(2026, 12, 5, 8, 0, tzinfo=timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.isoformat().replace("+00:00", "Z")


def _record_camera_run(
    monkeypatch: pytest.MonkeyPatch,
    run_dir: Path,
    camera_id: str,
    start: datetime,
    seconds: int,
    *,
    close: bool = True,
    roll_rows: int = 60,
    max_segments: int | None = None,
) -> list[datetime]:
    """One person (track 1) in zone "aisle" every second; a door crossing every 30 s.

    Returns the wall times of the crossings.
    """
    monkeypatch.setattr(streaming, "_utc_now", lambda: start)
    writer = RollingObservationWriter(
        run_dir,
        roll_seconds=3600,
        roll_rows=roll_rows,
        max_segments=max_segments,
        extra_manifest={"camera_id": camera_id},
    )
    monkeypatch.undo()
    crossings: list[datetime] = []
    for s in range(seconds):
        wall = start + timedelta(seconds=s)
        if s % 30 == 15:
            crossings.append(wall)
            writer.append_event(
                {
                    "frame_idx": s,
                    "timestamp_s": float(s),
                    "wall_time_utc": _iso(wall),
                    "type": "line_crossed",
                    "line": "door",
                    "direction": "in" if s % 60 == 15 else "out",
                    "track_id": 1,
                    "class_name": "person",
                }
            )
        row = Track(1, (10.0, 10.0, 40.0, 80.0), 0.9, 0, "person", zone="aisle").to_record(
            s, float(s), wall_time_utc=wall, generation=1
        )
        writer.append_track(row)
        writer.mark_complete(wall)
    if close:
        writer.close()
    else:
        # Part of a frame after the last complete one lands in the closed segment too.
        late = start + timedelta(seconds=seconds)
        writer.append_track(
            Track(9, (10.0, 10.0, 40.0, 80.0), 0.9, 0, "person").to_record(
                seconds, float(seconds), wall_time_utc=late, generation=1
            )
        )
        writer.append_event({"type": "line_crossed", "line": "door", "direction": "in", "wall_time_utc": _iso(late)})
        writer.maybe_rotate(force=True)
    return crossings


@pytest.fixture
def door_camera(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Camera "door": run-a 08:00-08:10 (ended), down until 08:12, run-b 08:12-08:20 (live)."""
    runs = tmp_path / "runs"
    a = _record_camera_run(monkeypatch, runs / "run-a", "door", T0, 600)
    b = _record_camera_run(
        monkeypatch, runs / "run-b", "door", T0 + timedelta(minutes=12), 480, close=False
    )
    _record_camera_run(monkeypatch, runs / "run-c", "lobby", T0, 600)
    return {"service": TrackflowQueryService(runs), "crossings": a + b, "runs": runs}


def test_a_camera_window_adds_up_its_runs_and_reports_the_gap(door_camera: dict[str, Any]) -> None:
    service: TrackflowQueryService = door_camera["service"]
    # Bounds off the minute, so the first and last segments also hold crossings outside it.
    lo, hi = T0 + timedelta(minutes=5, seconds=20), T0 + timedelta(minutes=15, seconds=20)
    res = service.query_line_counts(
        camera_id="door", min_wall_time_utc=_iso(lo), max_wall_time_utc=_iso(hi)
    )
    expected = [t for t in door_camera["crossings"] if lo <= t < hi]
    assert res["runs"] == ["run-a", "run-b"]
    assert [(c["line"], c["count_in"] + c["count_out"]) for c in res["crossings"]] == [
        ("door", len(expected))
    ]
    # run-a's last frame is 08:09:59; nothing was recorded until run-b started at 08:12.
    assert res["coverage"] == [
        ["2026-12-05T08:05:20Z", "2026-12-05T08:09:59Z"],
        ["2026-12-05T08:12:00Z", "2026-12-05T08:15:20Z"],
    ]
    assert res["closed_through_utc"] == "2026-12-05T08:19:59Z"
    assert "totals" not in res

    buckets = service.query_line_counts(
        camera_id="door",
        min_wall_time_utc=_iso(lo),
        max_wall_time_utc=_iso(hi),
        bucket_seconds=300,
    )["crossings"]
    per_bucket = {b["bucket_start_utc"]: b["count_in"] + b["count_out"] for b in buckets}
    split = T0 + timedelta(minutes=10, seconds=20)
    assert per_bucket == {
        "2026-12-05T08:05:20Z": sum(1 for t in expected if t < split),
        "2026-12-05T08:10:20Z": sum(1 for t in expected if t >= split),
    }


@pytest.mark.parametrize("from_0_10_0", [False, True])
def test_coverage_leaves_out_segments_deleted_by_max_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, from_0_10_0: bool
) -> None:
    # Ten one-minute segments, of which --max-segments keeps the last three (08:07-08:10).
    crossings = _record_camera_run(
        monkeypatch, tmp_path / "run-a", "door", T0, 600, max_segments=3
    )
    kept_from = "2026-12-05T08:06:59.000001Z"
    if from_0_10_0:  # its manifests don't say what was deleted
        path = tmp_path / "run-a" / "manifest.json"
        manifest = json.loads(path.read_text())
        del manifest["deleted_through_utc"]
        path.write_text(json.dumps(manifest))
        kept_from = "2026-12-05T08:07:00Z"
    service = TrackflowQueryService(tmp_path)

    lo, hi = T0 + timedelta(minutes=1), T0 + timedelta(minutes=5)
    window = {"camera_id": "door", "min_wall_time_utc": _iso(lo), "max_wall_time_utc": _iso(hi)}
    assert sum(lo <= t < hi for t in crossings) == 8
    counts = service.query_line_counts(**window)
    # Those eight crossings are deleted, so the window is unknown, not a recorded zero.
    assert (counts["crossings"], counts["coverage"]) == ([], [])
    assert service.query_dwell(**window)["coverage"] == []

    # A window that is partly deleted is covered only where data is left.
    window["max_wall_time_utc"] = _iso(T0 + timedelta(minutes=9))
    dwell = service.query_dwell(**window)
    assert dwell["coverage"] == [[kept_from, "2026-12-05T08:09:00Z"]]
    assert dwell["zones"][0]["observations"] == 120
    sql = service.query_sql(None, "SELECT count(*) AS n FROM tracks", **window)
    # SQL can read any view, so it is covered only where both tracks and events are left.
    sql_from = "2026-12-05T08:07:15Z" if from_0_10_0 else kept_from
    assert sql["coverage"] == [[sql_from, "2026-12-05T08:09:00Z"]]
    assert sql["rows"] == [{"n": 120}]
    # The same window asked by run_id says the same.
    by_run = {**window, "camera_id": None}
    assert service.query_dwell("run-a", **by_run)["coverage"] == dwell["coverage"]
    if not from_0_10_0:
        # Events only fill a segment when something happens, so theirs reach back further.
        assert service.query_line_counts(**window)["coverage"] == [
            ["2026-12-05T08:06:45.000001Z", "2026-12-05T08:09:00Z"]
        ]


def test_coverage_leaves_out_time_the_camera_sent_no_frames(tmp_path: Path) -> None:
    class Capture:
        """Connects slowly, then sends 60 frames with a dropout in the middle."""

        fps = 30.0
        i = 0

        def read(self) -> tuple[bool, np.ndarray | None]:
            time.sleep({0: 0.8, 30: 0.8}.get(self.i, 0.01))
            self.i += 1
            return self.i <= 60, np.zeros((100, 100, 3), np.uint8)

        def close(self) -> None:
            pass

    class Person:
        def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
            return [Detection((40.0, 20.0, 60.0, 80.0), 0.9, 0, "person")]

    TrackflowPipeline(detector=Person()).run(
        "rtsp://fake/door",
        output_dir=tmp_path / "run-a",
        save_video=False,
        reconnect=False,
        roll_seconds=0.1,
        max_gap_s=0.4,
        camera_id="door",
        capture_factory=lambda *_: Capture(),
    )
    service = TrackflowQueryService(tmp_path)
    manifest = json.loads((tmp_path / "run-a" / "manifest.json").read_text())
    slow_start, dropout = manifest["gaps_utc"]
    assert slow_start[0] == manifest["start_wall_time_utc"]
    expected = [[slow_start[1], dropout[0]], [dropout[1], manifest["closed_through_utc"]]]
    assert service.query_line_counts("run-a")["coverage"] == expected
    by_camera = service.query_line_counts(
        camera_id="door", min_wall_time_utc=manifest["start_wall_time_utc"]
    )
    assert by_camera["coverage"] == expected
    # Every recorded row is inside the coverage.
    rows = service.query_sql(
        "run-a", "SELECT DISTINCT epoch_us(wall_time_utc) AS t FROM tracks", limit=2000
    )["rows"]
    spans = [[datetime.fromisoformat(t.replace("Z", "+00:00")) for t in s] for s in expected]
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    seen = [epoch + timedelta(microseconds=r["t"]) for r in rows]
    assert len(seen) > 30 and all(any(a <= t <= b for a, b in spans) for t in seen)


def _record_multicam_run(run_dir: Path, *silent_at: dict[int, float] | None, **run_kwargs: Any) -> None:
    """Cameras at 20 fps see one person pace across the line "mid".

    Each ``silent_at`` is a camera: the seconds it pauses before the given frames, or ``None``
    for one that never connects.
    """

    class Capture:
        fps = 20.0
        i = 0

        def __init__(self, pauses: dict[int, float] | None) -> None:
            if pauses is None:
                raise RuntimeError("camera offline")
            self.pauses = pauses

        def read(self) -> tuple[bool, np.ndarray]:
            time.sleep(self.pauses.get(self.i, 0.05))
            self.i += 1
            frame = np.zeros((100, 100, 3), np.uint8)
            frame[0, 0] = int(50 + 30 * np.sin(time.monotonic() * 4))
            return True, frame

        def close(self) -> None:
            pass

    class Person:
        def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
            x = float(frame_bgr[0, 0, 0])
            return [Detection((x - 10, 20.0, x + 10, 60.0), 0.9, 0, "person")]

    corners = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
    floor = [(x / 10, y / 10) for x, y in corners]
    MultiCameraPipeline(
        [
            CameraSpec(
                f"cam{i}",
                f"rtsp://fake/{i}",
                FloorplanHomography(corners, floor, 10.0, 10.0),
                capture_factory=lambda *_, pauses=pauses: Capture(pauses),
            )
            for i, pauses in enumerate(silent_at)
        ],
        detector=Person(),
        min_hits=1,
        world_lines=[CountingLine("mid", (5.0, 0.0), (5.0, 10.0))],
    ).run(output_dir=run_dir, **run_kwargs)


def _inside(when: str, spans: list[list[str]]) -> bool:
    return any(_utc(a) <= _utc(when) <= _utc(b) for a, b in spans)


def _utc(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def test_multicam_coverage_is_when_every_camera_recorded(tmp_path: Path) -> None:
    # cam1 drops out for 2.3 s after half a second, and is silent again when the run ends.
    _record_multicam_run(
        tmp_path / "run", {}, {10: 2.3, 20: 60.0}, roll_seconds=0.2, max_duration_s=4.0, read_timeout_s=0.1
    )
    service = TrackflowQueryService(tmp_path)
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text())
    ((left, back),) = manifest["camera_gaps_utc"]["cam1"]
    assert 2.0 < (_utc(back) - _utc(left)).total_seconds() < 2.8
    assert manifest["camera_gaps_utc"]["cam0"] == []

    start, end = manifest["start_wall_time_utc"], manifest["closed_through_utc"]
    last = manifest["camera_last_frame_utc"]
    cam1 = [[start, left], [back, last["cam1"]]]
    assert _utc(last["cam1"]) < _utc(end) - timedelta(seconds=0.2)
    dwell = service.query_dwell("run")
    assert dwell["coverage_by_camera"] == {"cam0": [[start, last["cam0"]]], "cam1": cam1}
    assert dwell["coverage"] == cam1

    # Every row of a camera is inside its own coverage, though cam0 goes on without cam1.
    res = service.query_sql(
        "run", "SELECT DISTINCT camera_id, strftime(wall_time_utc AT TIME ZONE 'UTC', "
        "'%Y-%m-%dT%H:%M:%S.%fZ') AS t FROM camera_tracks", limit=2000
    )
    for row in res["rows"]:
        assert _inside(row["t"], res["coverage_by_camera"][row["camera_id"]]), row
    assert sum(not _inside(r["t"], res["coverage"]) for r in res["rows"]) > 20

    # Crossings carry clock times, so a window can be asked for; its halves add up to the whole.
    def crossings(**window: str) -> int:
        counts = service.query_line_counts("run", **window)
        assert all(_utc(a) >= _utc(window.get("min_wall_time_utc", start)) for a, _ in counts["coverage"])
        return sum(c["count_in"] + c["count_out"] for c in counts["crossings"])

    assert crossings() >= 2
    assert crossings(max_wall_time_utc=back) + crossings(min_wall_time_utc=back) == crossings()


def test_multicam_coverage_is_empty_when_a_camera_never_connects(tmp_path: Path) -> None:
    _record_multicam_run(
        tmp_path / "run", {}, None, roll_seconds=0.2, max_duration_s=1.0, read_timeout_s=0.1
    )
    res = TrackflowQueryService(tmp_path).query_dwell("run")
    assert res["coverage"] == res["coverage_by_camera"]["cam1"] == []
    assert len(res["coverage_by_camera"]["cam0"]) == 1


def test_multicam_coverage_leaves_out_deleted_segments(tmp_path: Path) -> None:
    _record_multicam_run(
        tmp_path / "run", {}, {}, roll_seconds=0.2, max_segments=2, max_duration_s=2.0, read_timeout_s=0.1
    )
    service = TrackflowQueryService(tmp_path)
    oldest = service.query_sql(
        "run",
        "SELECT (SELECT min(wall_time_utc) FROM world_tracks)::VARCHAR AS world, "
        "(SELECT min(wall_time_utc) FROM camera_tracks)::VARCHAR AS cam",
    )
    # SQL can read either table, so it is covered only from where both still have rows (just after
    # that instant if a segment ended partway through it).
    newest_start = max(_utc(t.replace(" ", "T")) for t in oldest["rows"][0].values())
    ((sql_from, _),) = oldest["coverage"]
    assert timedelta(microseconds=-1) <= newest_start - _utc(sql_from) < timedelta(seconds=0.3)
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text())
    ((dwell_from, _),) = service.query_dwell("run")["coverage"]
    deleted = _utc(manifest["deleted_through_utc"]["world_tracks"])
    assert _utc(dwell_from) == deleted + timedelta(microseconds=1)

    # Multi-camera runs from 0.10.1 never set closed_through_utc, so they can't report coverage.
    for key in ("camera_last_frame_utc", "camera_gaps_utc"):
        del manifest[key]
    manifest["closed_through_utc"] = None
    (tmp_path / "run" / "manifest.json").write_text(json.dumps(manifest))
    assert "coverage" not in service.query_dwell("run")


def test_the_same_track_id_in_two_runs_is_two_tracks(door_camera: dict[str, Any]) -> None:
    service: TrackflowQueryService = door_camera["service"]
    window = {"min_wall_time_utc": "2026-12-05T08:00:00Z", "max_wall_time_utc": "2026-12-05T08:21:00Z"}
    dwell = service.query_dwell(camera_id="door", zone="aisle", **window)
    assert dwell["zones"][0]["unique_tracks"] == 2
    # 600 s + 480 s at one second per row, with one frame credited to each first observation.
    assert dwell["zones"][0]["total_dwell_s"] == pytest.approx(599 + 479 + 2 / 30, abs=0.01)

    res = service.query_sql(
        None,
        "SELECT count(DISTINCT track_id) AS ids, count(DISTINCT (run_id, track_id)) AS tracks, "
        "min(wall_time_utc) AS first, max(wall_time_utc) AS last, any_value(camera_id) AS cam "
        "FROM tracks",
        camera_id="door",
        **window,
    )
    row = res["rows"][0]
    # run-b's partial frame at 08:20:00, after its closed_through_utc, is left out.
    assert (row["ids"], row["tracks"], row["cam"]) == (1, 2, "door")
    crossings = service.query_line_counts(camera_id="door", **window)["crossings"]
    assert sum(c["count_in"] + c["count_out"] for c in crossings) == len(door_camera["crossings"])
    assert row["first"].startswith("2026-12-05T08:00:00") and row["last"].startswith("2026-12-05T08:19:59")


def test_rows_outside_the_window_are_cut(door_camera: dict[str, Any]) -> None:
    service: TrackflowQueryService = door_camera["service"]
    res = service.query_sql(
        None,
        "SELECT count(*) AS n, min(wall_time_utc) AS first, max(wall_time_utc) AS last FROM tracks",
        camera_id="door",
        min_wall_time_utc="2026-12-05T08:09:30Z",
        max_wall_time_utc="2026-12-05T08:12:30",  # no offset: read as UTC
    )
    row = res["rows"][0]
    assert row["n"] == 30 + 30  # 08:09:30-08:09:59 from run-a, 08:12:00-08:12:29 from run-b
    assert row["first"].startswith("2026-12-05T08:09:30")
    assert row["last"].startswith("2026-12-05T08:12:29")


def test_camera_queries_fail_loudly_on_bad_scopes(door_camera: dict[str, Any]) -> None:
    service: TrackflowQueryService = door_camera["service"]
    with pytest.raises(ValueError, match="needs min_wall_time_utc"):
        service.query_line_counts(camera_id="door")
    with pytest.raises(ValueError, match="either run_id or camera_id"):
        service.query_line_counts("run-a", camera_id="door", min_wall_time_utc="2026-12-05T08:00:00Z")
    with pytest.raises(ValueError, match="either run_id or camera_id"):
        service.query_sql(None, "SELECT 1")
    with pytest.raises(FileNotFoundError, match="camera_id 'garage'"):
        service.query_line_counts(camera_id="garage", min_wall_time_utc="2026-12-05T08:00:00Z")
    with pytest.raises(ValueError, match="after min_wall_time_utc"):
        service.query_line_counts(
            camera_id="door",
            min_wall_time_utc="2026-12-05T08:10:00Z",
            max_wall_time_utc="2026-12-05T08:00:00Z",
        )
    # A window the camera never recorded is empty, and coverage says so.
    res = service.query_line_counts(
        camera_id="door",
        min_wall_time_utc="2026-12-05T09:00:00Z",
        max_wall_time_utc="2026-12-05T10:00:00Z",
    )
    assert (res["runs"], res["coverage"], res["crossings"]) == ([], [], [])


def test_a_ten_minute_window_reads_only_its_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    # 24 h at one row per minute and one segment per row: 1,440 track and 48 event segments.
    monkeypatch.setattr(streaming, "_utc_now", lambda: T0)
    writer = RollingObservationWriter(
        runs / "day", roll_seconds=3600, roll_rows=1, extra_manifest={"camera_id": "door"}
    )
    monkeypatch.undo()
    for m in range(1440):
        wall = T0 + timedelta(minutes=m)
        if m % 30 == 0:
            writer.append_event({"type": "line_crossed", "line": "door", "direction": "in", "wall_time_utc": _iso(wall)})
        row = Track(1, (10.0, 10.0, 40.0, 80.0), 0.9, 0, "person").to_record(m, m * 60.0, wall_time_utc=wall)
        writer.append_track(row)
        writer.mark_complete(wall)
    writer.close()

    opened: list[str] = []
    read_schema, load_jsonl = mcp_server.pq.read_schema, mcp_server._load_jsonl
    monkeypatch.setattr(mcp_server.pq, "read_schema", lambda p: opened.append(Path(p).name) or read_schema(p))
    monkeypatch.setattr(
        mcp_server, "_load_jsonl", lambda paths: opened.extend(Path(p).name for p in paths) or load_jsonl(paths)
    )
    res = TrackflowQueryService(runs).query_sql(
        None,
        "SELECT count(*) AS n FROM tracks",
        camera_id="door",
        min_wall_time_utc="2026-12-05T14:00:00Z",
        max_wall_time_utc="2026-12-05T14:10:00Z",
    )
    assert res["rows"] == [{"n": 10}]
    track_files = [n for n in opened if n.startswith("tracks_")]
    event_files = [n for n in opened if n.startswith("events_")]
    assert 10 <= len(track_files) <= 12
    assert len(event_files) <= 2


def test_runs_from_trackflow_0_8_0_still_answer_by_run_id(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    shutil.copytree(V080_RUNS, runs)
    service = TrackflowQueryService(runs)
    (listed,) = service.list_runs()
    assert (listed["run_id"], listed["camera_id"]) == ("door", None)

    res = service.query_sql(
        "door", "SELECT count(*) AS n, count(observed) AS known, any_value(run_id) AS run FROM tracks"
    )
    assert res["rows"] == [{"n": 37, "known": 0, "run": "door"}]
    counts = service.query_line_counts("door")
    assert counts["totals"] == {"door": {"in": 2, "out": 2}}
    # It recorded no camera id, so a camera query doesn't pick it up under its folder name.
    with pytest.raises(FileNotFoundError, match="camera_id 'door'"):
        service.query_line_counts(camera_id="door", min_wall_time_utc="2026-12-05T00:00:00Z")
    tracks = {c["column"]: c for c in service.describe_schema("door")["views"]["tracks"]}
    assert tracks["observed"]["type"] == "BOOLEAN"


def test_describe_schema_explains_every_column(door_camera: dict[str, Any]) -> None:
    assert set(TRACK_COLUMN_DOCS) == set(PARQUET_SCHEMA.names)
    service: TrackflowQueryService = door_camera["service"]
    described = service.describe_schema(camera_id="door")
    assert (described["camera_id"], described["run_id"]) == ("door", "run-b")
    assert {"tracks", "events"} <= set(described["views"])
    for view, columns in described["views"].items():
        for col in columns:
            assert col["description"], (view, col["column"])
    track_cols = [c["column"] for c in described["views"]["tracks"]]
    assert track_cols[:2] == ["run_id", "camera_id"]
    assert track_cols[2:] == PARQUET_SCHEMA.names
    assert any("(run_id, track_id)" in note for note in described["notes"])


def test_re_id_merges_apply_only_within_their_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs = tmp_path / "runs"
    for name, start, merged in (("run-a", T0, True), ("run-b", T0 + timedelta(minutes=1), False)):
        monkeypatch.setattr(streaming, "_utc_now", lambda start=start: start)
        writer = RollingObservationWriter(
            runs / name, roll_seconds=3600, extra_manifest={"camera_id": "door"}
        )
        monkeypatch.undo()
        for s, tid in ((0, 1), (1, 2)):
            wall = start + timedelta(seconds=s)
            writer.append_track(
                Track(tid, (10.0, 10.0, 40.0, 80.0), 0.9, 0, "person").to_record(s, float(s), wall_time_utc=wall)
            )
            writer.mark_complete(wall)
        if merged:  # run-a's Re-ID decided its track 2 is track 1 coming back
            writer.append_alias(raw_track_id=2, canonical_track_id=1, valid_from_frame=1, timestamp_s=1.0)
        writer.close()
    res = TrackflowQueryService(runs).query_sql(
        None,
        "SELECT run_id, raw_track_id, track_id FROM tracks_canonical ORDER BY run_id, raw_track_id",
        camera_id="door",
        min_wall_time_utc="2026-12-05T08:00:00Z",
        max_wall_time_utc="2026-12-05T08:05:00Z",
    )
    assert [tuple(r.values()) for r in res["rows"]] == [
        ("run-a", 1, 1),
        ("run-a", 2, 1),
        ("run-b", 1, 1),
        ("run-b", 2, 2),
    ]
