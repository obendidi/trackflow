"""Live status.json, the closed_through_utc watermark, and camera ids on supervised runs."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from trackflow import CountingLine, Detection, TrackflowPipeline
from trackflow.streaming import RollingObservationWriter, _utc_iso


def _frame(i: int, width: int = 100) -> np.ndarray:
    frame = np.zeros((100, width, 3), np.uint8)
    frame[0, 0, 0], frame[0, 0, 1] = i % 256, i // 256
    return frame


def _frame_index(frame: np.ndarray) -> int:
    return int(frame[0, 0, 0]) + 256 * int(frame[0, 0, 1])


class _Walker:
    """One person walking up and down across y=50, a full cycle every 60 frames."""

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        phase = _frame_index(frame_bgr) % 60
        foot = 20.0 + 60.0 * (phase if phase < 30 else 60 - phase) / 30.0
        return [Detection((40.0, foot - 20.0, 50.0, foot), 0.9, 0, "person")]


class _Nobody:
    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        return []


class _Capture:
    """Fake capture: ``n`` frames ``delay_s`` apart, then an optional stall, then end of stream."""

    def __init__(
        self, n: int, delay_s: float = 0.0, stall_s: float = 0.0, width: int = 100
    ) -> None:
        self.n, self.delay_s, self.stall_s, self.width = n, delay_s, stall_s, width

    def __call__(self, source: Any, open_ms: int, read_ms: int) -> _Capture:
        self.i = 0
        return self

    @property
    def fps(self) -> float:
        return 30.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.i >= self.n:
            time.sleep(self.stall_s)
            return False, None
        time.sleep(self.delay_s)
        self.i += 1
        return True, _frame(self.i - 1, self.width)

    def close(self) -> None:
        pass


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _events(run: Path, rel_paths: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for rel in rel_paths:
        out.extend(json.loads(ln) for ln in (run / rel).read_text().splitlines() if ln)
    return out


def test_status_reports_offline_while_the_camera_sends_nothing(tmp_path: Path) -> None:
    run = tmp_path / "run"
    seen: list[tuple[str, bool]] = []
    done = threading.Event()

    def poll() -> None:
        while not done.is_set():
            try:
                st = _read_json(run / "status.json")
                seen.append((st["state"], st["online"]))
            except (FileNotFoundError, json.JSONDecodeError):
                pass
            time.sleep(0.05)

    poller = threading.Thread(target=poll)
    poller.start()
    try:
        TrackflowPipeline(detector=_Walker()).run(
            "rtsp://fake/door",
            output_dir=run,
            save_video=False,
            reconnect=False,
            max_gap_s=0.3,
            capture_factory=_Capture(10, delay_s=0.03, stall_s=2.5),
        )
    finally:
        done.set()
        poller.join()

    assert ("running", True) in seen
    # The capture stalls for 2.5 s: status flips offline without waiting for another frame.
    assert seen.index(("running", False), seen.index(("running", True))) > 0
    final = _read_json(run / "status.json")
    assert final["state"] == "ended" and final["end_reason"] == "source_ended"
    assert final["camera_id"] == "run" and final["in_view"] is None


def test_quiet_camera_still_advances_the_watermark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "run"
    live_watermarks: list[str] = []
    write_manifest = RollingObservationWriter.write_manifest

    def recording_write_manifest(self: RollingObservationWriter, **kwargs: Any) -> Path:
        path = write_manifest(self, **kwargs)
        m = _read_json(path)
        if m["live"] and m["closed_through_utc"] is not None:
            live_watermarks.append(m["closed_through_utc"])
        return path

    monkeypatch.setattr(RollingObservationWriter, "write_manifest", recording_write_manifest)
    summary = TrackflowPipeline(detector=_Nobody()).run(
        "rtsp://fake/empty-hall",
        output_dir=run,
        save_video=False,
        roll_seconds=0.05,
        max_frames=20,
        reconnect=False,
        camera_id="hall",
        capture_factory=_Capture(40, delay_s=0.01),
    )
    manifest, status = _read_json(run / "manifest.json"), _read_json(run / "status.json")
    assert summary.processed_frames == 20
    assert manifest["segments"]["tracks"] == []  # nobody in view: no segments written
    assert len(set(live_watermarks)) >= 2  # it moves while the run is live, not only at close
    assert (
        manifest["closed_through_utc"] == status["closed_through_utc"] == status["last_frame_utc"]
    )
    assert manifest["camera_id"] == status["camera_id"] == "hall"
    assert status["state"] == "ended" and status["end_reason"] == "limit"


@pytest.mark.parametrize("postprocess_mode", ["off", "stream"])
def test_windows_below_the_watermark_never_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, postprocess_mode: str
) -> None:
    run = tmp_path / "run"
    snapshots: list[tuple[str, list[dict[str, Any]]]] = []
    write_manifest = RollingObservationWriter.write_manifest

    def recording_write_manifest(self: RollingObservationWriter, **kwargs: Any) -> Path:
        path = write_manifest(self, **kwargs)
        m = _read_json(path)
        if m["closed_through_utc"] is not None:
            evs = _events(run, m["segments"]["events"])
            snapshots.append(
                (
                    m["closed_through_utc"],
                    [e for e in evs if e["wall_time_utc"] < m["closed_through_utc"]],
                )
            )
        return path

    monkeypatch.setattr(RollingObservationWriter, "write_manifest", recording_write_manifest)
    TrackflowPipeline(
        detector=_Walker(),
        lines=[CountingLine("door", (0.0, 50.0), (100.0, 50.0))],
        postprocess_mode=postprocess_mode,
    ).run(
        "replay.mp4",  # not a live source: media time comes from the frame index
        output_dir=run,
        save_video=False,
        roll_seconds=0.05,
        reconnect=False,
        capture_factory=_Capture(600, delay_s=0.003),
    )

    final = _read_json(run / "manifest.json")
    events = _events(run, final["segments"]["events"])
    crossings = [e for e in events if e["type"] == "line_crossed"]
    assert len(crossings) >= 15 and all("wall_time_utc" in e for e in events)
    windows = [s for s in snapshots if s[1]]
    assert len({t for t, _ in windows}) >= 3
    for closed_through, seen_then in snapshots:
        assert [e for e in events if e["wall_time_utc"] < closed_through] == seen_then


class _Crowd:
    """Forty people side by side, each walking like ``_Walker``: 40 crossings every 30 frames."""

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        (person,) = _Walker().detect(frame_bgr)
        y1, y2 = person.bbox[1], person.bbox[3]
        return [Detection((25.0 * k, y1, 25.0 * k + 10.0, y2), 0.9, 0, "person") for k in range(40)]


def test_stream_without_rolling_keeps_every_event(tmp_path: Path) -> None:
    run = tmp_path / "run"
    TrackflowPipeline(
        detector=_Crowd(), lines=[CountingLine("door", (0.0, 50.0), (1000.0, 50.0))]
    ).run(
        "replay.mp4",  # a stream run without --roll-seconds, timed by frame index
        output_dir=run,
        save_video=False,
        reconnect=False,
        capture_factory=_Capture(420, width=1000),
    )
    assert not (run / "manifest.json").exists()
    crossings = [e for e in _read_json(run / "events.json") if e["type"] == "line_crossed"]
    totals = _read_json(run / "summary.json")["line_counts"]["door"]
    assert len(crossings) == totals["in"] + totals["out"] > 500


def test_camera_id_needs_a_supervised_run(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="camera-id"):
        TrackflowPipeline(detector=_Nobody()).run(
            tmp_path / "clip.mp4", output_dir=tmp_path / "run", camera_id="door"
        )


def test_failed_run_ends_with_error(tmp_path: Path) -> None:
    class _Breaks(_Walker):
        def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
            if _frame_index(frame_bgr) == 5:
                raise RuntimeError("detector crashed")
            return super().detect(frame_bgr)

    run = tmp_path / "run"
    with pytest.raises(RuntimeError, match="detector crashed"):
        TrackflowPipeline(detector=_Breaks()).run(
            "rtsp://fake/door",
            output_dir=run,
            save_video=False,
            roll_seconds=0.05,
            reconnect=False,
            capture_factory=_Capture(20, delay_s=0.01),
        )
    status = _read_json(run / "status.json")
    assert status["state"] == "ended" and status["end_reason"] == "error"


def _write_status(run: Path, camera_id: str, start: str, **fields: Any) -> None:
    run.mkdir(parents=True)
    status = {
        "schema": "trackflow.status.v1",
        "camera_id": camera_id,
        "start_wall_time_utc": start,
        "state": "running",
        "end_reason": None,
        "online": True,
        "in_view": {"person": 2},
        "line_totals": {"door": {"in": 3, "out": 1}},
        "closed_through_utc": None,
        "updated_utc": _utc_iso(),
        **fields,
    }
    (run / "status.json").write_text(json.dumps(status), encoding="utf-8")


def test_live_status_reports_each_camera(tmp_path: Path) -> None:
    pytest.importorskip("duckdb")
    from trackflow.mcp_server import TrackflowQueryService

    stale = _utc_iso(datetime.now(timezone.utc) - timedelta(seconds=30))
    _write_status(
        tmp_path / "door-1",
        "door",
        "2026-12-04T10:00:00Z",
        state="ended",
        end_reason="source_ended",
        online=False,
        line_totals={"door": {"in": 40, "out": 38}},
    )
    _write_status(tmp_path / "door-2", "door", "2026-12-04T11:00:00Z")
    _write_status(tmp_path / "lobby-1", "lobby", "2026-12-04T11:00:00Z", online=False)
    _write_status(tmp_path / "hall-1", "hall", "2026-12-04T11:00:00Z", updated_utc=stale)
    _write_status(tmp_path / "gate-1", "gate", "2026-12-04T11:00:00Z")
    _write_status(tmp_path / "gate-2", "gate", "2026-12-04T11:05:00Z")
    service = TrackflowQueryService(tmp_path)

    cams = {c["camera_id"]: c for c in service.live_status()}
    door = cams["door"]
    assert (door["state"], door["run_id"], door["in_view"]) == ("online", "door-2", {"person": 2})
    assert door["previous_run"] == {
        "run_id": "door-1",
        "state": "ended",
        "end_reason": "source_ended",
        "last_frame_utc": None,
        "line_totals": {"door": {"in": 40, "out": 38}},
    }
    assert (cams["lobby"]["state"], cams["lobby"]["in_view"]) == ("offline", None)
    assert cams["hall"]["state"] == "unknown"  # no update for 30 s: crashed or hung
    assert cams["gate"]["conflicting_run_ids"] == ["gate-1", "gate-2"]
    assert "conflicting_run_ids" not in door
    assert [c["camera_id"] for c in service.live_status("lobby")] == ["lobby"]
    with pytest.raises(FileNotFoundError, match="nope"):
        service.live_status("nope")


def test_line_counts_by_clock_time_window(tmp_path: Path) -> None:
    pytest.importorskip("duckdb")
    from trackflow.mcp_server import TrackflowQueryService

    run = tmp_path / "door-1"
    TrackflowPipeline(
        detector=_Walker(), lines=[CountingLine("door", (0.0, 50.0), (100.0, 50.0))]
    ).run(
        "replay.mp4",
        output_dir=run,
        save_video=False,
        roll_seconds=0.05,
        reconnect=False,
        camera_id="door",
        capture_factory=_Capture(300, delay_s=0.003),
    )
    manifest = _read_json(run / "manifest.json")
    crossings = [
        e for e in _events(run, manifest["segments"]["events"]) if e["type"] == "line_crossed"
    ]
    start, end = manifest["start_wall_time_utc"], manifest["closed_through_utc"]
    middle = crossings[len(crossings) // 2]["wall_time_utc"]
    service = TrackflowQueryService(tmp_path)

    def window(lo: str, hi: str) -> int:
        res = service.query_line_counts("door-1", min_wall_time_utc=lo, max_wall_time_utc=hi)
        assert res["closed_through_utc"] == end
        return sum(r["count_in"] + r["count_out"] for r in res["crossings"])

    assert window(start, end) == len([e for e in crossings if e["wall_time_utc"] < end])
    # Half-open windows tile: the crossing at `middle` is counted once.
    assert window(start, middle) + window(middle, end) == window(start, end)
    assert window(start, middle) == len([e for e in crossings if e["wall_time_utc"] < middle])
    assert service.list_runs()[0]["camera_id"] == "door"


def test_clock_time_window_needs_wall_times(tmp_path: Path) -> None:
    pytest.importorskip("duckdb")
    from trackflow.mcp_server import TrackflowQueryService

    run = tmp_path / "old"
    run.mkdir()
    (run / "summary.json").write_text("{}", encoding="utf-8")
    (run / "events.json").write_text(
        json.dumps(
            [
                {
                    "frame_idx": 3,
                    "timestamp_s": 0.1,
                    "type": "line_crossed",
                    "line": "door",
                    "direction": "in",
                    "track_id": 1,
                }
            ]
        ),
        encoding="utf-8",
    )
    service = TrackflowQueryService(tmp_path)
    assert service.query_line_counts("old")["crossings"][0]["count_in"] == 1
    with pytest.raises(ValueError, match="no wall_time_utc"):
        service.query_line_counts("old", min_wall_time_utc="2026-12-04T10:00:00Z")
