"""Frame times and early-ending checks on real video files.

The fixtures hold the same 90 drawn frames: a white box moving up and down, and the frame number as
seven blocks along the bottom edge. ``browser.webm`` lists no frame rate, like Chrome's recordings.
``variable-rate.mp4`` runs at 10 fps for 3 s, then 30 fps for 2 s. ``trimmed.mp4`` is an intact file
whose first 42 frames are hidden by a trim.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

import trackflow.cli as cli
from trackflow import TrackflowPipeline
from trackflow.homography import DwellZone, FloorplanHomography
from trackflow.lines import CountingLine
from trackflow.multicam import CameraSpec, MultiCameraPipeline
from trackflow.streaming import source_frame_rate
from trackflow.types import Detection

VIDEOS = Path(__file__).parent / "fixtures" / "videos"
VFR_TIMES = [i / 10 if i < 30 else 3 + (i - 30) / 30 for i in range(90)]


class _Box:
    """Finds the white box; misses it on ``gap`` frames, for post-processing to fill in."""

    def __init__(self, gap: range = range(0)) -> None:
        self.calls = -1
        self.gap = gap

    def detect(self, frame: np.ndarray) -> list[Detection]:
        self.calls += 1
        ys, xs = np.where(frame[:80, :, 0] > 128)
        if self.calls in self.gap or len(ys) < 50:
            return []
        box = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
        return [Detection(box, 0.9, 0, "person")]


def _floor() -> FloorplanHomography:
    corners = [(0.0, 0.0), (96.0, 0.0), (96.0, 96.0), (0.0, 96.0)]
    return FloorplanHomography(
        image_points=corners,
        world_points=corners,
        width_m=96.0,
        height_m=96.0,
        zones=[DwellZone(name="all", polygon=corners)],
    )


def _run(path: Path, out: Path, *, postprocess: bool = False, gap: range = range(0), **kwargs):
    pipe = TrackflowPipeline(
        detector=_Box(gap),
        lines=[CountingLine("l", (0, 60), (96, 60))],
        homography=_floor(),
        postprocess=postprocess,
    )
    return pipe.run(path, output_dir=out, exports=["parquet", "html"], **kwargs)


def _times(out: Path) -> dict[int, float]:
    files = sorted(out.glob("segments/tracks*.parquet")) or [out / "tracks.parquet"]
    rows = [r for f in files for r in pq.read_table(f).to_pylist()]
    return {r["frame_idx"]: r["timestamp_s"] for r in rows}


def _cut(name: str, tmp_path: Path, share: float) -> Path:
    data = (VIDEOS / name).read_bytes()
    path = tmp_path / f"cut-{name}"
    path.write_bytes(data[: int(len(data) * share)])
    return path


@pytest.mark.parametrize("kwargs", [{}, {"roll_seconds": 60.0}, {"postprocess": True}])
def test_browser_recording_is_not_read_at_1000_fps(tmp_path: Path, kwargs) -> None:
    source = VIDEOS / "browser.webm"
    assert cv2.VideoCapture(str(source)).get(cv2.CAP_PROP_FPS) == 1000

    summary = _run(source, tmp_path / "out", save_video=True, **kwargs)

    assert summary.source_fps == pytest.approx(30, abs=0.3)
    assert max(_times(tmp_path / "out").values()) == pytest.approx(2.97, abs=0.05)
    # Post-processing smooths away the last, shallow crossing at any frame rate.
    expected = 5 if kwargs.get("postprocess") else 6
    assert sum(summary.line_counts["l"].values()) == expected
    assert summary.zone_dwell_totals_s["all"] == pytest.approx(3.0, abs=0.1)
    assert summary.source_ended_early is None


@pytest.mark.parametrize("skip", [0, 2])
@pytest.mark.parametrize("kwargs", [{}, {"roll_seconds": 60.0}, {"postprocess": True}])
def test_variable_rate_file_uses_its_own_timestamps(tmp_path: Path, kwargs, skip: int) -> None:
    out = tmp_path / "out"
    summary = _run(VIDEOS / "variable-rate.mp4", out, save_video=False, skip=skip, **kwargs)

    times = _times(out)
    assert len(times) > 80 // (skip + 1)
    for frame, seconds in times.items():
        assert seconds == pytest.approx(VFR_TIMES[frame], abs=0.002)
    assert summary.zone_dwell_totals_s["all"] == pytest.approx(5.0, abs=0.2)
    card = json.loads((out / "track_cards.json").read_text())["cards"][0]
    assert card["dwell_seconds"]["all"] == pytest.approx(5.0, abs=0.2)


def test_postprocess_filled_rows_use_the_frame_time(tmp_path: Path) -> None:
    _run(
        VIDEOS / "variable-rate.mp4",
        tmp_path / "out",
        save_video=False,
        postprocess=True,
        gap=range(50, 54),
    )
    rows = pq.read_table(tmp_path / "out" / "tracks.parquet").to_pylist()
    filled = {r["frame_idx"]: r["timestamp_s"] for r in rows if not r["observed"]}
    assert set(filled) == {50, 51, 52, 53}
    for frame, seconds in filled.items():
        assert seconds == pytest.approx(VFR_TIMES[frame], abs=0.002)


def test_fps_override_spaces_frames_evenly(tmp_path: Path) -> None:
    summary = _run(VIDEOS / "variable-rate.mp4", tmp_path / "out", save_video=False, fps=20.0)
    assert summary.source_fps == 20.0
    assert all(t == pytest.approx(i / 20, abs=1e-6) for i, t in _times(tmp_path / "out").items())
    assert summary.source_ended_early is None


@pytest.mark.parametrize("kwargs", [{}, {"roll_seconds": 60.0}])
def test_time_lapse_zone_time_is_not_capped(tmp_path: Path, kwargs) -> None:
    # 2 fps with --skip 5 is one processed frame every 3 s, longer than the 2 s cap.
    source = tmp_path / "lapse.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 2, (96, 96))
    frame = np.zeros((96, 96, 3), np.uint8)
    frame[20:60, 30:60] = 255
    for _ in range(60):
        writer.write(frame)
    writer.release()
    summary = _run(source, tmp_path / "out", save_video=False, skip=5, **kwargs)
    assert summary.zone_dwell_totals_s["all"] == pytest.approx(30.0, abs=0.1)


def test_real_high_speed_rate_is_kept(tmp_path: Path) -> None:
    path = tmp_path / "fast.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 240, (32, 32))
    for _ in range(48):
        writer.write(np.zeros((32, 32, 3), np.uint8))
    writer.release()
    assert source_frame_rate(path, 240.0) == 240.0


@pytest.mark.parametrize("kwargs", [{}, {"roll_seconds": 60.0}, {"fps": 20.0}])
def test_cut_off_file_is_reported(tmp_path: Path, kwargs) -> None:
    source = _cut("variable-rate.mp4", tmp_path, 0.6)
    summary = _run(source, tmp_path / "out", save_video=False, **kwargs)

    gap = summary.source_ended_early
    assert gap is not None
    assert gap["expected_s"] == pytest.approx(5.0, abs=0.2)
    assert 0 < gap["read_s"] < 4
    saved = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert saved["source_ended_early"] == gap
    assert "may be cut off or damaged" in (tmp_path / "out" / "report.html").read_text()


def test_intact_and_deliberately_shortened_runs_are_not_reported(tmp_path: Path) -> None:
    # OpenCV lists all 90 frames of the trimmed file but can only show 48.
    trimmed = _run(VIDEOS / "trimmed.mp4", tmp_path / "trimmed", save_video=False)
    assert trimmed.total_frames < 60
    assert trimmed.source_ended_early is None

    source = VIDEOS / "variable-rate.mp4"
    limited = _run(source, tmp_path / "limited", save_video=False, max_frames=10)
    assert limited.source_ended_early is None
    assert "source_ended_early" not in json.loads((tmp_path / "limited/summary.json").read_text())


def test_cli_warns_about_a_cut_off_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("trackflow.pipeline.create_detector", lambda *a, **k: _Box())
    source = _cut("variable-rate.mp4", tmp_path, 0.6)
    result = CliRunner().invoke(
        cli.app, ["run", str(source), "-o", str(tmp_path / "out"), "--no-video"]
    )
    assert result.exit_code == 0, result.output
    assert "may be cut off or damaged" in " ".join(result.output.split())


def test_multi_reports_the_cut_off_camera_file(tmp_path: Path) -> None:
    pipe = MultiCameraPipeline(
        [
            CameraSpec("good", VIDEOS / "variable-rate.mp4", _floor()),
            CameraSpec("cut", _cut("variable-rate.mp4", tmp_path, 0.6), _floor(), time_offset_s=9.0),
        ],
        detector=_Box(),
    )
    summary = pipe.run(output_dir=tmp_path / "out")
    assert set(summary.sources_ended_early) == {"cut"}


def test_clip_export_picks_the_right_frames_in_a_variable_rate_file(tmp_path: Path) -> None:
    pytest.importorskip("duckdb")
    from trackflow.mcp_server import TrackflowQueryService

    source = tmp_path / "vfr.mp4"
    shutil.copy(VIDEOS / "variable-rate.mp4", source)
    _run(source, tmp_path / "runs" / "r", save_video=False)
    service = TrackflowQueryService(tmp_path / "runs", allow_raw_clips=True)
    clip = service.export_clip("r", start_s=3.5, end_s=4.0, anonymize="none")

    ok, frame = cv2.VideoCapture(clip["clip_path"]).read()
    assert ok
    number = sum((frame[88:93, b * 12 + 3 : b * 12 + 9].mean() > 100) << b for b in range(7))
    assert number == 45  # 3.5 s is frame 30 + 0.5 s x 30 fps; frame / average rate gave 61
    assert clip["frames_written"] == 16
