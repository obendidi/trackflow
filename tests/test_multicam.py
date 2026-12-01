"""Tests for PR 2 & PR 3: WorldFusionTracker (Rust/Python parity) and MultiCameraPipeline."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from trackflow import (
    CameraSpec,
    Detection,
    FloorplanHomography,
    MultiCameraPipeline,
    WorldFusionTracker,
    WorldObservation,
)
from trackflow.cli import app
from trackflow.multicam import _PyWorldFusion


def test_homography_from_matrix_covariance_and_floor_error() -> None:
    pts_img = [(100.0, 400.0), (500.0, 400.0), (500.0, 100.0), (100.0, 100.0)]
    pts_wld = [(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0)]
    h4 = FloorplanHomography(pts_img, pts_wld, width_m=10.0, height_m=8.0, floor_error_m=0.30)
    hm = FloorplanHomography.from_matrix(h4._matrix, width_m=10.0, height_m=8.0, floor_error_m=0.30)

    res = hm.project_with_covariance((300.0, 250.0), pixel_sigma=4.0)
    assert res is not None
    (wx, wy), (cxx, cxy, cyy) = res
    assert wx == pytest.approx(5.0, abs=1e-2)
    assert wy == pytest.approx(4.0, abs=1e-2)
    # Covariance includes the floor_error_m^2 = 0.09 floor.
    assert cxx >= 0.09 and cyy >= 0.09 and abs(cxy) < np.sqrt(cxx * cyy)

    # Out-of-bounds projection rejected cleanly.
    assert hm.project_with_covariance((10_000.0, 10_000.0)) is None

    # Held-out calibration residual updates floor_error_m.
    rms = hm.calibrate_floor_error([(300.0, 250.0)], [(5.4, 4.3)])
    assert rms == pytest.approx(0.5, abs=1e-2)
    assert hm.floor_error_m == pytest.approx(0.5, abs=1e-2)


def test_world_fusion_rust_python_exact_parity_and_camera_order_invariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(7)
    emb_a = rng.normal(size=16).astype(np.float32)
    emb_b = rng.normal(size=16).astype(np.float32)

    def _build_ticks() -> list[tuple[float, list[WorldObservation]]]:
        ticks = []
        for step in range(25):
            t = step * 0.1
            xa, ya = 2.0 + 0.8 * t, 3.0 + 0.2 * t
            xb, yb = 8.0 - 0.7 * t, 3.2 - 0.1 * t
            obs = [
                WorldObservation("cam0", 1, 0, "person", xa, ya, 0.16, 0.0, 0.16, 0.9, embedding=emb_a),
                WorldObservation("cam1", 10, 0, "person", xa + 0.08, ya - 0.04, 0.20, 0.0, 0.20, 0.85, embedding=emb_a),
                WorldObservation("cam0", 2, 0, "person", xb, yb, 0.16, 0.0, 0.16, 0.92, embedding=emb_b),
                WorldObservation("cam1", 20, 0, "person", xb - 0.06, yb + 0.05, 0.18, 0.0, 0.18, 0.88, embedding=emb_b),
            ]
            # Occlude person A in cam0 during steps 8..14, then re-acquire as new local ID 99!
            if 8 <= step <= 14:
                obs = [o for o in obs if not (o.camera_id == "cam0" and o.local_track_id == 1)]
            elif step >= 15:
                for o in obs:
                    if o.camera_id == "cam0" and o.local_track_id == 1:
                        o.local_track_id = 99
            ticks.append((t, obs))
        return ticks

    ticks = _build_ticks()

    # Run with Rust backend
    monkeypatch.delenv("TRACKFLOW_BACKEND", raising=False)
    rust_fusion = WorldFusionTracker(min_hits=1)
    assert rust_fusion.backend == "rust"
    rust_out = [rust_fusion.update(t, obs) for t, obs in ticks]

    # Run with reversed observation order (camera-order permutation invariance!)
    rust_perm = WorldFusionTracker(min_hits=1)
    perm_out = [rust_perm.update(t, list(reversed(obs))) for t, obs in ticks]

    # Run with pure-Python backend
    monkeypatch.setenv("TRACKFLOW_BACKEND", "python")
    py_fusion = WorldFusionTracker(min_hits=1)
    assert py_fusion.backend == "python"
    py_out = [py_fusion.update(t, obs) for t, obs in ticks]

    for r_step, p_step, perm_step in zip(rust_out, py_out, perm_out, strict=True):
        assert len(r_step) == len(p_step) == len(perm_step) == 2
        for rt, pt, qt in zip(r_step, p_step, perm_step, strict=True):
            assert rt.global_track_id == pt.global_track_id == qt.global_track_id
            assert rt.camera_tracks == pt.camera_tracks == qt.camera_tracks
            assert rt.world_x == pytest.approx(pt.world_x, abs=1e-6)
            assert rt.world_y == pytest.approx(pt.world_y, abs=1e-6)
            assert rt.world_x == pytest.approx(qt.world_x, abs=1e-6)
            assert rt.world_y == pytest.approx(qt.world_y, abs=1e-6)

    # Confirm occlusion recovery: on final tick, cam0's new local ID 99 re-attached to global ID 1!
    final_a = [wt for wt in rust_out[-1] if wt.camera_tracks.get("cam1") == 10][0]
    assert final_a.global_track_id == 1
    assert final_a.camera_tracks == {"cam0": 99, "cam1": 10}


def test_world_fusion_same_camera_must_not_link() -> None:
    fusion = WorldFusionTracker(min_hits=1)
    obs = [
        WorldObservation("cam0", 1, 0, "person", 5.0, 5.0, 0.25, 0.0, 0.25, 0.9),
        WorldObservation("cam0", 2, 0, "person", 5.04, 5.02, 0.25, 0.0, 0.25, 0.9),
    ]
    tracks = fusion.update(0.0, obs)
    assert len(tracks) == 2
    assert {t.global_track_id for t in tracks} == {1, 2}
    # Verify pure-Python matches directly too.
    py = _PyWorldFusion(min_hits=1)
    py_res = py.update(
        0.0,
        [(0, 1, 1, 0, 5.0, 5.0, 0.25, 0.0, 0.25, 0.9, None), (0, 1, 2, 0, 5.04, 5.02, 0.25, 0.0, 0.25, 0.9, None)],
    )
    assert len(py_res) == 2


def test_multicam_pipeline_end_to_end_deduplicates_dwell_and_line_counts(tmp_path: Path) -> None:
    # Create two synthetic image directories representing 2 overlapping views of a 10m x 10m room.
    for name in ("cam0", "cam1"):
        d = tmp_path / name
        d.mkdir()
        for i in range(20):
            cv2.imwrite(str(d / f"{i:03d}.png"), np.full((100, 100, 3), i * 10, dtype=np.uint8))

    pts = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
    w_pts = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    hom0 = FloorplanHomography(pts, w_pts, 10.0, 10.0)
    hom1 = FloorplanHomography(pts, w_pts, 10.0, 10.0)
    hom0.save_json(tmp_path / "hom0.json")
    hom1.save_json(tmp_path / "hom1.json")

    class _WalkingDetector:
        def __init__(self, drop_mid: bool = False) -> None:
            self.n = 0
            self.drop_mid = drop_mid

        def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
            i = self.n
            self.n += 1
            if self.drop_mid and 8 <= i <= 11:
                return []
            # Walk across world x = 1.0 -> 9.0 (pixel x = 10 -> 90), crossing world line x=5.0.
            px = 10.0 + 4.0 * i
            return [Detection((px - 6.0, 30.0, px + 6.0, 50.0), 0.92, 0, "person")]

    cfg = {
        "cameras": [
            {"id": "cam0", "source": "cam0", "homography": "hom0.json"},
            {"id": "cam1", "source": "cam1", "homography": "hom1.json"},
        ],
        "zones": [{"name": "lobby", "polygon": [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]}],
        "world_lines": [{"name": "doorway", "start": [5.0, 0.0], "end": [5.0, 10.0]}],
    }
    cfg_path = tmp_path / "multi_cfg.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    pipe = MultiCameraPipeline.from_config(
        cfg_path,
        detector_by_camera={
            "cam0": _WalkingDetector(drop_mid=True),  # occluded mid-walk!
            "cam1": _WalkingDetector(drop_mid=False),  # sees whole walk!
        },
        min_hits=1,
    )
    summary = pipe.run(output_dir=tmp_path / "out", fps=10.0)

    assert summary.ticks == 20
    # 1 person walked across 2 overlapping cameras (with cam0 occluded mid-walk) -> 1 global ID!
    assert summary.unique_global_tracks == 1
    # Deduplicated doorway crossing: counted ONCE (not twice for 2 cameras!).
    assert summary.world_line_counts["doorway"] == {"in": 0, "out": 1} or summary.world_line_counts[
        "doorway"
    ] == {"in": 1, "out": 0}
    # Deduplicated dwell: ~2.0s total (20 ticks at 10fps), NOT ~4.0s!
    assert 1.5 <= summary.zone_dwell_totals_s["lobby"] <= 2.3

    wt = pq.read_table(summary.output_files["world_tracks"])
    ct = pq.read_table(summary.output_files["camera_tracks"])
    assert wt.num_rows == 20
    assert ct.num_rows > wt.num_rows
    assert set(wt["global_track_id"].to_pylist()) == {1}
    assert Path(summary.output_files["floorplan"]).is_file()
    assert json.loads(Path(summary.output_files["summary"]).read_text())["mode"] == "multi"


def test_cli_multi_help_and_validation() -> None:
    import re

    runner = CliRunner()
    res = runner.invoke(
        app, ["multi", "--help"], env={"NO_COLOR": "1", "FORCE_COLOR": "0", "TERM": "dumb"}
    )
    assert res.exit_code == 0
    plain = re.sub(r"\x1b\[[0-9;]*m", "", res.output)
    assert "--camera" in plain
    bad = runner.invoke(app, ["multi"])
    assert bad.exit_code != 0


def test_world_fusion_rejects_far_apart_views_around_midpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two people 2.4 m apart must NOT fuse into one track when max_dist_m=1.5 (Rust & Python)."""
    for env_val in (None, "python"):
        if env_val is None:
            monkeypatch.delenv("TRACKFLOW_BACKEND", raising=False)
        else:
            monkeypatch.setenv("TRACKFLOW_BACKEND", env_val)
        fusion = WorldFusionTracker(min_hits=1, max_dist_m=1.5, max_mahalanobis=25.0)
        # Seed a global track at midpoint (5.0, 5.0)
        t0 = fusion.update(
            0.0,
            [
                WorldObservation("cam0", 1, 0, "person", 5.0, 5.0, 0.25, 0.0, 0.25, 0.9),
                WorldObservation("cam1", 1, 0, "person", 5.0, 5.0, 0.25, 0.0, 0.25, 0.9),
            ],
        )
        assert len(t0) == 1
        # Next tick: cam0 sees person at x=3.8 (1.2m left), cam1 sees person at x=6.2 (1.2m right)
        # Pairwise distance = 2.4m > max_dist_m=1.5 -> MUST split into 2 distinct global tracks!
        t1 = fusion.update(
            0.1,
            [
                WorldObservation("cam0", 1, 0, "person", 3.8, 5.0, 0.25, 0.0, 0.25, 0.9),
                WorldObservation("cam1", 1, 0, "person", 6.2, 5.0, 0.25, 0.0, 0.25, 0.9),
            ],
        )
        assert len(t1) == 2
        assert len({wt.global_track_id for wt in t1}) == 2


def test_multicam_offline_camera_does_not_stall_healthy_camera(tmp_path: Path) -> None:
    import time

    pts = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
    w_pts = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    hom = FloorplanHomography(pts, w_pts, 10.0, 10.0)

    def _healthy_factory(source, open_ms, read_ms):
        _ = (source, open_ms, read_ms)

        class _H:
            def __init__(self) -> None:
                self.i = 0

            @property
            def fps(self) -> float:
                return 20.0

            def read(self):
                if self.i >= 8:
                    return False, None
                time.sleep(0.01)
                self.i += 1
                return True, np.full((100, 100, 3), self.i * 10, dtype=np.uint8)

            def close(self) -> None:
                pass

        return _H()

    def _offline_factory(source, open_ms, read_ms):
        _ = (source, open_ms, read_ms)
        raise RuntimeError("camera offline")

    class _Det:
        def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
            return [Detection((40.0, 40.0, 60.0, 60.0), 0.9, 0, "person")]

    pipe = MultiCameraPipeline(
        [
            CameraSpec("cam_ok", "rtsp://ok/1", hom, capture_factory=_healthy_factory),
            CameraSpec("cam_down", "rtsp://down/2", hom, capture_factory=_offline_factory),
        ],
        detector=_Det(),
        min_hits=1,
    )
    t0 = time.monotonic()
    summary = pipe.run(output_dir=tmp_path / "out", max_frames=5, max_duration_s=1.5, read_timeout_s=0.3)
    elapsed = time.monotonic() - t0
    assert summary.ticks == 5
    assert summary.unique_global_tracks == 1
    assert elapsed < 2.0
    # Default live runs automatically use bounded rolling output (manifest.json).
    assert "manifest" in summary.output_files
    assert Path(summary.output_files["manifest"]).is_file()


def test_world_fusion_retries_step2b_rejected_obs_against_compatible_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When Step 2b rejects a view from target 1, Step 2c retries target 2 instead of spawning ID 3."""
    for env_val in (None, "python"):
        if env_val is None:
            monkeypatch.delenv("TRACKFLOW_BACKEND", raising=False)
        else:
            monkeypatch.setenv("TRACKFLOW_BACKEND", env_val)
        fusion = WorldFusionTracker(min_hits=1, max_dist_m=1.5, max_mahalanobis=25.0)
        # Seed 2 distinct global tracks at x=4.0 and x=5.8 (1.8m apart).
        t0 = fusion.update(
            0.0,
            [
                WorldObservation("cam0", 1, 0, "person", 4.0, 5.0, 0.25, 0.0, 0.25, 0.9),
                WorldObservation("cam1", 1, 0, "person", 4.0, 5.0, 0.25, 0.0, 0.25, 0.9),
                WorldObservation("cam0", 2, 0, "person", 5.8, 5.0, 0.25, 0.0, 0.25, 0.9),
                WorldObservation("cam1", 2, 0, "person", 5.8, 5.0, 0.25, 0.0, 0.25, 0.9),
            ],
        )
        assert len(t0) == 2

        # Next tick: cam0 sees person 1 at x=3.3 (0.7m from target 1 -> enters target 1's clique first).
        # cam1 sees person 2 at x=4.85 (0.85m from target 1 vs 0.95m from target 2, so cam1's LAP
        # initially assigns it to target 1, where pairwise |4.85 - 3.3| = 1.55m > max_dist_m=1.5!).
        # Step 2b rejects cam1's x=4.85 from target 1, and Step 2c MUST match it to target 2 (0.95m)
        # instead of creating a 3rd global ID!
        t1 = fusion.update(
            0.1,
            [
                WorldObservation("cam0", 1, 0, "person", 3.3, 5.0, 0.25, 0.0, 0.25, 0.9),
                WorldObservation("cam1", 1, 0, "person", 4.85, 5.0, 0.25, 0.0, 0.25, 0.9),
            ],
        )
        assert len(t1) == 2
        assert {wt.global_track_id for wt in t1} == {1, 2}


def test_multicam_live_clock_monotonic_with_negative_offset_and_slower_camera(tmp_path: Path) -> None:
    import time

    pts = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
    w_pts = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    hom = FloorplanHomography(pts, w_pts, 10.0, 10.0)

    def _paced_factory(period_s: float, count: int):
        def _factory(source, open_ms, read_ms):
            _ = (source, open_ms, read_ms)

            class _H:
                def __init__(self) -> None:
                    self.i = 0

                @property
                def fps(self) -> float:
                    return 1.0 / period_s

                def read(self):
                    if self.i >= count:
                        return False, None
                    time.sleep(period_s)
                    self.i += 1
                    return True, np.full((100, 100, 3), (self.i * 15) % 256, dtype=np.uint8)

                def close(self) -> None:
                    pass

            return _H()

        return _factory

    class _Det:
        def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
            return [Detection((40.0, 40.0, 60.0, 60.0), 0.9, 0, "person")]

    for neg_offset in (-0.15, -0.5):
        out_dir = tmp_path / f"mono_{abs(neg_offset):.2f}"
        pipe = MultiCameraPipeline(
            [
                CameraSpec(
                    "cam_fast", "rtsp://fast/1", hom, capture_factory=_paced_factory(0.03, 35)
                ),
                CameraSpec(
                    "cam_slow",
                    "rtsp://slow/2",
                    hom,
                    time_offset_s=neg_offset,
                    capture_factory=_paced_factory(0.06, 18),
                ),
            ],
            detector=_Det(),
            min_hits=1,
            sync_tolerance_s=0.05,
        )
        pipe.run(output_dir=out_dir, max_frames=25, max_duration_s=1.2)
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        ts_list: list[float] = []
        for rel in manifest["segments"]["world_tracks"]:
            ts_list.extend(pq.read_table(out_dir / rel)["timestamp_s"].to_pylist())
        assert len(ts_list) >= 8
        # Fusion timestamps MUST be strictly non-decreasing.
        assert ts_list == sorted(ts_list)

        # Lagging camera with negative offset MUST NOT be starved in camera_tracks!
        cam_rows = []
        for p in sorted((out_dir / "camera_segments" / "segments").glob("camera_tracks_*.parquet")):
            cam_rows.extend(pq.read_table(p).to_pylist())
        slow_rows = [r for r in cam_rows if r["camera_id"] == "cam_slow"]
        fast_rows = [r for r in cam_rows if r["camera_id"] == "cam_fast"]
        assert len(slow_rows) >= 5, f"slow camera starved for offset={neg_offset}: {len(slow_rows)}"
        assert len(fast_rows) >= 5, f"fast camera starved for offset={neg_offset}: {len(fast_rows)}"

