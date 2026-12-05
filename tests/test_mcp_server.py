"""Tests for PR 4: Trackflow MCP server, sandboxed DuckDB queries, and fail-closed clip export."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from trackflow import (
    CountingLine,
    Detection,
    DwellZone,
    FloorplanHomography,
    MultiCameraPipeline,
    RollingObservationWriter,
    Track,
    TrackflowPipeline,
)
from trackflow.cli import app
from trackflow.mcp_server import TrackflowQueryService, create_mcp_server

pytest.importorskip("duckdb")


def _make_video(path: Path, n_frames: int = 20, w: int = 160, h: int = 120, fps: float = 10.0) -> Path:
    rng = np.random.default_rng(123)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert vw.isOpened()
    for i in range(n_frames):
        frame = rng.integers(40, 220, size=(h, w, 3), dtype=np.uint8)
        cv2.rectangle(frame, (20 + i * 3, 20), (60 + i * 3, 100), (20, 20, 240), -1)
        vw.write(frame)
    vw.release()
    return path


class _BoxDetector:
    def __init__(self) -> None:
        self.i = 0

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        x1 = 20.0 + self.i * 3.0
        self.i += 1
        return [Detection((x1, 20.0, x1 + 40.0, 100.0), 0.92, 0, "person")]


class _FakeVlm:
    backend = "clip"
    supports_text = True

    def encode_image(self, crop_bgr: np.ndarray) -> np.ndarray:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def encode_text(self, text: str) -> np.ndarray:
        if "red" in text.lower():
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)


def test_mcp_catalog_queries_live_rolling_and_multicam_runs(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()

    # 1. Completed single-camera run with homography, counting line, and VLM cards.
    vid = _make_video(tmp_path / "sample.mp4", n_frames=18, fps=10.0)
    pts = [(0.0, 0.0), (160.0, 0.0), (160.0, 120.0), (0.0, 120.0)]
    w_pts = [(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0)]
    hom = FloorplanHomography(pts, w_pts, 10.0, 8.0, [DwellZone("lobby", w_pts)])
    line = CountingLine("door", (60.0, 0.0), (60.0, 120.0))
    pipe = TrackflowPipeline(
        detector=_BoxDetector(),
        vlm_embedder=_FakeVlm(),  # type: ignore[arg-type]
        homography=hom,
        lines=[line],
    )
    pipe.run(vid, output_dir=runs_dir / "single-1", save_video=True, exports="parquet,jsonl")

    # 2. Live rolling run with immutable id_aliases and wall_time_utc.
    live_dir = runs_dir / "live-1"
    rw = RollingObservationWriter(
        live_dir, roll_seconds=60.0, roll_rows=5, source="rtsp://cam/1", anonymize_mode="none"
    )
    t0 = datetime(2026, 12, 1, 14, 0, 0, tzinfo=timezone.utc)
    for i in range(6):
        tid = 1 if i < 3 else 2
        rec = Track(tid, (10.0, 10.0, 40.0, 80.0), 0.9, 0, "person", world_xy=(2.0, 2.0), zone="aisle").to_record(i, i * 0.5)
        rec["wall_time_utc"] = t0 + timedelta(seconds=i * 0.5)
        rec["generation"] = 1
        rw.append_track(rec)
    rw.append_alias(
        raw_track_id=2,
        canonical_track_id=1,
        valid_from_frame=3,
        timestamp_s=1.5,
        wall_time_utc=t0 + timedelta(seconds=1.5),
        similarity=0.92,
    )
    rw.maybe_rotate(force=True)  # still live=True!

    # 3. Multi-camera run with deduplicated world_tracks.
    for cname in ("c0", "c1"):
        cd = tmp_path / cname
        cd.mkdir()
        for i in range(10):
            cv2.imwrite(str(cd / f"{i:03d}.png"), np.full((100, 100, 3), i * 10, dtype=np.uint8))
    h_mc = FloorplanHomography(
        [(0, 0), (100, 0), (100, 100), (0, 100)],
        [(0, 0), (10, 0), (10, 10), (0, 10)],
        10.0,
        10.0,
        [DwellZone("floor", [(0, 0), (10, 0), (10, 10), (0, 10)])],
    )
    h_mc.save_json(tmp_path / "hmc.json")
    mc_cfg = tmp_path / "mc.json"
    mc_cfg.write_text(
        json.dumps(
            {
                "cameras": [
                    {"id": "c0", "source": str(tmp_path / "c0"), "homography": str(tmp_path / "hmc.json")},
                    {"id": "c1", "source": str(tmp_path / "c1"), "homography": str(tmp_path / "hmc.json")},
                ],
                "world_lines": [{"name": "gate", "start": [5.0, 0.0], "end": [5.0, 10.0]}],
            }
        ),
        encoding="utf-8",
    )
    mc = MultiCameraPipeline.from_config(
        mc_cfg,
        detector_by_camera={"c0": _BoxDetector(), "c1": _BoxDetector()},
        min_hits=1,
    )
    mc.run(output_dir=runs_dir / "multi-1", fps=10.0)

    svc = TrackflowQueryService(runs_dir)
    listed = {r["run_id"]: r for r in svc.list_runs()}
    assert set(listed) == {"live-1", "multi-1", "single-1"}
    assert listed["live-1"]["live"] is True
    assert listed["multi-1"]["mode"] == "multi"

    # Dwell query on single-1, live-1 (with UTC filter + canonical alias!), and multi-1 (deduplicated!).
    d_single = svc.query_dwell("single-1")
    assert d_single["zones"][0]["zone"] == "lobby"
    assert d_single["zones"][0]["unique_tracks"] == 1

    d_live = svc.query_dwell(
        "live-1",
        min_wall_time_utc="2026-12-01T14:00:00Z",
        max_wall_time_utc="2026-12-01T14:00:10Z",
    )
    assert d_live["source_table"] == "tracks_canonical"
    assert d_live["zones"][0]["unique_tracks"] == 1  # raw IDs 1 & 2 unified via id_aliases!

    d_multi = svc.query_dwell("multi-1")
    assert d_multi["source_table"] == "world_tracks"
    assert d_multi["zones"][0]["unique_tracks"] == 1

    # Line counts query
    lc = svc.query_line_counts("single-1", bucket_seconds=1.0)
    assert "door" in lc["totals"]

    # Natural-language VLM search
    hits = svc.search_tracks("single-1", "person in red jacket", embedder=_FakeVlm())  # type: ignore[arg-type]
    assert len(hits["results"]) == 1
    assert hits["results"][0]["search_score"] == pytest.approx(1.0)

    # Read-only SQL over registered views (including semicolon inside string literal)
    sql_res = svc.query_sql(
        "multi-1",
        "SELECT COUNT(*) AS n, COUNT(DISTINCT global_track_id) AS g, 'a;b' AS tag FROM world_tracks",
    )
    assert sql_res["rows"] == [{"n": 10, "g": 1, "tag": "a;b"}]


def test_mcp_sql_sandbox_blocks_external_files_writes_and_traversal(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    run1 = runs_dir / "r1"
    run1.mkdir(parents=True)
    pq.write_table(pa.table({"frame_idx": [0], "track_id": [1]}), run1 / "tracks.parquet")
    (run1 / "summary.json").write_text(json.dumps({"anonymize_mode": "none"}), encoding="utf-8")

    # Secret file outside runs_dir
    secret = tmp_path / "secret.parquet"
    pq.write_table(pa.table({"secret": ["top-secret"]}), secret)

    svc = TrackflowQueryService(runs_dir)

    # Path traversal blocked
    with pytest.raises(ValueError):
        svc.query_sql("../secret", "SELECT 1")

    # Non-SELECT & multi-statement blocked
    with pytest.raises(ValueError):
        svc.query_sql("r1", "COPY (SELECT 1) TO '/tmp/x.csv'")
    with pytest.raises(ValueError):
        svc.query_sql("r1", "SELECT 1; DROP VIEW tracks")

    # External file read blocked AND media files inside the same run_dir are ALSO blocked!
    crop_file = run1 / "crops" / "track_0001.jpg"
    crop_file.parent.mkdir()
    crop_file.write_bytes(b"fake-jpeg-bytes")
    with pytest.raises(Exception, match="(?i)permission|disabled|access"):
        svc.query_sql("r1", f"SELECT * FROM read_parquet('{secret.as_posix()}')")
    with pytest.raises(Exception, match="(?i)permission|disabled|access"):
        svc.query_sql("r1", f"SELECT * FROM read_blob('{crop_file.as_posix()}')")


def test_mcp_query_dwell_reentry_does_not_credit_time_away(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    run1 = runs_dir / "dwell-reentry"
    run1.mkdir(parents=True)
    # Track 1: in 'lobby' at t=0.0, 0.5; leaves (zone=None) at t=1.0..9.0; returns to 'lobby' at t=10.0, 10.5.
    # At 2 FPS (default_dt=0.5s): visit 1 = 0.5 + 0.5 = 1.0s; visit 2 = 0.5 + 0.5 = 1.0s -> total 2.0s!
    tbl = pa.Table.from_pylist(
        [
            {"frame_idx": 0, "timestamp_s": 0.0, "track_id": 1, "class_name": "person", "zone": "lobby"},
            {"frame_idx": 1, "timestamp_s": 0.5, "track_id": 1, "class_name": "person", "zone": "lobby"},
            {"frame_idx": 2, "timestamp_s": 1.0, "track_id": 1, "class_name": "person", "zone": None},
            {"frame_idx": 18, "timestamp_s": 9.0, "track_id": 1, "class_name": "person", "zone": None},
            {"frame_idx": 20, "timestamp_s": 10.0, "track_id": 1, "class_name": "person", "zone": "lobby"},
            {"frame_idx": 21, "timestamp_s": 10.5, "track_id": 1, "class_name": "person", "zone": "lobby"},
        ]
    )
    pq.write_table(tbl, run1 / "tracks.parquet")
    (run1 / "summary.json").write_text(
        json.dumps({"anonymize_mode": "none", "source_fps": 2.0, "frame_stride": 1}),
        encoding="utf-8",
    )
    svc = TrackflowQueryService(runs_dir)
    res = svc.query_dwell("dwell-reentry", zone="lobby")
    assert res["zones"][0]["total_dwell_s"] == pytest.approx(2.0, abs=1e-3)


def test_mcp_export_clip_privacy_enforcement_and_live_fail_closed(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    vid = _make_video(tmp_path / "people.mp4", n_frames=16, fps=10.0)

    # 1. Un-anonymized run: raw export blocked by default; custom detector with no detector passed
    # MUST fail closed (PermissionError) instead of writing unmasked frames!
    pipe_raw = TrackflowPipeline(detector=_BoxDetector(), anonymize="none")
    pipe_raw.run(vid, output_dir=runs_dir / "raw-run", save_video=False, exports="parquet")

    svc = TrackflowQueryService(runs_dir, allow_raw_clips=False)
    with pytest.raises(PermissionError):
        svc.export_clip("raw-run", start_s=0.0, end_s=1.0, anonymize="none")
    with pytest.raises(PermissionError, match="without a person detector"):
        svc.export_clip("raw-run", track_id=1, pad_s=0.1, anonymize="blur")

    # Passing a working person detector blurs cleanly and succeeds!
    clipped = svc.export_clip(
        "raw-run", track_id=1, pad_s=0.1, anonymize="blur", detector=_BoxDetector()
    )
    assert Path(clipped["clip_path"]).is_file()
    assert clipped["frames_written"] >= 5
    assert clipped["anonymize_mode"] == "blur"

    # 2. Already-anonymized run: NEVER reads raw source; deletes raw source to prove it uses annotated.mp4!
    pipe_anon = TrackflowPipeline(detector=_BoxDetector(), anonymize="pixelate")
    pipe_anon.run(vid, output_dir=runs_dir / "anon-run", save_video=True, exports="parquet")
    vid.unlink()  # raw source gone — anonymized clip must still work strictly from annotated.mp4!

    anon_clip = svc.export_clip("anon-run", start_s=0.0, end_s=1.0, anonymize="none")
    assert Path(anon_clip["clip_path"]).is_file()
    assert anon_clip["source_already_anonymized"] is True
    assert anon_clip["anonymize_mode"] == "pixelate"

    # 3. Live run with no video fails closed!
    live_dir = runs_dir / "live-novid"
    live_dir.mkdir()
    (live_dir / "manifest.json").write_text(
        json.dumps({"schema": "trackflow.manifest.v1", "live": True, "anonymize_mode": "none", "segments": {}}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="seekable"):
        svc.export_clip("live-novid", start_s=0.0, end_s=1.0)


def test_mcp_export_clip_rejects_face_blur_for_full_blur_and_uses_lazy_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    vid = _make_video(tmp_path / "people.mp4", n_frames=12, fps=10.0)

    # 1. face-blur run MUST NOT satisfy default full-person anonymize='blur' without a detector!
    pipe_face = TrackflowPipeline(detector=_BoxDetector(), anonymize="face-blur")
    pipe_face.run(vid, output_dir=runs_dir / "face-run", save_video=True, exports="parquet")

    svc = TrackflowQueryService(runs_dir, allow_raw_clips=False)
    with pytest.raises(PermissionError, match="without a person detector"):
        svc.export_clip("face-run", start_s=0.0, end_s=0.8, anonymize="blur")

    # Requesting face-blur on a face-blur run works directly without a detector.
    same_mode = svc.export_clip("face-run", start_s=0.0, end_s=0.8, anonymize="face-blur")
    assert same_mode["anonymize_mode"] == "face-blur"
    assert same_mode["source_already_anonymized"] is True

    # Requesting blur on a face-blur run WITH a detector upgrades masking to full blur.
    upgraded = svc.export_clip(
        "face-run", start_s=0.0, end_s=0.8, anonymize="blur", detector=_BoxDetector()
    )
    assert upgraded["anonymize_mode"] == "blur"
    assert upgraded["source_already_anonymized"] is False

    # 2. Lazy dataset verification: queries MUST NOT call pq.read_table eagerly.
    import pyarrow.parquet as _pq

    def _forbid_eager(*args, **kwargs):
        raise AssertionError("pq.read_table should not be called eagerly in MCP queries")

    monkeypatch.setattr(_pq, "read_table", _forbid_eager)
    res = svc.query_sql("face-run", "SELECT COUNT(*) AS n FROM tracks")
    assert res["rows"][0]["n"] > 0


def test_mcp_query_retries_on_concurrent_rolling_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "live-evict"
    seg_dir = run_dir / "segments"
    seg_dir.mkdir(parents=True)
    pq.write_table(pa.table({"frame_idx": [0, 1], "track_id": [1, 1]}), seg_dir / "tracks_000001.parquet")
    pq.write_table(pa.table({"frame_idx": [2, 3], "track_id": [1, 1]}), seg_dir / "tracks_000002.parquet")
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema": "trackflow.manifest.v1",
                "live": True,
                "anonymize_mode": "none",
                "segments": {"tracks": ["segments/tracks_000001.parquet"]},
            }
        ),
        encoding="utf-8",
    )

    svc = TrackflowQueryService(runs_dir)
    orig_open = svc._open_sandboxed_connection
    evicted_once = False

    def _evicting_open(rdir: Path):
        nonlocal evicted_once
        con, views = orig_open(rdir)
        if not evicted_once:
            evicted_once = True
            # Simulate rolling rotation updating manifest & unlinking segment 1 right after bind!
            manifest_path.write_text(
                json.dumps(
                    {
                        "schema": "trackflow.manifest.v1",
                        "live": True,
                        "anonymize_mode": "none",
                        "segments": {"tracks": ["segments/tracks_000002.parquet"]},
                    }
                ),
                encoding="utf-8",
            )
            (seg_dir / "tracks_000001.parquet").unlink()
        return con, views

    monkeypatch.setattr(svc, "_open_sandboxed_connection", _evicting_open)
    res = svc.query_sql("live-evict", "SELECT frame_idx FROM tracks ORDER BY frame_idx")
    assert [r["frame_idx"] for r in res["rows"]] == [2, 3]


def test_mcp_fastmcp_server_registers_all_tools_and_cli_help(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    server = create_mcp_server(tmp_path)
    tool_names = {t.name for t in server._tool_manager.list_tools()}
    assert tool_names == {
        "describe_schema",
        "list_runs",
        "live_status",
        "query_dwell",
        "query_line_counts",
        "query_sql",
        "search_tracks",
        "export_clip",
    }
    import re

    res = CliRunner().invoke(
        app, ["mcp", "--help"], env={"NO_COLOR": "1", "FORCE_COLOR": "0", "TERM": "dumb"}
    )
    assert res.exit_code == 0
    plain = re.sub(r"\x1b\[[0-9;]*m", "", res.output)
    assert "--allow-raw-clips" in plain
