"""Parity tests ensuring the default Rust native core matches the pure-Python reference."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from trackflow._accel import backend_name, native_module
from trackflow.boosttrack import BoostTracker
from trackflow.detector import OnnxDetrDetector, postprocess_detr_outputs
from trackflow.nltrack import NonLinearTracker
from trackflow.ocsort import OcSortTracker
from trackflow.postprocess import postprocess_records
from trackflow.reid import ReidEmbedder
from trackflow.tracker import (
    BotSortTracker,
    ByteTracker,
    _linear_assignment,
    compute_hmiou_matrix,
    compute_ioa_matrix,
    compute_iou_matrix,
)
from trackflow.types import Detection


def test_native_rust_backend_enabled_by_default_and_overridable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert native_module() is not None
    assert backend_name() == "rust"

    monkeypatch.setenv("TRACKFLOW_BACKEND", "python")
    assert native_module() is None
    assert backend_name() == "python"


def test_preprocess_and_postprocess_rust_matches_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(11)
    frame = rng.integers(0, 256, size=(360, 640, 3), dtype=np.uint8)

    det = OnnxDetrDetector.__new__(OnnxDetrDetector)
    det.input_hw = (320, 320)
    det.do_rescale = True
    det.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    det.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    det.input_dtype = np.float32

    for do_norm in (False, True):
        det.do_normalize = do_norm
        monkeypatch.delenv("TRACKFLOW_BACKEND", raising=False)
        out_rs = det.preprocess(frame)
        monkeypatch.setenv("TRACKFLOW_BACKEND", "python")
        out_py = det.preprocess(frame)
        np.testing.assert_allclose(out_rs, out_py, atol=1e-6)

    # Re-ID batch crop preprocessing
    crops = [
        rng.integers(0, 256, size=(120 + 10 * i, 55 + 5 * i, 3), dtype=np.uint8) for i in range(6)
    ]
    reid = ReidEmbedder.__new__(ReidEmbedder)
    reid._input_hw = (256, 128)
    monkeypatch.delenv("TRACKFLOW_BACKEND", raising=False)
    reid_rs = reid._preprocess_batch(crops)
    monkeypatch.setenv("TRACKFLOW_BACKEND", "python")
    reid_py = reid._preprocess_batch(crops)
    np.testing.assert_allclose(reid_rs, reid_py, atol=1e-6)

    # DETR output postprocessing (sigmoid & softmax)
    logits = rng.normal(-4.0, 2.5, size=(1, 100, 12)).astype(np.float32)
    boxes = np.concatenate(
        [rng.uniform(0.1, 0.9, size=(1, 100, 2)), rng.uniform(0.05, 0.3, size=(1, 100, 2))],
        axis=-1,
    ).astype(np.float32)
    id2label = {i: ("person" if i == 0 else f"cls{i}") for i in range(12)}
    for use_softmax in (False, True):
        monkeypatch.delenv("TRACKFLOW_BACKEND", raising=False)
        d_rs = postprocess_detr_outputs(
            logits, boxes, (360, 640), id2label, threshold=0.35, softmax=use_softmax
        )
        monkeypatch.setenv("TRACKFLOW_BACKEND", "python")
        d_py = postprocess_detr_outputs(
            logits, boxes, (360, 640), id2label, threshold=0.35, softmax=use_softmax
        )
        assert len(d_rs) == len(d_py)
        for a, b in zip(d_rs, d_py, strict=True):
            assert a.class_id == b.class_id
            assert abs(a.confidence - b.confidence) < 1e-6
            np.testing.assert_allclose(a.bbox, b.bbox, atol=1e-5)


def test_geometry_and_lap_rust_matches_python(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(19)
    a = np.column_stack([rng.uniform(0, 200, 20), rng.uniform(0, 200, 20)])
    a = np.column_stack([a, a[:, 0] + rng.uniform(20, 80, 20), a[:, 1] + rng.uniform(40, 120, 20)])
    b = np.column_stack([rng.uniform(0, 200, 15), rng.uniform(0, 200, 15)])
    b = np.column_stack([b, b[:, 0] + rng.uniform(20, 80, 15), b[:, 1] + rng.uniform(40, 120, 15)])
    cost = rng.uniform(0.0, 1.0, size=(12, 9))

    monkeypatch.delenv("TRACKFLOW_BACKEND", raising=False)
    iou_rs, ioa_rs, hm_rs = (
        compute_iou_matrix(a, b),
        compute_ioa_matrix(a, b),
        compute_hmiou_matrix(a, b),
    )
    lap_rs = _linear_assignment(cost, 0.7)

    monkeypatch.setenv("TRACKFLOW_BACKEND", "python")
    iou_py, ioa_py, hm_py = (
        compute_iou_matrix(a, b),
        compute_ioa_matrix(a, b),
        compute_hmiou_matrix(a, b),
    )
    lap_py = _linear_assignment(cost, 0.7)

    np.testing.assert_allclose(iou_rs, iou_py, atol=1e-12)
    np.testing.assert_allclose(ioa_rs, ioa_py, atol=1e-12)
    np.testing.assert_allclose(hm_rs, hm_py, atol=1e-12)
    assert lap_rs == lap_py


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ByteTracker(track_high_thresh=0.45, track_low_thresh=0.15, new_track_thresh=0.50),
        lambda: BotSortTracker(
            track_high_thresh=0.45, track_low_thresh=0.15, new_track_thresh=0.50, use_cmc=False
        ),
        lambda: OcSortTracker(
            det_thresh=0.45, low_thresh=0.15, new_track_thresh=0.50, use_cmc=False
        ),
        lambda: BoostTracker(det_thresh=0.45, new_track_thresh=0.50, use_cmc=False),
        lambda: NonLinearTracker(
            track_high_thresh=0.45, track_low_thresh=0.15, new_track_thresh=0.50, use_cmc=False
        ),
    ],
    ids=["bytetrack", "botsort", "ocsort", "boosttrack", "nltrack"],
)
def test_all_five_trackers_rust_matches_python(
    factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(7)
    # 6 moving people over 30 frames with crossing paths, occlusions, low-conf dips, and embeddings.
    base_embs = rng.normal(0.0, 1.0, size=(6, 32)).astype(np.float32)
    base_embs /= np.linalg.norm(base_embs, axis=1, keepdims=True)
    frames: list[list[Detection]] = []
    for f in range(30):
        dets: list[Detection] = []
        for pid in range(6):
            if pid == 2 and 10 <= f <= 13:
                continue  # full occlusion gap
            x = 40.0 + pid * 75.0 + (f * (4.0 if pid % 2 == 0 else -3.0))
            y = 50.0 + (pid % 3) * 45.0 + f * 1.2
            conf = 0.25 if (pid == 1 and f in (8, 9)) else 0.88
            emb = (base_embs[pid] + rng.normal(0.0, 0.03, size=32)).astype(np.float32)
            dets.append(
                Detection(
                    bbox=(x, y, x + 42.0, y + 108.0),
                    confidence=conf,
                    class_id=0,
                    class_name="person",
                    embedding=emb,
                )
            )
        frames.append(dets)

    monkeypatch.delenv("TRACKFLOW_BACKEND", raising=False)
    tr_rs = factory()
    out_rs = [tr_rs.update(fd) for fd in frames]
    coast_rs = tr_rs.coasting_tracks(3)

    monkeypatch.setenv("TRACKFLOW_BACKEND", "python")
    tr_py = factory()
    out_py = [tr_py.update(fd) for fd in frames]
    coast_py = tr_py.coasting_tracks(3)

    for f_idx, (rs_f, py_f) in enumerate(zip(out_rs, out_py, strict=True)):
        assert [t.track_id for t in rs_f] == [t.track_id for t in py_f], f"frame {f_idx}"
        for a, b in zip(rs_f, py_f, strict=True):
            np.testing.assert_allclose(a.bbox, b.bbox, atol=1e-8)
            assert a.recovered == b.recovered
    assert [t.track_id for t in coast_rs] == [t.track_id for t in coast_py]


def test_postprocess_records_rust_matches_python(monkeypatch: pytest.MonkeyPatch) -> None:
    records = []
    for f in range(40):
        for tid in (1, 2, 3):
            if tid == 2 and 15 <= f <= 18:
                continue
            x1 = 50.0 + tid * 60.0 + f * 2.0
            y1 = 40.0 + tid * 20.0
            records.append(
                {
                    "frame_idx": f,
                    "timestamp_s": round(f / 25.0, 4),
                    "track_id": tid,
                    "class_id": 0,
                    "class_name": "person",
                    "confidence": 0.9,
                    "x1": x1,
                    "y1": y1,
                    "x2": x1 + 40.0,
                    "y2": y1 + 100.0,
                    "width": 40.0,
                    "height": 100.0,
                    "age": f + 1,
                    "hits": f + 1,
                    "recovered": False,
                    "query_score": None,
                    "query_match": True,
                    "world_x": None,
                    "world_y": None,
                    "zone": None,
                }
            )
    monkeypatch.delenv("TRACKFLOW_BACKEND", raising=False)
    res_rs = postprocess_records(records, fps=25.0, frame_width=640, frame_height=480)
    monkeypatch.setenv("TRACKFLOW_BACKEND", "python")
    res_py = postprocess_records(records, fps=25.0, frame_width=640, frame_height=480)
    assert res_rs.records == res_py.records


def test_build_variants_stages_rust_sources_for_all_three_packages(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parent.parent / "scripts" / "build_variants.py"
    spec = importlib.util.spec_from_file_location("build_variants", script)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for variant in ("cpu", "cuda", "tensorrt"):
        stage = tmp_path / variant
        mod.stage_variant(variant, stage)
        assert (stage / "Cargo.toml").is_file()
        assert (stage / "rust" / "src" / "lib.rs").is_file()
        assert (stage / "pyproject.toml").is_file()
        assert 'build-backend = "maturin"' in (stage / "pyproject.toml").read_text(encoding="utf-8")
