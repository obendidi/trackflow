"""Reproducible Rust-native vs pure-Python speed benchmark for Trackflow.

Runs on any machine (CPU, Apple Silicon CoreML, NVIDIA CUDA, or NVIDIA TensorRT) with zero
dataset downloads required. Measures:

- DETR detector preprocessing (`norm=False` and `norm=True`)
- DETR output postprocessing + class-aware NMS (`300 x 80`)
- OSNet Re-ID crop batching (16 variable-size person crops)
- All 5 built-in trackers (`bytetrack`, `botsort`, `botsort+osnet`, `ocsort`, `boosttrack`,
  `boosttrack+osnet`, `nltrack`, `nltrack+osnet`) on a synthetic 40-person crowded scene
- Offline `--postprocess` (`postprocess_records`)

Usage:
    uv run python scripts/bench_rust_vs_python.py
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from trackflow._accel import backend_name, native_module
from trackflow.boosttrack import BoostTracker
from trackflow.detector import OnnxDetrDetector, postprocess_detr_outputs
from trackflow.nltrack import NonLinearTracker
from trackflow.ocsort import OcSortTracker
from trackflow.postprocess import postprocess_records
from trackflow.reid import ReidEmbedder
from trackflow.tracker import BotSortTracker, ByteTracker
from trackflow.types import Detection


def _time_ab(fn: Callable[[], Any], *, repeats: int = 3) -> tuple[float, float]:
    """Return median (python_ms, rust_ms) with interleaved A/B rounds."""
    py_times: list[float] = []
    rs_times: list[float] = []
    for _ in range(repeats):
        os.environ["TRACKFLOW_BACKEND"] = "python"
        t0 = time.perf_counter()
        fn()
        py_times.append((time.perf_counter() - t0) * 1000.0)

        os.environ.pop("TRACKFLOW_BACKEND", None)
        t0 = time.perf_counter()
        fn()
        rs_times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(py_times)), float(np.median(rs_times))


def _make_crowd_frames(
    n_frames: int = 200, n_people: int = 40, emb_dim: int = 512
) -> tuple[list[list[Detection]], list[list[Detection]]]:
    rng = np.random.default_rng(42)
    embs = rng.normal(0.0, 1.0, size=(n_people, emb_dim)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    vx = rng.uniform(-3.0, 3.0, size=n_people)
    vy = rng.uniform(-1.5, 1.5, size=n_people)
    x0 = rng.uniform(40.0, 1700.0, size=n_people)
    y0 = rng.uniform(60.0, 820.0, size=n_people)
    w0 = rng.uniform(38.0, 72.0, size=n_people)
    h0 = rng.uniform(110.0, 210.0, size=n_people)

    plain_frames: list[list[Detection]] = []
    reid_frames: list[list[Detection]] = []
    for f in range(n_frames):
        pf: list[Detection] = []
        rf: list[Detection] = []
        for i in range(n_people):
            if (f + i * 7) % 37 in (0, 1):
                continue
            cx = (x0[i] + vx[i] * f) % 1800.0
            cy = (y0[i] + vy[i] * f) % 860.0
            bbox = (float(cx), float(cy), float(cx + w0[i]), float(cy + h0[i]))
            conf = 0.25 if (f + i * 5) % 29 == 0 else float(rng.uniform(0.60, 0.96))
            pf.append(Detection(bbox=bbox, confidence=conf, class_id=0, class_name="person"))
            e = (embs[i] + rng.normal(0.0, 0.04, size=emb_dim)).astype(np.float32)
            rf.append(
                Detection(bbox=bbox, confidence=conf, class_id=0, class_name="person", embedding=e)
            )
        plain_frames.append(pf)
        reid_frames.append(rf)
    return plain_frames, reid_frames


def main() -> None:
    if native_module() is None:
        raise SystemExit(
            "trackflow._native is not available. Reinstall Trackflow from a compiled wheel."
        )
    print(f"Trackflow native backend: {backend_name()} (comparing TRACKFLOW_BACKEND=python vs rust)\n")

    rng = np.random.default_rng(7)
    frame_1080p = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
    det = OnnxDetrDetector.__new__(OnnxDetrDetector)
    det.input_hw = (640, 640)
    det.do_rescale = True
    det.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    det.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    det.input_dtype = np.float32

    crops = [
        rng.integers(0, 256, size=(int(rng.integers(120, 300)), int(rng.integers(50, 140)), 3), dtype=np.uint8)
        for _ in range(16)
    ]
    reid = ReidEmbedder.__new__(ReidEmbedder)
    reid._input_hw = (256, 128)

    logits = rng.normal(-5.0, 2.0, size=(1, 300, 80)).astype(np.float32)
    logits[0, :15, 0] = rng.uniform(0.5, 4.0, size=15)
    boxes = np.concatenate(
        [rng.uniform(0.1, 0.9, size=(1, 300, 2)), rng.uniform(0.03, 0.25, size=(1, 300, 2))],
        axis=-1,
    ).astype(np.float32)
    id2label = {i: ("person" if i == 0 else f"c{i}") for i in range(80)}

    rows: list[tuple[str, float, float, str]] = []

    for norm in (False, True):
        det.do_normalize = norm
        py_ms, rs_ms = _time_ab(lambda: [det.preprocess(frame_1080p) for _ in range(40)])
        rows.append((f"detector.preprocess (norm={norm})", py_ms / 40, rs_ms / 40, "ms/frame"))

    py_ms, rs_ms = _time_ab(lambda: [reid._preprocess_batch(crops) for _ in range(40)])
    rows.append(("ReidEmbedder crop prep (16 crops)", py_ms / 40, rs_ms / 40, "ms/frame"))

    py_ms, rs_ms = _time_ab(
        lambda: [
            postprocess_detr_outputs(logits, boxes, (1080, 1920), id2label, 0.45, {"person"})
            for _ in range(200)
        ]
    )
    rows.append(("postprocess_detr_outputs (300x80)", py_ms / 200, rs_ms / 200, "ms/frame"))

    n_frames = 200
    plain_frames, reid_frames = _make_crowd_frames(n_frames=n_frames, n_people=40)
    tracker_cases: list[tuple[str, Callable[[], Any], list[list[Detection]]]] = [
        ("bytetrack (40 people)", lambda: ByteTracker(track_high_thresh=0.45, track_low_thresh=0.15, new_track_thresh=0.50), plain_frames),
        ("botsort (40 people)", lambda: BotSortTracker(track_high_thresh=0.45, track_low_thresh=0.15, new_track_thresh=0.50, use_cmc=False), plain_frames),
        ("botsort+osnet (40 people)", lambda: BotSortTracker(track_high_thresh=0.45, track_low_thresh=0.15, new_track_thresh=0.50, use_cmc=False), reid_frames),
        ("ocsort (40 people)", lambda: OcSortTracker(det_thresh=0.45, low_thresh=0.15, new_track_thresh=0.50, use_cmc=False), plain_frames),
        ("boosttrack (40 people)", lambda: BoostTracker(det_thresh=0.45, new_track_thresh=0.50, use_cmc=False), plain_frames),
        ("boosttrack+osnet (40 people)", lambda: BoostTracker(det_thresh=0.45, new_track_thresh=0.50, use_cmc=False), reid_frames),
        ("nltrack (40 people)", lambda: NonLinearTracker(track_high_thresh=0.45, track_low_thresh=0.15, new_track_thresh=0.50, use_cmc=False), plain_frames),
        ("nltrack+osnet (40 people)", lambda: NonLinearTracker(track_high_thresh=0.45, track_low_thresh=0.15, new_track_thresh=0.50, use_cmc=False), reid_frames),
    ]
    for label, factory, frames in tracker_cases:
        def _run_tr(f_make=factory, f_seq=frames) -> None:
            tr = f_make()
            for fd in f_seq:
                tr.update(fd)
        py_ms, rs_ms = _time_ab(_run_tr, repeats=3)
        rows.append((label, py_ms / n_frames, rs_ms / n_frames, "ms/frame"))

    # Offline postprocess on 20k records
    pp_recs = []
    for f in range(250):
        for tid in range(1, 81):
            if (f + tid) % 23 == 0:
                continue
            x1 = float(80.0 + (tid * 19) % 1500 + f * 0.6)
            y1 = float(60.0 + (tid * 13) % 720 + f * 0.2)
            pp_recs.append(
                {
                    "frame_idx": f, "timestamp_s": round(f / 25.0, 4), "track_id": tid,
                    "class_id": 0, "class_name": "person", "confidence": 0.85,
                    "x1": round(x1, 2), "y1": round(y1, 2), "x2": round(x1 + 45.0, 2), "y2": round(y1 + 115.0, 2),
                    "width": 45.0, "height": 115.0, "age": f + 1, "hits": f + 1,
                    "recovered": False, "query_score": None, "query_match": True,
                    "world_x": None, "world_y": None, "zone": None,
                }
            )
    py_ms, rs_ms = _time_ab(
        lambda: postprocess_records(pp_recs, fps=25.0, frame_width=1920, frame_height=1080),
        repeats=2,
    )
    rows.append((f"postprocess_records ({len(pp_recs)} rows)", py_ms, rs_ms, "ms/video"))

    print(f"| {'Workload':<38} | {'Python':>10} | {'Rust':>10} | {'Speedup':>8} |")
    print(f"| :{'-' * 37} | {'-' * 9}: | {'-' * 9}: | {'-' * 7}: |")
    for label, py_v, rs_v, unit in rows:
        sp = py_v / max(rs_v, 1e-9)
        fmt = f"{py_v:.3f}" if unit == "ms/frame" else f"{py_v:.1f}"
        fmt_r = f"{rs_v:.3f}" if unit == "ms/frame" else f"{rs_v:.1f}"
        print(f"| {label:<38} | {fmt:>7} ms | {fmt_r:>7} ms | {sp:>6.1f}x |")


if __name__ == "__main__":
    main()
