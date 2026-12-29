"""The browser studio (web/trackflow_core.wasm + web/*.js) must match Python/Rust native exactly.

Replays recorded real-video detections (tests/fixtures/vtest_detections.json) through both the
Python/Rust native trackers (`ByteTracker` and `NonLinearTracker`) and the browser Rust-WASM
bridge (`web/tracker.js`), verifies kinematic offline `--postprocess` parity, and checks DETR
decoding and letterboxing. Requires Node.js; skipped when ``node`` is not installed.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from trackflow import privacy
from trackflow.detector import _letterbox, _unletterbox, postprocess_detr_outputs
from trackflow.lines import CountingLine, LineCounter
from trackflow.nltrack import NonLinearTracker
from trackflow.postprocess import postprocess_tracks_array
from trackflow.sinks import write_mot
from trackflow.tracker import ByteTracker
from trackflow.types import Detection, Track

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "vtest_detections.json"
REPLAY = ROOT / "tests" / "js" / "replay.mjs"
THRESHOLD = 0.45  # TrackflowPipeline / studio default

node = shutil.which("node")


def _python_replay(
    frames: list[list[list[float]]],
    iou_buffer: float = 0.0,
    kind: str = "bytetrack",
) -> list[dict[str, list]]:
    if kind == "nltrack":
        tracker = NonLinearTracker(
            track_high_thresh=THRESHOLD,
            track_low_thresh=max(0.10, THRESHOLD * 0.35),
            new_track_thresh=min(0.95, THRESHOLD + 0.05),
            iou_buffer=iou_buffer,
            use_cmc=False,
        )
    else:
        tracker = ByteTracker(
            track_high_thresh=THRESHOLD,
            track_low_thresh=max(0.10, THRESHOLD * 0.35),
            new_track_thresh=min(0.95, THRESHOLD + 0.05),
            iou_buffer=iou_buffer,
        )
    out = []
    for dets in frames:
        tracks = tracker.update(
            [
                Detection(
                    bbox=tuple(d[:4]),
                    confidence=d[4],
                    class_id=int(d[5]) if len(d) > 5 else 0,
                    class_name="person" if len(d) <= 5 else str(int(d[5])),
                )
                for d in dets
            ]
        )
        fmt = lambda t: [t.track_id, *t.bbox]  # noqa: E731
        out.append(
            {
                "tracks": [fmt(t) for t in tracks],
                "coasting": [fmt(t) for t in tracker.coasting_tracks(3)],
            }
        )
    return out


def _run_node(*args: str) -> object:
    res = subprocess.run(
        [node, str(REPLAY), *args], capture_output=True, text=True, check=True, timeout=120
    )
    return json.loads(res.stdout)


@pytest.mark.skipif(node is None, reason="Node.js not installed")
@pytest.mark.parametrize("kind", ["bytetrack", "nltrack"])
@pytest.mark.parametrize("iou_buffer", [0.0, 0.3])
def test_web_wasm_trackers_match_python_exactly(kind: str, iou_buffer: float) -> None:
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    # Buffered case on every 3rd frame: the low-FPS situation it exists for.
    stride = 1 if iou_buffer == 0.0 else 3
    js = _run_node("tracker", str(FIXTURE), str(THRESHOLD), str(iou_buffer), str(stride), kind)

    for name, frames in fixture["sequences"].items():
        py = _python_replay(frames[::stride], iou_buffer, kind=kind)
        assert len(js[name]) == len(py)
        for f, (p, j) in enumerate(zip(py, js[name], strict=True)):
            for key in ("tracks", "coasting"):
                assert [t[0] for t in p[key]] == [t[0] for t in j[key]], (
                    f"{kind} {name} frame {f} {key}"
                )
                if p[key]:
                    np.testing.assert_allclose(
                        np.array(p[key])[:, 1:], np.array(j[key])[:, 1:], atol=1e-9
                    )


@pytest.mark.skipif(node is None, reason="Node.js not installed")
def test_web_wasm_postprocess_matches_python_on_real_and_synthetic_tracks(tmp_path: Path) -> None:
    # 1. Synthetic fragmented + multiclass + crossing-swap case
    rows: list[list[float]] = []
    class_ids: list[int] = []
    # Crossing swap pair (tracks 1 & 2 swap IDs at frame 25)
    for f in range(51):
        xa = 40.0 + 6.0 * f
        xb = 340.0 - 6.0 * f
        tid_a, tid_b = (1, 2) if f < 25 else (2, 1)
        rows.append([float(f), float(tid_a), xa - 20.0, 100.0, xa + 20.0, 200.0, 0.9])
        class_ids.append(0)
        rows.append([float(f), float(tid_b), xb - 20.0, 100.0, xb + 20.0, 200.0, 0.9])
        class_ids.append(0)
    # Fragmented linear track with a 10-frame gap (tracks 3 & 4, class 0) + different class (track 5, class 24)
    for f in range(0, 15):
        cx = 40.0 + 5.0 * f
        rows.append([float(f), 3.0, cx - 20.0, 260.0, cx + 20.0, 360.0, 0.85])
        class_ids.append(0)
    for f in range(25, 40):
        cx = 40.0 + 5.0 * f
        rows.append([float(f), 4.0, cx - 20.0, 260.0, cx + 20.0, 360.0, 0.85])
        class_ids.append(0)
        rows.append([float(f), 5.0, cx - 18.0, 260.0, cx + 22.0, 360.0, 0.85])
        class_ids.append(24)

    case_path = tmp_path / "postproc_synth.json"
    case_path.write_text(
        json.dumps(
            {
                "rows": rows,
                "class_ids": class_ids,
                "fps": 30.0,
                "frame_width": 640,
                "frame_height": 480,
                "frame_stride": 1,
            }
        ),
        encoding="utf-8",
    )
    wasm_out = _run_node("postproc_tracks", str(case_path))
    py_out = postprocess_tracks_array(
        np.array(rows, dtype=np.float64),
        class_ids=np.array(class_ids, dtype=np.int64),
        fps=30.0,
        frame_width=640,
        frame_height=480,
        frame_stride=1,
    )
    wasm_arr = np.array(wasm_out["rows"], dtype=np.float64)
    assert wasm_arr.shape == py_out.shape
    assert np.rint(wasm_arr[:, 0]).astype(int).tolist() == np.rint(py_out[:, 0]).astype(int).tolist()
    assert np.rint(wasm_arr[:, 1]).astype(int).tolist() == np.rint(py_out[:, 1]).astype(int).tolist()
    np.testing.assert_allclose(wasm_arr[:, 2:], py_out[:, 2:], atol=1e-6)

    # 2. Real-video recorded sequence tracked with ByteTracker -> offline postprocess
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for name, frames in fixture["sequences"].items():
        tracked = _python_replay(frames, 0.0, kind="bytetrack")
        real_rows = [
            [float(f_idx), float(t[0]), t[1], t[2], t[3], t[4], 0.85]
            for f_idx, fr in enumerate(tracked)
            for t in fr["tracks"]
        ]
        real_path = tmp_path / f"postproc_{name}.json"
        real_path.write_text(
            json.dumps(
                {
                    "rows": real_rows,
                    "class_ids": [0] * len(real_rows),
                    "fps": 25.0,
                    "frame_width": 768,
                    "frame_height": 576,
                    "frame_stride": 1,
                }
            ),
            encoding="utf-8",
        )
        w_res = _run_node("postproc_tracks", str(real_path))
        p_res = postprocess_tracks_array(
            np.array(real_rows, dtype=np.float64),
            class_ids=np.zeros((len(real_rows),), dtype=np.int64),
            fps=25.0,
            frame_width=768,
            frame_height=576,
            frame_stride=1,
        )
        w_arr = np.array(w_res["rows"], dtype=np.float64)
        assert w_arr.shape == p_res.shape, name
        assert (
            np.rint(w_arr[:, 1]).astype(int).tolist()
            == np.rint(p_res[:, 1]).astype(int).tolist()
        ), f"ID mismatch on {name}"
        np.testing.assert_allclose(w_arr[:, 2:], p_res[:, 2:], atol=1e-6)


@pytest.mark.skipif(node is None, reason="Node.js not installed")
def test_web_postprocess_matches_python(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    nq, nc = 300, 91
    logits = rng.normal(-6.0, 1.5, size=(1, nq, nc)).astype(np.float32)
    boxes = np.concatenate(
        [rng.uniform(0.1, 0.9, size=(1, nq, 2)), rng.uniform(0.02, 0.3, size=(1, nq, 2))], axis=-1
    ).astype(np.float32)
    # A few confident people (class 1) incl. a near-duplicate pair, plus other classes.
    for q, c, v in [(3, 1, 4.0), (10, 1, 2.5), (11, 1, 2.4), (20, 3, 3.0), (42, 1, -0.5)]:
        logits[0, q, c] = v
    boxes[0, 11] = boxes[0, 10] + np.array([0.002, 0.0, 0.0, 0.0], dtype=np.float32)
    id2label = {i: f"class{i}" for i in range(nc)}
    id2label[1] = "person"

    for allowed in (None, {"person"}):
        case = {
            "logits": logits.ravel().tolist(),
            "dims": [1, nq, nc],
            "boxes": boxes.ravel().tolist(),
            "id2label": {str(k): v for k, v in id2label.items()},
            "width": 768,
            "height": 576,
            "threshold": 0.15,
            "allowed": sorted(allowed) if allowed else None,
        }
        path = tmp_path / "case.json"
        path.write_text(json.dumps(case), encoding="utf-8")
        js = _run_node("postprocess", str(path))
        py = postprocess_detr_outputs(
            logits, boxes, (576, 768), id2label, threshold=0.15, allowed_classes=allowed
        )
        assert len(py) == len(js) and len(py) >= 3
        for d, j in zip(py, js, strict=True):
            assert d.class_id == j[0]
            assert abs(d.confidence - j[1]) < 1e-5
            np.testing.assert_allclose(d.bbox, j[2:], atol=1e-3)


def test_tracker_quality_on_recorded_detections() -> None:
    """Guardrail: fixed real-video detections must not regress into ghost IDs again."""
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for name, frames in fixture["sequences"].items():
        lengths: dict[int, int] = {}
        for frame in _python_replay(frames):
            for t in frame["tracks"]:
                lengths[t[0]] = lengths.get(t[0], 0) + 1
        short = sum(1 for n in lengths.values() if n < 10)
        # Before track confirmation: 75 IDs / 38 short on the full RT-DETR video.
        assert short <= 3, f"{name}: {short} IDs lived < 10 frames"
        assert len(lengths) <= 20, f"{name}: {len(lengths)} unique IDs in 250 frames"


@pytest.mark.skipif(node is None, reason="Node.js not installed")
@pytest.mark.parametrize("kind", ["bytetrack", "nltrack"])
def test_web_multiclass_tracks_match_python(tmp_path: Path, kind: str) -> None:
    frames = [
        [[0, 0, 80, 100, 0.9, 0], [10, 10, 60, 70, 0.85, 24]],
        [[11, 10, 61, 70, 0.3, 24]],
        [[12, 10, 62, 70, 0.95, 24], [1, 0, 81, 100, 0.9, 0]],
    ]
    path = tmp_path / "mixed.json"
    path.write_text(json.dumps({"sequences": {"mixed": frames}}))
    js = _run_node("tracker", str(path), str(THRESHOLD), "0.0", "1", kind)["mixed"]
    py = _python_replay(frames, kind=kind)
    assert [[t[0] for t in f["tracks"]] for f in js] == [[t[0] for t in f["tracks"]] for f in py]
    for a, b in zip(js, py, strict=True):
        np.testing.assert_allclose(a["tracks"], b["tracks"], atol=1e-9)


@pytest.mark.skipif(node is None, reason="Node.js not installed")
def test_web_letterbox_matches_python(tmp_path: Path) -> None:
    boxes = [[0, 0, 640, 640], [100, 150, 300, 400], [10, 5, 11, 60], [600, 300, 700, 500]]
    sizes = [((1920, 1080), (640, 640)), ((768, 576), (640, 640)), ((1080, 1920), (640, 640))]
    cases = [{"src": list(s), "dst": list(d), "boxes": boxes} for s, d in sizes]
    path = tmp_path / "letterbox.json"
    path.write_text(json.dumps({"cases": cases}), encoding="utf-8")
    js = _run_node("letterbox", str(path))
    for (src, dst), out in zip(sizes, js, strict=True):
        _, placement = _letterbox(np.zeros((src[1], src[0], 3), np.uint8), (dst[1], dst[0]), 114)
        np.testing.assert_allclose(placement, out["placement"], rtol=1e-9)
        expected = []
        for box in _unletterbox(np.array(boxes, float), placement):
            x1, x2 = np.clip(box[[0, 2]], 0, src[0])
            y1, y2 = np.clip(box[[1, 3]], 0, src[1])
            if x2 - x1 >= 2 and y2 - y1 >= 2:
                expected.append([x1, y1, x2, y2])
        np.testing.assert_allclose(expected, out["boxes"], atol=1e-6)


@pytest.mark.skipif(node is None, reason="Node.js not installed")
def test_web_line_counter_and_exports_match_python(tmp_path: Path) -> None:
    lines_spec = [{"name": "door", "start": [100, 200], "end": [400, 200]}]
    # Track 1 crosses downward (in) and stays >= 0.3s; track 2 jitters across for 0.1s and retreats.
    steps = [
        {"ts": 0.0, "tracks": [[1, 180, 80, 220, 180], [2, 280, 80, 320, 180]]},
        {"ts": 0.1, "tracks": [[1, 180, 120, 220, 220], [2, 280, 110, 320, 210]]},
        {"ts": 0.2, "tracks": [[1, 180, 130, 220, 230], [2, 280, 85, 320, 185]]},
        {"ts": 0.45, "tracks": [[1, 180, 140, 220, 240], [2, 280, 80, 320, 180]]},
    ]
    lpath = tmp_path / "lines.json"
    lpath.write_text(json.dumps({"lines": lines_spec, "hold_s": 0.3, "steps": steps}), encoding="utf-8")
    js = _run_node("lines", str(lpath))

    py_counter = LineCounter([CountingLine("door", (100, 200), (400, 200))], hold_s=0.3)
    py_events = []
    for step in steps:
        tracks = [
            Track(t[0], tuple(t[1:]), 0.9, 0, "person") for t in step["tracks"]
        ]
        py_events.append(py_counter.update(tracks, step["ts"]))
    assert js["counts"] == py_counter.counts == {"door": {"in": 1, "out": 0}}
    assert js["events"] == py_events

    # MOTChallenge export parity with sinks.write_mot
    recs = [
        {
            "frame_idx": 0,
            "timestamp_s": 0.0,
            "track_id": 1,
            "class_id": 0,
            "class_name": "person",
            "confidence": 0.875,
            "x1": 10.5,
            "y1": 20.25,
            "x2": 50.5,
            "y2": 120.25,
            "width": 40.0,
            "height": 100.0,
            "age": 1,
            "hits": 1,
            "recovered": False,
        }
    ]
    epath = tmp_path / "exp.json"
    epath.write_text(json.dumps({"records": recs}), encoding="utf-8")
    js_exp = _run_node("exports", str(epath))
    mot_file = tmp_path / "py_tracks.txt"
    write_mot(recs, mot_file)
    py_mot_vals = [float(x) for x in mot_file.read_text(encoding="utf-8").strip().split(",")]
    js_mot_vals = [float(x) for x in js_exp["mot"].strip().split(",")]
    np.testing.assert_allclose(js_mot_vals, py_mot_vals, atol=1e-9)
    assert js_exp["csv"].startswith("frame_idx,timestamp_s,track_id,")


@pytest.mark.skipif(node is None, reason="Node.js is not installed")
def test_browser_privacy_masks_are_as_strong_as_python() -> None:
    sizes = [(60, 170), (345, 1270), (1720, 1685), (4055, 1690)]
    script = """
    const m = await import(process.argv[1]);
    const out = JSON.parse(process.argv[2]).map(([w, h]) => [
      m.blurRadius(w, h), m.mosaicGrid(w, h).cols, m.headHeight(w, h, false), m.headHeight(w, h, true),
    ]);
    // A small box inside a close-up must not repaint it with a weaker blur.
    const filters = [];
    globalThis.CanvasRenderingContext2D = class {};
    const ctx = new Proxy({}, {
      get: (t, k) => k in t ? t[k] : () => {},
      set: (t, k, v) => { t[k] = v; if (k === 'filter') filters.push(v); return true; },
    });
    const box = (xmin, ymin, xmax, ymax) => ({ box: { xmin, ymin, xmax, ymax } });
    m.drawPrivacyBackdrop(ctx, {
      mode: 'blur', latestFrame: {}, width: 2000, height: 1600,
      tracks: [box(100, 100, 1900, 1600)], rawDets: [box(900, 400, 1000, 600)], coasting: [],
    });
    console.log(JSON.stringify({ out, filters }));
    """
    url = (ROOT / "web" / "privacy.js").as_uri()
    result = subprocess.run(
        [node, "--input-type=module", "-e", script, url, json.dumps(sizes)],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(result.stdout)
    for (w, h), (radius, cols, full, cut) in zip(sizes, data["out"], strict=True):
        scale = privacy._person_scale(w, h)
        assert radius == pytest.approx(max(16, privacy._BLUR_PER_SCALE * scale), abs=0.51)
        block = max(privacy._MIN_BLOCK_PX, privacy._BLOCK_PER_SCALE * scale)
        assert cols == pytest.approx(w / block, abs=0.51)
        assert full == pytest.approx(privacy._head_height(w, h, cut_off=False), abs=1)
        assert cut == pytest.approx(privacy._head_height(w, h, cut_off=True), abs=1)
    radii = [int(f[5:-3]) for f in data["filters"]]
    assert radii == sorted(radii) and radii[-1] > 100


@pytest.mark.skipif(node is None, reason="Node.js not installed")
def test_web_detector_handles_coco_aliases_and_nan_logits() -> None:
    js_code = r"""
import { postprocessDetr } from './web/detector.js';
const aliasOut = postprocessDetr({
  logits: new Float32Array([-5, 5, -5]),
  logitsDims: [1, 1, 3],
  boxes: new Float32Array([0.5, 0.5, 0.2, 0.4]),
  id2label: { 0: 'person', 1: 'motorbike', 2: 'car' },
  width: 640, height: 480, mode: 'sigmoid', threshold: 0.45,
  allowedLabels: new Set(['motorcycle']),
});
const nanOut = postprocessDetr({
  logits: new Float32Array([5, NaN, -5]),
  logitsDims: [1, 1, 3],
  boxes: new Float32Array([0.5, 0.5, 0.2, 0.4]),
  id2label: { 0: 'person', 1: 'motorbike', 2: 'car' },
  width: 640, height: 480, mode: 'sigmoid', threshold: 0.45,
});
console.log(JSON.stringify({ aliasCount: aliasOut.length, nanCount: nanOut.length }));
"""
    res = subprocess.run([node, "--input-type=module", "-e", js_code], capture_output=True, text=True, check=True)
    assert json.loads(res.stdout) == {"aliasCount": 1, "nanCount": 0}
