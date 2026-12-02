"""Tests for Track Cards, opt-in cross-exit Re-ID merges, and natural-language video search."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from trackflow import reid
from trackflow.reid import (
    ReidEmbedder,
    TrackCardIndex,
    VlmEmbedder,
    create_vlm_embedder,
    search_track_cards,
)
from trackflow.types import Track

RED = (10, 10, 230)  # BGR
BLUE = (230, 10, 10)
GREEN = (10, 230, 10)


def _mean_color_unit(crop_bgr: np.ndarray) -> np.ndarray:
    b, g, r = crop_bgr.mean(axis=(0, 1))
    vec = np.array([r, g, b], dtype=np.float32)
    return vec / max(float(np.linalg.norm(vec)), 1e-6)


class _MockVlm(VlmEmbedder):
    """Deterministic vision-language embedder mapping red vs blue crops & prompts cleanly."""

    def __init__(self) -> None:
        self.backend = "clip"
        self.precision = "int8"
        self._vision_sess = object()
        self._text_sess = object()
        self._tokenizer = object()  # type: ignore[assignment]
        self._text_cache = {}

    def encode_image(self, crop_bgr: np.ndarray | None) -> np.ndarray | None:
        return None if crop_bgr is None or crop_bgr.size == 0 else _mean_color_unit(crop_bgr)

    def encode_text(self, query: str) -> np.ndarray:
        q = query.lower()
        if "red" in q:
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if "blue" in q:
            return np.array([0.0, 0.0, 1.0], dtype=np.float32)
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)


class _MockReid(ReidEmbedder):
    """Identity embedder: people are distinguished by their (solid) clothing color."""

    def __init__(self) -> None:
        self.backend = "osnet"

    def encode_images(self, crops: list[np.ndarray | None]) -> list[np.ndarray | None]:
        return [None if c is None or c.size == 0 else _mean_color_unit(c) for c in crops]


def _frame(*people: tuple[tuple[int, int, int, int], tuple[int, int, int]]) -> np.ndarray:
    frame = np.zeros((200, 400, 3), dtype=np.uint8)
    for (x1, y1, x2, y2), color in people:
        frame[y1:y2, x1:x2] = color
    return frame


def _track(tid: int, box: tuple[int, int, int, int]) -> Track:
    return Track(track_id=tid, bbox=box, confidence=0.9, class_id=0, class_name="person")


LEFT = (20, 20, 80, 140)
RIGHT = (180, 20, 240, 140)
FAR = (300, 20, 360, 140)


def _feed(idx: TrackCardIndex, start: int, n: int, *people) -> list[dict]:
    """Show the same people for n frames; returns all events."""
    events = []
    frame = _frame(*[(box, color) for _, box, color in people])
    for f in range(start, start + n):
        tracks = [_track(tid, box) for tid, box, _ in people]
        events += idx.update(frame_idx=f, timestamp_s=f / 10, frame_bgr=frame, tracks=tracks)
    return events


def test_query_scoring_and_natural_language_search(tmp_path: Path) -> None:
    vlm = _MockVlm()
    idx = TrackCardIndex(vlm=vlm, query="person in red jacket", query_threshold=0.8)
    frame = _frame((LEFT, RED), (RIGHT, BLUE))
    tr_red, tr_blue = _track(1, LEFT), _track(2, RIGHT)
    idx.update(frame_idx=0, timestamp_s=0.0, frame_bgr=frame, tracks=[tr_red, tr_blue])
    assert tr_red.query_match is True
    assert tr_blue.query_match is False

    idx.save_json(tmp_path / "track_cards.json", vlm_backend="clip")
    hits = search_track_cards(tmp_path, "person in blue coat", top_k=2, embedder=vlm)
    assert [h["track_id"] for h in hits] == [2, 1]
    assert hits[0]["search_score"] > hits[1]["search_score"]


def test_search_loads_the_embedder_the_run_was_indexed_with(tmp_path: Path, monkeypatch) -> None:
    vlm = _MockVlm()
    idx = TrackCardIndex(vlm=vlm)
    idx.update(
        frame_idx=0,
        timestamp_s=0.0,
        frame_bgr=_frame((LEFT, RED), (RIGHT, BLUE)),
        tracks=[_track(1, LEFT), _track(2, RIGHT)],
    )
    idx.save_json(tmp_path / "track_cards.json", vlm_backend="embeddinggemma")
    loaded: list[str] = []

    def fake_create(backend: str, **_: object) -> VlmEmbedder:
        loaded.append(backend)
        return vlm

    monkeypatch.setattr(reid, "create_vlm_embedder", fake_create)
    hits = search_track_cards(tmp_path, "person in red", top_k=1)
    assert loaded == ["embeddinggemma"]
    assert hits[0]["track_id"] == 1


def test_query_threshold_defaults_to_the_models_score_scale() -> None:
    from trackflow.pipeline import TrackflowPipeline

    def vlm(backend: str) -> _MockVlm:
        embedder = _MockVlm()
        embedder.backend = backend
        return embedder

    def pipe(backend: str, **kwargs: object) -> float:
        return TrackflowPipeline(
            model="mock",
            detector=object(),
            query="person in red",
            vlm_embedder=vlm(backend),
            **kwargs,
        ).query_threshold

    assert pipe("clip") == 0.27
    assert pipe("siglip") == 0.08
    assert pipe("siglip2") == 0.09
    assert pipe("embeddinggemma") == 0.71
    assert pipe("embeddinggemma", query_threshold=0.5) == 0.5
    assert TrackCardIndex(vlm=vlm("siglip"), query="red").query_threshold == 0.08
    assert TrackCardIndex(vlm=vlm("siglip2"), query="red").query_threshold == 0.09


def test_embeddinggemma_explains_the_missing_extra(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ImportError, match=r"trackflow-python\[transformers\]"):
        create_vlm_embedder("embeddinggemma")


def test_track_is_embedded_when_first_seen_then_at_doubling_ages() -> None:
    class _CountingVlm(_MockVlm):
        def __init__(self) -> None:
            super().__init__()
            self.ages: list[float] = []

        def encode_image(self, crop_bgr: np.ndarray | None) -> np.ndarray | None:
            self.ages.append(self.now)
            return super().encode_image(crop_bgr)

    vlm = _CountingVlm()
    idx = TrackCardIndex(vlm=vlm)
    frame = _frame((LEFT, RED))
    for f in range(100):  # 10 s at 10 FPS
        vlm.now = f / 10
        idx.update(frame_idx=f, timestamp_s=f / 10, frame_bgr=frame, tracks=[_track(1, LEFT)])

    assert vlm.ages == pytest.approx([0.0, 1.0, 2.0, 4.0, 8.0])
    assert idx.cards[1].embedding == pytest.approx([1.0, 0.0, 0.0], abs=0.05)


def test_query_never_merges_identities() -> None:
    """A --query run (VLM only) must not merge different raw IDs, however similar they look."""
    idx = TrackCardIndex(vlm=_MockVlm(), query="red")
    _feed(idx, 0, 5, (1, LEFT, RED))
    _feed(idx, 30, 5, (7, LEFT, RED))
    assert idx.reid_merges == 0
    assert sorted(idx.cards) == [1, 7]


def test_merge_is_opt_in_and_needs_reid_model() -> None:
    with pytest.raises(ValueError):
        TrackCardIndex(vlm=_MockVlm(), reid_merge=True)

    idx = TrackCardIndex(reid=_MockReid())  # Re-ID model but merging not enabled
    _feed(idx, 0, 5, (1, LEFT, RED))
    _feed(idx, 30, 10, (7, LEFT, RED))
    assert idx.reid_merges == 0


def test_returning_person_gets_earlier_id_after_enough_samples() -> None:
    idx = TrackCardIndex(
        reid=_MockReid(), reid_merge=True, merge_min_samples=3, reid_sample_every=1
    )
    _feed(idx, 0, 10, (1, LEFT, RED), (2, RIGHT, BLUE))

    # Red person leaves, comes back 20 frames later as raw ID 9.
    first = _feed(idx, 30, 2, (9, LEFT, RED))
    assert first == [] and 9 in idx.cards  # not decided yet: provisional ID
    events = _feed(idx, 32, 3, (9, LEFT, RED))
    assert [e["type"] for e in events] == ["reid_cross_exit_merge"]
    assert events[0]["raw_track_id"] == 9 and events[0]["canonical_track_id"] == 1
    assert idx.canonical_id(9) == 1
    assert sorted(idx.cards) == [1, 2]
    assert idx.cards[1].frame_count == 15 and idx.cards[1].merged_track_ids == [9]

    later = _track(9, LEFT)
    idx.update(frame_idx=40, timestamp_s=4.0, frame_bgr=_frame((LEFT, RED)), tracks=[later])
    assert later.track_id == 1 and later.reid_merged_from == 9


def test_no_merge_with_someone_visible_at_the_same_time() -> None:
    idx = TrackCardIndex(reid=_MockReid(), reid_merge=True, reid_sample_every=1)
    # Two people in identical red clothes visible together: the second can't be the first.
    _feed(idx, 0, 10, (1, LEFT, RED), (2, FAR, RED))
    assert idx.reid_merges == 0 and sorted(idx.cards) == [1, 2]


def test_ambiguous_look_alikes_are_not_merged() -> None:
    idx = TrackCardIndex(reid=_MockReid(), reid_merge=True, reid_sample_every=1)
    _feed(idx, 0, 10, (1, LEFT, RED), (2, FAR, RED))  # two people in red, both leave
    _feed(idx, 50, 10, (3, LEFT, RED))  # matches #1 and #2 equally -> leave it alone
    assert idx.reid_merges == 0 and sorted(idx.cards) == [1, 2, 3]

    _feed(idx, 70, 10, (4, LEFT, GREEN))  # nobody similar -> new person
    assert idx.reid_merges == 0


def test_color_reid_embedder_produces_unit_vectors() -> None:
    emb = ReidEmbedder(backend="color")
    crop = np.full((80, 40, 3), (30, 140, 220), dtype=np.uint8)
    vecs = emb.encode_images([crop, None])
    assert vecs[1] is None
    assert vecs[0] is not None and vecs[0].shape == (96,)
    assert np.isclose(np.linalg.norm(vecs[0]), 1.0, atol=1e-4)


def test_export_search_prompts_writes_sam3_compatible_manifest(tmp_path: Path) -> None:
    import json

    from trackflow.reid import export_search_prompts

    vlm = _MockVlm()
    idx = TrackCardIndex(vlm=vlm)
    _feed(idx, 10, 5, (1, LEFT, RED), (2, RIGHT, BLUE))
    idx.save_json(tmp_path / "track_cards.json", vlm_backend="clip")
    (tmp_path / "summary.json").write_text(
        json.dumps(
            {
                "source": "lobby.mp4",
                "frame_width": 400,
                "frame_height": 200,
                "source_fps": 10.0,
                "total_frames": 100,
            }
        ),
        encoding="utf-8",
    )
    hits = search_track_cards(tmp_path, "person in red", top_k=1, embedder=vlm)
    out_file = export_search_prompts(tmp_path, "person in red", hits, tmp_path / "prompts.json", pad_s=0.5)
    manifest = json.loads(out_file.read_text(encoding="utf-8"))
    assert manifest["schema"] == "trackflow.prompts.v1"
    assert manifest["source"] == "lobby.mp4"
    assert len(manifest["prompts"]) == 1
    item = manifest["prompts"][0]
    assert item["track_id"] == 1
    assert item["start_frame"] == 5 and item["end_frame"] == 19
    assert item["prompt_frame"] == 10
    assert item["bbox_xyxy"] == [20.0, 20.0, 80.0, 140.0]
    assert item["sam3_box_xywh_norm"] == pytest.approx([0.05, 0.1, 0.15, 0.6], abs=1e-6)
    assert item["sam3_point_xy_norm"] == pytest.approx([0.125, 0.4], abs=1e-6)

    # Overhanging Kalman box must be clipped strictly to [0, 1] for SAM 3, and missing summary errors.
    hits_overhang = [{**hits[0], "best_bbox": [-10.0, -5.0, 420.0, 210.0]}]
    out_clip = export_search_prompts(tmp_path, "red", hits_overhang, tmp_path / "clipped.json")
    clipped = json.loads(out_clip.read_text(encoding="utf-8"))["prompts"][0]
    assert clipped["sam3_box_xywh_norm"] == [0.0, 0.0, 1.0, 1.0]
    assert clipped["sam3_point_xy_norm"] == [0.5, 0.5]

    with pytest.raises(FileNotFoundError, match="summary.json"):
        export_search_prompts(tmp_path / "missing_run", "red", hits, tmp_path / "fail.json")


def test_new_apache2_presets_are_pinned_and_rfdetr_normalizes() -> None:
    from trackflow.models import (
        MODEL_REGISTRY,
        REID_REGISTRY,
        VLM_REGISTRY,
        resolve_detector_artifacts,
    )

    for name in ("dfine-s", "dfine-m", "dfine-s-person", "dfine-s-crowd", "dfine-s-amodal", "dfine-m-amodal"):
        spec = MODEL_REGISTRY[name]
        assert spec.license == "Apache-2.0"
        assert spec.revision and len(spec.revision) == 40
    for name in ("dfine-s-amodal", "dfine-m-amodal"):
        assert MODEL_REGISTRY[name].precisions == ("fp32", "fp16")
        with pytest.raises(ValueError, match="available only in fp32, fp16"):
            resolve_detector_artifacts(name, precision="int8")
    for name in ("rfdetr-nano", "rfdetr-small", "rfdetr-medium", "rfdetr-base"):
        assert MODEL_REGISTRY[name].normalize is True
    vit_reid = REID_REGISTRY["vit-tiny"]
    assert vit_reid.license == "Apache-2.0"
    assert vit_reid.revision and len(vit_reid.revision) == 40
    assert vit_reid.filename == "onnx/model_fp16.onnx"
    sig2 = VLM_REGISTRY["siglip2"]
    assert sig2.license == "Apache-2.0"
    assert sig2.revision and len(sig2.revision) == 40


def test_osnet_coreml_uses_static_padded_batches_and_mps_falls_back_to_cpu(
    monkeypatch, tmp_path: Path
) -> None:
    calls: list[tuple[str, tuple[int, ...], bool]] = []

    class _FakeInput:
        name = "input"

    class _FakeSess:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def get_inputs(self) -> list[_FakeInput]:
            return [_FakeInput()]

        def run(self, _outputs, feeds):
            batch = feeds["input"]
            # Check padded tail rows are zeroed on partial static chunks.
            has_zero_tail = bool(np.all(batch[-1] == 0.0))
            calls.append((self.tag, tuple(batch.shape), has_zero_tail))
            return [batch.mean(axis=(2, 3), dtype=np.float64).astype(np.float32)]

    seen_devices: list[str] = []

    def fake_session(_path: Path, device: str = "auto", **_kw):
        seen_devices.append(device)
        if device == "coreml":
            return _FakeSess("coreml"), "CoreMLExecutionProvider"
        if device == "tensorrt":
            return _FakeSess("tensorrt"), "TensorrtExecutionProvider"
        return _FakeSess("cpu"), "CPUExecutionProvider"

    monkeypatch.setattr(reid, "resolve_reid_model", lambda *_a, **_kw: tmp_path / "osnet.onnx")
    monkeypatch.setattr(reid, "create_onnx_session", fake_session)

    cpu_emb = ReidEmbedder(backend="osnet", device="mps")
    cm_emb = ReidEmbedder(backend="osnet", device="coreml")
    trt_emb = ReidEmbedder(backend="osnet", device="tensorrt")
    assert seen_devices == ["cpu", "coreml", "tensorrt"]
    assert cpu_emb._static_batch is None
    assert cm_emb._static_batch == reid._STATIC_OSNET_BATCH
    assert trt_emb._static_batch == reid._STATIC_OSNET_BATCH

    rng = np.random.default_rng(7)
    for n in (0, 1, 7, 8, 9, 17):
        crops: list[np.ndarray | None] = [
            rng.integers(0, 255, (64, 32, 3), dtype=np.uint8) for _ in range(n)
        ]
        if n > 0:
            crops.insert(min(2, n), None)
        calls.clear()
        ref = cpu_emb.encode_images(crops)
        for tag, emb in (("coreml", cm_emb), ("tensorrt", trt_emb)):
            got = emb.encode_images(crops)
            assert len(got) == len(ref)
            for a, b in zip(ref, got, strict=True):
                if a is None:
                    assert b is None
                else:
                    assert b is not None and np.allclose(a, b, atol=1e-6)
            ep_calls = [c for c in calls if c[0] == tag]
            bs = reid._STATIC_OSNET_BATCH
            expected_chunks = (n + bs - 1) // bs if n > 0 else 0
            assert len(ep_calls) == expected_chunks
            assert all(shape == (bs, 3, 256, 128) for _, shape, _ in ep_calls)
            if n % bs != 0:
                assert ep_calls[-1][2] is True


def test_vit_tiny_static_batch_input_pads_on_cpu_and_casts_fp16_output(
    monkeypatch, tmp_path: Path
) -> None:
    calls: list[tuple[tuple[int, ...], bool]] = []

    class _StaticInput:
        name = "images"
        shape = [8, 3, 256, 128]

    class _StaticFp16Sess:
        def get_inputs(self) -> list[_StaticInput]:
            return [_StaticInput()]

        def run(self, _outputs, feeds):
            batch = feeds["images"]
            assert batch.shape == (8, 3, 256, 128)
            has_zero_tail = bool(np.all(batch[-1] == 0.0))
            calls.append((tuple(batch.shape), has_zero_tail))
            # Simulate float16 output tensor like onnx/model_fp16.onnx
            return [batch.mean(axis=(2, 3)).astype(np.float16)]

    seen: list[str] = []

    def fake_resolve(backend: str = "osnet", **_kw) -> Path:
        seen.append(backend)
        return tmp_path / f"{backend}.onnx"

    monkeypatch.setattr(reid, "resolve_reid_model", fake_resolve)
    monkeypatch.setattr(
        reid, "create_onnx_session", lambda *_a, **_kw: (_StaticFp16Sess(), "CPUExecutionProvider")
    )

    emb = ReidEmbedder(backend="vit-tiny", device="cpu")
    assert seen == ["vit-tiny"]
    assert emb._static_batch == 8

    rng = np.random.default_rng(11)
    crops: list[np.ndarray | None] = [
        rng.integers(0, 255, (64, 32, 3), dtype=np.uint8),
        None,
        rng.integers(0, 255, (48, 24, 3), dtype=np.uint8),
    ]
    out = emb.encode_images(crops)
    assert out[1] is None
    assert len(calls) == 1 and calls[0] == ((8, 3, 256, 128), True)
    for idx in (0, 2):
        vec = out[idx]
        assert vec is not None
        assert vec.dtype == np.float32
        assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5
