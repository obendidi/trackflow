"""Person Re-ID, vision-language queries, Track Cards, opt-in cross-exit merges, and NL search.

Two different kinds of embeddings live here and must not be mixed up:

* :class:`ReidEmbedder` (``--reid vit-tiny|osnet|color``) produces *identity* embeddings trained to tell
  people apart. Only these are used for BoT-SORT appearance matching and cross-exit merges.
* :class:`VlmEmbedder` (``--vlm clip|siglip``) and :class:`EmbeddingGemmaEmbedder`
  (``--vlm embeddinggemma``) produce image/text-aligned embeddings. They are
  great for "person in a red jacket" queries and post-run search, but they barely separate
  individuals (on vtest.avi, different people scored 0.83 cosine on average vs 0.86 for the same
  person), so they are never used to decide identity.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from tokenizers import Tokenizer

from trackflow._accel import native_module
from trackflow.detector import create_onnx_session
from trackflow.models import (
    REID_REGISTRY,
    VLM_REGISTRY,
    Precision,
    resolve_reid_model,
    resolve_vlm_artifacts,
)
from trackflow.types import Track, TrackCard

ReidBackend = Literal["none", "color", "vit-tiny", "osnet"]
VlmBackend = Literal["none", "clip", "siglip", "siglip2", "embeddinggemma"]
# Default --query cut-off per model: text-image cosine scores sit on a different scale for each.
QUERY_THRESHOLDS: dict[str, float] = {
    "clip": 0.27,
    "siglip": 0.08,
    "siglip2": 0.09,
    "embeddinggemma": 0.71,
}

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_IMAGENET_MEAN_RGB_255 = (0.485 * 255.0, 0.456 * 255.0, 0.406 * 255.0)
_IMAGENET_INV_STD = (1.0 / _IMAGENET_STD).reshape(1, 3, 1, 1).astype(np.float32)
_IMAGENET_SCALE_TUPLE = tuple(float(1.0 / (255.0 * s)) for s in _IMAGENET_STD)
_IMAGENET_BIAS_TUPLE = tuple(float(-m / s) for m, s in zip(_IMAGENET_MEAN, _IMAGENET_STD, strict=True))
# Fixed padded batch size for OSNet on CoreML and TensorRT so the engine compiles once per
# session instead of stalling on dynamic per-frame crowd counts.
_STATIC_OSNET_BATCH = 8
_COREML_OSNET_BATCH = _STATIC_OSNET_BATCH


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        return arr
    return arr / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = _l2_normalize(a)
    nb = _l2_normalize(b)
    if na.shape != nb.shape:
        return 0.0
    return float(np.dot(na, nb))


def _crop_bbox(frame_bgr: np.ndarray, bbox: tuple[float, float, float, float]) -> np.ndarray | None:
    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(round(bbox[0]))))
    y1 = max(0, min(h - 1, int(round(bbox[1]))))
    x2 = max(x1 + 1, min(w, int(round(bbox[2]))))
    y2 = max(y1 + 1, min(h, int(round(bbox[3]))))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return frame_bgr[y1:y2, x1:x2]


def _color_spatial_embedding(crop_bgr: np.ndarray) -> np.ndarray:
    """Fast 96-dim spatial upper/lower-body HSV color descriptor (zero external weights)."""
    resized = cv2.resize(crop_bgr, (48, 96), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    parts = [hsv[:48, :, :], hsv[48:, :, :]]  # upper body + lower body
    feats: list[np.ndarray] = []
    for part in parts:
        h_hist = cv2.calcHist([part], [0], None, [24], [0, 180]).ravel()
        s_hist = cv2.calcHist([part], [1], None, [12], [0, 256]).ravel()
        v_hist = cv2.calcHist([part], [2], None, [12], [0, 256]).ravel()
        feats.extend([h_hist, s_hist, v_hist])
    return _l2_normalize(np.concatenate(feats).astype(np.float32))


# Re-ID crops embedded per frame on live sources. Re-ID costs about 0.7 ms per crop on an M4 Pro,
# so a dense frame (180+ people) would spend most of its time here and the stream would drop frames.
REID_CROPS_PER_FRAME = 48


def reid_subset(n: int, rotation: int, budget: int = REID_CROPS_PER_FRAME) -> range:
    """Indices of the ``n`` eligible detections to embed on a live frame.

    All of them when ``n <= budget``. In denser frames, every ``m``-th detection starting at
    ``rotation % m``, so per-frame cost stays bounded and successive frames cover every position;
    the tracker matches the others by motion.
    """
    if n <= budget:
        return range(n)
    m = -(-n // budget)
    return range(rotation % m, n, m)


class ReidEmbedder:
    """Person identity embeddings: ONNX Re-ID preset (``vit-tiny``, ``osnet``) or HSV color."""

    def __init__(
        self,
        backend: ReidBackend = "osnet",
        *,
        device: str = "auto",
        cache_dir: str | Path | None = None,
    ) -> None:
        valid_backends = ("color", *REID_REGISTRY)
        if backend not in valid_backends:
            choices = ", ".join(f"'{b}'" for b in valid_backends)
            raise ValueError(f"Unknown Re-ID backend '{backend}'. Choose {choices}.")
        self.backend: ReidBackend = backend
        self._sess = None
        self._input_name = ""
        self._input_hw = (256, 128)
        self._static_batch: int | None = None
        if backend in REID_REGISTRY:
            spec = REID_REGISTRY[backend]
            self._input_hw = spec.input_hw
            # ONNX Runtime has no MPS provider; map mps to CPU. Static-batch graphs (e.g.
            # vit-tiny B=8) pad on every EP; dynamic graphs pad on CoreML and TensorRT so the
            # engine compiles only once.
            eff_dev = "cpu" if device.lower().strip() == "mps" else device
            self._sess, active_provider = create_onnx_session(
                resolve_reid_model(backend, cache_dir=cache_dir),
                device=eff_dev,
                trt_fp16=True,
                cache_dir=cache_dir,
            )
            inp0 = self._sess.get_inputs()[0]
            self._input_name = inp0.name
            shape0 = inp0.shape[0] if getattr(inp0, "shape", None) else None
            if isinstance(shape0, int) and shape0 > 0:
                self._static_batch = shape0
            elif active_provider in ("CoreMLExecutionProvider", "TensorrtExecutionProvider"):
                self._static_batch = _STATIC_OSNET_BATCH

    def _preprocess_batch(
        self, crops_bgr: list[np.ndarray], *, out_buf: np.ndarray | None = None
    ) -> np.ndarray:
        """Convert a non-empty list of BGR uint8 crops to an NCHW float32 ImageNet batch."""
        h, w = self._input_hw
        native = native_module()
        if native is not None:
            resized = [
                c if c.shape[:2] == (h, w) else cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR)
                for c in crops_bgr
            ]
            return native.bgr_batch_to_nchw_f32(
                resized, _IMAGENET_SCALE_TUPLE, _IMAGENET_BIAS_TUPLE, out_buf
            )
        # cv2.dnn.blobFromImages(..., swapRB=True) swaps mean[0]/mean[2] internally,
        # so pass ImageNet mean in RGB order scaled to [0, 255].
        blob = cv2.dnn.blobFromImages(
            crops_bgr,
            scalefactor=1.0 / 255.0,
            size=(w, h),
            mean=_IMAGENET_MEAN_RGB_255,
            swapRB=True,
            crop=False,
        )
        blob *= _IMAGENET_INV_STD
        if out_buf is not None:
            out_buf[: len(crops_bgr)] = blob
            return out_buf
        return blob

    def _preprocess(self, crop_bgr: np.ndarray) -> np.ndarray:
        return self._preprocess_batch([crop_bgr])[0]

    def encode_images(self, crops: list[np.ndarray | None]) -> list[np.ndarray | None]:
        """Embed a batch of BGR crops; ``None``/empty crops map to ``None``."""
        out: list[np.ndarray | None] = [None] * len(crops)
        valid = [i for i, c in enumerate(crops) if c is not None and c.size > 0]
        if not valid:
            return out
        if self.backend == "color":
            for i in valid:
                out[i] = _color_spatial_embedding(crops[i])  # type: ignore[arg-type]
            return out
        assert self._sess is not None
        if self._static_batch is None:
            batch = self._preprocess_batch([crops[i] for i in valid])  # type: ignore[misc]
            embs = self._sess.run(None, {self._input_name: batch})[0]
            for i, e in zip(valid, embs, strict=True):
                out[i] = _l2_normalize(e)
            return out

        bs = self._static_batch
        h, w = self._input_hw
        buf = np.empty((bs, 3, h, w), dtype=np.float32)
        for start in range(0, len(valid), bs):
            chunk = valid[start : start + bs]
            m = len(chunk)
            self._preprocess_batch([crops[idx] for idx in chunk], out_buf=buf)  # type: ignore[misc]
            if m < bs:
                buf[m:] = 0.0
            embs = self._sess.run(None, {self._input_name: buf})[0]
            for slot, idx in enumerate(chunk):
                out[idx] = _l2_normalize(embs[slot])
        return out

    def encode_image(self, crop_bgr: np.ndarray | None) -> np.ndarray | None:
        return self.encode_images([crop_bgr])[0]


class VlmEmbedder:
    """CLIP / SigLIP image+text embeddings for natural-language queries and search."""

    def __init__(
        self,
        backend: VlmBackend = "clip",
        *,
        precision: Precision = "int8",
        device: str = "auto",
        cache_dir: str | Path | None = None,
    ) -> None:
        if backend not in ("clip", "siglip", "siglip2"):
            raise ValueError(
                f"Unknown VLM backend '{backend}'. Choose 'clip', 'siglip', 'siglip2' or 'embeddinggemma'."
            )
        self.backend: VlmBackend = backend
        self.precision = precision
        self._vision_sess = None
        self._text_sess = None
        self._tokenizer: Tokenizer | None = None
        self._image_size = (224, 224)
        self._shortest_edge: int | None = None
        self._mean = np.array([0.5, 0.5, 0.5], dtype=np.float32).reshape(3, 1, 1)
        self._std = np.array([0.5, 0.5, 0.5], dtype=np.float32).reshape(3, 1, 1)
        self._max_length = 77 if backend == "clip" else 64
        self._text_cache: dict[str, np.ndarray] = {}

        artifacts = resolve_vlm_artifacts(backend=backend, precision=precision, cache_dir=cache_dir)
        req_dev = device.lower().strip()
        if req_dev == "auto" and precision == "int8":
            eff_dev = "cpu"
        elif req_dev == "tensorrt" and precision == "int8":
            # INT8 VLM graphs run on CUDA in a few ms without a multi-minute TRT engine build.
            eff_dev = "cuda"
        else:
            eff_dev = device
        # ONNX Runtime's default CoreML setup: MLProgram can't load these INT8 graphs, and
        # NeuralNetwork limited to CPU and GPU returns NaN for some CLIP crops.
        self._vision_sess, _ = create_onnx_session(
            artifacts["vision_onnx"], device=eff_dev, coreml_format=None, cache_dir=cache_dir
        )
        self._text_sess, _ = create_onnx_session(
            artifacts["text_onnx"], device=eff_dev, coreml_format=None, cache_dir=cache_dir
        )
        self._tokenizer = Tokenizer.from_file(str(artifacts["tokenizer"]))
        self._load_preprocess(artifacts["preprocessor"], artifacts["config"])

    @property
    def supports_text(self) -> bool:
        return self._text_sess is not None and self._tokenizer is not None

    def _load_preprocess(self, prep_path: Path, config_path: Path) -> None:
        if prep_path.is_file():
            cfg = json.loads(prep_path.read_text(encoding="utf-8"))
            if cfg.get("do_center_crop") and isinstance(cfg.get("size"), dict):
                self._shortest_edge = cfg["size"].get("shortest_edge")
            size = cfg.get("crop_size") or cfg.get("size") or {}
            if isinstance(size, int):
                self._image_size = (size, size)
            elif isinstance(size, dict):
                h = int(size.get("height", size.get("shortest_edge", 224)))
                w = int(size.get("width", size.get("shortest_edge", 224)))
                self._image_size = (h, w)
            if "image_mean" in cfg:
                self._mean = np.array(cfg["image_mean"], dtype=np.float32).reshape(3, 1, 1)
            if "image_std" in cfg:
                self._std = np.array(cfg["image_std"], dtype=np.float32).reshape(3, 1, 1)

        if config_path.is_file():
            mcfg = json.loads(config_path.read_text(encoding="utf-8"))
            tcfg = mcfg.get("text_config", {})
            if isinstance(tcfg, dict) and "max_position_embeddings" in tcfg:
                self._max_length = int(tcfg["max_position_embeddings"])

    def _preprocess_crop(self, crop_bgr: np.ndarray) -> np.ndarray:
        th, tw = self._image_size
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        if self._shortest_edge:
            h, w = rgb.shape[:2]
            scale = self._shortest_edge / min(h, w)
            rh, rw = max(th, int(h * scale)), max(tw, int(w * scale))
            resized = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_CUBIC)
            top, left = (rh - th) // 2, (rw - tw) // 2
            resized = resized[top : top + th, left : left + tw]
        else:
            resized = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_CUBIC)
        arr = resized.astype(np.float32) * (1.0 / 255.0)
        chw = np.transpose(arr, (2, 0, 1))
        chw = (chw - self._mean) / self._std
        return np.expand_dims(chw, axis=0).astype(np.float32)

    def encode_image(self, crop_bgr: np.ndarray | None) -> np.ndarray | None:
        """Encode a BGR crop into an L2-normalized image embedding (text-aligned)."""
        if crop_bgr is None or crop_bgr.size == 0:
            return None
        assert self._vision_sess is not None
        inp = self._vision_sess.get_inputs()[0]
        tensor = self._preprocess_crop(crop_bgr)
        if "float16" in inp.type:
            tensor = tensor.astype(np.float16)

        outputs = self._vision_sess.run(None, {inp.name: tensor})
        out_names = [o.name for o in self._vision_sess.get_outputs()]
        by_name = dict(zip(out_names, outputs, strict=False))
        emb = by_name.get("image_embeds")
        if emb is None:
            emb = by_name.get("pooler_output", outputs[0])
        emb_arr = np.asarray(emb, dtype=np.float32)
        if emb_arr.ndim == 3:
            emb_arr = emb_arr[:, 0, :]
        return _l2_normalize(emb_arr[0])

    def encode_text(self, query: str) -> np.ndarray:
        """Encode a natural-language query into the shared vision-language embedding space."""
        cleaned = query.strip()
        if cleaned in self._text_cache:
            return self._text_cache[cleaned]
        assert self._tokenizer is not None and self._text_sess is not None
        self._tokenizer.enable_truncation(max_length=self._max_length)
        text = cleaned
        if self.backend == "siglip":
            self._tokenizer.enable_padding(length=self._max_length, pad_id=1)
        elif self.backend == "siglip2":
            self._tokenizer.enable_padding(length=self._max_length, pad_id=0)
            text = cleaned.lower()
        else:
            self._tokenizer.no_padding()

        enc = self._tokenizer.encode(text)
        input_ids = np.array([enc.ids], dtype=np.int64)
        attention_mask = np.array([enc.attention_mask], dtype=np.int64)

        feed: dict[str, np.ndarray] = {}
        for inp in self._text_sess.get_inputs():
            if inp.name == "input_ids":
                feed[inp.name] = input_ids
            elif inp.name == "attention_mask":
                feed[inp.name] = attention_mask

        outputs = self._text_sess.run(None, feed)
        out_names = [o.name for o in self._text_sess.get_outputs()]
        by_name = dict(zip(out_names, outputs, strict=False))
        emb = by_name.get("text_embeds")
        if emb is None:
            emb = by_name.get("pooler_output", outputs[0])
        emb_arr = np.asarray(emb, dtype=np.float32)
        if emb_arr.ndim == 3:
            emb_arr = emb_arr[:, 0, :]
        vec = _l2_normalize(emb_arr[0])
        self._text_cache[cleaned] = vec
        return vec

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        return cosine_similarity(a, b)


class EmbeddingGemmaEmbedder(VlmEmbedder):
    """EmbeddingGemma 2 image+text embeddings in PyTorch, for ``--vlm embeddinggemma``.

    Needs ``trackflow-python[transformers]``. The audio encoder is not loaded, and each crop is
    encoded with 70 vision tokens instead of the model's default 280: on person crops that is
    about 5 times faster and at least as accurate. Weights load in bfloat16 on MPS and on CUDA
    GPUs that support it, else in float32.
    """

    _VISION_TOKENS = 70

    def __init__(self, *, device: str = "auto", cache_dir: str | Path | None = None) -> None:
        try:
            import torch
            from PIL import Image
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Install 'trackflow-python[transformers]' to use --vlm embeddinggemma."
            ) from exc
        if device == "auto":
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )
        elif device == "coreml":
            device = "mps"
        if device not in ("cpu", "cuda", "mps"):
            raise ValueError(
                "--vlm embeddinggemma supports --device auto, cpu, cuda, mps or coreml."
            )
        bf16 = device == "mps" or (device == "cuda" and torch.cuda.is_bf16_supported())
        spec = VLM_REGISTRY["embeddinggemma"]
        self.backend = "embeddinggemma"
        self._image_cls = Image
        self._text_cache = {}
        self._model = SentenceTransformer(
            spec.repo_id,
            revision=spec.revision,
            device=device,
            cache_folder=str(cache_dir) if cache_dir is not None else None,
            config_kwargs={"audio_config": None},
            model_kwargs={"dtype": torch.bfloat16 if bf16 else torch.float32},
        )
        processor = self._model[0].processor
        processor.image_processor.max_soft_tokens = self._VISION_TOKENS
        processor.image_processor.image_seq_length = self._VISION_TOKENS
        processor.image_seq_length = self._VISION_TOKENS

    @property
    def supports_text(self) -> bool:
        return True

    def encode_image(self, crop_bgr: np.ndarray | None) -> np.ndarray | None:
        """Encode a BGR crop into an L2-normalized image embedding (text-aligned)."""
        if crop_bgr is None or crop_bgr.size == 0:
            return None
        image = self._image_cls.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        emb = self._model.encode([{"image": image}], show_progress_bar=False)
        return _l2_normalize(emb[0])

    def encode_text(self, query: str) -> np.ndarray:
        """Encode a natural-language query with the model's search-query prompt."""
        cleaned = query.strip()
        if cleaned not in self._text_cache:
            emb = self._model.encode([cleaned], prompt_name="SearchQuery", show_progress_bar=False)
            self._text_cache[cleaned] = _l2_normalize(emb[0])
        return self._text_cache[cleaned]


def create_vlm_embedder(
    backend: str, *, device: str = "auto", cache_dir: str | Path | None = None
) -> VlmEmbedder:
    """Load the ``--vlm`` embedder: CLIP and SigLIP in ONNX Runtime, EmbeddingGemma 2 in PyTorch."""
    if backend == "embeddinggemma":
        return EmbeddingGemmaEmbedder(device=device, cache_dir=cache_dir)
    # ONNX Runtime has no MPS provider; CLIP and SigLIP fall back to the CPU there.
    onnx_device = "cpu" if device == "mps" else device
    return VlmEmbedder(backend, device=onnx_device, cache_dir=cache_dir)  # type: ignore[arg-type]


class TrackCardIndex:
    """Persistent Track Cards, NL query scores, and opt-in cross-exit identity merges.

    Cross-exit merging (``reid_merge=True``, requires a :class:`ReidEmbedder`) gives a returning
    person their earlier ID. A new track is compared only after ``merge_min_samples`` identity
    samples, only against cards that ended at least ``min_exit_gap_frames`` before it started (so
    two people visible at the same time can never share an ID), and it merges only when the best
    match clears ``reid_merge_threshold`` *and* beats the runner-up by ``reid_merge_margin``.
    Look-alikes (e.g. several people in dark jackets) are left unmerged rather than guessed.
    """

    def __init__(
        self,
        *,
        vlm: VlmEmbedder | None = None,
        reid: ReidEmbedder | None = None,
        query: str | None = None,
        query_threshold: float | None = None,
        reid_merge: bool = False,
        reid_merge_threshold: float = 0.80,
        reid_merge_margin: float = 0.05,
        merge_min_samples: int = 3,
        reid_sample_every: int = 3,
        min_reid_height: float = 48.0,
        min_exit_gap_frames: int = 8,
        crops_dir: Path | None = None,
    ) -> None:
        if reid_merge and reid is None:
            raise ValueError("Cross-exit merging needs a person Re-ID embedder (--reid vit-tiny or --reid osnet).")
        self.vlm = vlm
        self.reid = reid
        self.query = query.strip() if query else None
        if query_threshold is None:
            query_threshold = QUERY_THRESHOLDS.get(vlm.backend if vlm else "none", 0.22)
        self.query_threshold = float(query_threshold)
        self.reid_merge = bool(reid_merge)
        self.reid_merge_threshold = float(reid_merge_threshold)
        self.reid_merge_margin = float(reid_merge_margin)
        self.merge_min_samples = max(1, int(merge_min_samples))
        self.reid_sample_every = max(1, int(reid_sample_every))
        self.min_reid_height = float(min_reid_height)
        self.min_exit_gap_frames = int(min_exit_gap_frames)
        self.crops_dir = crops_dir

        self._query_vec: np.ndarray | None = None
        if self.query and self.vlm is not None and self.vlm.supports_text:
            self._query_vec = self.vlm.encode_text(self.query)

        self.cards: dict[int, TrackCard] = {}
        self._vlm_sum: dict[int, np.ndarray] = {}  # sum of a card's sampled crop embeddings
        self._vlm_emb: dict[int, np.ndarray] = {}  # its normalized mean
        self._vlm_samples: dict[tuple[int, int], np.ndarray] = {}  # (frame_idx, card_id) -> vemb
        self._next_embed_s: dict[int, float] = {}
        self._reid_sum: dict[int, np.ndarray] = {}
        self._alias: dict[int, int] = {}  # raw tracker ID -> canonical card ID
        self._raw_first_frame: dict[int, int] = {}
        self._pending: dict[int, list[np.ndarray]] = {}
        self._decided: set[int] = set()
        self.reid_merges: int = 0

    def canonical_id(self, raw_track_id: int) -> int:
        cid = raw_track_id
        while cid in self._alias:
            cid = self._alias[cid]
        return cid

    def _reid_vec(self, cid: int) -> np.ndarray | None:
        s = self._reid_sum.get(cid)
        return None if s is None else _l2_normalize(s)

    def _try_merge(self, raw: int, class_name: str, visible: set[int]) -> tuple[int, float] | None:
        samples = self._pending.pop(raw, [])
        self._decided.add(raw)
        if not samples:
            return None
        new_vec = _l2_normalize(np.mean(samples, axis=0))
        start = self._raw_first_frame[raw]
        sims: list[tuple[float, int]] = []
        for cid, card in self.cards.items():
            if cid in visible or card.class_name != class_name:
                continue
            if start - card.last_frame < self.min_exit_gap_frames:
                continue  # overlaps in time (or too recent) -> must be someone else
            vec = self._reid_vec(cid)
            if vec is not None:
                sims.append((float(np.dot(new_vec, vec)), cid))
        if not sims:
            return None
        sims.sort(reverse=True)
        best, best_cid = sims[0]
        runner_up = sims[1][0] if len(sims) > 1 else -1.0
        if best >= self.reid_merge_threshold and best - runner_up >= self.reid_merge_margin:
            return best_cid, best
        return None

    def _fold_card(self, src_id: int, dst_id: int) -> None:
        src = self.cards.pop(src_id)
        dst = self.cards[dst_id]
        if src.first_frame < dst.first_frame:
            dst.first_frame, dst.first_timestamp_s = src.first_frame, src.first_timestamp_s
        if src.last_frame > dst.last_frame:
            dst.last_frame, dst.last_timestamp_s = src.last_frame, src.last_timestamp_s
        dst.frame_count += src.frame_count
        if src.best_confidence > dst.best_confidence:
            dst.best_confidence, dst.best_frame, dst.best_bbox = (
                src.best_confidence,
                src.best_frame,
                src.best_bbox,
            )
            dst.thumbnail_relpath = src.thumbnail_relpath or dst.thumbnail_relpath
        for z in src.zones_visited:
            if z not in dst.zones_visited:
                dst.zones_visited.append(z)
        for z, s in src.dwell_seconds.items():
            dst.dwell_seconds[z] = dst.dwell_seconds.get(z, 0.0) + s
        dst.merged_track_ids.extend([src_id, *src.merged_track_ids])

        if src_id in self._reid_sum:
            self._reid_sum[dst_id] = self._reid_sum.get(dst_id, 0.0) + self._reid_sum.pop(src_id)
        if src_id in self._vlm_sum:
            self._vlm_sum[dst_id] = self._vlm_sum.get(dst_id, 0.0) + self._vlm_sum.pop(src_id)
            self._vlm_emb.pop(src_id, None)
            self._vlm_emb[dst_id] = _l2_normalize(self._vlm_sum[dst_id])
            dst.embedding = [round(float(x), 5) for x in self._vlm_emb[dst_id].tolist()]

    def reconcile_relink(self, src_id: int, dst_id: int) -> None:
        """Fold a short-lived fragmented track card into its mask-reconciled destination."""
        src_cid = self.canonical_id(src_id)
        dst_cid = self.canonical_id(dst_id)
        self._pending.pop(src_id, None)
        self._decided.add(src_id)
        if src_cid == dst_cid:
            return
        self._alias[src_cid] = dst_cid
        if src_cid in self.cards and dst_cid in self.cards:
            self._fold_card(src_cid, dst_cid)

    def update(
        self,
        frame_idx: int,
        timestamp_s: float,
        frame_bgr: np.ndarray,
        tracks: list[Track],
        frame_dt_s: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Update Track Cards, perform opt-in cross-exit merges, and score NL queries."""
        events: list[dict[str, Any]] = []

        # Pass 1: crops + batched identity embeddings.
        crops: list[np.ndarray | None] = []
        reid_crops: list[np.ndarray | None] = []
        for tr in tracks:
            raw = tr.track_id
            is_new = raw not in self._raw_first_frame
            if is_new:
                self._raw_first_frame[raw] = frame_idx
            crop = _crop_bbox(frame_bgr, tr.bbox)
            crops.append(crop)
            want = (
                self.reid_merge
                and self.reid is not None
                and tr.class_name.lower() == "person"
                and crop is not None
                and tr.height >= self.min_reid_height
                and (is_new or frame_idx % self.reid_sample_every == 0)
            )
            reid_crops.append(crop if want else None)
        reid_embs = (
            self.reid.encode_images(reid_crops)
            if self.reid is not None and any(c is not None for c in reid_crops)
            else [None] * len(tracks)
        )

        # Pass 2: merges, cards, query scores.
        visible = {self.canonical_id(tr.track_id) for tr in tracks} if self.reid_merge else set()
        for tr, crop, remb in zip(tracks, crops, reid_embs, strict=True):
            raw = tr.track_id
            cid = self.canonical_id(raw)

            card = self.cards.get(cid)
            if card is None:
                card = TrackCard(
                    track_id=cid,
                    class_name=tr.class_name,
                    first_frame=frame_idx,
                    last_frame=frame_idx,
                    first_timestamp_s=timestamp_s,
                    last_timestamp_s=timestamp_s,
                    frame_count=1,
                    best_confidence=tr.confidence,
                    best_frame=frame_idx,
                    best_bbox=tr.bbox,
                )
                self.cards[cid] = card
                self._save_crop(card, crop)
            else:
                card.last_frame = frame_idx
                card.last_timestamp_s = timestamp_s
                card.frame_count += 1
                if tr.confidence > card.best_confidence:
                    card.best_confidence = tr.confidence
                    card.best_frame = frame_idx
                    card.best_bbox = tr.bbox
                    self._save_crop(card, crop)

            if remb is not None:
                self._reid_sum[cid] = self._reid_sum.get(cid, 0.0) + remb

            # Opt-in cross-exit merge, decided once per raw track after enough samples.
            if self.reid_merge and raw not in self._decided and raw not in self._alias:
                if remb is not None:
                    self._pending.setdefault(raw, []).append(remb)
                if len(self._pending.get(raw, [])) >= self.merge_min_samples:
                    hit = self._try_merge(raw, tr.class_name, visible)
                    if hit is not None:
                        dst, sim = hit
                        self._fold_card(raw, dst)
                        self._alias[raw] = dst
                        self.reid_merges += 1
                        events.append(
                            {
                                "type": "reid_cross_exit_merge",
                                "raw_track_id": raw,
                                "canonical_track_id": dst,
                                "similarity": round(sim, 3),
                            }
                        )
                        cid = dst
                        visible.add(dst)
                        card = self.cards[cid]

            if cid != raw:
                tr.reid_merged_from = raw
                tr.track_id = cid

            if tr.zone is not None:
                if tr.zone not in card.zones_visited:
                    card.zones_visited.append(tr.zone)
                card.dwell_seconds[tr.zone] = card.dwell_seconds.get(tr.zone, 0.0) + frame_dt_s

            # Text-aligned embedding for --query scoring and post-run search: the mean of crops
            # taken when the track is first seen and at ages 1, 2, 4, 8 s and so on, so a long
            # track costs a few encoder calls instead of one every few frames.
            due = self._next_embed_s.get(cid)
            if self.vlm is not None and crop is not None and (due is None or timestamp_s >= due):
                vemb = self.vlm.encode_image(crop)
                if vemb is not None:
                    self._vlm_samples[(frame_idx, cid)] = vemb
                    self._vlm_sum[cid] = self._vlm_sum.get(cid, 0.0) + vemb
                    self._vlm_emb[cid] = _l2_normalize(self._vlm_sum[cid])
                    card.embedding = [round(float(x), 5) for x in self._vlm_emb[cid].tolist()]
                    age_s = timestamp_s - card.first_timestamp_s
                    self._next_embed_s[cid] = timestamp_s + max(1.0, age_s)

            if self._query_vec is not None and cid in self._vlm_emb:
                score = cosine_similarity(self._vlm_emb[cid], self._query_vec)
                card.query_score = score
                card.query_match = score >= self.query_threshold
                tr.query_score = score
                tr.query_match = card.query_match

        return events

    def _save_crop(self, card: TrackCard, crop_bgr: np.ndarray | None) -> None:
        if self.crops_dir is None or crop_bgr is None:
            return
        self.crops_dir.mkdir(parents=True, exist_ok=True)
        filename = f"track_{card.track_id:04d}.jpg"
        out_path = self.crops_dir / filename
        cv2.imwrite(str(out_path), crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        card.thumbnail_relpath = f"crops/{filename}"

    def sorted_cards(self) -> list[TrackCard]:
        return sorted(self.cards.values(), key=lambda c: c.track_id)

    def prune_inactive(
        self,
        current_frame: int,
        max_idle_frames: int,
        *,
        max_cards: int | None = None,
    ) -> list[TrackCard]:
        """Evict retired track cards and auxiliary dicts to bound 24/7 RAM and merge CPU.

        Returns the evicted :class:`TrackCard` objects (sorted by ``track_id``) so callers can
        flush them to rolling storage before dropping in-memory state.
        """
        cutoff = int(current_frame) - max(1, int(max_idle_frames))
        evict_ids: set[int] = {
            cid for cid, card in self.cards.items() if card.last_frame < cutoff
        }
        if max_cards is not None and max_cards >= 0:
            remaining = len(self.cards) - len(evict_ids)
            if remaining > max_cards:
                overflow = remaining - max_cards
                oldest = sorted(
                    (
                        (card.last_frame, cid)
                        for cid, card in self.cards.items()
                        if cid not in evict_ids
                    ),
                    key=lambda pair: (pair[0], pair[1]),
                )
                for _, cid in oldest[:overflow]:
                    evict_ids.add(cid)

        evicted: list[TrackCard] = []
        for cid in sorted(evict_ids):
            card = self.cards.pop(cid, None)
            if card is not None:
                evicted.append(card)
            self._vlm_sum.pop(cid, None)
            self._vlm_emb.pop(cid, None)
            self._next_embed_s.pop(cid, None)
            self._reid_sum.pop(cid, None)
        if evict_ids and self._vlm_samples:
            for key in [k for k in self._vlm_samples if k[1] in evict_ids]:
                self._vlm_samples.pop(key, None)

        # Clean auxiliary raw-track maps for stale or evicted IDs so nothing grows unboundedly.
        stale_raw = {
            raw
            for raw, first_f in self._raw_first_frame.items()
            if first_f < cutoff
            and (self.canonical_id(raw) not in self.cards or raw in self._decided)
        }
        for raw, dst in list(self._alias.items()):
            if dst in evict_ids or self.canonical_id(dst) not in self.cards:
                stale_raw.add(raw)
        for raw in stale_raw:
            self._raw_first_frame.pop(raw, None)
            self._pending.pop(raw, None)
            self._decided.discard(raw)
            self._alias.pop(raw, None)
        return evicted

    def rebuild_from_postprocess(
        self,
        records: list[dict[str, Any]],
        source_row_indices: np.ndarray,
        raw_track_ids: list[int],
        *,
        frame_dts: Mapping[int, float] | None = None,
        reid_merges: int = 0,
    ) -> None:
        """Rebuild Track Cards from finalized offline post-processed records.

        Carries over saved thumbnails and VLM embeddings from contributing raw cards (averaging
        embeddings across merged raw IDs), recomputes query scores, and updates each record's
        ``query_score`` and ``query_match`` fields in place. Never writes crops when
        ``self.crops_dir`` is ``None`` (anonymized runs).
        """
        dts = frame_dts or {}
        old_cards = self.cards
        old_vlm_sum = self._vlm_sum
        old_vlm_samples = self._vlm_samples

        by_tid: dict[int, list[tuple[dict[str, Any], int]]] = {}
        for rec, src_i in zip(records, source_row_indices.tolist(), strict=True):
            by_tid.setdefault(int(rec["track_id"]), []).append((rec, int(src_i)))

        # Track how many finalized tracks each Pass-1 card ID contributed to, so split raw tracks
        # never leak thumbnails or mixed VLM embeddings across their two halves.
        raw_usage_count: dict[int, int] = {}
        for items in by_tid.values():
            rids_in_tid = {raw_track_ids[src_i] for _, src_i in items if src_i >= 0}
            for rid in rids_in_tid:
                raw_usage_count[rid] = raw_usage_count.get(rid, 0) + 1

        samples_by_raw: dict[int, list[tuple[int, np.ndarray]]] = {}
        for (f_s, rid_s), vec in old_vlm_samples.items():
            samples_by_raw.setdefault(rid_s, []).append((f_s, vec))

        new_cards: dict[int, TrackCard] = {}
        new_vlm_sum: dict[int, np.ndarray] = {}
        new_vlm_emb: dict[int, np.ndarray] = {}

        for tid, items in sorted(by_tid.items()):
            first_rec = items[0][0]
            last_rec = items[-1][0]
            best_rec = first_rec
            best_src_raw: int | None = None
            contrib_raw_ids: list[int] = []
            seen_raw: set[int] = set()
            obs_pairs: set[tuple[int, int]] = set()
            obs_frames_by_raw: dict[int, list[int]] = {}
            zones_visited: list[str] = []
            dwell_seconds: dict[str, float] = {}

            for rec, src_i in items:
                if src_i >= 0:
                    raw_id = raw_track_ids[src_i]
                    f_i = int(rec["frame_idx"])
                    obs_pairs.add((f_i, raw_id))
                    obs_frames_by_raw.setdefault(raw_id, []).append(f_i)
                    if raw_id not in seen_raw:
                        seen_raw.add(raw_id)
                        contrib_raw_ids.append(raw_id)
                    if best_src_raw is None or float(rec["confidence"]) > float(
                        best_rec["confidence"]
                    ):
                        best_rec = rec
                        best_src_raw = raw_id
                elif best_src_raw is None and float(rec["confidence"]) > float(
                    best_rec["confidence"]
                ):
                    best_rec = rec

                zone = rec.get("zone")
                if zone is not None:
                    if zone not in zones_visited:
                        zones_visited.append(zone)
                    dwell_seconds[zone] = dwell_seconds.get(zone, 0.0) + dts.get(
                        int(rec["frame_idx"]), 0.0
                    )

            # Pick thumbnail from the highest-confidence contributing raw card whose peak frame
            # belongs to this track (or was never split across multiple tracks).
            thumb: str | None = None
            if self.crops_dir is not None:
                best_thumb_conf = -1.0
                for rid in contrib_raw_ids:
                    oc = old_cards.get(rid)
                    if oc is None or not oc.thumbnail_relpath:
                        continue
                    if raw_usage_count.get(rid, 1) > 1 and (oc.best_frame, rid) not in obs_pairs:
                        continue
                    if oc.best_confidence > best_thumb_conf:
                        best_thumb_conf = oc.best_confidence
                        thumb = oc.thumbnail_relpath

            # Aggregate VLM embeddings strictly from this track's own observations when per-frame
            # samples exist, preventing cross-contamination after split swaps.
            v_sum: np.ndarray | None = None
            for f_i, rid in sorted(obs_pairs):
                s_vec = old_vlm_samples.get((f_i, rid))
                if s_vec is not None:
                    v_sum = s_vec.copy() if v_sum is None else v_sum + s_vec
            if v_sum is None:
                for rid in contrib_raw_ids:
                    if raw_usage_count.get(rid, 1) == 1 and rid in old_vlm_sum:
                        v_sum = (
                            old_vlm_sum[rid].copy() if v_sum is None else v_sum + old_vlm_sum[rid]
                        )
            if v_sum is None:
                best_dist: int | None = None
                nearest_vec: np.ndarray | None = None
                for rid, f_list in obs_frames_by_raw.items():
                    mid_f = f_list[len(f_list) // 2]
                    for f_s, s_vec in samples_by_raw.get(rid, ()):
                        d = abs(f_s - mid_f)
                        if best_dist is None or d < best_dist:
                            best_dist = d
                            nearest_vec = s_vec
                if nearest_vec is not None:
                    v_sum = nearest_vec.copy()
                else:
                    for rid in contrib_raw_ids:
                        if rid in old_vlm_sum:
                            v_sum = (
                                old_vlm_sum[rid].copy()
                                if v_sum is None
                                else v_sum + old_vlm_sum[rid]
                            )

            emb_list: list[float] | None = None
            q_score: float | None = None
            q_match = True
            if v_sum is not None:
                v_unit = _l2_normalize(v_sum)
                new_vlm_sum[tid] = v_sum
                new_vlm_emb[tid] = v_unit
                emb_list = [round(float(x), 5) for x in v_unit.tolist()]
                if self._query_vec is not None:
                    q_score = cosine_similarity(v_unit, self._query_vec)
                    q_match = q_score >= self.query_threshold
            elif self._query_vec is not None:
                q_match = False

            for rec, _ in items:
                rec["query_score"] = None if q_score is None else round(float(q_score), 4)
                rec["query_match"] = bool(q_match)

            new_cards[tid] = TrackCard(
                track_id=tid,
                class_name=str(first_rec["class_name"]),
                first_frame=int(first_rec["frame_idx"]),
                last_frame=int(last_rec["frame_idx"]),
                first_timestamp_s=float(first_rec["timestamp_s"]),
                last_timestamp_s=float(last_rec["timestamp_s"]),
                frame_count=len(items),
                best_confidence=float(best_rec["confidence"]),
                best_frame=int(best_rec["frame_idx"]),
                best_bbox=(
                    float(best_rec["x1"]),
                    float(best_rec["y1"]),
                    float(best_rec["x2"]),
                    float(best_rec["y2"]),
                ),
                thumbnail_relpath=thumb,
                embedding=emb_list,
                query_score=q_score,
                query_match=q_match,
                merged_track_ids=[],
                zones_visited=zones_visited,
                dwell_seconds=dwell_seconds,
            )

        self.cards = new_cards
        self._vlm_sum = new_vlm_sum
        self._vlm_emb = new_vlm_emb
        self._reid_sum.clear()
        self._alias.clear()
        self.reid_merges = int(reid_merges)

    def save_json(
        self, path: Path, *, reid_backend: str = "none", vlm_backend: str = "none"
    ) -> None:
        payload = {
            "reid_backend": reid_backend,
            "vlm_backend": vlm_backend,
            "query": self.query,
            "query_threshold": self.query_threshold,
            "reid_merges": self.reid_merges,
            "cards": [c.to_dict(include_embedding=True) for c in self.sorted_cards()],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def search_track_cards(
    run_dir: str | Path,
    query: str,
    *,
    top_k: int = 10,
    min_score: float = -1.0,
    embedder: VlmEmbedder | None = None,
) -> list[dict[str, Any]]:
    """Search saved Track Cards in a run directory using a natural-language query."""
    run_path = Path(run_dir)
    cards_path = run_path / "track_cards.json" if run_path.is_dir() else run_path
    if not cards_path.is_file():
        raise FileNotFoundError(f"No track_cards.json found at {cards_path}")

    payload = json.loads(cards_path.read_text(encoding="utf-8"))
    backend = payload.get("vlm_backend")
    if backend in (None, "none") and payload.get("reid_backend") in ("clip", "siglip"):
        backend = payload["reid_backend"]  # runs recorded before --vlm existed
    cards: list[dict[str, Any]] = payload.get("cards", [])

    if embedder is None:
        if backend not in ("clip", "siglip", "siglip2", "embeddinggemma"):
            raise ValueError(
                "This run has no text-aligned embeddings. Re-run with `--vlm clip` (or "
                "`--vlm siglip`, `--vlm siglip2`, `--vlm embeddinggemma`, or any `--query`) "
                "to enable natural-language search."
            )
        embedder = create_vlm_embedder(backend)

    q_vec = embedder.encode_text(query)
    scored: list[dict[str, Any]] = []
    for card in cards:
        emb = card.get("embedding")
        if not emb:
            continue
        score = cosine_similarity(np.asarray(emb, dtype=np.float32), q_vec)
        if score >= min_score:
            item = {k: v for k, v in card.items() if k != "embedding"}
            item["search_score"] = round(float(score), 4)
            scored.append(item)

    scored.sort(key=lambda r: r["search_score"], reverse=True)
    return scored[:top_k]


def export_search_prompts(
    run_dir: str | Path,
    query: str,
    hits: list[dict[str, Any]],
    output_path: str | Path,
    *,
    pad_s: float = 0.0,
) -> Path:
    """Export top search hits as a prompt manifest for downstream mask models (e.g., SAM 3) or VLMs.

    Uses only metadata already recorded in ``summary.json`` and ``track_cards.json``, adding zero
    external dependencies. Each hit includes pixel ``bbox_xyxy``, normalized ``[0, 1]``
    ``sam3_box_xywh_norm`` and ``sam3_point_xy_norm`` at ``prompt_frame`` (the track's highest-
    confidence observation), plus padded time/frame bounds for windowed video propagation.
    """
    run_path = Path(run_dir)
    if run_path.is_file():
        run_path = run_path.parent
    summary_path = run_path / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Exporting prompts requires summary.json with video dimensions and FPS at {summary_path}."
        )
    summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8"))
    width = float(summary.get("frame_width") or 0.0)
    height = float(summary.get("frame_height") or 0.0)
    fps = float(summary.get("source_fps") or 0.0)
    if width <= 0.0 or height <= 0.0 or fps <= 0.0:
        raise ValueError(
            f"{summary_path} must contain positive frame_width, frame_height, and source_fps."
        )
    total_frames = int(summary.get("total_frames") or 0)
    pad_frames = int(round(max(0.0, pad_s) * fps))

    prompts: list[dict[str, Any]] = []
    for h in hits:
        first_f = int(h["first_frame"])
        last_f = int(h["last_frame"])
        start_f = max(0, first_f - pad_frames)
        end_f = min(total_frames - 1, last_f + pad_frames) if total_frames > 0 else last_f + pad_frames
        rx1, ry1, rx2, ry2 = [float(v) for v in h["best_bbox"]]
        # Clip Kalman/raw boxes strictly inside the frame so SAM 3 normalized coordinates stay in [0, 1].
        x1 = float(np.clip(rx1, 0.0, width))
        y1 = float(np.clip(ry1, 0.0, height))
        x2 = float(np.clip(rx2, 0.0, width))
        y2 = float(np.clip(ry2, 0.0, height))
        if x2 <= x1 or y2 <= y1:
            continue
        prompts.append(
            {
                "track_id": int(h["track_id"]),
                "class_name": str(h["class_name"]),
                "search_score": float(h["search_score"]),
                "start_frame": start_f,
                "end_frame": end_f,
                "start_s": round(start_f / fps, 3),
                "end_s": round(end_f / fps, 3),
                "prompt_frame": int(h["best_frame"]),
                "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "sam3_box_xywh_norm": [
                    round(x1 / width, 6),
                    round(y1 / height, 6),
                    round((x2 - x1) / width, 6),
                    round((y2 - y1) / height, 6),
                ],
                "sam3_point_xy_norm": [
                    round(0.5 * (x1 + x2) / width, 6),
                    round(0.5 * (y1 + y2) / height, 6),
                ],
            }
        )

    manifest = {
        "schema": "trackflow.prompts.v1",
        "query": query,
        "source": summary.get("source"),
        "frame_width": int(width) if width > 0 else None,
        "frame_height": int(height) if height > 0 else None,
        "source_fps": fps if fps > 0 else None,
        "prompts": prompts,
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out
