"""End-to-end Trackflow video/webcam/directory tracking pipeline."""

from __future__ import annotations

import contextlib
import json
import queue
import re
import signal
import tempfile
import threading
import time
import warnings
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from datetime import datetime
from itertools import count
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from trackflow.detector import Detector, _allowed_classes, _class_key, create_detector
from trackflow.homography import FloorplanHomography
from trackflow.lines import CountingLine, LineCounter
from trackflow.mask_fallback import (
    MaskFallbackConfig,
    MaskFallbackResolver,
    MaskPropagator,
)
from trackflow.models import Precision
from trackflow.postprocess import StreamingPostprocessor, postprocess_records
from trackflow.privacy import AnonymizeMode, PrivacyAnonymizer
from trackflow.reid import (
    QUERY_THRESHOLDS,
    ReidBackend,
    ReidEmbedder,
    TrackCardIndex,
    VlmBackend,
    VlmEmbedder,
    create_vlm_embedder,
    reid_subset,
)
from trackflow.sinks import ObservationWriter, draw_tracks, write_run_report
from trackflow.streaming import (
    STREAM_PARQUET_SCHEMA,
    CaptureFactory,
    LiveStatusWriter,
    MediaClock,
    OpenCvCaptureHandle,
    RollingObservationWriter,
    StreamHealth,
    StreamSupervisor,
    _utc_iso,
    redact_source,
    source_ended_early,
    source_frame_rate,
)
from trackflow.tracker import Tracker, compute_iou_matrix, create_tracker, iou_buffer_for_interval
from trackflow.types import Detection, FrameResult, RunSummary, Track

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def fresh_run_dir(stem: str = "run", parent: str | Path = "runs") -> Path:
    """Create and return the first unused ``<parent>/<stem>-N`` directory."""
    for number in count(1):
        path = Path(parent) / f"{stem}-{number}"
        try:
            path.mkdir(parents=True)
        except FileExistsError:
            continue
        return path
    raise AssertionError("unreachable")


@contextlib.contextmanager
def _stop_on_interrupt() -> Iterator[threading.Event]:
    """Turn the first Ctrl-C or SIGTERM into a stop request that ``run`` checks between frames.

    SIGTERM is what ``systemctl stop`` and ``docker stop`` send, so a managed run also writes its
    outputs. After the first signal the previous handlers are back, so a second one interrupts
    as usual. Signal handlers can only be set from the main thread; elsewhere both keep their
    defaults.
    """
    stop = threading.Event()
    if threading.current_thread() is not threading.main_thread():
        yield stop
        return
    previous = {
        sig: handler
        for sig in (signal.SIGINT, signal.SIGTERM)
        if (handler := signal.getsignal(sig)) is not None
    }

    def restore() -> None:
        for sig, handler in previous.items():
            signal.signal(sig, handler)

    def request_stop(signum: int, frame: Any) -> None:
        stop.set()
        restore()

    for sig in previous:
        signal.signal(sig, request_stop)
    try:
        yield stop
    finally:
        restore()


@contextlib.contextmanager
def _run_directory(output_dir: str | Path | None) -> Iterator[Path]:
    if output_dir is None:
        path = fresh_run_dir()
        created = True
    else:
        path = Path(output_dir)
        created = not path.exists()
        path.mkdir(parents=True, exist_ok=True)

    # Two callers can arrive at an existing empty directory simultaneously.
    lock = path / ".trackflow-running"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(f"Output {path} is in use. Choose a fresh output directory.") from exc
    try:
        if any(p != lock for p in path.iterdir()):
            raise FileExistsError(
                f"Output {path} is not empty. Choose a fresh output directory (-o)."
            )
        yield path
    except BaseException:
        # A run that fails before writing anything leaves no empty folder behind.
        lock.unlink(missing_ok=True)
        if created and not any(path.iterdir()):
            path.rmdir()
        raise
    finally:
        lock.unlink(missing_ok=True)


def _is_stream_url(source: str | Path | int) -> bool:
    return isinstance(source, str) and source.lower().startswith(
        ("rtsp://", "rtsps://", "http://", "https://")
    )


def _is_camera_source(source: str | Path | int) -> bool:
    return isinstance(source, int) or (
        isinstance(source, str)
        and (source.isdigit() or source.lower() == "camera")
        and not Path(source).exists()
    )


def _is_live_source(source: str | Path | int) -> bool:
    return _is_camera_source(source) or _is_stream_url(source)


_WRITER_STOP = object()


@contextlib.contextmanager
def _prefetch_frames(
    frame_iter: Generator[tuple[int, float, np.ndarray], None, None],
    *,
    maxsize: int = 2,
) -> Iterator[Iterator[tuple[int, float, np.ndarray]]]:
    """Decode frames one step ahead on a worker thread so file I/O overlaps inference."""
    q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=maxsize)
    cancel = threading.Event()

    def _put(item: tuple[str, Any]) -> bool:
        while not cancel.is_set():
            try:
                q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _reader() -> None:
        try:
            for item in frame_iter:
                if not _put(("frame", item)):
                    return
            _put(("eof", None))
        except BaseException as exc:
            _put(("error", exc))
        finally:
            frame_iter.close()

    thread = threading.Thread(target=_reader, name="trackflow-frame-reader", daemon=True)
    thread.start()

    def _consume() -> Iterator[tuple[int, float, np.ndarray]]:
        while True:
            kind, payload = q.get()
            if kind == "frame":
                yield payload
            elif kind == "eof":
                return
            else:
                raise payload

    try:
        yield _consume()
    finally:
        cancel.set()
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break
        thread.join()


class _AsyncVideoWriter:
    """Render annotations and encode video frames on a worker thread with bounded backpressure."""

    def __init__(
        self,
        video_writer: cv2.VideoWriter,
        render_fn: Callable[..., np.ndarray],
        *,
        maxsize: int = 2,
    ) -> None:
        self._video_writer = video_writer
        self._render_fn = render_fn
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=maxsize)
        self._abort = threading.Event()
        self._error: BaseException | None = None
        self._closed = False
        self._thread = threading.Thread(
            target=self._worker, name="trackflow-video-writer", daemon=True
        )
        self._thread.start()

    def _worker(self) -> None:
        try:
            while True:
                item = self._queue.get()
                if item is _WRITER_STOP:
                    return
                if self._abort.is_set():
                    continue
                rendered = self._render_fn(*item)
                self._video_writer.write(rendered)
        except BaseException as exc:
            self._error = exc
            self._abort.set()

    def submit(self, *args: Any) -> None:
        while True:
            if self._error is not None:
                raise self._error
            try:
                self._queue.put(args, timeout=0.05)
                return
            except queue.Full:
                continue

    def close(self, *, abort: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        if abort:
            self._abort.set()
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
        while self._thread.is_alive():
            try:
                self._queue.put(_WRITER_STOP, timeout=0.05)
                break
            except queue.Full:
                continue
        self._thread.join()
        if not abort and self._error is not None:
            raise self._error


def _source_label(source: str | Path | int) -> str:
    return redact_source(source)


def _iter_frames(
    source: str | Path | int,
    *,
    max_frames: int | None = None,
    fps: float | None = None,
    clock: MediaClock | None = None,
) -> tuple[Generator[tuple[int, float, np.ndarray], None, None], float, int, int, int]:
    """Open files, image sequences, OpenCV network streams or cameras.

    Video-file frames are stamped with their own timestamps unless ``fps`` overrides them. A
    caller-supplied ``clock`` follows those timestamps in both cases.
    """
    if fps is not None and (not np.isfinite(fps) or fps <= 0):
        raise ValueError("fps must be positive and finite.")
    is_camera = _is_camera_source(source)
    if is_camera:
        capture_source = 0 if str(source).lower() == "camera" else int(source)
    elif _is_stream_url(source):
        capture_source = str(source)
    else:
        path = Path(source)
        if path.is_dir():

            def natural_order(p: Path) -> list[int | str]:
                return [
                    int(part) if part.isdecimal() else part
                    for part in re.split(r"(\d+)", p.name.casefold())
                ]

            images = sorted(
                (p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
                key=natural_order,
            )
            if not images:
                raise FileNotFoundError(f"No images found in directory: {path}")
            first = cv2.imread(str(images[0]))
            if first is None:
                raise RuntimeError(f"Failed to read image: {images[0]}")
            h, w = first.shape[:2]
            rate = fps or 25.0
            total = min(len(images), max_frames) if max_frames is not None else len(images)

            def images_iter() -> Generator[tuple[int, float, np.ndarray], None, None]:
                for idx, p in enumerate(images[:total]):
                    frame = first if idx == 0 else cv2.imread(str(p))
                    if frame is None or frame.shape[:2] != (h, w):
                        raise ValueError(f"Expected a readable {w}x{h} image at {p}")
                    yield idx, idx / rate, frame

            return images_iter(), rate, w, h, total
        if not path.is_file():
            raise FileNotFoundError(f"Video source not found: {path}")
        capture_source = str(path)

    cap = (
        OpenCvCaptureHandle._open_capture(capture_source, 5000, 5000)
        if _is_stream_url(source)
        else cv2.VideoCapture(capture_source)
    )
    ok, first = cap.read()
    if not ok or first is None:
        cap.release()
        raise RuntimeError(f"Could not read video source: {_source_label(source)}")
    h, w = first.shape[:2]
    reported_fps = cap.get(cv2.CAP_PROP_FPS)
    rate = fps or source_frame_rate(capture_source, reported_fps)
    is_file = not is_camera and not _is_stream_url(source)
    clock = clock or MediaClock()
    first_pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
    reported = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    total = int(reported) if np.isfinite(reported) and reported > 0 else 0
    if total and fps is None and np.isfinite(reported_fps) and reported_fps > 0:
        # OpenCV estimates the count from the rate for WebM, so correct both together.
        total = max(1, round(total * rate / reported_fps))
    if max_frames is not None:
        total = min(total, max_frames) if total else max_frames

    def capture_iter() -> Generator[tuple[int, float, np.ndarray], None, None]:
        try:
            idx, frame, pos_ms = 0, first, first_pos_ms
            while True:
                if frame.shape[:2] != (h, w):
                    raise ValueError("Video dimensions changed during tracking.")
                media_s = clock.tick(pos_ms, 1.0 / rate) if is_file else None
                yield idx, idx / rate if fps or media_s is None else media_s, frame
                idx += 1
                if max_frames is not None and idx >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        finally:
            cap.release()

    return capture_iter(), rate, w, h, total


def _crop(frame_bgr: np.ndarray, bbox: tuple[float, float, float, float]) -> np.ndarray | None:
    h, w = frame_bgr.shape[:2]
    x1, y1 = max(0, int(round(bbox[0]))), max(0, int(round(bbox[1])))
    x2, y2 = min(w, int(round(bbox[2]))), min(h, int(round(bbox[3])))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return frame_bgr[y1:y2, x1:x2]


def _match_track_embeddings(
    tracks: list[Track],
    detections: list[Detection],
    frame_bgr: np.ndarray | None,
    reid_embedder: ReidEmbedder | None,
    *,
    seen_counts: dict[int, int] | None = None,
    sample_every: int = 3,
) -> list[np.ndarray | None]:
    """Attach a float16 Re-ID embedding to each track, reusing detection embeddings when present.

    When a tracker did not attach embeddings to detections (e.g. ByteTrack/OC-SORT with
    ``--reid osnet``), crops are encoded on track birth and every ``sample_every`` observations of
    each raw track to match ``TrackCardIndex.reid_sample_every`` and bound CPU overhead.
    """
    if not tracks:
        return []

    out: list[np.ndarray | None] = [None] * len(tracks)
    det_with_emb = [d for d in detections if d.embedding is not None]
    if det_with_emb:
        t_boxes = np.array([t.bbox for t in tracks], dtype=np.float64).reshape(-1, 4)
        d_boxes = np.array([d.bbox for d in det_with_emb], dtype=np.float64).reshape(-1, 4)
        iou = compute_iou_matrix(t_boxes, d_boxes)
        for i, tr in enumerate(tracks):
            j = int(np.argmax(iou[i]))
            if float(iou[i, j]) >= 0.5 and det_with_emb[j].class_id == tr.class_id:
                emb = det_with_emb[j].embedding
                if emb is not None:
                    out[i] = np.asarray(emb, dtype=np.float16)

    if reid_embedder is None or frame_bgr is None:
        return out

    missing: list[int] = []
    for i, tr in enumerate(tracks):
        obs_n = seen_counts.get(tr.track_id, 0) if seen_counts is not None else 0
        if seen_counts is not None:
            seen_counts[tr.track_id] = obs_n + 1
        if (
            out[i] is None
            and tr.class_name.lower() == "person"
            and (sample_every <= 1 or obs_n % sample_every == 0)
        ):
            missing.append(i)
    if missing:
        crops = [_crop(frame_bgr, tracks[i].bbox) for i in missing]
        for i, emb in zip(missing, reid_embedder.encode_images(crops), strict=True):
            if emb is not None:
                out[i] = np.asarray(emb, dtype=np.float16)
    return out


def _pack_postprocess_embeddings(
    embs: Sequence[np.ndarray | None],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Pack per-observation optional embeddings into dense ``(N, D)`` float32 + bool mask."""
    dim = next((int(e.shape[0]) for e in embs if e is not None), 0)
    if dim <= 0:
        return None, None
    dense = np.zeros((len(embs), dim), dtype=np.float32)
    valid = np.zeros((len(embs),), dtype=bool)
    for i, emb in enumerate(embs):
        if emb is not None:
            dense[i] = np.asarray(emb, dtype=np.float32)
            valid[i] = True
    return dense, valid


def _remap_tracker_events(
    raw_events: list[dict[str, Any]],
    records: list[dict[str, Any]],
    source_row_indices: np.ndarray,
    raw_tids: list[int],
    raw_frames: list[int],
) -> list[dict[str, Any]]:
    """Remap Pass-1 tracker lifecycle events from raw IDs to finalized post-processed IDs."""
    exact: dict[tuple[int, int], int] = {}
    by_raw: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for rec, si in zip(records, source_row_indices.tolist(), strict=True):
        if si < 0:
            continue
        fid = int(rec["track_id"])
        rid = raw_tids[si]
        f_i = raw_frames[si]
        exact[(f_i, rid)] = fid
        by_raw[rid].append((f_i, fid))

    def _resolve(frame_idx: int, raw_id: int) -> int | None:
        hit = exact.get((frame_idx, raw_id))
        if hit is not None:
            return hit
        hist = by_raw.get(raw_id)
        if not hist:
            return None
        return min(hist, key=lambda pair: abs(pair[0] - frame_idx))[1]

    remapped: list[dict[str, Any]] = []
    for ev in raw_events:
        f_i = int(ev.get("frame_idx", 0))
        et = ev.get("type")
        if et == "possible_id_switch":
            new_id = _resolve(f_i, int(ev["new_track_id"]))
            prev_id = _resolve(f_i, int(ev["previous_track_id"]))
            if new_id is None or prev_id is None or new_id == prev_id:
                continue
            remapped.append({**ev, "new_track_id": new_id, "previous_track_id": prev_id})
        elif "track_id" in ev:
            fid = _resolve(f_i, int(ev["track_id"]))
            if fid is None:
                continue
            remapped.append({**ev, "track_id": fid})
        else:
            remapped.append(ev)
    return remapped


class TrackflowPipeline:
    """Unified real-time tracking pipeline combining detection, MOT, Re-ID/NL query, privacy & floorplan."""

    def __init__(
        self,
        *,
        model: str | Path | None = None,
        precision: Precision = "fp32",
        tracker: str = "bytetrack",
        use_cmc: bool = True,
        device: str = "auto",
        threshold: float = 0.45,
        classes: Sequence[str] | None = ("person",),
        reid: ReidBackend = "none",
        vlm: VlmBackend | None = None,
        reid_merge: bool = False,
        postprocess: bool = False,
        postprocess_mode: Literal["off", "offline", "stream"] | None = None,
        static_crowd_gate: Literal["off", "auto", "on"] = "off",
        query: str | None = None,
        query_threshold: float | None = None,
        anonymize: AnonymizeMode = "none",
        save_crops: bool | None = None,
        homography: FloorplanHomography | str | Path | None = None,
        lines: Sequence[CountingLine] = (),
        detector: Detector | None = None,
        tracker_factory: Callable[[], Tracker] | None = None,
        reid_embedder: ReidEmbedder | None = None,
        vlm_embedder: VlmEmbedder | None = None,
        mask_fallback: str | None = None,
        mask_propagator: MaskPropagator | None = None,
        mask_fallback_config: MaskFallbackConfig | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.model_name = (
            str(model)
            if model is not None
            else (
                getattr(detector, "model_name", type(detector).__name__)
                if detector is not None
                else "rtdetr-v2-r18"
            )
        )
        self.tracker_name = tracker
        self.use_cmc = bool(use_cmc)
        self.tracker_factory = tracker_factory
        if tracker_factory is None:
            create_tracker(tracker, use_cmc=self.use_cmc)  # reject an unknown name before any model loads
        self.threshold = float(threshold)
        if not 0 <= self.threshold <= 1:
            raise ValueError("threshold must be between 0 and 1.")
        self._allowed = _allowed_classes(classes)
        self.classes = sorted(self._allowed) if self._allowed is not None else ["all"]
        self.query = query.strip() if query else None
        self.anonymize_mode: AnonymizeMode = anonymize
        if save_crops and anonymize != "none":
            raise ValueError(
                "--save-crops writes raw person crops, so it cannot be combined with --anonymize."
            )
        self.save_crops = save_crops

        # Validate mask fallback options early before loading detectors/embedders.
        mf_name = mask_fallback.strip() if isinstance(mask_fallback, str) else None
        if mf_name and mf_name.lower() == "none":
            mf_name = None
        if mask_fallback_config is not None and mf_name is None and mask_propagator is None:
            raise ValueError(
                "--mask-budget / mask_fallback_config requires --mask-fallback or mask_propagator."
            )
        if mask_propagator is not None:
            if self.anonymize_mode != "none" and getattr(
                mask_propagator, "writes_frames_to_disk", False
            ):
                raise ValueError(
                    "Cannot use a mask propagator that writes raw frames to disk "
                    "(such as Sam3MaskPropagator) when anonymize != 'none'. "
                    "Use an in-memory propagator such as Sam2MaskPropagator."
                )
            self.mask_propagator: MaskPropagator | None = mask_propagator
            self.mask_fallback_backend: str | None = getattr(
                mask_propagator, "model_name", type(mask_propagator).__name__
            )
        elif mf_name is not None:
            from trackflow.sam2_adapter import create_mask_propagator

            self.mask_propagator = create_mask_propagator(
                mf_name, device=device, cache_dir=cache_dir
            )
            self.mask_fallback_backend = mf_name
        else:
            self.mask_propagator = None
            self.mask_fallback_backend = None
        self.mask_fallback_config = mask_fallback_config

        if reid in ("clip", "siglip"):
            # Pre-0.1 runs used `--reid clip` for queries. CLIP can't tell people apart, so it is
            # now only a vision-language model for --query / search, never an identity model.
            warnings.warn(
                f"--reid {reid} is now `--vlm {reid}` (text queries & search only). Use "
                "`--reid vit-tiny` (or `--reid osnet`) for person re-identification.",
                stacklevel=2,
            )
            vlm = vlm if vlm not in (None, "none") else reid  # type: ignore[assignment]
            reid = "none"
        if vlm is None:
            vlm = "clip" if self.query else "none"
        if reid_merge and reid == "none" and reid_embedder is None:
            raise ValueError("--reid-merge needs a person Re-ID model: add `--reid vit-tiny` (or `--reid osnet`).")

        self.reid_backend: ReidBackend = reid_embedder.backend if reid_embedder else reid
        self.vlm_backend: VlmBackend = vlm_embedder.backend if vlm_embedder else vlm
        self.query_threshold = float(
            QUERY_THRESHOLDS.get(self.vlm_backend, 0.22)
            if query_threshold is None
            else query_threshold
        )
        self.reid_merge = bool(reid_merge)
        if postprocess_mode is None:
            self.postprocess_mode: Literal["off", "offline", "stream"] = (
                "offline" if postprocess else "off"
            )
        else:
            pm = str(postprocess_mode).strip().lower()
            if pm not in ("off", "offline", "stream"):
                raise ValueError(
                    f"Unknown postprocess_mode {postprocess_mode!r}. Choose 'off', 'offline', or 'stream'."
                )
            if postprocess and pm == "off":
                raise ValueError("Cannot pass postprocess=True with postprocess_mode='off'.")
            self.postprocess_mode = pm  # type: ignore[assignment]
        self.postprocess = self.postprocess_mode == "offline"
        gate = str(static_crowd_gate).strip().lower()
        if gate not in ("off", "auto", "on"):
            raise ValueError(
                f"Unknown static_crowd_gate {static_crowd_gate!r}. Choose 'off', 'auto', or 'on'."
            )
        if gate != "off" and not self.postprocess:
            raise ValueError(
                "--static-crowd-gate needs offline post-processing; add --postprocess."
            )
        self.static_crowd_gate: Literal["off", "auto", "on"] = gate  # type: ignore[assignment]
        if self.query and self.vlm_backend == "none":
            raise ValueError(
                "A text query needs a vision-language model. Choose clip, siglip, siglip2 or embeddinggemma."
            )
        if self.postprocess_mode == "stream" and (self.query or self.vlm_backend != "none"):
            raise ValueError(
                "postprocess_mode='stream' does not support --query or --vlm yet; "
                "use --postprocess-mode off or offline."
            )

        detect_classes = self._allowed
        if detect_classes is not None and anonymize in ("blur", "pixelate", "face-blur"):
            detect_classes = detect_classes | {"person"}
        self.detector = (
            detector
            if detector is not None
            else create_detector(
                model=self.model_name,
                precision=precision,
                device=device,
                threshold=min(0.15, threshold, max(0.10, threshold * 0.35)),
                classes=sorted(detect_classes) if detect_classes else None,
                cache_dir=cache_dir,
            )
        )
        self.reid_embedder = reid_embedder or (
            ReidEmbedder(
                backend=self.reid_backend,
                device=device,
                cache_dir=cache_dir,
            )
            if self.reid_backend != "none"
            else None
        )
        self.vlm_embedder = vlm_embedder or (
            create_vlm_embedder(self.vlm_backend, device=device, cache_dir=cache_dir)
            if self.vlm_backend != "none"
            else None
        )
        self.anonymizer = PrivacyAnonymizer(mode=anonymize)
        if isinstance(homography, (str, Path)):
            self.homography: FloorplanHomography | None = FloorplanHomography.from_json(homography)
        else:
            self.homography = homography
        self.lines = list(lines)
        LineCounter(self.lines)  # reject duplicate names before any frame is read

    def _new_mask_resolver(self) -> MaskFallbackResolver | None:
        if self.mask_propagator is None:
            return None
        return MaskFallbackResolver(self.mask_propagator, self.mask_fallback_config)

    def _new_counter(self) -> LineCounter | None:
        return LineCounter(self.lines) if self.lines else None

    def _new_tracker(self, frame_dt: float) -> Tracker:
        if self.tracker_factory is not None:
            return self.tracker_factory()
        return create_tracker(
            self.tracker_name,
            track_high_thresh=self.threshold,
            track_low_thresh=min(self.threshold, max(0.10, self.threshold * 0.35)),
            new_track_thresh=max(self.threshold, min(0.95, self.threshold + 0.05)),
            iou_buffer=iou_buffer_for_interval(frame_dt),
            use_cmc=self.use_cmc,
        )

    def _crops_dir(self, out_dir: Path, *, rolling: bool) -> Path | None:
        """Folder for raw person-crop thumbnails, or ``None`` when this run saves none.

        Anonymized runs never save crops. Otherwise ``save_crops`` decides, and by default only
        finite runs save them: a 24/7 ``--roll-seconds`` run would keep raw crops indefinitely.
        """
        if self.anonymize_mode != "none":
            return None
        save = self.save_crops if self.save_crops is not None else not rolling
        return out_dir / "crops" if save else None

    def _new_cards(
        self,
        tracker: Tracker,
        stride: int,
        crops_dir: Path | None = None,
        *,
        enable_online_reid_merge: bool | None = None,
    ) -> TrackCardIndex:
        online_merge = self.reid_merge if enable_online_reid_merge is None else enable_online_reid_merge
        buffer = getattr(tracker, "track_buffer", None)
        if online_merge and buffer is None:
            raise ValueError(
                "A custom tracker using reid_merge must expose its track_buffer in processed frames."
            )
        return TrackCardIndex(
            vlm=self.vlm_embedder,
            reid=self.reid_embedder,
            query=self.query,
            query_threshold=self.query_threshold,
            reid_merge=online_merge,
            # A lost raw ID can still be recovered during the track buffer. Merging a
            # different raw ID into it during that window can give two objects the same ID.
            min_exit_gap_frames=max(8, ((buffer or 0) + 1) * stride),
            crops_dir=crops_dir,
        )

    def _process_frame(
        self,
        frame: np.ndarray,
        idx: int,
        timestamp: float,
        dt: float,
        tracker: Tracker,
        cards: TrackCardIndex | None,
        floorplan: FloorplanHomography | None,
        counter: LineCounter | None = None,
        mask_resolver: MaskFallbackResolver | None = None,
        *,
        record_floorplan: bool = False,
        id_offset: int = 0,
        reid_rotation: int | None = None,
    ) -> tuple[FrameResult, list[Detection], list[int]]:
        """Detect, embed, and track one frame.

        ``reid_rotation`` is set on live sources only (the count of frames processed so far): it
        caps Re-ID at ``REID_CROPS_PER_FRAME`` crops and picks which subset to embed. ``None``
        embeds every eligible person.
        """
        start = time.perf_counter()
        raw = self.detector.detect(frame)
        detected = time.perf_counter()
        targets = (
            raw
            if self._allowed is None
            else [d for d in raw if _class_key(d.class_name) in self._allowed]
        )
        min_conf = getattr(tracker, "embedding_min_confidence", None)
        if min_conf is not None and self.reid_embedder is not None:
            people = [
                d for d in targets if d.confidence >= min_conf and d.class_name.lower() == "person"
            ]
            if reid_rotation is not None:
                people = [people[i] for i in reid_subset(len(people), reid_rotation)]
            for det, emb in zip(
                people,
                self.reid_embedder.encode_images([_crop(frame, d.bbox) for d in people]),
                strict=True,
            ):
                det.embedding = emb
        tracks = tracker.update(targets, frame_bgr=frame)
        if id_offset > 0:
            for tr in tracks:
                tr.track_id += id_offset
        raw_track_ids = [int(tr.track_id) for tr in tracks]
        mask_events = (
            mask_resolver.observe(idx, frame, tracks) if mask_resolver is not None else []
        )
        tracked = time.perf_counter()
        if floorplan is not None:
            for tr in tracks:
                tr.world_xy = floorplan.project(tr.foot_point)
                tr.zone = floorplan.locate_zone(tr.world_xy)
        raw_tracker_events = list(getattr(tracker, "last_events", ()))
        if id_offset > 0 and raw_tracker_events:
            events: list[dict[str, Any]] = []
            for ev in raw_tracker_events:
                shifted = dict(ev)
                for key in ("track_id", "new_track_id", "previous_track_id"):
                    if key in shifted and shifted[key] is not None:
                        shifted[key] = int(shifted[key]) + id_offset
                events.append(shifted)
        else:
            events = raw_tracker_events
        events.extend(mask_events)
        if counter is not None:
            # Raw tracker IDs: a Re-ID merge would join a track to a point from before it left.
            events.extend(counter.update(tracks, timestamp))
        card_events: list[dict[str, Any]] = []
        if cards is not None:
            for ev in mask_events:
                for src_id, dst_id in ev.get("relink_pairs", ()):
                    cards.reconcile_relink(int(src_id), int(dst_id))
            card_events = cards.update(idx, timestamp, frame, tracks, frame_dt_s=dt)
            events.extend(card_events)
        if floorplan is not None and record_floorplan:
            for ev in card_events:
                if ev.get("type") == "reid_cross_exit_merge":
                    floorplan.relabel_track(int(ev["raw_track_id"]), int(ev["canonical_track_id"]))
            for tr in tracks:
                if tr.world_xy is not None:
                    floorplan.record(tr.track_id, tr.world_xy, tr.zone, dt_s=dt)
        return (
            FrameResult(
                frame_idx=idx,
                timestamp_s=timestamp,
                tracks=tracks,
                num_detections=len(targets),
                inference_ms=(detected - start) * 1000,
                tracking_ms=(tracked - detected) * 1000,
                events=events,
            ),
            raw,
            raw_track_ids,
        )

    def stream(self, frames: Iterable[np.ndarray], *, fps: float = 30.0) -> Iterator[FrameResult]:
        """Yield observations for consecutive BGR uint8 frames without writing any files.

        Each call starts a fresh tracker. With re-entry merging or mask fallback enabled,
        committed fixes apply to subsequent frames; observations already yielded keep their
        original ID.
        """
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be positive and finite.")
        dt = 1.0 / fps
        tracker = self._new_tracker(dt)
        cards = self._new_cards(tracker, 1) if self.vlm_embedder or self.reid_merge else None
        counter = self._new_counter()
        mask_resolver = self._new_mask_resolver()
        shape = None
        for idx, frame in enumerate(frames):
            if (
                not isinstance(frame, np.ndarray)
                or frame.ndim != 3
                or frame.shape[2] != 3
                or frame.dtype != np.uint8
                or not frame.size
            ):
                raise ValueError(f"Frame {idx} must be a nonempty H×W×3 uint8 BGR array.")
            if shape is not None and frame.shape != shape:
                raise ValueError(
                    f"Frame {idx} changed size. Start a new stream when geometry changes."
                )
            shape = frame.shape
            result, _, _ = self._process_frame(
                frame, idx, idx / fps, dt, tracker, cards, self.homography, counter, mask_resolver
            )
            yield result

    def _finalize_postprocess(
        self,
        pp_records: list[dict[str, Any]],
        pp_embs: list[np.ndarray | None],
        pp_cmc_by_frame: dict[int, np.ndarray],
        pp_frame_indices: list[int],
        frame_times: dict[int, float],
        frame_dts: dict[int, float],
        raw_events: list[dict[str, Any]],
        *,
        event_raw_tids: list[int] | None = None,
        card_pass1_tids: list[int] | None = None,
        tracker: Tracker,
        card_index: TrackCardIndex,
        floorplan: FloorplanHomography | None,
        counter: LineCounter | None,
        src_fps: float,
        stride: int,
        width: int,
        height: int,
    ) -> tuple[
        list[dict[str, Any]],
        dict[int, list[dict[str, Any]]],
        list[dict[str, Any]],
        dict[int, dict[str, dict[str, int]]],
        int,
    ]:
        """Run offline post-processing and recompute floorplan, line counts, cards, and events."""
        raw_tids = [int(r["track_id"]) for r in pp_records]
        ev_tids = raw_tids if event_raw_tids is None else event_raw_tids
        card_tids = raw_tids if card_pass1_tids is None else card_pass1_tids
        raw_frames = [int(r["frame_idx"]) for r in pp_records]
        emb_dense, emb_valid = _pack_postprocess_embeddings(pp_embs)

        cmc_warps: np.ndarray | None = None
        cmc_valid: np.ndarray | None = None
        if pp_cmc_by_frame:
            n_cmc = max(pp_frame_indices[-1] + 1, max(pp_cmc_by_frame) + 1)
            cmc_warps = np.broadcast_to(
                np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
                (n_cmc, 2, 3),
            ).copy()
            cmc_valid = np.zeros((n_cmc,), dtype=bool)
            for f_i, w_mat in pp_cmc_by_frame.items():
                cmc_warps[f_i] = w_mat
                cmc_valid[f_i] = True

        buf = getattr(tracker, "track_buffer", None)
        min_exit_gap = max(8, ((buf or 0) + 1) * stride)
        pp_res = postprocess_records(
            pp_records,
            fps=src_fps,
            frame_width=width,
            frame_height=height,
            embeddings=emb_dense,
            emb_valid=emb_valid,
            cmc_warps=cmc_warps,
            cmc_valid=cmc_valid,
            frame_stride=stride,
            allow_long_reid_merge=self.reid_merge,
            min_exit_gap_frames=min_exit_gap,
            suppress_static_background=self.static_crowd_gate,
            frame_times=frame_times,
        )
        final_records = pp_res.records

        by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
        by_frame_src: dict[int, list[int]] = defaultdict(list)
        for rec, si in zip(final_records, pp_res.source_row_indices.tolist(), strict=True):
            f_i = int(rec["frame_idx"])
            by_frame[f_i].append(rec)
            by_frame_src[f_i].append(int(si))

        if floorplan is not None:
            for f_i in pp_frame_indices:
                for rec in by_frame.get(f_i, ()):
                    foot = (0.5 * (rec["x1"] + rec["x2"]), rec["y2"])
                    wxy, zone = floorplan.observe(
                        int(rec["track_id"]), foot, dt_s=frame_dts[f_i]
                    )
                    rec["world_x"] = round(float(wxy[0]), 3)
                    rec["world_y"] = round(float(wxy[1]), 3)
                    rec["zone"] = zone

        final_events = _remap_tracker_events(
            raw_events, final_records, pp_res.source_row_indices, ev_tids, raw_frames
        )
        for ev in pp_res.reid_merge_events:
            ev_frame = int(ev["frame_idx"])
            ev_ts = frame_times.get(ev_frame, ev_frame / max(src_fps, 1e-6))
            final_events.append({**ev, "timestamp_s": round(ev_ts, 3)})

        line_counts_by_frame: dict[int, dict[str, dict[str, int]]] = {}
        if counter is not None:
            last_seen_frame: dict[int, int] = {}
            last_raw_id: dict[int, int] = {}
            for f_i in pp_frame_indices:
                f_recs = by_frame.get(f_i, ())
                f_srcs = by_frame_src.get(f_i, ())
                if f_recs:
                    f_tracks: list[Track] = []
                    ts = float(f_recs[0]["timestamp_s"])
                    for rec, si in zip(f_recs, f_srcs, strict=True):
                        tid = int(rec["track_id"])
                        prev_frame = last_seen_frame.get(tid)
                        if si >= 0:
                            cur_raw = raw_tids[si]
                            prev_raw = last_raw_id.get(tid)
                            # Reset line state only across an un-interpolated stitched exit gap
                            # between different raw IDs (never mid-trajectory after interpolation).
                            if (
                                prev_raw is not None
                                and prev_frame is not None
                                and cur_raw != prev_raw
                                and f_i - prev_frame >= min_exit_gap
                            ):
                                counter.forget_track(tid)
                            last_raw_id[tid] = cur_raw
                        last_seen_frame[tid] = f_i
                        f_tracks.append(
                            Track(
                                track_id=tid,
                                bbox=(rec["x1"], rec["y1"], rec["x2"], rec["y2"]),
                                confidence=rec["confidence"],
                                class_id=rec["class_id"],
                                class_name=rec["class_name"],
                            )
                        )
                    for ev in counter.update(f_tracks, ts):
                        final_events.append({"frame_idx": f_i, "timestamp_s": round(ts, 3), **ev})
                line_counts_by_frame[f_i] = {name: dict(c) for name, c in counter.counts.items()}

        card_index.rebuild_from_postprocess(
            final_records,
            pp_res.source_row_indices,
            card_tids,
            frame_dts=frame_dts,
            reid_merges=pp_res.reid_merges,
        )
        final_events.append(
            {
                "frame_idx": pp_frame_indices[-1],
                "timestamp_s": round(frame_times[pp_frame_indices[-1]], 3),
                "type": "offline_postprocess",
                "unique_tracks_before": pp_res.unique_tracks_before,
                "unique_tracks_after": pp_res.unique_tracks_after,
                "interpolated_rows": pp_res.interpolated_rows,
                "merges": pp_res.merges,
                "reid_merges": pp_res.reid_merges,
                "splits": pp_res.splits,
                "elapsed_ms": round(pp_res.elapsed_ms, 2),
            }
        )
        final_events.sort(key=lambda e: int(e.get("frame_idx", 0)))
        return final_records, by_frame, final_events, line_counts_by_frame, min_exit_gap

    def _replay_postprocess_video(
        self,
        source: str | Path | int,
        video_path: Path,
        by_frame: dict[int, list[dict[str, Any]]],
        pp_privacy_masks: dict[int, tuple[list[Detection], list[Track]]],
        line_counts_by_frame: dict[int, dict[str, dict[str, int]]],
        *,
        seen_frames: int,
        src_fps: float,
        skip: int,
        width: int,
        height: int,
        gap_reset_frames: int,
    ) -> None:
        """Render ``annotated.mp4`` from finalized post-processed tracks while preserving masks."""
        replay_iter, _, _, _, _ = _iter_frames(source, max_frames=seen_frames, fps=src_fps)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_fps = src_fps / max(1, skip + 1)
        v_writer = cv2.VideoWriter(str(video_path), fourcc, out_fps, (width, height))
        if not v_writer.isOpened():
            replay_iter.close()
            v_writer.release()
            video_path.unlink(missing_ok=True)
            raise RuntimeError(f"Could not open MP4 video writer at {video_path}")
        pp_trails: dict[int, list[tuple[int, int]]] = defaultdict(list)
        last_trail_frame: dict[int, int] = {}
        written_frames = 0
        try:
            with _stop_on_interrupt() as replay_stop:
                for f_i, _ts, f_bgr in replay_iter:
                    if replay_stop.is_set():
                        break
                    if skip > 0 and (f_i % (skip + 1) != 0):
                        continue
                    f_recs = by_frame.get(f_i, ())
                    f_tracks = [
                        Track(
                            track_id=int(r["track_id"]),
                            bbox=(r["x1"], r["y1"], r["x2"], r["y2"]),
                            confidence=float(r["confidence"]),
                            class_id=int(r["class_id"]),
                            class_name=str(r["class_name"]),
                            query_score=r["query_score"],
                            query_match=bool(r["query_match"]),
                            zone=r["zone"],
                        )
                        for r in f_recs
                    ]
                    for tr in f_tracks:
                        prev_f = last_trail_frame.get(tr.track_id)
                        if prev_f is not None and f_i - prev_f >= gap_reset_frames:
                            pp_trails[tr.track_id].clear()
                        last_trail_frame[tr.track_id] = f_i
                        fx, fy = tr.foot_point
                        trl = pp_trails[tr.track_id]
                        trl.append((int(round(fx)), int(round(fy))))
                        del trl[:-48]
                    saved_dets, saved_coasting = pp_privacy_masks.get(f_i, ([], []))
                    # In skeleton mode, draw only finalized tracks (avoid double-drawing stale coasting).
                    mask_coasting = () if self.anonymize_mode == "skeleton" else saved_coasting
                    anon_frame = self.anonymizer.apply(
                        f_bgr,
                        f_tracks,
                        detections=saved_dets,
                        coasting=mask_coasting,
                    )
                    rendered = draw_tracks(
                        anon_frame,
                        f_tracks,
                        trails=pp_trails,
                        query=self.query,
                        anonymize_mode=self.anonymize_mode,
                        lines=self.lines,
                        line_counts=line_counts_by_frame.get(f_i) if self.lines else None,
                    )
                    v_writer.write(rendered)
                    written_frames += 1
        finally:
            replay_iter.close()
            v_writer.release()
            if written_frames == 0:
                video_path.unlink(missing_ok=True)

    def _run_supervised(
        self,
        source: str | Path | int,
        *,
        output_dir: str | Path | None,
        skip: int,
        fps: float | None,
        max_frames: int | None,
        save_video: bool,
        export_set: set[str],
        display: bool,
        progress_callback: Callable[[int, int, float], None] | None,
        roll_seconds: float | None,
        roll_rows: int,
        max_segments: int | None,
        reconnect: bool,
        read_timeout_s: float,
        max_gap_s: float,
        max_duration_s: float | None,
        capture_factory: CaptureFactory | None,
        camera_id: str | None,
    ) -> RunSummary:
        """Execute resilient 24/7 supervised tracking with optional atomic rolling segments."""
        stride = skip + 1
        start_wall_utc = _utc_iso()
        is_live_src = _is_live_source(source) or (capture_factory is not None and reconnect)
        effective_reconnect = reconnect if (_is_live_source(source) or capture_factory is not None) else False

        with contextlib.ExitStack() as stack:
            out_dir = stack.enter_context(_run_directory(output_dir))
            stop = stack.enter_context(_stop_on_interrupt())
            camera_id = camera_id or out_dir.name

            # Validate/initialize rolling output BEFORE starting capture so a non-empty
            # directory fails fast.
            rolling: RollingObservationWriter | None = None
            if roll_seconds is not None:
                rolling = RollingObservationWriter(
                    out_dir,
                    schema=STREAM_PARQUET_SCHEMA,
                    roll_seconds=roll_seconds,
                    roll_rows=roll_rows,
                    max_segments=max_segments,
                    source=_source_label(source),
                    anonymize_mode=self.anonymize_mode,
                    extra_manifest={
                        "camera_id": camera_id,
                        "model": self.model_name,
                        "tracker": self.tracker_name,
                        "frame_stride": stride,
                        "postprocess_mode": self.postprocess_mode,
                    },
                )
                writer = rolling

                def _discard_unused_rolling_output(exc_type: Any, *_: Any) -> None:
                    # Like a batch run, a run that fails or stops before its first data leaves
                    # no folder behind (``_run_directory`` removes it once it is empty).
                    if exc_type is not None:
                        writer.discard_if_empty()

                stack.push(_discard_unused_rolling_output)

            supervisor = stack.enter_context(
                StreamSupervisor(
                    source,
                    fps=fps,
                    open_timeout_s=read_timeout_s,
                    read_timeout_s=read_timeout_s,
                    max_gap_s=max_gap_s,
                    drop_oldest=effective_reconnect,
                    reconnect=effective_reconnect,
                    is_live=is_live_src,
                    max_frames=max_frames,
                    max_duration_s=max_duration_s,
                    capture_factory=capture_factory,
                    stop_event=stop,
                )
            )

            sink: ObservationWriter | None = None
            writer_stack = stack.enter_context(contextlib.ExitStack())
            extensions = {"parquet": "parquet", "jsonl": "jsonl", "csv": "csv", "mot": "txt"}
            paths = (
                {}
                if roll_seconds is not None
                else {
                    fmt: out_dir / f"tracks.{ext}"
                    for fmt, ext in extensions.items()
                    if fmt in export_set
                }
            )
            if paths:
                sink = ObservationWriter(paths, writer_stack)

            tracker: Tracker | None = None
            card_index: TrackCardIndex | None = None
            floorplan: FloorplanHomography | None = None
            counter = self._new_counter()
            mask_resolver = self._new_mask_resolver()

            video_writer: cv2.VideoWriter | None = None
            video_seg_seq = 0
            video_seg_shape: tuple[int, int] | None = None
            closed_video_segs: deque[str] = deque()
            video_segments: list[dict[str, Any]] = []

            def _close_video() -> None:
                nonlocal video_writer, video_seg_shape
                if video_writer is not None:
                    video_writer.release()
                    video_writer = None
                    video_seg_shape = None

            def _ensure_video(w: int, h: int, out_fps: float, frame_idx: int) -> cv2.VideoWriter:
                nonlocal video_writer, video_seg_seq, video_seg_shape
                if video_writer is not None and video_seg_shape == (w, h):
                    if video_segments:
                        video_segments[-1]["end_frame"] = int(frame_idx)
                    return video_writer
                _close_video()
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                video_seg_seq += 1
                if roll_seconds is not None:
                    seg_dir = out_dir / "segments"
                    seg_dir.mkdir(parents=True, exist_ok=True)
                    vpath = seg_dir / f"video_{video_seg_seq:06d}.mp4"
                    rel_path = f"segments/{vpath.name}"
                    closed_video_segs.append(rel_path)
                    if max_segments is not None:
                        while len(closed_video_segs) > max_segments:
                            old_rel = closed_video_segs.popleft()
                            (out_dir / old_rel).unlink(missing_ok=True)
                            video_segments[:] = [s for s in video_segments if s["path"] != old_rel]
                else:
                    vpath = out_dir / (
                        "annotated.mp4" if video_seg_seq == 1 else f"annotated_{video_seg_seq:06d}.mp4"
                    )
                    rel_path = vpath.name
                vw = cv2.VideoWriter(str(vpath), fourcc, out_fps, (w, h))
                if not vw.isOpened():
                    vw.release()
                    raise RuntimeError(f"Could not open MP4 video writer at {vpath}")
                video_writer = vw
                video_seg_shape = (w, h)
                video_segments.append(
                    {
                        "path": rel_path,
                        "start_frame": int(frame_idx),
                        "end_frame": int(frame_idx),
                        "width": int(w),
                        "height": int(h),
                    }
                )
                return vw

            stack.callback(_close_video)

            src_fps = float(fps or 30.0)
            width = height = 0
            id_offset = 0
            max_local_id = 0
            retired_cards_count = 0
            use_stream_pp = self.postprocess_mode == "stream"
            stream_pp: StreamingPostprocessor | None = None
            pp_seen_counts: dict[int, int] = {}
            last_final_ts: float | None = None

            trails: dict[int, list[tuple[int, int]]] = {}
            trail_last_ts: dict[int, float] = {}
            # events.json keeps every event unless rolling segments already hold them all.
            recent_events: deque[dict[str, Any]] = deque(maxlen=500 if rolling is not None else None)
            recent_counts: deque[int] = deque(maxlen=720)

            total_dets = 0
            recovered_count = 0
            total_inf_ms = total_trk_ms = 0.0
            observations = 0
            processed = 0
            seen_frames = 0
            t_start = time.perf_counter()

            def _emit_finalized(rows: list[dict[str, Any]]) -> None:
                nonlocal observations, last_final_ts
                if not rows:
                    return
                by_f: dict[int, list[dict[str, Any]]] = defaultdict(list)
                for r in rows:
                    by_f[int(r["frame_idx"])].append(r)
                for f_i in sorted(by_f):
                    f_rows = by_f[f_i]
                    f_ts = float(f_rows[0]["timestamp_s"])
                    f_dt = (
                        stride / max(src_fps, 1e-3)
                        if last_final_ts is None
                        else min(max(f_ts - last_final_ts, 1e-6), max_gap_s)
                    )
                    last_final_ts = f_ts
                    f_tracks: list[Track] = []
                    for r in f_rows:
                        tid = int(r["track_id"])
                        if floorplan is not None:
                            foot = (0.5 * (float(r["x1"]) + float(r["x2"])), float(r["y2"]))
                            wxy, zone = floorplan.observe(tid, foot, dt_s=f_dt)
                            r["world_x"] = round(float(wxy[0]), 3)
                            r["world_y"] = round(float(wxy[1]), 3)
                            r["zone"] = zone
                        f_tracks.append(
                            Track(
                                track_id=tid,
                                bbox=(float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])),
                                confidence=float(r["confidence"]),
                                class_id=int(r["class_id"]),
                                class_name=str(r["class_name"]),
                                zone=r["zone"],
                            )
                        )
                    if counter is not None:
                        f_wall = f_rows[0].get("wall_time_utc")
                        for ev in counter.update(f_tracks, f_ts):
                            ev_full = {
                                "frame_idx": f_i,
                                "timestamp_s": round(f_ts, 3),
                                "wall_time_utc": (
                                    _utc_iso(f_wall) if isinstance(f_wall, datetime) else f_wall
                                ),
                                **ev,
                            }
                            recent_events.append(ev_full)
                            if rolling is not None:
                                rolling.append_event(ev_full)
                    if card_index is not None:
                        for r in f_rows:
                            tid = int(r["track_id"])
                            card = card_index.cards.get(tid)
                            bbox_t = (float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]))
                            if card is None:
                                from trackflow.types import TrackCard

                                card = TrackCard(
                                    track_id=tid,
                                    class_name=str(r["class_name"]),
                                    first_frame=f_i,
                                    last_frame=f_i,
                                    first_timestamp_s=f_ts,
                                    last_timestamp_s=f_ts,
                                    frame_count=1,
                                    best_confidence=float(r["confidence"]),
                                    best_frame=f_i,
                                    best_bbox=bbox_t,
                                )
                                card_index.cards[tid] = card
                            else:
                                card.last_frame = f_i
                                card.last_timestamp_s = f_ts
                                card.frame_count += 1
                                if float(r["confidence"]) > card.best_confidence:
                                    card.best_confidence = float(r["confidence"])
                                    card.best_frame = f_i
                                    card.best_bbox = bbox_t
                            z = r.get("zone")
                            if z is not None:
                                if z not in card.zones_visited:
                                    card.zones_visited.append(z)
                                card.dwell_seconds[z] = card.dwell_seconds.get(z, 0.0) + f_dt
                    for r in f_rows:
                        observations += 1
                        if rolling is not None:
                            rolled = rolling.append_track(r)
                            if rolled and card_index is not None:
                                if save_video:
                                    _close_video()
                                card_index.save_json(
                                    out_dir / "track_cards.json",
                                    reid_backend=self.reid_backend,
                                    vlm_backend=self.vlm_backend,
                                )
                                rolling.write_manifest(
                                    live=True,
                                    health=supervisor.health().to_dict(),
                                    line_counts=counter.counts if counter else {},
                                    zone_dwell_totals_s=(
                                        dict(floorplan.zone_dwell_totals_s) if floorplan else {}
                                    ),
                                )
                        elif sink is not None:
                            sink.append(r)
                    recent_counts.append(len(f_rows))

            pending_epoch_reset = False
            last_processed_gen: int | None = None
            last_processed_ts: float | None = None
            last_processed_mono = time.monotonic()
            delivered_pp_frame = 0

            status = LiveStatusWriter(
                out_dir, camera_id=camera_id, start_wall_time_utc=start_wall_utc
            )
            last_frame_utc: datetime | None = None
            in_view: dict[str, int] = {}
            frame_times: deque[float] = deque()  # monotonic times of frames processed in 10 s
            t_status_start = time.monotonic()
            user_quit = False

            def _end_status_on_error(exc_type: Any, *_: Any) -> None:
                if exc_type is None:
                    return
                if processed == 0:
                    status.discard()
                    return
                status.end(
                    reason="stopped" if issubclass(exc_type, KeyboardInterrupt) else "error",
                    last_frame_utc=last_frame_utc,
                    line_totals=counter.counts if counter else {},
                    closed_through_utc=rolling.closed_through_utc if rolling else None,
                )

            stack.push(_end_status_on_error)

            def _roll_if_due(health: StreamHealth) -> None:
                if rolling is None or card_index is None:
                    return
                if rolling.maybe_rotate(
                    health=health.to_dict(),
                    line_counts=counter.counts if counter else {},
                    zone_dwell_totals_s=dict(floorplan.zone_dwell_totals_s) if floorplan else {},
                ):
                    if save_video:
                        _close_video()
                    card_index.save_json(
                        out_dir / "track_cards.json",
                        reid_backend=self.reid_backend,
                        vlm_backend=self.vlm_backend,
                    )

            def _refresh_live_status() -> None:
                health = supervisor.health()
                _roll_if_due(health)
                now = time.monotonic()
                while frame_times and frame_times[0] < now - 10.0:
                    frame_times.popleft()
                age = (
                    None
                    if health.last_frame_monotonic_s is None
                    else now - health.last_frame_monotonic_s
                )
                status.update(
                    online=health.connected and age is not None and age <= max_gap_s,
                    last_frame_utc=last_frame_utc,
                    frame_age_s=age,
                    fps=len(frame_times) / min(10.0, max(now - t_status_start, 1e-3)),
                    in_view=in_view,
                    line_totals=counter.counts if counter else {},
                    closed_through_utc=rolling.closed_through_utc if rolling else None,
                )

            _refresh_live_status()
            try:
                while True:
                    # A bounded wait keeps status fresh while the camera sends nothing.
                    kind, sf = supervisor.get(timeout_s=1.0)
                    if stop.is_set() or kind == "eof":
                        break
                    if kind == "timeout":
                        _refresh_live_status()
                        continue
                    assert sf is not None
                    seen_frames += 1
                    # Latch epoch resets & forward supervisor lifecycle events BEFORE frame skipping
                    # so `skip > 0` never discards a reconnect/resize epoch boundary.
                    if sf.epoch_reset or (
                        last_processed_gen is not None and sf.generation != last_processed_gen
                    ):
                        pending_epoch_reset = True
                    for sup_ev in sf.events:
                        # Stamped with the delivering frame's time, not when the event happened: a
                        # dropped frame's events ride on a later frame, and the watermark may
                        # already be past the event's own time.
                        ev_full = {
                            "frame_idx": sf.frame_idx,
                            "timestamp_s": round(sf.timestamp_s, 3),
                            **sup_ev,
                            "wall_time_utc": _utc_iso(sf.wall_time_utc),
                        }
                        if "wall_time_utc" in sup_ev:
                            ev_full["occurred_utc"] = sup_ev["wall_time_utc"]
                        recent_events.append(ev_full)
                        if rolling is not None:
                            rolling.append_event(ev_full)
                    if skip > 0 and (sf.frame_idx % stride != 0):
                        continue

                    frame_bgr = sf.frame_bgr
                    h_now, w_now = frame_bgr.shape[:2]
                    if tracker is None:
                        width, height = w_now, h_now
                        src_fps = sf.source_fps
                        nominal_dt = stride / max(src_fps, 1e-3)
                        tracker = self._new_tracker(nominal_dt)
                        card_index = self._new_cards(
                            tracker,
                            stride,
                            self._crops_dir(out_dir, rolling=rolling is not None),
                            enable_online_reid_merge=False if use_stream_pp else None,
                        )
                        if self.homography is not None:
                            floorplan = self.homography.fresh(
                                max_trajectory_points=128 if roll_seconds is not None else None,
                                max_trajectories=512 if roll_seconds is not None else None,
                            )
                        if use_stream_pp:
                            buf = getattr(tracker, "track_buffer", None)
                            stream_pp = StreamingPostprocessor(
                                fps=src_fps,
                                frame_width=width,
                                frame_height=height,
                                frame_stride=stride,
                                allow_long_reid_merge=self.reid_merge,
                                min_exit_gap_frames=max(8, ((buf or 0) + 1) * stride),
                            )
                    else:
                        width, height = w_now, h_now

                    assert card_index is not None
                    nominal_dt = stride / max(src_fps, 1e-3)
                    do_epoch_reset = pending_epoch_reset
                    pending_epoch_reset = False
                    last_processed_gen = sf.generation

                    if do_epoch_reset:
                        if stream_pp is not None:
                            _emit_finalized(stream_pp.flush())
                            stream_pp.frame_width = width
                            stream_pp.frame_height = height
                            pp_seen_counts.clear()
                            last_final_ts = None
                        id_offset += max(1, max_local_id)
                        max_local_id = 0
                        if hasattr(tracker, "reset"):
                            tracker.reset()
                        else:
                            tracker = self._new_tracker(nominal_dt)
                        if counter is not None:
                            counter.reset_state()
                        trails.clear()
                        trail_last_ts.clear()
                        if roll_seconds is not None and save_video:
                            _close_video()
                        eff_dt = nominal_dt
                    else:
                        # ``dt_s`` spans one source frame, so ``--skip`` on a file needs the time
                        # since the last processed one.
                        frame_dt = (
                            sf.dt_s
                            if supervisor.is_live
                            else nominal_dt
                            if last_processed_ts is None
                            else sf.timestamp_s - last_processed_ts
                        )
                        # Time-lapse frames can be further apart than ``max_gap_s``.
                        cap_s = max_gap_s if supervisor.is_live else max(max_gap_s, nominal_dt)
                        eff_dt = min(max(frame_dt, 1e-6), cap_s)
                    last_processed_ts = sf.timestamp_s
                    # The camera (or a slow detector) skipped this time, so nothing in it was counted.
                    if (
                        rolling is not None
                        and supervisor.is_live
                        and sf.capture_monotonic_s - last_processed_mono
                        > max(max_gap_s, 1.5 * nominal_dt)
                    ):
                        rolling.record_gap(last_frame_utc, sf.wall_time_utc)
                    last_processed_mono = sf.capture_monotonic_s

                    fr, dets, raw_track_ids = self._process_frame(
                        frame_bgr,
                        sf.frame_idx,
                        sf.timestamp_s,
                        eff_dt,
                        tracker,
                        None if use_stream_pp else card_index,
                        None if use_stream_pp else floorplan,
                        None if use_stream_pp else counter,
                        mask_resolver,
                        record_floorplan=not use_stream_pp,
                        id_offset=id_offset,
                        reid_rotation=processed if supervisor.is_live else None,
                    )
                    for rid in raw_track_ids:
                        local_id = rid - id_offset
                        if local_id > max_local_id:
                            max_local_id = local_id

                    tracks = fr.tracks
                    total_dets += fr.num_detections
                    total_inf_ms += fr.inference_ms
                    total_trk_ms += fr.tracking_ms

                    for ev in fr.events:
                        ev_full = {
                            "frame_idx": sf.frame_idx,
                            "timestamp_s": round(sf.timestamp_s, 3),
                            "wall_time_utc": _utc_iso(sf.wall_time_utc),
                            **ev,
                        }
                        recent_events.append(ev_full)
                        if rolling is not None:
                            rolling.append_event(ev_full)
                            if ev.get("type") == "reid_cross_exit_merge":
                                rolling.append_alias(
                                    raw_track_id=int(ev["raw_track_id"]),
                                    canonical_track_id=int(ev["canonical_track_id"]),
                                    valid_from_frame=sf.frame_idx,
                                    timestamp_s=sf.timestamp_s,
                                    wall_time_utc=sf.wall_time_utc,
                                    similarity=ev.get("similarity"),
                                )

                    if stream_pp is not None:
                        obs_embs = _match_track_embeddings(
                            tracks,
                            dets,
                            frame_bgr,
                            self.reid_embedder,
                            seen_counts=pp_seen_counts,
                            sample_every=card_index.reid_sample_every,
                        )
                        # On live streams with drop-oldest backpressure, feed a sequential delivered
                        # frame index so dropped frames are not synthesized as occlusion gaps.
                        pp_f_idx = delivered_pp_frame if supervisor.is_live else sf.frame_idx
                        delivered_pp_frame += stride
                        raw_recs: list[dict[str, Any]] = []
                        for tr in tracks:
                            if tr.recovered:
                                recovered_count += 1
                            rec = tr.to_record(pp_f_idx, sf.timestamp_s)
                            rec["x1"], rec["y1"], rec["x2"], rec["y2"] = tr.bbox
                            raw_recs.append(rec)
                        warp = getattr(tracker, "last_cmc_warp", None)
                        committed = stream_pp.push(
                            pp_f_idx,
                            sf.timestamp_s,
                            raw_recs,
                            obs_embs,
                            warp,
                            wall_time_utc=sf.wall_time_utc,
                            generation=sf.generation,
                        )
                        _emit_finalized(committed)
                    else:
                        observations += len(tracks)
                        for tr in tracks:
                            if tr.recovered:
                                recovered_count += 1
                            rec = tr.to_record(
                                sf.frame_idx,
                                sf.timestamp_s,
                                wall_time_utc=sf.wall_time_utc,
                                generation=sf.generation,
                            )
                            if rolling is not None:
                                rolled = rolling.append_track(rec)
                                if rolled:
                                    if save_video:
                                        _close_video()
                                    card_index.save_json(
                                        out_dir / "track_cards.json",
                                        reid_backend=self.reid_backend,
                                        vlm_backend=self.vlm_backend,
                                    )
                                    rolling.write_manifest(
                                        live=True,
                                        health=supervisor.health().to_dict(),
                                        line_counts=counter.counts if counter else {},
                                        zone_dwell_totals_s=(
                                            dict(floorplan.zone_dwell_totals_s) if floorplan else {}
                                        ),
                                    )
                            elif sink is not None:
                                sink.append(rec)

                            if save_video or display:
                                fx, fy = tr.foot_point
                                trail = trails.setdefault(tr.track_id, [])
                                trail.append((int(round(fx)), int(round(fy))))
                                del trail[:-48]
                                trail_last_ts[tr.track_id] = sf.timestamp_s

                        recent_counts.append(len(tracks))
                    processed += 1

                    # Periodic bounded-memory pruning for 24/7 stability.
                    if processed % 60 == 0:
                        if pp_seen_counts:
                            active_raw = set(raw_track_ids)
                            for k in [k for k in pp_seen_counts if k not in active_raw]:
                                del pp_seen_counts[k]
                        if counter is not None:
                            counter.prune_inactive(sf.timestamp_s, max_idle_s=60.0)
                        if trails:
                            cutoff_ts = sf.timestamp_s - 60.0
                            stale_t = [tid for tid, ts_v in trail_last_ts.items() if ts_v < cutoff_ts]
                            for tid in stale_t:
                                trails.pop(tid, None)
                                trail_last_ts.pop(tid, None)
                        if roll_seconds is not None:
                            evicted = card_index.prune_inactive(
                                sf.frame_idx,
                                max_idle_frames=max(300, int(src_fps * 60)),
                                max_cards=1024,
                            )
                            if evicted:
                                retired_cards_count += len(evicted)
                                assert rolling is not None
                                rolling.append_retired_cards(
                                    [c.to_dict(include_embedding=True) for c in evicted]
                                )

                    if rolling is not None:
                        rolling.mark_complete(
                            stream_pp.committed_through_utc
                            if stream_pp is not None
                            else sf.wall_time_utc
                        )
                    last_frame_utc = sf.wall_time_utc
                    in_view = dict(Counter(tr.class_name for tr in tracks))
                    frame_times.append(time.monotonic())
                    _refresh_live_status()

                    elapsed_now = max(time.perf_counter() - t_start, 1e-6)
                    live_fps = processed / elapsed_now

                    if save_video or display:
                        coasting = (
                            tracker.coasting_tracks(3) if hasattr(tracker, "coasting_tracks") else []
                        )
                        if id_offset > 0:
                            for c in coasting:
                                c.track_id += id_offset
                        for c in coasting:
                            cid = (
                                mask_resolver.resolve_id(sf.frame_idx, c.track_id)
                                if mask_resolver is not None
                                else c.track_id
                            )
                            c.track_id = card_index.canonical_id(cid)
                        anon_frame = self.anonymizer.apply(
                            frame_bgr, tracks, detections=dets, coasting=coasting
                        )
                        rendered = draw_tracks(
                            anon_frame,
                            tracks,
                            coasting=coasting,
                            trails=trails,
                            fps=live_fps,
                            query=self.query,
                            anonymize_mode=self.anonymize_mode,
                            lines=self.lines,
                            line_counts=counter.counts if counter else None,
                        )
                        if save_video:
                            vw = _ensure_video(w_now, h_now, src_fps / max(1, stride), sf.frame_idx)
                            vw.write(rendered)
                        if display:
                            try:
                                cv2.imshow("Trackflow", rendered)
                                if cv2.waitKey(1) & 0xFF == ord("q"):
                                    user_quit = True
                                    break
                            except cv2.error:
                                display = False

                    if progress_callback is not None:
                        progress_callback(processed, max_frames or 0, live_fps)
            finally:
                _close_video()
                if display:
                    with contextlib.suppress(cv2.error):
                        cv2.destroyAllWindows()

            if processed == 0:
                if stop.is_set():
                    raise KeyboardInterrupt
                raise RuntimeError(f"No readable frames in {_source_label(source)}")

            if stream_pp is not None:
                _emit_finalized(stream_pp.flush())
                if rolling is not None:
                    rolling.mark_complete(stream_pp.committed_through_utc)

            assert tracker is not None and card_index is not None
            writer_stack.close()
            health_dict = supervisor.health().to_dict()
            output_files = {fmt: str(path) for fmt, path in paths.items()}

            if rolling is not None:
                if video_segments:
                    rolling._extra_manifest["video_segments"] = list(video_segments)
                manifest_path = rolling.close(
                    health=health_dict,
                    line_counts=counter.counts if counter else {},
                    zone_dwell_totals_s=dict(floorplan.zone_dwell_totals_s) if floorplan else {},
                )
                output_files["manifest"] = str(manifest_path)
            elif save_video and (out_dir / "annotated.mp4").is_file():
                output_files["video"] = str(out_dir / "annotated.mp4")
            status.end(
                reason=(
                    "stopped"
                    if stop.is_set() or user_quit
                    else (supervisor.end_reason or "source_ended")
                ),
                last_frame_utc=last_frame_utc,
                line_totals=counter.counts if counter else {},
                closed_through_utc=rolling.closed_through_utc if rolling is not None else None,
            )
            output_files["status"] = str(status.path)

            cards_path = out_dir / "track_cards.json"
            card_index.save_json(
                cards_path, reid_backend=self.reid_backend, vlm_backend=self.vlm_backend
            )
            output_files["track_cards"] = str(cards_path)

            events_list = list(recent_events)
            events_path = out_dir / "events.json"
            events_path.write_text(json.dumps(events_list, indent=2), encoding="utf-8")
            output_files["events"] = str(events_path)

            if floorplan is not None:
                fp_png = floorplan.render_floorplan(out_dir / "floorplan.png")
                fp_json = out_dir / "homography.json"
                floorplan.save_json(fp_json)
                output_files["floorplan"] = str(fp_png)
                output_files["homography"] = str(fp_json)

            elapsed_s = max(time.perf_counter() - t_start, 1e-6)
            summary = RunSummary(
                source=_source_label(source),
                model=self.model_name,
                model_revision=getattr(self.detector, "revision", None),
                precision=getattr(self.detector, "precision", None),
                tracking_threshold=self.threshold,
                tracker=getattr(tracker, "name", type(tracker).__name__)
                if self.tracker_factory
                else self.tracker_name,
                postprocessed=use_stream_pp,
                device=getattr(self.detector, "active_provider", "custom"),
                total_frames=seen_frames,
                processed_frames=processed,
                source_fps=src_fps,
                avg_fps=processed / elapsed_s,
                avg_inference_ms=total_inf_ms / processed,
                avg_tracking_ms=total_trk_ms / processed,
                total_detections=total_dets,
                total_track_observations=observations,
                frame_stride=stride,
                unique_tracks=retired_cards_count + len(card_index.cards),
                recovered_tracks=recovered_count,
                reid_merges=card_index.reid_merges,
                elapsed_s=elapsed_s,
                frame_width=video_segments[0]["width"] if video_segments else width,
                frame_height=video_segments[0]["height"] if video_segments else height,
                classes=self.classes,
                query=self.query,
                anonymize_mode=self.anonymize_mode,
                output_files=output_files,
                zone_dwell_totals_s=(
                    dict(floorplan.zone_dwell_totals_s) if floorplan is not None else {}
                ),
                line_counts=counter.counts if counter else {},
                mask_fallback=(
                    {
                        "backend": self.mask_fallback_backend,
                        **mask_resolver.stats.to_dict(),
                    }
                    if mask_resolver is not None
                    else None
                ),
                source_ended_early=(
                    source_ended_early(source, supervisor.media_clock.last_s + 1.0 / src_fps)
                    if supervisor.end_reason == "source_ended"
                    and capture_factory is None
                    and supervisor.media_clock.last_s is not None
                    else None
                ),
                start_wall_time_utc=start_wall_utc,
                stream_health=health_dict,
                video_segments=list(video_segments) if video_segments else None,
            )

            if "html" in export_set:
                html_path = write_run_report(
                    summary,
                    list(recent_counts),
                    events_list,
                    card_index.sorted_cards(),
                    out_dir / "report.html",
                )
                summary.output_files["html"] = str(html_path)

            summary_path = out_dir / "summary.json"
            summary.output_files["summary"] = str(summary_path)
            tmp_summary = out_dir / ".summary.tmp"
            tmp_summary.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
            tmp_summary.replace(summary_path)
            return summary

    def run(
        self,
        source: str | Path | int,
        *,
        output_dir: str | Path | None = None,
        skip: int = 0,
        fps: float | None = None,
        max_frames: int | None = None,
        save_video: bool = True,
        exports: Sequence[str] = ("parquet", "jsonl", "html"),
        display: bool = False,
        progress_callback: Callable[[int, int, float], None] | None = None,
        roll_seconds: float | None = None,
        roll_rows: int = 50_000,
        max_segments: int | None = None,
        reconnect: bool = True,
        read_timeout_s: float = 5.0,
        max_gap_s: float = 2.0,
        max_duration_s: float | None = None,
        capture_factory: CaptureFactory | None = None,
        camera_id: str | None = None,
    ) -> RunSummary:
        """Execute tracking on ``source`` and write requested artifacts into ``output_dir``.

        Ctrl-C stops reading frames and still writes every artifact for the frames processed so
        far, which is how a camera or stream run ends. A second Ctrl-C aborts.

        Stream and ``roll_seconds`` runs also keep ``status.json`` current for agents. They are
        tagged with ``camera_id`` (default: the output folder name), so a restarted camera keeps
        its id across run folders.
        """
        if skip < 0 or (max_frames is not None and max_frames < 1):
            raise ValueError("skip must be nonnegative and max_frames must be positive.")
        if self.postprocess and (_is_live_source(source) or roll_seconds is not None):
            raise ValueError("--postprocess requires a recorded video file or image directory.")
        if isinstance(exports, str):
            exports = exports.split(",")
        export_set = {e.lower().strip() for e in exports}
        unknown = export_set - {"parquet", "jsonl", "csv", "mot", "html"}
        if unknown:
            raise ValueError(f"Unknown export format(s): {', '.join(sorted(unknown))}")

        supervised = (
            self.postprocess_mode == "stream"
            or roll_seconds is not None
            or capture_factory is not None
            or _is_stream_url(source)
        )
        if camera_id is not None and not supervised:
            raise ValueError("--camera-id needs a stream URL or --roll-seconds.")
        if camera_id is not None and not camera_id.strip():
            raise ValueError("--camera-id must not be empty.")
        if supervised:
            return self._run_supervised(
                source,
                output_dir=output_dir,
                skip=skip,
                fps=fps,
                max_frames=max_frames,
                save_video=save_video,
                export_set=export_set,
                display=display,
                progress_callback=progress_callback,
                roll_seconds=roll_seconds,
                roll_rows=roll_rows,
                max_segments=max_segments,
                reconnect=reconnect,
                read_timeout_s=read_timeout_s,
                max_gap_s=max_gap_s,
                max_duration_s=max_duration_s,
                capture_factory=capture_factory,
                camera_id=camera_id,
            )
        stride = skip + 1
        with contextlib.ExitStack() as stack:
            out_dir = stack.enter_context(_run_directory(output_dir))
            clock = MediaClock()
            frame_iter, src_fps, width, height, total_frames = _iter_frames(
                source, max_frames=max_frames, fps=fps, clock=clock
            )

            capture_stack = stack.enter_context(contextlib.ExitStack())
            capture_stack.callback(frame_iter.close)
            frame_dt_s = stride / src_fps
            tracker = self._new_tracker(frame_dt_s)
            # In offline --postprocess mode, defer Re-ID merging to the global post-processor
            # instead of mutating raw IDs greedily mid-pass.
            card_index = self._new_cards(
                tracker,
                stride,
                self._crops_dir(out_dir, rolling=False),
                enable_online_reid_merge=False if self.postprocess else None,
            )
            floorplan = self.homography.fresh() if self.homography else None
            counter = self._new_counter()
            mask_resolver = self._new_mask_resolver()

            defer_video = self.postprocess and save_video
            video_writer: cv2.VideoWriter | None = None
            video_path = out_dir / "annotated.mp4"
            if save_video and not defer_video:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                out_fps = src_fps / max(1, skip + 1)
                video_writer = cv2.VideoWriter(str(video_path), fourcc, out_fps, (width, height))
                if not video_writer.isOpened():
                    video_writer.release()
                    raise RuntimeError(f"Could not open MP4 video writer at {video_path}")
                capture_stack.callback(video_writer.release)

            counts: list[int] = []
            extensions = {"parquet": "parquet", "jsonl": "jsonl", "csv": "csv", "mot": "txt"}
            paths = {
                fmt: out_dir / f"tracks.{ext}"
                for fmt, ext in extensions.items()
                if fmt in export_set
            }
            writer_stack = stack.enter_context(contextlib.ExitStack())
            sink = ObservationWriter(paths, writer_stack)
            # Re-entry and mask-fallback IDs can change retrospectively. Only non-postprocess
            # modes need a disk spool; offline postprocess buffers full-precision records in memory.
            spool = (
                stack.enter_context(
                    tempfile.TemporaryFile(mode="w+", encoding="utf-8", dir=out_dir)
                )
                if (self.reid_merge or mask_resolver is not None) and not self.postprocess and paths
                else None
            )
            pp_records: list[dict[str, Any]] = []
            pp_embs: list[np.ndarray | None] = []
            pp_raw_tracker_tids: list[int] = []
            pp_pass1_card_tids: list[int] = []
            pp_seen_counts: dict[int, int] = {}
            pp_cmc_by_frame: dict[int, np.ndarray] = {}
            pp_frame_indices: list[int] = []
            pp_frame_times: dict[int, float] = {}
            pp_frame_dts: dict[int, float] = {}
            pp_privacy_masks: dict[int, tuple[list[Detection], list[Track]]] = {}
            trails: dict[int, list[tuple[int, int]]] = defaultdict(list)
            all_events: list[dict[str, Any]] = []

            total_dets = 0
            recovered_count = 0
            total_inf_ms = total_trk_ms = 0.0
            observations = 0

            t_start = time.perf_counter()
            processed = 0
            seen_frames = 0

            def _render_frame(
                frame_bgr: np.ndarray,
                tracks: list[Any],
                dets: list[Detection],
                coasting: list[Any],
                trails_snap: dict[int, list[tuple[int, int]]],
                live_fps: float,
                line_counts_snap: dict[str, dict[str, int]] | None,
            ) -> np.ndarray:
                anon_frame = self.anonymizer.apply(
                    frame_bgr, tracks, detections=dets, coasting=coasting
                )
                return draw_tracks(
                    anon_frame,
                    tracks,
                    coasting=coasting,
                    trails=trails_snap,
                    fps=live_fps,
                    query=self.query,
                    anonymize_mode=self.anonymize_mode,
                    lines=self.lines,
                    line_counts=line_counts_snap,
                )

            frames: Iterator[tuple[int, float, np.ndarray]] = (
                capture_stack.enter_context(_prefetch_frames(frame_iter))
                if not _is_live_source(source) and total_frames != 1
                else frame_iter
            )
            async_writer = (
                _AsyncVideoWriter(video_writer, _render_frame)
                if video_writer is not None and not display
                else None
            )

            interrupted_pass1 = False
            aborted = False
            source_exhausted = False
            prev_ts: float | None = None
            with _stop_on_interrupt() as stop:
                try:
                    for frame_idx, timestamp_s, frame_bgr in frames:
                        if stop.is_set():
                            break
                        seen_frames += 1
                        if skip > 0 and (frame_idx % (skip + 1) != 0):
                            continue
                        dt_s = (
                            frame_dt_s
                            if prev_ts is None
                            else min(max(timestamp_s - prev_ts, 1e-6), max(max_gap_s, frame_dt_s))
                        )
                        prev_ts = timestamp_s

                        fr, dets, raw_track_ids = self._process_frame(
                            frame_bgr,
                            frame_idx,
                            timestamp_s,
                            dt_s,
                            tracker,
                            card_index,
                            floorplan if not self.postprocess else None,
                            counter if not self.postprocess else None,
                            mask_resolver,
                            record_floorplan=not self.postprocess,
                        )
                        tracks = fr.tracks
                        observations += len(tracks)
                        total_dets += fr.num_detections
                        total_inf_ms += fr.inference_ms
                        total_trk_ms += fr.tracking_ms
                        for ev in fr.events:
                            all_events.append(
                                {"frame_idx": frame_idx, "timestamp_s": round(timestamp_s, 3), **ev}
                            )

                        if self.postprocess:
                            pp_frame_indices.append(frame_idx)
                            pp_frame_times[frame_idx] = timestamp_s
                            pp_frame_dts[frame_idx] = dt_s
                            warp = getattr(tracker, "last_cmc_warp", None)
                            if warp is not None:
                                pp_cmc_by_frame[frame_idx] = np.asarray(warp, dtype=np.float32)
                            obs_embs = _match_track_embeddings(
                                tracks,
                                dets,
                                frame_bgr,
                                self.reid_embedder,
                                seen_counts=pp_seen_counts,
                                sample_every=card_index.reid_sample_every,
                            )
                            for tr, raw_tid, emb in zip(tracks, raw_track_ids, obs_embs, strict=True):
                                if tr.recovered:
                                    recovered_count += 1
                                rec = tr.to_record(frame_idx, timestamp_s)
                                # Keep full-precision coordinates for offline post-processing.
                                rec["x1"], rec["y1"], rec["x2"], rec["y2"] = tr.bbox
                                if mask_resolver is not None:
                                    rec["_raw_track_id"] = raw_tid
                                pp_records.append(rec)
                                pp_embs.append(emb)
                                pp_raw_tracker_tids.append(raw_tid)
                                pp_pass1_card_tids.append(int(tr.track_id))
                                if display:
                                    fx, fy = tr.foot_point
                                    trail = trails[tr.track_id]
                                    trail.append((int(round(fx)), int(round(fy))))
                                    del trail[:-48]
                        else:
                            for tr, raw_tid in zip(tracks, raw_track_ids, strict=True):
                                if tr.recovered:
                                    recovered_count += 1
                                if paths:
                                    record = tr.to_record(frame_idx, timestamp_s)
                                    if spool is None:
                                        sink.append(record)
                                    else:
                                        if mask_resolver is not None:
                                            record["_raw_track_id"] = raw_tid
                                        spool.write(json.dumps(record) + "\n")
                                if save_video or display:
                                    fx, fy = tr.foot_point
                                    trail = trails[tr.track_id]
                                    trail.append((int(round(fx)), int(round(fy))))
                                    del trail[:-48]
                            if "html" in export_set:
                                counts.append(len(tracks))
                        processed += 1

                        elapsed_now = max(time.perf_counter() - t_start, 1e-6)
                        live_fps = processed / elapsed_now

                        if defer_video and self.anonymize_mode != "none":
                            coasting = (
                                tracker.coasting_tracks(3)
                                if hasattr(tracker, "coasting_tracks")
                                else []
                            )
                            # Preserve all raw detections, Pass-1 track boxes & coasting boxes so
                            # Pass-2 privacy masking covers every box even after smoothing shifts.
                            raw_track_masks = [
                                Track(tr.track_id, tr.bbox, tr.confidence, tr.class_id, tr.class_name)
                                for tr in tracks
                            ]
                            pp_privacy_masks[frame_idx] = (
                                [
                                    Detection(
                                        bbox=d.bbox,
                                        confidence=d.confidence,
                                        class_id=d.class_id,
                                        class_name=d.class_name,
                                    )
                                    for d in dets
                                ],
                                [*coasting, *raw_track_masks],
                            )

                        if (save_video and not defer_video) or display:
                            # Anonymize every box that may hold a person, not just confirmed tracks.
                            coasting = (
                                tracker.coasting_tracks(3)
                                if hasattr(tracker, "coasting_tracks")
                                else []
                            )
                            for c in coasting:
                                cid = (
                                    mask_resolver.resolve_id(frame_idx, c.track_id)
                                    if mask_resolver is not None
                                    else c.track_id
                                )
                                c.track_id = card_index.canonical_id(cid)
                            if async_writer is not None:
                                trails_snap = {
                                    tr.track_id: trails[tr.track_id][-32:] for tr in tracks
                                }
                                line_counts_snap = (
                                    {k: dict(v) for k, v in counter.counts.items()}
                                    if counter
                                    else None
                                )
                                async_writer.submit(
                                    frame_bgr,
                                    tracks,
                                    dets,
                                    coasting,
                                    trails_snap,
                                    live_fps,
                                    line_counts_snap,
                                )
                            else:
                                rendered = _render_frame(
                                    frame_bgr,
                                    tracks,
                                    dets,
                                    coasting,
                                    trails,
                                    live_fps,
                                    counter.counts if counter else None,
                                )
                                if video_writer is not None:
                                    video_writer.write(rendered)
                                if display:
                                    try:
                                        cv2.imshow("Trackflow", rendered)
                                        if cv2.waitKey(1) & 0xFF == ord("q"):
                                            break
                                    except cv2.error:
                                        display = False

                        if progress_callback is not None:
                            progress_callback(processed, (total_frames + skip) // stride, live_fps)
                    else:
                        source_exhausted = max_frames is None or seen_frames < max_frames
                except BaseException:
                    aborted = True
                    raise
                finally:
                    interrupted_pass1 = stop.is_set()
                    try:
                        if async_writer is not None:
                            async_writer.close(abort=aborted)
                    finally:
                        capture_stack.close()
                        if display:
                            with contextlib.suppress(cv2.error):
                                cv2.destroyAllWindows()

            # Merges are decided a few frames into a returning person's new track; relabel the
            # observations recorded before that so exports use one ID per person.
            if processed == 0:
                if interrupted_pass1:
                    raise KeyboardInterrupt
                raise RuntimeError(f"No readable frames in {source}")

            if self.postprocess:
                if mask_resolver is not None:
                    for rec in pp_records:
                        raw_tid = rec.pop("_raw_track_id", rec["track_id"])
                        rec["track_id"] = mask_resolver.resolve_id(rec["frame_idx"], raw_tid)
                (
                    final_records,
                    by_frame,
                    all_events,
                    line_counts_by_frame,
                    gap_reset_frames,
                ) = self._finalize_postprocess(
                    pp_records,
                    pp_embs,
                    pp_cmc_by_frame,
                    pp_frame_indices,
                    pp_frame_times,
                    pp_frame_dts,
                    all_events,
                    event_raw_tids=pp_raw_tracker_tids,
                    card_pass1_tids=pp_pass1_card_tids,
                    tracker=tracker,
                    card_index=card_index,
                    floorplan=floorplan,
                    counter=counter,
                    src_fps=src_fps,
                    stride=stride,
                    width=width,
                    height=height,
                )
                if self.anonymize_mode == "none" and card_index.crops_dir is not None:
                    missing_thumbs: dict[int, list[Any]] = defaultdict(list)
                    for card in card_index.cards.values():
                        if card.thumbnail_relpath is None:
                            missing_thumbs[card.best_frame].append(card)
                    if missing_thumbs:
                        max_needed = max(missing_thumbs) + 1
                        thumb_iter, _, _, _, _ = _iter_frames(
                            source, max_frames=min(seen_frames, max_needed), fps=src_fps
                        )
                        try:
                            for f_i, _ts, f_bgr in thumb_iter:
                                cards_on_f = missing_thumbs.get(f_i)
                                if cards_on_f:
                                    for card in cards_on_f:
                                        card_index._save_crop(card, _crop(f_bgr, card.best_bbox))
                        finally:
                            thumb_iter.close()
                observations = len(final_records)
                if paths:
                    for rec in final_records:
                        sink.append(rec)
                if "html" in export_set:
                    counts = [len(by_frame.get(f_i, ())) for f_i in pp_frame_indices]
                if defer_video:
                    self._replay_postprocess_video(
                        source,
                        video_path,
                        by_frame,
                        pp_privacy_masks,
                        line_counts_by_frame,
                        seen_frames=seen_frames,
                        src_fps=src_fps,
                        skip=skip,
                        width=width,
                        height=height,
                        gap_reset_frames=gap_reset_frames,
                    )
            elif spool is not None:
                spool.seek(0)
                for line in spool:
                    rec = json.loads(line)
                    raw_tid = rec.pop("_raw_track_id", rec["track_id"])
                    tid = (
                        mask_resolver.resolve_id(rec["frame_idx"], raw_tid)
                        if mask_resolver is not None
                        else rec["track_id"]
                    )
                    rec["track_id"] = card_index.canonical_id(tid)
                    sink.append(rec)
            writer_stack.close()

            elapsed_s = max(time.perf_counter() - t_start, 1e-6)
            avg_fps = processed / elapsed_s
            avg_inf = total_inf_ms / processed
            avg_trk = total_trk_ms / processed

            device_label = getattr(self.detector, "active_provider", "custom")
            output_files = {fmt: str(path) for fmt, path in paths.items()}
            if save_video and video_path.is_file():
                output_files["video"] = str(video_path)

            # Persist Track Cards & diagnostic events (always written for `trackflow inspect` / `search`)
            cards_path = out_dir / "track_cards.json"
            card_index.save_json(
                cards_path, reid_backend=self.reid_backend, vlm_backend=self.vlm_backend
            )
            output_files["track_cards"] = str(cards_path)

            events_path = out_dir / "events.json"
            events_path.write_text(json.dumps(all_events, indent=2), encoding="utf-8")
            output_files["events"] = str(events_path)

            if floorplan is not None:
                fp_png = floorplan.render_floorplan(out_dir / "floorplan.png")
                fp_json = out_dir / "homography.json"
                floorplan.save_json(fp_json)
                output_files["floorplan"] = str(fp_png)
                output_files["homography"] = str(fp_json)

            summary = RunSummary(
                source=_source_label(source),
                model=self.model_name,
                model_revision=getattr(self.detector, "revision", None),
                precision=getattr(self.detector, "precision", None),
                tracking_threshold=self.threshold,
                tracker=getattr(tracker, "name", type(tracker).__name__)
                if self.tracker_factory
                else self.tracker_name,
                postprocessed=self.postprocess,
                device=device_label,
                total_frames=seen_frames,
                processed_frames=processed,
                source_fps=src_fps,
                avg_fps=avg_fps,
                avg_inference_ms=avg_inf,
                avg_tracking_ms=avg_trk,
                total_detections=total_dets,
                total_track_observations=observations,
                frame_stride=stride,
                unique_tracks=len(card_index.cards),
                recovered_tracks=recovered_count,
                reid_merges=card_index.reid_merges,
                elapsed_s=elapsed_s,
                frame_width=width,
                frame_height=height,
                classes=self.classes,
                query=self.query,
                anonymize_mode=self.anonymize_mode,
                output_files=output_files,
                zone_dwell_totals_s=(
                    dict(floorplan.zone_dwell_totals_s) if floorplan is not None else {}
                ),
                line_counts=counter.counts if counter else {},
                mask_fallback=(
                    {
                        "backend": self.mask_fallback_backend,
                        **mask_resolver.stats.to_dict(),
                    }
                    if mask_resolver is not None
                    else None
                ),
                source_ended_early=(
                    source_ended_early(source, clock.last_s + 1.0 / src_fps)
                    if source_exhausted and clock.last_s is not None
                    else None
                ),
            )

            if "html" in export_set:
                html_path = write_run_report(
                    summary, counts, all_events, card_index.sorted_cards(), out_dir / "report.html"
                )
                summary.output_files["html"] = str(html_path)

            summary_path = out_dir / "summary.json"
            summary.output_files["summary"] = str(summary_path)
            tmp_summary = out_dir / ".summary.tmp"
            tmp_summary.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
            tmp_summary.replace(summary_path)
            return summary
