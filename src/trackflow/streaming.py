"""24/7 production streaming runtime: resilient capture supervisor and rolling atomic sinks."""

from __future__ import annotations

import contextlib
import json
import os
import struct
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from trackflow.sinks import PARQUET_SCHEMA

# Rolling segments and ``tracks.parquet`` share one schema; this name is kept for imports.
STREAM_PARQUET_SCHEMA = PARQUET_SCHEMA

MANIFEST_SCHEMA = "trackflow.manifest.v1"
STATUS_SCHEMA = "trackflow.status.v1"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_iso(dt: datetime | None = None) -> str:
    val = _utc_now() if dt is None else dt
    return val.isoformat().replace("+00:00", "Z")


def _wall_range(values: Iterable[datetime | str | None]) -> list[str] | None:
    """Earliest and latest of ``values`` (datetimes or ISO strings) as ISO strings, or ``None``."""
    times = [
        v if isinstance(v, datetime) else datetime.fromisoformat(v.replace("Z", "+00:00"))
        for v in values
        if v is not None
    ]
    if not times:
        return None
    return [_utc_iso(min(times)), _utc_iso(max(times))]


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def redact_source(source: str | Path | int) -> str:
    """Strip credentials and query tokens from network stream URLs."""
    if isinstance(source, str) and "://" in source:
        url = urlsplit(source)
        if url.scheme.lower() in ("rtsp", "rtsps", "rtmp", "rtmps", "http", "https"):
            return urlunsplit((url.scheme, url.netloc.rsplit("@", 1)[-1], url.path, "", ""))
    return str(source)


_redact_source = redact_source


def _is_network_url(source: str | Path | int) -> bool:
    if not isinstance(source, str) or "://" not in source:
        return False
    return urlsplit(source).scheme.lower() in ("rtsp", "rtsps", "rtmp", "rtmps", "http", "https")


def _source_is_live(source: str | Path | int) -> bool:
    if isinstance(source, int):
        return True
    if isinstance(source, str):
        low = source.lower()
        if _is_network_url(source):
            return True
        if (source.isdigit() or low == "camera") and not Path(source).exists():
            return True
    return False


class MediaClock:
    """Seconds from the start of a recording for each frame, from its decoded timestamps.

    Frame number / frame rate is wrong for variable-rate files, and for browser recordings whose
    container names no usable rate. It is only the fallback for frames without a usable timestamp.
    """

    def __init__(self) -> None:
        self.last_s: float | None = None

    def tick(self, pos_ms: float | None, nominal_dt_s: float) -> float:
        media_s = (
            float(pos_ms) / 1000.0
            if pos_ms is not None and np.isfinite(pos_ms) and pos_ms >= 0.0
            else None
        )
        if self.last_s is None:
            self.last_s = 0.0 if media_s is None else media_s
        elif media_s is not None and media_s > self.last_s:
            self.last_s = media_s
        else:
            self.last_s += nominal_dt_s
        return self.last_s


# Rates above this are checked against the frames: containers without a usable rate make OpenCV
# report their clock resolution instead (1000 fps for Chrome's MediaRecorder WebM).
_MAX_TRUSTED_FPS = 120.0
_FPS_PROBE_FRAMES = 900


def source_frame_rate(source: str | Path | int, reported: float) -> float:
    """``reported``, or the rate measured from a local file's frames when it is implausible."""
    valid = bool(np.isfinite(reported) and reported > 0)
    if valid and reported <= _MAX_TRUSTED_FPS:
        return float(reported)
    if not isinstance(source, int) and not _is_network_url(source) and Path(source).is_file():
        times: list[float] = []
        cap = cv2.VideoCapture(str(source))
        try:
            while len(times) < _FPS_PROBE_FRAMES and cap.grab():
                times.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0)
        finally:
            cap.release()
        span = max(times) - times[0] if times else 0.0
        if np.isfinite(span) and span > 0:
            measured = (len(times) - 1) / span
            # Real high-speed footage: keep the exact rate the container gives.
            return float(reported) if valid and abs(measured / reported - 1) < 0.1 else measured
    return float(reported) if valid else 30.0


def _mp4_duration_s(path: Path) -> float | None:
    """Playing time from an MP4/MOV movie header, which leaves out frames hidden by a trim."""
    with path.open("rb") as fh:
        pos, first = 0, True
        while True:
            fh.seek(pos)
            head = fh.read(16)
            if len(head) < 8 or (first and head[4:8] != b"ftyp"):
                return None
            first = False
            size, kind = struct.unpack(">I4s", head[:8])
            header = 8
            if size == 1 and len(head) == 16:
                size, header = struct.unpack(">Q", head[8:])[0], 16
            if kind == b"mvhd":
                fh.seek(pos + header)
                body = fh.read(32)
                if len(body) < 32:
                    return None
                layout, offset = (">IQ", 20) if body[0] else (">II", 12)
                scale, ticks = struct.unpack_from(layout, body, offset)
                return ticks / scale if scale and ticks else None
            if kind == b"moov":
                pos += header
            elif size < header:
                return None
            else:
                pos += size


# The container's duration and the last frame differ by up to a few frames in intact files.
_EARLY_END_TOLERANCE_S = 1.0


def source_ended_early(source: str | Path | int, read_s: float) -> dict[str, float] | None:
    """Compare what was read from a video file with the duration its container lists.

    OpenCV reports a damaged or cut-off file as a normal end of file. Returns ``None`` when the
    whole file was read, or when the container lists no duration (browser recordings). Frame counts
    are not compared, because for many containers OpenCV only estimates them.
    """
    if isinstance(source, int) or _is_network_url(source) or not Path(source).is_file():
        return None
    cap = cv2.VideoCapture(str(source))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    if not (np.isfinite(fps) and np.isfinite(frames) and fps > 0 and frames > 0):
        return None
    expected_s = frames / fps
    movie_s = _mp4_duration_s(Path(source))
    if movie_s is not None:
        expected_s = min(expected_s, movie_s)
    if expected_s - read_s <= _EARLY_END_TOLERANCE_S:
        return None
    return {"read_s": round(read_s, 3), "expected_s": round(expected_s, 3)}


class CaptureHandle(Protocol):
    """Minimal frame capture handle owned exclusively by one :class:`StreamSupervisor`."""

    @property
    def fps(self) -> float: ...

    def read(self) -> tuple[bool, np.ndarray | None]: ...

    def close(self) -> None: ...


class OpenCvCaptureHandle:
    """OpenCV ``VideoCapture`` wrapper configured with bounded open/read timeouts."""

    def __init__(
        self,
        source: str | int,
        *,
        open_timeout_ms: int = 5000,
        read_timeout_ms: int = 5000,
        fps_override: float | None = None,
    ) -> None:
        self._cap = self._open_capture(source, open_timeout_ms, read_timeout_ms)
        if not self._cap.isOpened():
            self._cap.release()
            raise RuntimeError(f"Could not open stream source: {redact_source(source)}")
        if _is_network_url(source):
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        reported = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps_override is not None and np.isfinite(fps_override) and fps_override > 0:
            self._fps = float(fps_override)
        else:
            self._fps = source_frame_rate(source, reported)
        self._closed = False
        self.last_pos_msec: float | None = None

    @staticmethod
    def _open_capture(
        source: str | int, open_timeout_ms: int, read_timeout_ms: int
    ) -> cv2.VideoCapture:
        params: list[int] = []
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            params.extend([int(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC), max(100, int(open_timeout_ms))])
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            params.extend([int(cv2.CAP_PROP_READ_TIMEOUT_MSEC), max(100, int(read_timeout_ms))])

        if _is_network_url(source):
            # Network streams MUST stay on the explicit FFmpeg backend so OpenCV never falls
            # back to auto-probing backends that log raw URLs (credentials/query tokens) to stderr.
            try:
                if params:
                    return cv2.VideoCapture(str(source), cv2.CAP_FFMPEG, params)
                cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG)
            except (TypeError, cv2.error):
                cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG)
            if cap.isOpened():
                if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                    cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, max(100, int(open_timeout_ms)))
                if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                    cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, max(100, int(read_timeout_ms)))
            return cap

        if isinstance(source, str) and params:
            try:
                cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG, params)
                if cap.isOpened():
                    return cap
                cap.release()
            except (TypeError, cv2.error):
                pass
        cap = cv2.VideoCapture(source)
        if cap.isOpened():
            if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, max(100, int(open_timeout_ms)))
            if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, max(100, int(read_timeout_ms)))
        return cap

    @property
    def fps(self) -> float:
        return self._fps

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._closed:
            return False, None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            self.last_pos_msec = None
            return False, None
        raw_pos = float(self._cap.get(cv2.CAP_PROP_POS_MSEC))
        self.last_pos_msec = raw_pos if np.isfinite(raw_pos) and raw_pos >= 0.0 else None
        return True, frame

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._cap.release()


CaptureFactory = Callable[[str | Path | int, int, int], CaptureHandle]


@dataclass(slots=True)
class StreamFrame:
    """Single frame emitted by :class:`StreamSupervisor` with monotonic and UTC timestamps."""

    frame_idx: int
    timestamp_s: float
    wall_time_utc: datetime
    frame_bgr: np.ndarray
    generation: int
    dt_s: float
    epoch_reset: bool
    capture_monotonic_s: float
    source_fps: float
    events: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class StreamHealth:
    """Thread-safe health snapshot for a supervised live stream."""

    reconnect_count: int = 0
    dropped_frames: int = 0
    delivered_frames: int = 0
    generation: int = 0
    connected: bool = False
    last_frame_monotonic_s: float | None = None
    last_disconnect_reason: str | None = None
    reconnect_recoveries_s: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        now = time.monotonic()
        age = None if self.last_frame_monotonic_s is None else round(now - self.last_frame_monotonic_s, 3)
        return {
            "reconnect_count": self.reconnect_count,
            "dropped_frames": self.dropped_frames,
            "delivered_frames": self.delivered_frames,
            "generation": self.generation,
            "connected": self.connected,
            "last_frame_age_s": age,
            "last_disconnect_reason": self.last_disconnect_reason,
            "recent_recoveries_s": [round(v, 3) for v in self.reconnect_recoveries_s[-20:]],
        }


class StreamSupervisor:
    """Resilient single-owner live capture supervisor with drop-oldest queue and backoff reconnect.

    Guarantees at most one active capture handle per stream at any time, assigns a monotonic
    ``generation`` across reconnects and frame-dimension changes, and propagates ``epoch_reset``
    even if an intermediate frame is dropped under backpressure.
    """

    def __init__(
        self,
        source: str | Path | int,
        *,
        fps: float | None = None,
        open_timeout_s: float = 5.0,
        read_timeout_s: float = 5.0,
        backoff_base_s: float = 0.5,
        backoff_max_s: float = 30.0,
        max_gap_s: float = 2.0,
        queue_size: int = 2,
        drop_oldest: bool = True,
        reconnect: bool = True,
        is_live: bool | None = None,
        max_reconnects: int | None = None,
        max_frames: int | None = None,
        max_duration_s: float | None = None,
        capture_factory: CaptureFactory | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        if queue_size < 1:
            raise ValueError("queue_size must be >= 1.")
        if read_timeout_s <= 0 or open_timeout_s <= 0:
            raise ValueError("open_timeout_s and read_timeout_s must be positive.")
        if backoff_base_s <= 0 or backoff_max_s < backoff_base_s:
            raise ValueError("backoff_base_s must be positive and <= backoff_max_s.")
        if max_gap_s <= 0:
            raise ValueError("max_gap_s must be positive.")

        self.source = source
        self.fps_override = fps
        self.open_timeout_s = float(open_timeout_s)
        self.read_timeout_s = float(read_timeout_s)
        self.backoff_base_s = float(backoff_base_s)
        self.backoff_max_s = float(backoff_max_s)
        self.max_gap_s = float(max_gap_s)
        self.queue_size = int(queue_size)
        self.drop_oldest = bool(drop_oldest)
        self.reconnect = bool(reconnect)
        self.is_live = (
            bool(is_live)
            if is_live is not None
            else (_source_is_live(source) or (capture_factory is not None and reconnect))
        )
        self.max_reconnects = max_reconnects
        self.max_frames = max_frames
        self.max_duration_s = max_duration_s
        self._capture_factory = capture_factory
        self._external_stop = stop_event

        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._queue: deque[StreamFrame] = deque()
        self._pending_events: deque[dict[str, Any]] = deque(maxlen=256)
        self._eof = False
        self._error: BaseException | None = None
        self._health = StreamHealth()
        # Why the reader stopped: ``error``, ``stopped``, ``limit`` (max frames or duration), or
        # ``source_ended``. Set before the queue reports end of stream.
        self.end_reason: str | None = None
        self.media_clock = MediaClock()
        self._thread: threading.Thread | None = None
        self._start_mono = 0.0
        self._prev_delivered_mono: float | None = None
        self._started = False

    def _should_stop(self) -> bool:
        return self._stop.is_set() or (
            self._external_stop is not None and self._external_stop.is_set()
        )

    def _wait_stop(self, seconds: float) -> bool:
        deadline = time.monotonic() + seconds
        while not self._should_stop():
            rem = deadline - time.monotonic()
            if rem <= 0:
                return False
            self._stop.wait(timeout=min(0.05, rem))
        return True

    def _open_handle(self) -> CaptureHandle:
        open_ms = int(round(self.open_timeout_s * 1000))
        read_ms = int(round(self.read_timeout_s * 1000))
        if self._capture_factory is not None:
            return self._capture_factory(self.source, open_ms, read_ms)
        src: str | int
        if isinstance(self.source, int):
            src = self.source
        elif str(self.source).isdigit() and not Path(str(self.source)).exists():
            src = int(str(self.source))
        elif str(self.source).lower() == "camera" and not Path(str(self.source)).exists():
            src = 0
        else:
            src = str(self.source)
        return OpenCvCaptureHandle(
            src,
            open_timeout_ms=open_ms,
            read_timeout_ms=read_ms,
            fps_override=self.fps_override,
        )

    def health(self) -> StreamHealth:
        with self._cond:
            return StreamHealth(
                reconnect_count=self._health.reconnect_count,
                dropped_frames=self._health.dropped_frames,
                delivered_frames=self._health.delivered_frames,
                generation=self._health.generation,
                connected=self._health.connected,
                last_frame_monotonic_s=self._health.last_frame_monotonic_s,
                last_disconnect_reason=self._health.last_disconnect_reason,
                reconnect_recoveries_s=list(self._health.reconnect_recoveries_s),
            )

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._start_mono = time.monotonic()
        self._thread = threading.Thread(
            target=self._reader_loop,
            name="trackflow-stream-supervisor",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=max(1.0, self.read_timeout_s + 1.0))

    def __enter__(self) -> StreamSupervisor:
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    def _enqueue_frame(self, item: StreamFrame) -> None:
        with self._cond:
            if not self.drop_oldest:
                while len(self._queue) >= self.queue_size and not self._should_stop():
                    self._cond.wait(timeout=0.05)
                if self._should_stop():
                    return
            elif len(self._queue) >= self.queue_size:
                dropped = self._queue.popleft()
                self._health.dropped_frames += 1
                # Preserve epoch_reset and lifecycle events even when backpressure drops a frame.
                if dropped.epoch_reset:
                    item.epoch_reset = True
                if dropped.events:
                    item.events = [*dropped.events, *item.events]
            self._queue.append(item)
            self._cond.notify_all()

    def _record_event(self, ev: dict[str, Any]) -> None:
        with self._cond:
            self._pending_events.append(ev)

    def _drain_events(self) -> list[dict[str, Any]]:
        with self._cond:
            if not self._pending_events:
                return []
            out = list(self._pending_events)
            self._pending_events.clear()
            return out

    def _reader_loop(self) -> None:
        attempt = 0
        generation = 0
        frame_idx = 0
        last_shape: tuple[int, int] | None = None
        last_emit_mono: float | None = None
        disconnect_mono: float | None = None
        had_connected = False

        def _sanitize_error(exc: BaseException) -> BaseException:
            if not _is_network_url(self.source):
                return exc
            raw = str(self.source)
            msg = str(exc)
            if raw and raw in msg:
                return RuntimeError(msg.replace(raw, redact_source(self.source)))
            return exc

        try:
            while not self._should_stop():
                if (
                    self.max_duration_s is not None
                    and time.monotonic() - self._start_mono >= self.max_duration_s
                ):
                    break
                if self.max_frames is not None and frame_idx >= self.max_frames:
                    break

                handle: CaptureHandle | None = None
                try:
                    t_open = time.monotonic()
                    handle = self._open_handle()
                    if time.monotonic() - t_open > self.open_timeout_s and self._should_stop():
                        handle.close()
                        break
                except Exception as exc:
                    if handle is not None:
                        handle.close()
                    if not self.reconnect:
                        with self._cond:
                            self._error = _sanitize_error(exc)
                            self._eof = True
                            self._cond.notify_all()
                        return
                    if self.max_reconnects is not None and attempt >= self.max_reconnects:
                        with self._cond:
                            self._error = _sanitize_error(exc)
                            self._eof = True
                            self._cond.notify_all()
                        return
                    now_m = time.monotonic()
                    if disconnect_mono is None:
                        disconnect_mono = now_m
                    with self._cond:
                        self._health.connected = False
                        self._health.last_disconnect_reason = "open_failed"
                        if had_connected:
                            self._health.reconnect_count += 1
                    self._record_event(
                        {
                            "type": "stream_disconnected",
                            "reason": "open_failed",
                            "source": _redact_source(self.source),
                            "attempt": attempt + 1,
                            "wall_time_utc": _utc_iso(),
                        }
                    )
                    delay = min(self.backoff_max_s, self.backoff_base_s * (2 ** min(attempt, 30)))
                    attempt += 1
                    if self._wait_stop(delay):
                        break
                    continue

                # Fresh connection established -> new generation on first good frame.
                first_in_conn = True
                try:
                    src_fps = (
                        float(self.fps_override)
                        if self.fps_override is not None and self.fps_override > 0
                        else max(1.0, float(handle.fps or 30.0))
                    )
                    while not self._should_stop():
                        if (
                            self.max_duration_s is not None
                            and time.monotonic() - self._start_mono >= self.max_duration_s
                        ):
                            break
                        if self.max_frames is not None and frame_idx >= self.max_frames:
                            break

                        t_read_start = time.monotonic()
                        ok, frame = handle.read()
                        now_m = time.monotonic()
                        read_elapsed = now_m - t_read_start

                        if not ok or frame is None:
                            reason = "read_timeout" if read_elapsed >= self.read_timeout_s else "eof_or_drop"
                            if not self.reconnect:
                                with self._cond:
                                    self._health.connected = False
                                    self._health.last_disconnect_reason = reason
                                    self._eof = True
                                    self._cond.notify_all()
                                return
                            if disconnect_mono is None:
                                disconnect_mono = now_m
                            with self._cond:
                                self._health.connected = False
                                self._health.reconnect_count += 1
                                self._health.last_disconnect_reason = reason
                            self._record_event(
                                {
                                    "type": "stream_disconnected",
                                    "reason": reason,
                                    "generation": generation,
                                    "wall_time_utc": _utc_iso(),
                                }
                            )
                            break

                        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
                            continue

                        shape = (int(frame.shape[0]), int(frame.shape[1]))
                        epoch_reset = False
                        events = self._drain_events()

                        if first_in_conn:
                            first_in_conn = False
                            attempt = 0
                            generation += 1
                            if had_connected:
                                epoch_reset = True
                                rec_s = (
                                    max(0.0, now_m - disconnect_mono)
                                    if disconnect_mono is not None
                                    else 0.0
                                )
                                with self._cond:
                                    self._health.reconnect_recoveries_s.append(rec_s)
                                    if len(self._health.reconnect_recoveries_s) > 100:
                                        del self._health.reconnect_recoveries_s[:-100]
                                events.append(
                                    {
                                        "type": "stream_reconnected",
                                        "generation": generation,
                                        "recovery_s": round(rec_s, 3),
                                        "wall_time_utc": _utc_iso(),
                                    }
                                )
                            had_connected = True
                            disconnect_mono = None
                            with self._cond:
                                self._health.connected = True
                                self._health.generation = generation
                        elif last_shape is not None and shape != last_shape:
                            generation += 1
                            epoch_reset = True
                            with self._cond:
                                self._health.generation = generation
                            events.append(
                                {
                                    "type": "stream_resolution_changed",
                                    "generation": generation,
                                    "from_shape": [last_shape[1], last_shape[0]],
                                    "to_shape": [shape[1], shape[0]],
                                    "wall_time_utc": _utc_iso(),
                                }
                            )

                        last_shape = shape
                        if self.is_live:
                            dt_s = (
                                1.0 / src_fps
                                if last_emit_mono is None
                                else max(1e-6, now_m - last_emit_mono)
                            )
                            if last_emit_mono is not None and dt_s > self.max_gap_s:
                                epoch_reset = True
                            ts_s = max(0.0, now_m - self._start_mono)
                        else:
                            prev_s = self.media_clock.last_s
                            ts_s = self.media_clock.tick(
                                getattr(handle, "last_pos_msec", None), 1.0 / src_fps
                            )
                            dt_s = 1.0 / src_fps if prev_s is None else max(1e-6, ts_s - prev_s)
                        last_emit_mono = now_m
                        wall_dt = _utc_now()

                        sf = StreamFrame(
                            frame_idx=frame_idx,
                            timestamp_s=ts_s,
                            wall_time_utc=wall_dt,
                            frame_bgr=frame,
                            generation=generation,
                            dt_s=dt_s,
                            epoch_reset=epoch_reset,
                            capture_monotonic_s=now_m,
                            source_fps=src_fps,
                            events=events,
                        )
                        frame_idx += 1
                        with self._cond:
                            self._health.last_frame_monotonic_s = now_m
                        self._enqueue_frame(sf)
                finally:
                    handle.close()

                if not self.reconnect or self._should_stop():
                    break
                if self.max_reconnects is not None and attempt >= self.max_reconnects:
                    break
                delay = min(self.backoff_max_s, self.backoff_base_s * (2 ** min(attempt, 30)))
                attempt += 1
                if self._wait_stop(delay):
                    break
        except BaseException as exc:
            with self._cond:
                self._error = _sanitize_error(exc)
        finally:
            with self._cond:
                self._health.connected = False
                if self._error is not None:
                    self.end_reason = "error"
                elif self._should_stop():
                    self.end_reason = "stopped"
                elif (self.max_frames is not None and frame_idx >= self.max_frames) or (
                    self.max_duration_s is not None
                    and time.monotonic() - self._start_mono >= self.max_duration_s
                ):
                    self.end_reason = "limit"
                else:
                    self.end_reason = "source_ended"
                self._eof = True
                self._cond.notify_all()

    def get(self, timeout_s: float | None = None) -> tuple[str, StreamFrame | None]:
        """Pull the next frame with an optional bounded wait (``'frame'``, ``'timeout'``, ``'eof'``)."""
        self.start()
        deadline = None if timeout_s is None else (time.monotonic() + max(0.0, float(timeout_s)))
        with self._cond:
            while not self._queue and not self._eof:
                if self._should_stop():
                    return ("eof", None)
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        return ("timeout", None)
                    self._cond.wait(timeout=min(0.05, rem))
                else:
                    self._cond.wait(timeout=0.05)
            if self._queue:
                item = self._queue.popleft()
                self._health.delivered_frames += 1
                self._cond.notify_all()
            elif self._error is not None:
                raise self._error
            else:
                return ("eof", None)

        if self.is_live and self._prev_delivered_mono is not None:
            eff_dt = max(1e-6, item.capture_monotonic_s - self._prev_delivered_mono)
            item.dt_s = eff_dt
            if eff_dt > self.max_gap_s:
                item.epoch_reset = True
        self._prev_delivered_mono = item.capture_monotonic_s
        return ("frame", item)

    def __iter__(self) -> Iterator[StreamFrame]:
        self.start()
        while True:
            status, item = self.get(timeout_s=None)
            if status == "frame" and item is not None:
                yield item
            else:
                return


class RollingObservationWriter:
    """Crash-safe rolling Parquet + JSONL segment writer with atomic manifest & disk retention.

    Writes each track segment to a hidden ``.tmp`` file and atomically renames it into
    ``<out_dir>/segments/tracks_NNNNNN.parquet`` on rotation so live DuckDB/MCP readers never
    observe partially written Parquet footers. Also rolls events, immutable ``id_aliases``, and
    evicted track cards, keeping ``manifest.json`` updated atomically.
    """

    def __init__(
        self,
        out_dir: str | Path,
        *,
        schema: pa.Schema = STREAM_PARQUET_SCHEMA,
        roll_seconds: float = 60.0,
        roll_rows: int = 50_000,
        max_segments: int | None = None,
        table_prefix: str = "tracks",
        mode: str = "single",
        source: str = "",
        anonymize_mode: str = "none",
        extra_manifest: dict[str, Any] | None = None,
    ) -> None:
        if roll_seconds <= 0 or roll_rows < 1:
            raise ValueError("roll_seconds must be positive and roll_rows must be >= 1.")
        if max_segments is not None and max_segments < 1:
            raise ValueError("max_segments must be >= 1 when set.")
        self.out_dir = Path(out_dir)
        self.segments_dir = self.out_dir / "segments"
        self.segments_dir.mkdir(parents=True, exist_ok=True)
        existing_segs = [p for p in self.segments_dir.iterdir() if not p.name.startswith(".")]
        manifest_path = self.out_dir / "manifest.json"
        if existing_segs or manifest_path.is_file():
            raise FileExistsError(
                f"Rolling output {self.out_dir} already contains segments or manifest.json. "
                "Choose a fresh output directory (or omit -o to auto-create one)."
            )

        self.schema = schema
        self.roll_seconds = float(roll_seconds)
        self.roll_rows = int(roll_rows)
        self.max_segments = max_segments
        self.table_prefix = table_prefix
        self.mode = mode
        self.source = source
        self.anonymize_mode = anonymize_mode
        self._extra_manifest = dict(extra_manifest or {})

        self._start_utc = _utc_iso()
        self._seg_seq = 0
        self._seg_start_mono = time.monotonic()
        self._track_rows: list[dict[str, Any]] = []
        self._events_buf: list[dict[str, Any]] = []
        self._aliases_buf: list[dict[str, Any]] = []
        self._cards_buf: list[dict[str, Any]] = []

        self._closed_tracks: deque[str] = deque()
        self._closed_events: deque[str] = deque()
        self._closed_aliases: deque[str] = deque()
        self._closed_cards: deque[str] = deque()
        # Earliest and latest ``wall_time_utc`` in each retained segment file, so readers of a
        # time window can skip the others.
        self._segment_times: dict[str, list[str]] = {}
        # Latest ``wall_time_utc`` deleted by ``max_segments``, per kind of segment. Kinds roll
        # only when they have rows, so each one's history reaches back to a different time.
        self._deleted_through: dict[str, str] = {}
        # ``[last frame before, first frame after]`` wall times of each stretch without frames.
        self._gaps: list[list[str]] = []
        # The same per camera of a multi-camera run, plus each camera's newest frame (``None``
        # until its first one). Empty for single-camera runs.
        self._camera_last: dict[str, datetime | None] = dict.fromkeys(
            self._extra_manifest.get("cameras", ())
        )
        self._camera_gaps: dict[str, list[list[str]]] = {cid: [] for cid in self._camera_last}
        self.total_rows_written = 0
        self.segments_rotated = 0
        self._closed = False
        # Every row and event with ``wall_time_utc`` before ``closed_through_utc`` is in a closed
        # segment. ``_complete_through`` is the newest frame whose output has all been appended.
        self._complete_through: datetime | None = None
        self.closed_through_utc: datetime | None = None
        self.write_manifest(live=True)

    def discard_if_empty(self) -> None:
        """Remove ``manifest.json`` and the empty ``segments/`` folder if no data was buffered.

        Used when a run fails or stops before its first frame, so it is not listed as live.
        A closed writer is left alone.
        """
        if (
            self._closed
            or self.segments_rotated
            or self._track_rows
            or self._events_buf
            or self._aliases_buf
            or self._cards_buf
        ):
            return
        (self.out_dir / "manifest.json").unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            self.segments_dir.rmdir()

    def mark_complete(self, wall_time_utc: datetime | None) -> None:
        """Record that every row and event of frames up to ``wall_time_utc`` has been appended."""
        if wall_time_utc is not None and (
            self._complete_through is None or wall_time_utc > self._complete_through
        ):
            self._complete_through = wall_time_utc

    def record_gap(self, after: datetime | None, before: datetime) -> None:
        """Record that no frame arrived between ``after`` (``None``: the run's start) and ``before``."""
        self._gaps.append([self._start_utc if after is None else _utc_iso(after), _utc_iso(before)])

    def record_camera_frame(
        self, camera_id: str, wall_time_utc: datetime, *, after_gap: bool = False
    ) -> None:
        """Record a frame of one camera of a multi-camera run, before appending its rows.

        ``after_gap`` means the camera sent nothing between its previous frame and this one.
        """
        if after_gap:
            last = self._camera_last[camera_id]
            self._camera_gaps[camera_id].append(
                [self._start_utc if last is None else _utc_iso(last), _utc_iso(wall_time_utc)]
            )
        self._camera_last[camera_id] = wall_time_utc

    def append_track(self, record: dict[str, Any]) -> bool:
        """Buffer one observation row; returns ``True`` if this call triggered a segment roll."""
        self._track_rows.append(record)
        return self.maybe_rotate()

    def append_event(self, event: dict[str, Any]) -> None:
        self._events_buf.append(event)

    def append_alias(
        self,
        *,
        raw_track_id: int,
        canonical_track_id: int,
        valid_from_frame: int,
        timestamp_s: float,
        wall_time_utc: datetime | str | None = None,
        similarity: float | None = None,
    ) -> None:
        wt = (
            _utc_iso(wall_time_utc)
            if isinstance(wall_time_utc, datetime)
            else (wall_time_utc or _utc_iso())
        )
        self._aliases_buf.append(
            {
                "raw_track_id": int(raw_track_id),
                "canonical_track_id": int(canonical_track_id),
                "valid_from_frame": int(valid_from_frame),
                "timestamp_s": round(float(timestamp_s), 4),
                "wall_time_utc": wt,
                "similarity": None if similarity is None else round(float(similarity), 4),
            }
        )

    def append_retired_cards(self, cards: Sequence[dict[str, Any]]) -> None:
        self._cards_buf.extend(cards)

    def maybe_rotate(
        self,
        *,
        force: bool = False,
        health: dict[str, Any] | None = None,
        line_counts: dict[str, dict[str, int]] | None = None,
        zone_dwell_totals_s: dict[str, float] | None = None,
    ) -> bool:
        now = time.monotonic()
        has_data = bool(
            self._track_rows or self._events_buf or self._aliases_buf or self._cards_buf
        )
        due = (
            force
            or len(self._track_rows) >= self.roll_rows
            or (now - self._seg_start_mono) >= self.roll_seconds
        )
        if not due:
            return False
        if not has_data:
            # A camera with nobody in view writes no segment, but its watermark still advances.
            if self._complete_through != self.closed_through_utc:
                self._seg_start_mono = now
                self.closed_through_utc = self._complete_through
                self.write_manifest(
                    live=not self._closed,
                    health=health,
                    line_counts=line_counts,
                    zone_dwell_totals_s=zone_dwell_totals_s,
                )
            return False
        self._flush_segment(
            health=health,
            line_counts=line_counts,
            zone_dwell_totals_s=zone_dwell_totals_s,
            live=not self._closed,
        )
        return True

    def _collect_evictions(self, ring: deque[str], kind: str) -> list[Path]:
        if self.max_segments is None:
            return []
        evicted: list[Path] = []
        while len(ring) > self.max_segments:
            rel = ring.popleft()
            span = self._segment_times.pop(rel, None)
            if span is not None:
                latest = _wall_range([self._deleted_through.get(kind), span[1]])
                assert latest is not None
                self._deleted_through[kind] = latest[1]
            evicted.append(self.out_dir / rel)
        return evicted

    def _close_segment_file(self, ring: deque[str], rel: str, rows: list[dict[str, Any]]) -> None:
        ring.append(rel)
        span = _wall_range(r.get("wall_time_utc") for r in rows)
        if span is not None:
            self._segment_times[rel] = span

    def _flush_segment(
        self,
        *,
        health: dict[str, Any] | None = None,
        line_counts: dict[str, dict[str, int]] | None = None,
        zone_dwell_totals_s: dict[str, float] | None = None,
        live: bool = True,
    ) -> None:
        self._seg_seq += 1
        seq = self._seg_seq
        self._seg_start_mono = time.monotonic()
        to_unlink: list[Path] = []

        if self._track_rows:
            rows, self._track_rows = self._track_rows, []
            final_pq = self.segments_dir / f"{self.table_prefix}_{seq:06d}.parquet"
            tmp_pq = self.segments_dir / f".{final_pq.name}.tmp.{os.getpid()}"
            table = pa.Table.from_pylist(rows, schema=self.schema)
            with pq.ParquetWriter(tmp_pq, self.schema, compression="snappy") as writer:
                writer.write_table(table)
            tmp_pq.replace(final_pq)
            self._close_segment_file(self._closed_tracks, f"segments/{final_pq.name}", rows)
            to_unlink.extend(self._collect_evictions(self._closed_tracks, self.table_prefix))
            self.total_rows_written += len(rows)

        if self._events_buf:
            evs, self._events_buf = self._events_buf, []
            final_ev = self.segments_dir / f"events_{seq:06d}.jsonl"
            _atomic_write_text(final_ev, "".join(json.dumps(e) + "\n" for e in evs))
            self._close_segment_file(self._closed_events, f"segments/{final_ev.name}", evs)
            to_unlink.extend(self._collect_evictions(self._closed_events, "events"))

        if self._aliases_buf:
            aliases, self._aliases_buf = self._aliases_buf, []
            final_al = self.segments_dir / f"id_aliases_{seq:06d}.jsonl"
            _atomic_write_text(final_al, "".join(json.dumps(a) + "\n" for a in aliases))
            self._close_segment_file(self._closed_aliases, f"segments/{final_al.name}", aliases)
            to_unlink.extend(self._collect_evictions(self._closed_aliases, "id_aliases"))

        if self._cards_buf:
            cards, self._cards_buf = self._cards_buf, []
            final_cd = self.segments_dir / f"cards_{seq:06d}.jsonl"
            _atomic_write_text(final_cd, "".join(json.dumps(c) + "\n" for c in cards))
            self._closed_cards.append(f"segments/{final_cd.name}")
            to_unlink.extend(self._collect_evictions(self._closed_cards, "cards"))

        if {self.table_prefix, "events"} <= self._deleted_through.keys():
            # Coverage starts after these times anyway, so older gaps no longer matter.
            kept_from = min(
                datetime.fromisoformat(self._deleted_through[kind].replace("Z", "+00:00"))
                for kind in (self.table_prefix, "events")
            )
            for gaps in (self._gaps, *self._camera_gaps.values()):
                gaps[:] = [
                    g for g in gaps
                    if datetime.fromisoformat(g[1].replace("Z", "+00:00")) > kept_from
                ]

        self.segments_rotated += 1
        self.closed_through_utc = self._complete_through
        # Publish the updated manifest BEFORE unlinking evicted segments so live readers never race.
        self.write_manifest(
            live=live,
            health=health,
            line_counts=line_counts,
            zone_dwell_totals_s=zone_dwell_totals_s,
        )
        for old_path in to_unlink:
            old_path.unlink(missing_ok=True)

    def write_manifest(
        self,
        *,
        live: bool,
        health: dict[str, Any] | None = None,
        line_counts: dict[str, dict[str, int]] | None = None,
        zone_dwell_totals_s: dict[str, float] | None = None,
    ) -> Path:
        payload: dict[str, Any] = {
            "schema": MANIFEST_SCHEMA,
            "mode": self.mode,
            "live": bool(live),
            "source": self.source,
            "anonymize_mode": self.anonymize_mode,
            "start_wall_time_utc": self._start_utc,
            "updated_wall_time_utc": _utc_iso(),
            "total_rows_written": self.total_rows_written,
            "segments_rotated": self.segments_rotated,
            "closed_through_utc": (
                None if self.closed_through_utc is None else _utc_iso(self.closed_through_utc)
            ),
            "segments": {
                self.table_prefix: list(self._closed_tracks),
                "events": list(self._closed_events),
                "id_aliases": list(self._closed_aliases),
                "cards": list(self._closed_cards),
            },
            "segment_times": dict(self._segment_times),
            "deleted_through_utc": dict(self._deleted_through),
            "gaps_utc": list(self._gaps),
            **self._extra_manifest,
        }
        if self._camera_last:
            payload["camera_gaps_utc"] = self._camera_gaps
            payload["camera_last_frame_utc"] = {
                cid: None if last is None else _utc_iso(last)
                for cid, last in self._camera_last.items()
            }
        if health is not None:
            payload["health"] = health
        if line_counts is not None:
            payload["line_counts"] = line_counts
        if zone_dwell_totals_s is not None:
            payload["zone_dwell_totals_s"] = {
                k: round(float(v), 3) for k, v in zone_dwell_totals_s.items()
            }
        manifest_path = self.out_dir / "manifest.json"
        _atomic_write_text(manifest_path, json.dumps(payload, indent=2))
        return manifest_path

    def close(
        self,
        *,
        health: dict[str, Any] | None = None,
        line_counts: dict[str, dict[str, int]] | None = None,
        zone_dwell_totals_s: dict[str, float] | None = None,
    ) -> Path:
        if self._closed:
            return self.out_dir / "manifest.json"
        self._closed = True
        if self._track_rows or self._events_buf or self._aliases_buf or self._cards_buf:
            self._flush_segment(
                health=health,
                line_counts=line_counts,
                zone_dwell_totals_s=zone_dwell_totals_s,
                live=False,
            )
        self.closed_through_utc = self._complete_through
        return self.write_manifest(
            live=False,
            health=health,
            line_counts=line_counts,
            zone_dwell_totals_s=zone_dwell_totals_s,
        )


class LiveStatusWriter:
    """Rewrites ``<run>/status.json`` so agents can poll a running camera.

    Writes at most once per ``interval_s``, right away when ``online`` changes, and once more when
    the run ends. A ``running`` status whose ``updated_utc`` stops moving means the process died
    or hung.
    """

    def __init__(
        self,
        out_dir: str | Path,
        *,
        camera_id: str,
        start_wall_time_utc: str,
        interval_s: float = 1.0,
    ) -> None:
        self.path = Path(out_dir) / "status.json"
        self.camera_id = camera_id
        self.start_wall_time_utc = start_wall_time_utc
        self.interval_s = float(interval_s)
        self._last_write_mono: float | None = None
        self._last_online: bool | None = None

    def update(
        self,
        *,
        online: bool,
        last_frame_utc: datetime | None,
        frame_age_s: float | None,
        fps: float | None,
        in_view: dict[str, int] | None,
        line_totals: dict[str, dict[str, int]],
        closed_through_utc: datetime | None,
    ) -> None:
        now = time.monotonic()
        if (
            online == self._last_online
            and self._last_write_mono is not None
            and now - self._last_write_mono < self.interval_s
        ):
            return
        self._write(
            state="running",
            end_reason=None,
            online=online,
            last_frame_utc=last_frame_utc,
            frame_age_s=frame_age_s,
            fps=fps,
            in_view=in_view if online else None,
            line_totals=line_totals,
            closed_through_utc=closed_through_utc,
        )
        self._last_write_mono = now
        self._last_online = online

    def end(
        self,
        *,
        reason: str,
        last_frame_utc: datetime | None,
        line_totals: dict[str, dict[str, int]],
        closed_through_utc: datetime | None,
    ) -> None:
        self._write(
            state="ended",
            end_reason=reason,
            online=False,
            last_frame_utc=last_frame_utc,
            frame_age_s=None,
            fps=None,
            in_view=None,
            line_totals=line_totals,
            closed_through_utc=closed_through_utc,
        )

    def discard(self) -> None:
        """Remove ``status.json`` of a run that failed before its first frame."""
        self.path.unlink(missing_ok=True)

    def _write(
        self,
        *,
        state: str,
        end_reason: str | None,
        online: bool,
        last_frame_utc: datetime | None,
        frame_age_s: float | None,
        fps: float | None,
        in_view: dict[str, int] | None,
        line_totals: dict[str, dict[str, int]],
        closed_through_utc: datetime | None,
    ) -> None:
        payload = {
            "schema": STATUS_SCHEMA,
            "camera_id": self.camera_id,
            "start_wall_time_utc": self.start_wall_time_utc,
            "state": state,
            "end_reason": end_reason,
            "online": bool(online),
            "last_frame_utc": None if last_frame_utc is None else _utc_iso(last_frame_utc),
            "frame_age_s": None if frame_age_s is None else round(float(frame_age_s), 3),
            "fps": None if fps is None else round(float(fps), 2),
            "in_view": in_view,
            "line_totals": {k: dict(v) for k, v in line_totals.items()},
            "closed_through_utc": (
                None if closed_through_utc is None else _utc_iso(closed_through_utc)
            ),
            "updated_utc": _utc_iso(),
        }
        _atomic_write_text(self.path, json.dumps(payload, indent=2))


__all__ = [
    "CaptureFactory",
    "CaptureHandle",
    "LiveStatusWriter",
    "MANIFEST_SCHEMA",
    "OpenCvCaptureHandle",
    "RollingObservationWriter",
    "STATUS_SCHEMA",
    "STREAM_PARQUET_SCHEMA",
    "StreamFrame",
    "StreamHealth",
    "StreamSupervisor",
    "redact_source",
]
