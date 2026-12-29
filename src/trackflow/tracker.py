"""Pure NumPy/SciPy multi-object trackers with Kalman filtering & CMC.

This module holds ByteTrack, BoT-SORT, the track lifecycle shared by the SORT-style trackers in
:mod:`trackflow.ocsort` and :mod:`trackflow.boosttrack`, and :func:`create_tracker`.

``web/tracker.js`` is a direct port of :class:`ByteTracker` for the browser playground. Keep the
two in sync: ``tests/test_web_parity.py`` replays the same recorded detections through both and
requires identical IDs and boxes.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from dataclasses import fields as dataclass_fields
from typing import Any, Protocol

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from trackflow._accel import native_module
from trackflow.types import Detection, Track


class Tracker(Protocol):
    """A stateful per-source tracker. Return the observations for the current frame."""

    def update(
        self, detections: list[Detection], frame_bgr: np.ndarray | None = None
    ) -> list[Track]: ...


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between two [N, 4] and [M, 4] xyxy arrays (float64)."""
    native = native_module()
    if native is not None:
        return native.compute_iou_matrix(boxes_a, boxes_b)
    boxes_a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    boxes_b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    inter_w = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    inter_h = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = np.maximum(area_a + area_b - inter_area, 1e-6)
    return inter_area / union


def compute_ioa_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Fraction of each box in ``boxes_a`` covered by each box in ``boxes_b`` (intersection / area_a)."""
    native = native_module()
    if native is not None:
        return native.compute_ioa_matrix(boxes_a, boxes_b)
    boxes_a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    boxes_b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]
    inter_w = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    inter_h = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    area_a = np.maximum(np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1), 1e-6)
    return (inter_w * inter_h) / area_a


def _xyxy_to_xyah(bbox: tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    a = w / h
    return np.array([cx, cy, a, h], dtype=np.float64)


def _xyah_to_xyxy(xyah: np.ndarray) -> tuple[float, float, float, float]:
    cx, cy, a, h = (
        float(xyah[0]),
        float(xyah[1]),
        max(0.05, float(xyah[2])),
        max(1.0, float(xyah[3])),
    )
    w = a * h
    return (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)


class KalmanBoxFilter:
    """8-state constant-velocity Kalman filter for bounding boxes: [cx, cy, a, h, vx, vy, va, vh]."""

    def __init__(self, initial_bbox: tuple[float, float, float, float]) -> None:
        self._F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self._F[i, i + 4] = 1.0
        self._H = np.eye(4, 8, dtype=np.float64)

        self._std_pos = 1.0 / 20.0
        self._std_vel = 1.0 / 160.0

        meas = _xyxy_to_xyah(initial_bbox)
        self.mean = np.zeros(8, dtype=np.float64)
        self.mean[:4] = meas

        h = max(10.0, meas[3])
        std = np.array(
            [
                2 * self._std_pos * h,
                2 * self._std_pos * h,
                1e-2,
                2 * self._std_pos * h,
                10 * self._std_vel * h,
                10 * self._std_vel * h,
                1e-5,
                10 * self._std_vel * h,
            ],
            dtype=np.float64,
        )
        self.cov = np.diag(std**2)

    def predict(self) -> tuple[float, float, float, float]:
        h = max(10.0, float(self.mean[3]))
        std = np.array(
            [
                self._std_pos * h,
                self._std_pos * h,
                1e-2,
                self._std_pos * h,
                self._std_vel * h,
                self._std_vel * h,
                1e-5,
                self._std_vel * h,
            ],
            dtype=np.float64,
        )
        q = np.diag(std**2)
        self.mean = self._F @ self.mean
        if self.mean[3] < 1.0:
            self.mean[3] = 1.0
            self.mean[7] = 0.0
        self.cov = self._F @ self.cov @ self._F.T + q
        return _xyah_to_xyxy(self.mean[:4])

    def update(self, bbox: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        meas = _xyxy_to_xyah(bbox)
        h = max(10.0, float(self.mean[3]))
        r = np.diag(
            np.array(
                [self._std_pos * h, self._std_pos * h, 1e-1, self._std_pos * h], dtype=np.float64
            )
            ** 2
        )
        proj_mean = self._H @ self.mean
        proj_cov = self._H @ self.cov @ self._H.T + r
        kalman_gain = np.linalg.solve(proj_cov, self._H @ self.cov).T
        innovation = meas - proj_mean
        self.mean = self.mean + kalman_gain @ innovation
        self.cov = self.cov - kalman_gain @ proj_cov @ kalman_gain.T
        return _xyah_to_xyxy(self.mean[:4])

    def apply_camera_warp(self, warp_2x3: np.ndarray) -> None:
        """Apply a 2x3 affine camera motion transform to the predicted center & velocity."""
        rot_scale = warp_2x3[:2, :2]
        trans = warp_2x3[:2, 2]
        self.mean[:2] = rot_scale @ self.mean[:2] + trans
        self.mean[4:6] = rot_scale @ self.mean[4:6]


@dataclass
class _TrackState:
    uid: int  # internal handle, assigned at spawn
    kf: KalmanBoxFilter
    confidence: float
    class_id: int
    class_name: str
    start_frame: int
    track_id: int = 0  # public ID, assigned only once the track is confirmed
    is_activated: bool = False
    age: int = 1
    hits: int = 1
    time_since_update: int = 0
    state: str = "tracked"  # tracked | lost
    recovered_now: bool = False
    embedding: np.ndarray | None = field(default=None, repr=False)

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return _xyah_to_xyxy(self.kf.mean[:4])

    def update_embedding(self, emb: np.ndarray | None, alpha: float = 0.9) -> None:
        if emb is None:
            return
        norm = float(np.linalg.norm(emb))
        if norm <= 1e-6:
            return
        unit = emb / norm
        if self.embedding is None:
            self.embedding = unit
        else:
            blended = alpha * self.embedding + (1.0 - alpha) * unit
            bnorm = float(np.linalg.norm(blended))
            self.embedding = blended / max(bnorm, 1e-6)

    def to_track(self, *, coasting: bool = False) -> Track:
        return Track(
            track_id=self.track_id,
            bbox=self.bbox,
            confidence=self.confidence,
            class_id=self.class_id,
            class_name=self.class_name,
            age=self.age,
            hits=self.hits,
            recovered=self.recovered_now and not coasting,
            coasting=coasting,
        )


class SparseOpticalFlowCMC:
    """Sparse optical-flow camera motion estimate from background corners (BoT-SORT style).

    Corners are only taken from the background: ``exclude_boxes`` (the objects being tracked) and
    a thin frame border are masked out, so a crowd moving together can't pass for camera motion.
    The estimate falls back to "no camera motion" (``None``) when too few background corners
    survive, when RANSAC keeps too small a share of them, or when the warp is implausible for one
    frame step. ``drop_foreground_flow`` also discards corners whose flow lands inside this
    frame's ``exclude_boxes``.
    """

    def __init__(self, downscale: int = 2, *, drop_foreground_flow: bool = True) -> None:
        self.downscale = max(1, int(downscale))
        self.drop_foreground_flow = drop_foreground_flow
        self._prev_gray: np.ndarray | None = None
        self._prev_pts: np.ndarray | None = None

    def _background_mask(self, gray: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        h, w = gray.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        bh, bw = max(1, int(0.02 * h)), max(1, int(0.02 * w))
        mask[bh : h - bh, bw : w - bw] = 255
        if len(boxes):
            b = np.round(np.asarray(boxes, dtype=np.float64) / self.downscale).astype(np.int64)
            b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, w)
            b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, h)
            for x1, y1, x2, y2 in b.tolist():
                mask[y1:y2, x1:x2] = 0
        return mask

    def estimate(
        self, frame_bgr: np.ndarray | None, exclude_boxes: np.ndarray | None = None
    ) -> np.ndarray | None:
        """2x3 affine warp from the previous frame to ``frame_bgr``, or ``None``."""
        if frame_bgr is None:
            return None
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self.downscale > 1:
            h, w = gray.shape[:2]
            gray = cv2.resize(gray, (max(32, w // self.downscale), max(32, h // self.downscale)))
        mask = self._background_mask(
            gray, np.zeros((0, 4)) if exclude_boxes is None else exclude_boxes
        )
        has_bg = cv2.countNonZero(mask) >= 0.1 * mask.size
        pts = (
            cv2.goodFeaturesToTrack(
                gray, maxCorners=1000, qualityLevel=0.01, minDistance=1, blockSize=3, mask=mask
            )
            if has_bg
            else None
        )

        warp: np.ndarray | None = None
        if (
            has_bg
            and self._prev_gray is not None
            and self._prev_gray.shape == gray.shape
            and self._prev_pts is not None
            and len(self._prev_pts) >= 10
        ):
            curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray, gray, self._prev_pts, None
            )
            if curr_pts is not None and status is not None:
                valid = status.ravel() == 1
                p0, p1 = self._prev_pts[valid].reshape(-1, 2), curr_pts[valid].reshape(-1, 2)
                gh, gw = gray.shape[:2]
                if self.drop_foreground_flow:
                    x, y = np.rint(p1).astype(np.int64).T
                    inside = (x >= 0) & (x < gw) & (y >= 0) & (y < gh)
                    in_bg = inside & (mask[np.clip(y, 0, gh - 1), np.clip(x, 0, gw - 1)] > 0)
                    p0, p1 = p0[in_bg], p1[in_bg]
                if len(p0) >= 10:
                    mat, inliers = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC)
                    if mat is not None and inliers is not None:
                        warp = self._checked(
                            mat.astype(np.float64), inliers.sum() / len(p0), gh, gw
                        )

        self._prev_gray = gray
        self._prev_pts = pts
        return warp

    def _checked(self, mat: np.ndarray, inlier_ratio: float, h: int, w: int) -> np.ndarray | None:
        if not np.isfinite(mat).all() or inlier_ratio < 0.5:
            return None
        scale = float(np.sqrt(abs(np.linalg.det(mat[:, :2]))))
        if not 0.9 <= scale <= 1.1 or np.abs(mat[:, 2]).max() > 0.15 * max(h, w):
            return None
        mat[:2, 2] *= float(self.downscale)
        return mat


def compute_hmiou_matrix(
    boxes_a: np.ndarray, boxes_b: np.ndarray, iou: np.ndarray | None = None
) -> np.ndarray:
    """Height-modulated IoU (Hybrid-SORT): ``iou * (0.75 + 0.25 * vertical IoU)``.

    The vertical overlap separates people who cross at different depths in the image. ``iou``
    defaults to the plain IoU of the boxes; pass a soft or buffered IoU of the same pairs to
    modulate that instead.
    """
    native = native_module()
    if native is not None:
        return native.compute_hmiou_matrix(boxes_a, boxes_b, iou)
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if iou is None:
        iou = compute_iou_matrix(a, b)
    inter = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    union = np.maximum(a[:, None, 3], b[None, :, 3]) - np.minimum(a[:, None, 1], b[None, :, 1])
    return iou * (0.75 + 0.25 * np.maximum(inter, 0.0) / np.maximum(union, 1e-6))


def _linear_assignment(
    cost_matrix: np.ndarray,
    max_cost: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    native = native_module()
    if native is not None:
        return native.linear_assignment(cost_matrix, float(max_cost))
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))

    # Cost-limited linear assignment. Each row can take a dummy at the cutoff; a
    # marginal pairing need not displace a strong one just to fill the matrix.
    transpose = n_rows > n_cols
    cost = cost_matrix.T if transpose else cost_matrix
    dummy = np.full((cost.shape[0], cost.shape[0]), np.nextafter(max_cost, np.inf))
    rows, cols = linear_sum_assignment(np.column_stack((cost, dummy)))
    matches: list[tuple[int, int]] = []
    matched_rows: set[int] = set()
    matched_cols: set[int] = set()

    for row, col in zip(rows.tolist(), cols.tolist(), strict=True):
        if col >= cost.shape[1]:
            continue
        r, c = (col, row) if transpose else (row, col)
        if cost_matrix[r, c] <= max_cost:
            matches.append((r, c))
            matched_rows.add(r)
            matched_cols.add(c)

    unmatched_rows = [r for r in range(n_rows) if r not in matched_rows]
    unmatched_cols = [c for c in range(n_cols) if c not in matched_cols]
    return matches, unmatched_rows, unmatched_cols


def _boxes(items: list[Any]) -> np.ndarray:
    return np.array([it.bbox for it in items], dtype=np.float64).reshape(-1, 4)


def _expand_boxes(boxes: np.ndarray, scale: float) -> np.ndarray:
    """Grow each xyxy box by ``scale`` x its width/height on every side (buffered IoU)."""
    if scale <= 0.0:
        return boxes
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    return np.stack(
        [
            boxes[:, 0] - scale * w,
            boxes[:, 1] - scale * h,
            boxes[:, 2] + scale * w,
            boxes[:, 3] + scale * h,
        ],
        axis=1,
    )


def _switch_event(
    new_id: int, box: tuple[float, float, float, float], recently_lost: list[tuple[int, Any]]
) -> dict[str, Any] | None:
    """Flag a possible ID switch when a new ID appears where another ID was just lost."""
    if not recently_lost:
        return None
    ious = compute_iou_matrix(np.array([box]), np.array([b for _, b in recently_lost]))[0]
    j = int(np.argmax(ious))
    if float(ious[j]) < 0.25:
        return None
    return {
        "type": "possible_id_switch",
        "new_track_id": new_id,
        "previous_track_id": recently_lost[j][0],
        "iou": round(float(ious[j]), 3),
    }


def iou_buffer_for_interval(dt_s: float) -> float:
    """Buffered-IoU scale for a given time between processed frames.

    Pedestrians move a roughly fixed fraction of their own size per second, so when frames are
    processed far apart (``--skip``, or a slow WASM browser at 2-4 FPS) consecutive boxes of the
    same person stop overlapping and plain IoU fragments IDs. Growing the boxes before computing
    IoU (C-BIoU, Yang et al. WACV 2023) restores the overlap. Calibrated on vtest.avi: no buffer at
    <= 0.1 s (it only adds swaps there), 0.3 at 0.3 s, capped at 0.5.
    """
    return float(min(0.5, max(0.0, 1.5 * (dt_s - 0.1))))


class _NativeKfView:
    __slots__ = ("mean",)

    def __init__(self, mean: list[float]) -> None:
        self.mean = np.asarray(mean, dtype=np.float64)


class _NativeTrackView:
    __slots__ = ("track_id", "kf", "state", "time_since_update", "class_id")

    def __init__(
        self, track_id: int, mean: list[float], is_lost: bool, tsu: int, class_id: int
    ) -> None:
        self.track_id = track_id
        self.kf = _NativeKfView(mean)
        self.state = "lost" if is_lost else "tracked"
        self.time_since_update = tsu
        self.class_id = class_id


class ByteTracker:
    """ByteTrack multi-object tracker (Zhang et al., ECCV 2022) with diagnostic event reporting.

    Follows the reference association order:

    1. confirmed + lost tracks  <->  high-score detections (IoU, optionally buffered)
    2. remaining tracked tracks <->  low-score detections (IoU)
    3. unconfirmed tracks       <->  remaining high-score detections (IoU, optionally buffered);
       unmatched ones are dropped
    4. new *unconfirmed* tracks from leftover high-score detections. A track only gets a public
       ID (and is only output) once a second detection confirms it, so one-frame false positives
       never show up as IDs. Detections mostly covered by a track already updated this frame
       (``spawn_overlap_thresh``, intersection over detection area) don't start new tracks, which
       stops partial-body duplicate boxes from spawning ghost IDs.
    5. tracked/lost tracks overlapping by IoU > ``duplicate_iou`` are de-duplicated (older wins).
    """

    name: str = "bytetrack"
    # Minimum detection confidence for which the pipeline computes person Re-ID embeddings;
    # None when the tracker doesn't use appearance.
    embedding_min_confidence: float | None = None

    def __init__(
        self,
        *,
        track_high_thresh: float = 0.5,
        track_low_thresh: float = 0.15,
        new_track_thresh: float = 0.55,
        match_thresh: float = 0.8,
        second_match_thresh: float = 0.5,
        unconfirmed_match_thresh: float = 0.7,
        track_buffer: int = 30,
        spawn_overlap_thresh: float = 0.8,
        duplicate_iou: float = 0.85,
        iou_buffer: float = 0.0,
    ) -> None:
        self.track_high_thresh = float(track_high_thresh)
        self.track_low_thresh = float(track_low_thresh)
        self.new_track_thresh = float(new_track_thresh)
        self.match_thresh = float(match_thresh)
        self.second_match_thresh = float(second_match_thresh)
        self.unconfirmed_match_thresh = float(unconfirmed_match_thresh)
        self.track_buffer = int(track_buffer)
        self.spawn_overlap_thresh = float(spawn_overlap_thresh)
        self.duplicate_iou = float(duplicate_iou)
        # Buffered IoU for high-score association (see iou_buffer_for_interval); may be changed
        # between updates when the processing rate changes.
        self.iou_buffer = float(iou_buffer)

        self._next_id = 1
        self._next_uid = 1
        self._frame_id = 0
        self._py_tracks: list[_TrackState] = []
        self.last_events: list[dict[str, Any]] = []
        self._native: Any = None
        if type(self) is ByteTracker:
            native = native_module()
            if native is not None:
                self._native = native.NativeByteBotTracker(
                    False,
                    self.track_high_thresh,
                    self.track_low_thresh,
                    self.new_track_thresh,
                    self.match_thresh,
                    self.second_match_thresh,
                    self.unconfirmed_match_thresh,
                    self.track_buffer,
                    self.spawn_overlap_thresh,
                    self.duplicate_iou,
                )

    @property
    def _tracks(self) -> list[Any]:
        if self._native is not None:
            return [_NativeTrackView(*row) for row in self._native.track_means()]
        return self._py_tracks

    @_tracks.setter
    def _tracks(self, value: list[_TrackState]) -> None:
        self._py_tracks = value

    def reset(self) -> None:
        self._next_id = 1
        self._next_uid = 1
        self._frame_id = 0
        self._py_tracks.clear()
        self.last_events = []
        if self._native is not None:
            self._native.reset()

    def _compute_first_stage_cost(
        self,
        pool: list[_TrackState],
        dets: list[Detection],
    ) -> np.ndarray:
        return 1.0 - compute_iou_matrix(
            _expand_boxes(_boxes(pool), self.iou_buffer),
            _expand_boxes(_boxes(dets), self.iou_buffer),
        )

    def _apply_cmc(self, frame_bgr: np.ndarray | None) -> None:
        """No-op in ByteTrack; overridden by BoT-SORT."""
        _ = frame_bgr

    def _associate(
        self,
        tracks: list[_TrackState],
        dets: list[Detection],
        max_cost: float,
        *,
        low: bool = False,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        if low:
            cost = 1.0 - compute_iou_matrix(_boxes(tracks), _boxes(dets))
        else:
            cost = self._compute_first_stage_cost(tracks, dets)
        different_class = np.not_equal.outer(
            [t.class_id for t in tracks], [d.class_id for d in dets]
        )
        cost[different_class] = np.inf
        return _linear_assignment(cost, max_cost)

    def _activate(self, tr: _TrackState, events: list[dict[str, Any]]) -> None:
        tr.is_activated = True
        tr.track_id = self._next_id
        self._next_id += 1
        events.append({"type": "track_started", "track_id": tr.track_id})
        switch = _switch_event(
            tr.track_id,
            tr.bbox,
            [
                (t.track_id, t.bbox)
                for t in self._tracks
                if t.state == "lost"
                and t.class_id == tr.class_id
                and t.is_activated
                and t.time_since_update <= 5
            ],
        )
        if switch is not None:
            events.append(switch)

    @staticmethod
    def _apply_detection(tr: _TrackState, det: Detection, *, update_class: bool) -> None:
        tr.kf.update(det.bbox)
        tr.confidence = det.confidence
        if update_class:
            tr.class_id = det.class_id
            tr.class_name = det.class_name
        tr.hits += 1
        tr.time_since_update = 0
        tr.update_embedding(det.embedding)

    def update(
        self,
        detections: list[Detection],
        frame_bgr: np.ndarray | None = None,
    ) -> list[Track]:
        """Advance the tracker by one frame and return the confirmed tracks observed this frame."""
        if self._native is not None:
            outputs, events = self._native.update(detections, self.iou_buffer, None)
            self.last_events = events
            return outputs
        self._frame_id += 1
        events: list[dict[str, Any]] = []

        # 1. Predict every track (lost tracks keep position velocity but stop growing/shrinking).
        for t in self._tracks:
            t.recovered_now = False
            if t.state != "tracked":
                t.kf.mean[7] = 0.0
            t.kf.predict()
            t.age += 1
            t.time_since_update += 1

        # Optional camera motion compensation (active in BoT-SORT)
        self._apply_cmc(frame_bgr)

        high_dets = [d for d in detections if d.confidence >= self.track_high_thresh]
        low_dets = [
            d for d in detections if self.track_low_thresh <= d.confidence < self.track_high_thresh
        ]

        confirmed = [t for t in self._tracks if t.is_activated and t.state == "tracked"]
        lost = [t for t in self._tracks if t.state == "lost"]
        unconfirmed = [t for t in self._tracks if not t.is_activated]
        pool = confirmed + lost
        updated: set[int] = set()

        # 2. First association: confirmed + lost tracks with high-score detections.
        matches, u_pool, u_high = self._associate(pool, high_dets, self.match_thresh)
        for ti, di in matches:
            tr = pool[ti]
            if tr.state == "lost":
                tr.recovered_now = True
                events.append({"type": "track_recovered", "track_id": tr.track_id})
            tr.state = "tracked"
            self._apply_detection(tr, high_dets[di], update_class=True)
            updated.add(tr.uid)

        # 3. Second association: remaining *tracked* tracks with low-score detections (IoU only).
        rem_tracked = [pool[i] for i in u_pool if pool[i].state == "tracked"]
        if rem_tracked and low_dets:
            low_matches, _, _ = self._associate(
                rem_tracked, low_dets, self.second_match_thresh, low=True
            )
            for ti, di in low_matches:
                self._apply_detection(rem_tracked[ti], low_dets[di], update_class=False)
                updated.add(rem_tracked[ti].uid)

        # 4. Unconfirmed tracks with the high-score detections left over from stage 1.
        rem_high = [high_dets[i] for i in u_high]
        un_matches, _, u_rem = self._associate(unconfirmed, rem_high, self.unconfirmed_match_thresh)
        for ti, di in un_matches:
            tr = unconfirmed[ti]
            self._apply_detection(tr, rem_high[di], update_class=True)
            updated.add(tr.uid)
            self._activate(tr, events)

        # 5. Lost-state transitions, expiry, and removal of unconfirmed tracks that missed.
        surviving: list[_TrackState] = []
        for tr in self._tracks:
            if tr.uid in updated:
                surviving.append(tr)
                continue
            if not tr.is_activated:
                continue  # unconfirmed and unmatched -> removed
            if tr.state == "tracked":
                tr.state = "lost"
                events.append({"type": "track_lost", "track_id": tr.track_id})
            if tr.time_since_update <= self.track_buffer:
                surviving.append(tr)
            else:
                events.append({"type": "track_ended", "track_id": tr.track_id})
        self._tracks = surviving

        # 6. Spawn new (unconfirmed) tracks from leftover high-score detections.
        occupied: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)
        for t in self._tracks:
            if t.uid in updated:
                occupied[t.class_id].append(t.bbox)
        leftovers = sorted((rem_high[i] for i in u_rem), key=lambda d: d.confidence, reverse=True)
        for det in leftovers:
            if det.confidence < self.new_track_thresh:
                continue
            same_class = occupied[det.class_id]
            if same_class and (
                float(compute_ioa_matrix(_boxes([det]), np.array(same_class)).max())
                >= self.spawn_overlap_thresh
            ):
                continue
            tr = _TrackState(
                uid=self._next_uid,
                kf=KalmanBoxFilter(det.bbox),
                confidence=det.confidence,
                class_id=det.class_id,
                class_name=det.class_name,
                start_frame=self._frame_id,
            )
            self._next_uid += 1
            tr.update_embedding(det.embedding)
            self._tracks.append(tr)
            updated.add(tr.uid)
            same_class.append(tr.bbox)
            if self._frame_id == 1:
                self._activate(tr, events)

        # 7. Remove tracked/lost duplicates (the longer-lived track wins).
        self._remove_duplicates()

        self.last_events = events
        outputs = [t.to_track() for t in self._tracks if t.is_activated and t.uid in updated]
        outputs.sort(key=lambda t: t.track_id)
        return outputs

    def _remove_duplicates(self) -> None:
        tracked = [t for t in self._tracks if t.state == "tracked"]
        lost = [t for t in self._tracks if t.state == "lost"]
        if not tracked or not lost:
            return
        iou = compute_iou_matrix(_boxes(tracked), _boxes(lost))
        drop: set[int] = set()
        for p, q in zip(*np.where(iou > self.duplicate_iou), strict=False):
            a, b = tracked[int(p)], lost[int(q)]
            if a.class_id != b.class_id:
                continue
            # Never delete an already-confirmed active track that matched this frame; only drop
            # the overlapping lost track, or a newly-spawned unconfirmed duplicate under an older one.
            if a.is_activated or (self._frame_id - a.start_frame) > (self._frame_id - b.start_frame):
                drop.add(b.uid)
            else:
                drop.add(a.uid)
        if drop:
            self._tracks = [t for t in self._tracks if t.uid not in drop]

    def coasting_tracks(self, max_frames: int = 3) -> list[Track]:
        """Confirmed tracks missed for at most ``max_frames`` frames, at their predicted position.

        Useful for display and anonymization so boxes don't blink when the detector misses a
        frame. These are predictions, not observations; they are never written to exports.
        """
        if self._native is not None:
            return self._native.coasting_tracks(max_frames)
        out = [
            t.to_track(coasting=True)
            for t in self._tracks
            if t.is_activated and t.state == "lost" and t.time_since_update <= max_frames
        ]
        out.sort(key=lambda t: t.track_id)
        return out


def _xyxy_to_xywh(bbox: tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    return np.array([x1 + 0.5 * w, y1 + 0.5 * h, w, h], dtype=np.float64)


def _xywh_to_xyxy(xywh: np.ndarray) -> tuple[float, float, float, float]:
    cx, cy = float(xywh[0]), float(xywh[1])
    w, h = max(1.0, float(xywh[2])), max(1.0, float(xywh[3]))
    return (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)


class XywhKalmanFilter:
    """Constant-velocity Kalman filter on ``[cx, cy, w, h, vx, vy, vw, vh]`` (BoT-SORT state).

    Tracking width directly (instead of aspect ratio) and scaling every noise term by the box's
    own size gives tighter boxes for people whose silhouette changes quickly. Each measurement's
    noise shrinks with detector confidence (NSA Kalman), floored at ``min_nsa``, so a confident
    detection pulls the state harder than a marginal one.

    By default x terms scale with the width and y terms with the height. ``height_scaled`` scales
    both position terms by the height and the width terms by ``max(w, 0.35 h)``, with a 10 px
    floor, which keeps thin or partly visible boxes from being trusted too much (BoostTrack++).
    """

    _std_pos = 1.0 / 20.0
    _std_vel = 1.0 / 160.0

    def __init__(
        self,
        initial_bbox: tuple[float, float, float, float],
        *,
        height_scaled: bool = False,
        min_nsa: float = 0.0,
    ) -> None:
        self.height_scaled = height_scaled
        self.min_nsa = float(min_nsa)
        self.mean = np.zeros(8, dtype=np.float64)
        self.mean[:4] = _xyxy_to_xywh(initial_bbox)
        s = self._size_scales()
        self.cov = np.diag(
            np.square(np.concatenate([2 * self._std_pos * s, 10 * self._std_vel * s]))
        )

    @property
    def box(self) -> tuple[float, float, float, float]:
        return _xywh_to_xyxy(self.mean[:4])

    def _size_scales(self) -> np.ndarray:
        w = max(1.0, float(self.mean[2]))
        h = max(1.0, float(self.mean[3]))
        if self.height_scaled:
            h = max(10.0, h)
            return np.array([h, h, max(10.0, w, 0.35 * h), h])
        return np.array([w, h, w, h])

    def measurement_var(self) -> np.ndarray:
        """Diagonal measurement variance before the NSA confidence factor."""
        return np.square(self._std_pos * self._size_scales())

    def predict(self) -> None:
        w = max(1.0, float(self.mean[2]))
        h = max(1.0, float(self.mean[3]))
        if self.height_scaled:
            h = max(10.0, h)
            s0 = s1 = s3 = h
            s2 = max(10.0, w, 0.35 * h)
        else:
            s0 = s2 = w
            s1 = s3 = h
        sp2 = self._std_pos * self._std_pos
        sv2 = self._std_vel * self._std_vel
        m = self.mean
        m[:4] += m[4:]
        if m[2] < 1.0:
            m[2] = 1.0
            m[6] = 0.0
        if m[3] < 1.0:
            m[3] = 1.0
            m[7] = 0.0
        # F @ P @ F.T for the constant-velocity F = [[I, I], [0, I]], written out blockwise.
        c = self.cov
        pp, pv, vv = c[:4, :4], c[:4, 4:], c[4:, 4:]
        new_pv = pv + vv
        c[:4, :4] = pp + pv + pv.T + vv
        c[:4, 4:] = new_pv
        c[4:, :4] = new_pv.T
        c[0, 0] += sp2 * s0 * s0
        c[1, 1] += sp2 * s1 * s1
        c[2, 2] += sp2 * s2 * s2
        c[3, 3] += sp2 * s3 * s3
        c[4, 4] += sv2 * s0 * s0
        c[5, 5] += sv2 * s1 * s1
        c[6, 6] += sv2 * s2 * s2
        c[7, 7] += sv2 * s3 * s3

    def update(self, bbox: tuple[float, float, float, float], confidence: float = 1.0) -> None:
        r = self.measurement_var() * max(self.min_nsa, 1e-4, 1.0 - float(confidence))
        s = self.cov[:4, :4].copy()
        s[0, 0] += r[0]
        s[1, 1] += r[1]
        s[2, 2] += r[2]
        s[3, 3] += r[3]
        gain = np.linalg.solve(s, self.cov[:, :4].T).T
        x1, y1, x2, y2 = bbox
        w = max(x2 - x1, 1e-3)
        h = max(y2 - y1, 1e-3)
        m = self.mean
        innov = np.array(
            [x1 + 0.5 * w - m[0], y1 + 0.5 * h - m[1], w - m[2], h - m[3]], dtype=np.float64
        )
        self.mean = m + gain @ innov
        self.cov = self.cov - gain @ s @ gain.T
        if self.mean[2] < 1.0:
            self.mean[2] = 1.0
        if self.mean[3] < 1.0:
            self.mean[3] = 1.0

    def apply_camera_warp(self, warp_2x3: np.ndarray) -> None:
        """Move the state into the current frame: rotate/translate the center, rotate the
        velocity, scale the box size by the warp's zoom, and transform the covariance alike."""
        rot = warp_2x3[:2, :2]
        det = float(rot[0, 0] * rot[1, 1] - rot[0, 1] * rot[1, 0])
        scale = math.sqrt(abs(det))
        m = self.mean
        m[0:2] = rot @ m[0:2] + warp_2x3[:2, 2]
        m[2:4] *= scale
        m[4:6] = rot @ m[4:6]
        m[6:8] *= scale
        # Block-diagonal T = diag(rot, scale*I, rot, scale*I): compute T @ P @ T.T in two passes.
        c = self.cov
        tmp = np.empty_like(c)
        tmp[0:2] = rot @ c[0:2]
        tmp[2:4] = scale * c[2:4]
        tmp[4:6] = rot @ c[4:6]
        tmp[6:8] = scale * c[6:8]
        rot_t = rot.T
        c[:, 0:2] = tmp[:, 0:2] @ rot_t
        c[:, 2:4] = tmp[:, 2:4] * scale
        c[:, 4:6] = tmp[:, 4:6] @ rot_t
        c[:, 6:8] = tmp[:, 6:8] * scale


@dataclass
class _BotSortTrackState(_TrackState):
    kf: Any  # XywhKalmanFilter

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return _xywh_to_xyxy(self.kf.mean[:4])


class BotSortTracker(ByteTracker):
    """BoT-SORT tracker: ByteTrack + camera motion compensation + appearance Re-ID fusion.

    Differs from :class:`ByteTracker` in three ways:

    - a Kalman filter on ``[cx, cy, w, h]`` with confidence-scaled measurement noise (see
      :class:`XywhKalmanFilter`);
    - camera motion estimated from background corners only (see :class:`SparseOpticalFlowCMC`),
      warping each track's position, size, velocity and covariance into the current frame;
    - optional appearance fusion with person Re-ID embeddings.

    Appearance only helps when embeddings come from a person Re-ID model (``--reid osnet``);
    CLIP/SigLIP image embeddings barely separate different people and must not be used here.
    """

    name: str = "botsort"

    def __init__(
        self,
        *,
        track_high_thresh: float = 0.5,
        track_low_thresh: float = 0.15,
        new_track_thresh: float = 0.55,
        match_thresh: float = 0.8,
        second_match_thresh: float = 0.5,
        unconfirmed_match_thresh: float = 0.7,
        track_buffer: int = 45,
        spawn_overlap_thresh: float = 0.8,
        iou_buffer: float = 0.0,
        use_cmc: bool = True,
        proximity_thresh: float = 0.5,
        appearance_thresh: float = 0.25,
    ) -> None:
        super().__init__(
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh,
            match_thresh=match_thresh,
            second_match_thresh=second_match_thresh,
            unconfirmed_match_thresh=unconfirmed_match_thresh,
            track_buffer=track_buffer,
            spawn_overlap_thresh=spawn_overlap_thresh,
            iou_buffer=iou_buffer,
        )
        self.use_cmc = use_cmc
        self.proximity_thresh = float(proximity_thresh)
        self.appearance_thresh = float(appearance_thresh)
        self._cmc = SparseOpticalFlowCMC(drop_foreground_flow=False) if use_cmc else None
        self.last_cmc_warp: np.ndarray | None = None
        self._frame_boxes = np.zeros((0, 4), dtype=np.float64)
        # Appearance is fused into the first association, which only sees high-score detections.
        self.embedding_min_confidence = self.track_high_thresh
        if type(self) is BotSortTracker:
            native = native_module()
            if native is not None:
                self._native = native.NativeByteBotTracker(
                    True,
                    self.track_high_thresh,
                    self.track_low_thresh,
                    self.new_track_thresh,
                    self.match_thresh,
                    self.second_match_thresh,
                    self.unconfirmed_match_thresh,
                    self.track_buffer,
                    self.spawn_overlap_thresh,
                    self.duplicate_iou,
                    self.proximity_thresh,
                    self.appearance_thresh,
                )

    def reset(self) -> None:
        super().reset()
        self.last_cmc_warp = None
        if self.use_cmc:
            self._cmc = SparseOpticalFlowCMC(drop_foreground_flow=False)

    def update(
        self,
        detections: list[Detection],
        frame_bgr: np.ndarray | None = None,
    ) -> list[Track]:
        if self._native is not None:
            self.last_cmc_warp = None
            warp: np.ndarray | None = None
            if self._cmc is not None:
                if frame_bgr is None:
                    self._cmc = SparseOpticalFlowCMC(drop_foreground_flow=False)
                else:
                    warp = self._cmc.estimate(frame_bgr, _boxes(detections))
                    self.last_cmc_warp = warp
            outputs, events = self._native.update(detections, self.iou_buffer, warp)
            self.last_events = events
            return outputs
        self._frame_boxes = _boxes(detections)
        # ByteTracker zeros mean[7] (vh) for lost tracks; XywhKalmanFilter also tracks width rate
        # in mean[6]. Keep it across brief occlusions, then zero it to prevent long-gap ballooning.
        for tr in self._tracks:
            if (
                tr.state != "tracked"
                and tr.time_since_update > 5
                and isinstance(tr, _BotSortTrackState)
            ):
                tr.kf.mean[6] = 0.0
        outputs = super().update(detections, frame_bgr)
        # ByteTracker spawns tracks with its own [cx, cy, a, h] filter; switch new ones to the
        # BoT-SORT filter. Both start at the detection box, so this frame's outputs are unchanged.
        for i, tr in enumerate(self._tracks):
            if not isinstance(tr, _BotSortTrackState):
                state = {f.name: getattr(tr, f.name) for f in dataclass_fields(tr)}
                state["kf"] = XywhKalmanFilter(tr.bbox)
                self._tracks[i] = _BotSortTrackState(**state)
        return outputs

    @staticmethod
    def _apply_detection(tr: _TrackState, det: Detection, *, update_class: bool) -> None:
        tr.kf.update(det.bbox, det.confidence)
        tr.confidence = det.confidence
        if update_class:
            tr.class_id = det.class_id
            tr.class_name = det.class_name
        tr.hits += 1
        tr.time_since_update = 0
        tr.update_embedding(det.embedding)

    def _apply_cmc(self, frame_bgr: np.ndarray | None) -> None:
        self.last_cmc_warp = None
        if self._cmc is None:
            return
        if frame_bgr is None:
            self._cmc = SparseOpticalFlowCMC(drop_foreground_flow=False)
            return
        # Estimate on every frame (even with no tracks) so the reference frame never goes stale.
        warp = self._cmc.estimate(frame_bgr, self._frame_boxes)
        self.last_cmc_warp = warp
        if warp is None:
            return
        for tr in self._tracks:
            tr.kf.apply_camera_warp(warp)

    def _compute_first_stage_cost(
        self,
        pool: list[_TrackState],
        dets: list[Detection],
    ) -> np.ndarray:
        iou_dist = super()._compute_first_stage_cost(pool, dets)
        t_has = [t.embedding is not None for t in pool]
        d_has = [d.embedding is not None for d in dets]
        if not any(t_has) or not any(d_has):
            return iou_dist

        dim = next(t.embedding for t in pool if t.embedding is not None).shape[0]
        t_emb = np.zeros((len(pool), dim), dtype=np.float64)
        d_emb = np.zeros((len(dets), dim), dtype=np.float64)
        for i, t in enumerate(pool):
            if t.embedding is not None:
                t_emb[i] = t.embedding
        for j, d in enumerate(dets):
            if d.embedding is not None:
                n = float(np.linalg.norm(d.embedding))
                if n > 1e-6:
                    d_emb[j] = d.embedding / n

        # Reference BoT-SORT fusion: cosine distance / 2, gated by appearance AND IoU proximity.
        emb_dist = np.clip(0.5 * (1.0 - t_emb @ d_emb.T), 0.0, 1.0)
        emb_dist[~np.array(t_has), :] = 1.0
        emb_dist[:, ~np.array(d_has)] = 1.0
        emb_dist[emb_dist > self.appearance_thresh] = 1.0
        emb_dist[iou_dist > self.proximity_thresh] = 1.0
        return np.minimum(iou_dist, emb_dist)


def _assign(
    similarity: np.ndarray, valid: np.ndarray
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Pair rows and columns to maximize total ``similarity`` over the ``valid`` pairs only."""
    cost = np.where(valid, -np.maximum(similarity, 0.0), np.inf)
    return _linear_assignment(cost, 0.0)


@dataclass(eq=False)
class _SortTrack:
    """One track of a SORT-style tracker.

    ``motion`` is the tracker's per-track model. It provides ``predict()`` and a ``box`` property
    with its current estimate, which is what coasting tracks report.
    """

    uid: int
    motion: Any
    class_id: int
    class_name: str
    confidence: float
    box: tuple[float, float, float, float]  # reported while the track is observed
    track_id: int = 0  # public ID, assigned on confirmation
    age: int = 0  # predictions since the spawn frame
    hits: int = 1  # matched detections, counting the one that spawned the track
    hit_streak: int = 0  # consecutive matched frames after the spawn frame
    time_since_update: int = 0
    reported: bool = False  # output this frame
    recovering: bool = False  # confirmed, missed, matched again, not yet reported again
    recovered_now: bool = False
    embedding: np.ndarray | None = field(default=None, repr=False)

    def to_track(self, *, coasting: bool = False) -> Track:
        return Track(
            track_id=self.track_id,
            bbox=self.motion.box if coasting else self.box,
            confidence=self.confidence,
            class_id=self.class_id,
            class_name=self.class_name,
            age=self.age + 1,
            hits=self.hits,
            recovered=self.recovered_now and not coasting,
            coasting=coasting,
        )

    def blend_embedding(self, emb: np.ndarray | None, alpha: float) -> None:
        """Exponential moving average of unit embeddings; ``alpha`` weights the old value."""
        if emb is None:
            return
        norm = float(np.linalg.norm(emb))
        if norm <= 1e-6:
            return
        unit = np.asarray(emb, dtype=np.float64) / norm
        if self.embedding is None:
            self.embedding = unit
            return
        blended = alpha * self.embedding + (1.0 - alpha) * unit
        self.embedding = blended / max(float(np.linalg.norm(blended)), 1e-6)


class _SortStyleTracker:
    """Track lifecycle shared by the SORT-style trackers (OC-SORT, BoostTrack).

    It follows SORT's conventions. Every track is predicted each frame. A track is reported on a
    frame when that frame ends a run of ``min_hits`` consecutive matched frames; the frame that
    spawned the track doesn't count. During the first ``min_hits`` frames, a match is enough. A
    track gets its public ID the first time it is reported. After a miss it is not reported
    again until it has a new run of ``min_hits`` matches, but :meth:`coasting_tracks` still
    returns it. A track is dropped after ``max_age`` frames without a match.
    """

    name: str = "sort"
    embedding_min_confidence: float | None = None

    def __init__(self, *, max_age: int, min_hits: int) -> None:
        if max_age < 1 or min_hits < 0:
            raise ValueError("max_age must be positive and min_hits nonnegative.")
        # Frames a lost track stays recoverable; Re-ID merging waits this long.
        self.track_buffer = int(max_age)
        self.min_hits = int(min_hits)
        self.reset()

    def reset(self) -> None:
        self._next_id = 1
        self._next_uid = 1
        self._frame_id = 0
        self._tracks: list[_SortTrack] = []
        self.last_events: list[dict[str, Any]] = []

    def _spawn(self, det: Detection, motion: Any) -> _SortTrack:
        tr = _SortTrack(
            uid=self._next_uid,
            motion=motion,
            class_id=det.class_id,
            class_name=det.class_name,
            confidence=det.confidence,
            box=det.bbox,
        )
        self._next_uid += 1
        self._tracks.append(tr)
        return tr

    def _predict(self) -> None:
        for tr in self._tracks:
            tr.recovered_now = False
            tr.reported = False
            tr.motion.predict()
            tr.age += 1
            if tr.time_since_update > 0:
                tr.hit_streak = 0
            tr.time_since_update += 1

    @staticmethod
    def _observe(
        tr: _SortTrack,
        det: Detection,
        box: tuple[float, float, float, float],
    ) -> None:
        """Record that ``tr`` matched ``det`` this frame and will report ``box``."""
        if tr.track_id and tr.time_since_update > 1:
            tr.recovering = True
        tr.time_since_update = 0
        tr.hits += 1
        tr.hit_streak += 1
        tr.confidence = det.confidence
        tr.box = box

    def _finish_frame(self, events: list[dict[str, Any]]) -> list[Track]:
        """Confirm, report, and expire tracks once this frame's matches are applied."""
        for tr in self._tracks:
            tr.reported = tr.time_since_update == 0 and (
                tr.hit_streak >= self.min_hits or self._frame_id <= self.min_hits
            )
            if not tr.reported:
                continue
            if tr.recovering:
                tr.recovering = False
                tr.recovered_now = True
                events.append({"type": "track_recovered", "track_id": tr.track_id})
            if not tr.track_id:
                tr.track_id = self._next_id
                self._next_id += 1
                events.append({"type": "track_started", "track_id": tr.track_id})
                switch = _switch_event(
                    tr.track_id,
                    tr.box,
                    [
                        (t.track_id, t.motion.box)
                        for t in self._tracks
                        if t.track_id
                        and t.class_id == tr.class_id
                        and 1 <= t.time_since_update <= 5
                    ],
                )
                if switch is not None:
                    events.append(switch)

        outputs: list[Track] = []
        surviving: list[_SortTrack] = []
        for tr in self._tracks:
            if tr.reported:
                outputs.append(tr.to_track())
            elif tr.track_id and tr.time_since_update == 1 and not tr.recovering:
                events.append({"type": "track_lost", "track_id": tr.track_id})
            if tr.time_since_update > self.track_buffer:
                if tr.track_id:
                    events.append({"type": "track_ended", "track_id": tr.track_id})
                continue
            surviving.append(tr)
        self._tracks = surviving
        self.last_events = events
        outputs.sort(key=lambda t: t.track_id)
        return outputs

    def coasting_tracks(self, max_frames: int = 3) -> list[Track]:
        """Confirmed tracks not reported this frame, at the filter's estimate.

        That is tracks missed for at most ``max_frames`` frames, and tracks matched again that
        are still rebuilding their hit streak. They are never written to exports.
        """
        out = [
            t.to_track(coasting=True)
            for t in self._tracks
            if t.track_id and not t.reported and t.time_since_update <= max_frames
        ]
        out.sort(key=lambda t: t.track_id)
        return out


TRACKER_NAMES = ("bytetrack", "botsort", "ocsort", "boosttrack", "nltrack")


def create_tracker(
    tracker_name: str = "bytetrack",
    *,
    track_high_thresh: float = 0.5,
    track_low_thresh: float = 0.15,
    new_track_thresh: float = 0.55,
    track_buffer: int = 30,
    iou_buffer: float = 0.0,
    use_cmc: bool = True,
) -> Tracker:
    """Factory for the built-in multi-object trackers, named as in :data:`TRACKER_NAMES`."""
    key = tracker_name.lower().strip().replace("-", "_")
    if key in ("bytetrack", "byte"):
        return ByteTracker(
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh,
            track_buffer=track_buffer,
            iou_buffer=iou_buffer,
        )
    if key in ("botsort", "bot_sort"):
        return BotSortTracker(
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh,
            track_buffer=max(track_buffer, 45),
            iou_buffer=iou_buffer,
            use_cmc=use_cmc,
        )
    if key in ("ocsort", "oc_sort"):
        from trackflow.ocsort import OcSortTracker

        return OcSortTracker(
            det_thresh=track_high_thresh,
            low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh,
            max_age=track_buffer,
            iou_buffer=iou_buffer,
            use_cmc=use_cmc,
        )
    if key in ("boosttrack", "boost_track", "boosttrack++", "boosttrackpp"):
        from trackflow.boosttrack import BoostTracker

        return BoostTracker(
            det_thresh=track_high_thresh,
            new_track_thresh=new_track_thresh,
            max_age=track_buffer,
            iou_buffer=iou_buffer,
            use_cmc=use_cmc,
        )
    if key in ("nltrack", "nl_track"):
        from trackflow.nltrack import NonLinearTracker

        return NonLinearTracker(
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh,
            track_buffer=max(track_buffer, 60),
            iou_buffer=iou_buffer,
            use_cmc=use_cmc,
        )
    raise ValueError(
        f"Unknown tracker '{tracker_name}'. Choose one of: {', '.join(TRACKER_NAMES)}."
    )
