"""Multi-camera world-space fusion (`WorldFusionTracker` + `MultiCameraPipeline`).

Projects per-camera 2D tracks onto a shared metric floorplan via :class:`FloorplanHomography`,
fuses multi-view identities in Rust (`trackflow._native.NativeWorldFusion`, with exact
pure-Python parity fallback), and writes deduplicated ``world_tracks.parquet`` and
``camera_tracks.parquet`` tables without touching single-camera ``PARQUET_SCHEMA``.
"""

from __future__ import annotations

import contextlib
import json
import math
import time
from collections import OrderedDict, defaultdict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment

from trackflow._accel import native_module
from trackflow.detector import Detector, _allowed_classes, _class_key, create_detector
from trackflow.homography import DwellZone, FloorplanHomography
from trackflow.lines import CountingLine, LineCounter
from trackflow.models import Precision
from trackflow.pipeline import (
    _crop,
    _is_live_source,
    _iter_frames,
    _run_directory,
    _stop_on_interrupt,
)
from trackflow.privacy import AnonymizeMode
from trackflow.reid import (
    QUERY_THRESHOLDS,
    ReidBackend,
    ReidEmbedder,
    VlmBackend,
    VlmEmbedder,
    _l2_normalize,
    cosine_similarity,
    create_vlm_embedder,
)
from trackflow.streaming import (
    CaptureFactory,
    MediaClock,
    RollingObservationWriter,
    StreamSupervisor,
    _atomic_write_text,
    _utc_iso,
    source_ended_early,
)
from trackflow.tracker import Tracker, create_tracker, iou_buffer_for_interval
from trackflow.types import Track, TrackCard

WORLD_TRACKS_SCHEMA = pa.schema(
    [
        ("tick_idx", pa.int64()),
        ("timestamp_s", pa.float64()),
        ("wall_time_utc", pa.timestamp("us", tz="UTC")),
        ("global_track_id", pa.int64()),
        ("class_id", pa.int64()),
        ("class_name", pa.string()),
        ("world_x", pa.float64()),
        ("world_y", pa.float64()),
        ("world_vx", pa.float64()),
        ("world_vy", pa.float64()),
        ("cov_xx", pa.float64()),
        ("cov_xy", pa.float64()),
        ("cov_yy", pa.float64()),
        ("confidence", pa.float64()),
        ("hits", pa.int64()),
        ("age", pa.int64()),
        ("num_cameras", pa.int64()),
        ("camera_ids", pa.string()),
        ("zone", pa.string()),
    ]
)

CAMERA_TRACKS_SCHEMA = pa.schema(
    [
        ("tick_idx", pa.int64()),
        ("frame_idx", pa.int64()),
        ("timestamp_s", pa.float64()),
        ("wall_time_utc", pa.timestamp("us", tz="UTC")),
        ("camera_id", pa.string()),
        ("generation", pa.int64()),
        ("local_track_id", pa.int64()),
        ("global_track_id", pa.int64()),
        ("class_id", pa.int64()),
        ("class_name", pa.string()),
        ("confidence", pa.float64()),
        ("x1", pa.float64()),
        ("y1", pa.float64()),
        ("x2", pa.float64()),
        ("y2", pa.float64()),
        ("world_x", pa.float64()),
        ("world_y", pa.float64()),
        ("zone", pa.string()),
    ]
)


@dataclass(slots=True)
class WorldObservation:
    """Single camera's projected world-plane track observation at one timestamp."""

    camera_id: str
    local_track_id: int
    class_id: int
    class_name: str
    world_x: float
    world_y: float
    cov_xx: float
    cov_xy: float
    cov_yy: float
    confidence: float
    generation: int = 1
    embedding: np.ndarray | None = field(default=None, repr=False)
    bbox: tuple[float, float, float, float] | None = None
    frame_idx: int = 0


@dataclass(slots=True)
class WorldTrack:
    """Fused global multi-camera target on the shared floorplan."""

    global_track_id: int
    class_id: int
    class_name: str
    world_x: float
    world_y: float
    world_vx: float
    world_vy: float
    cov_xx: float
    cov_xy: float
    cov_yy: float
    confidence: float
    hits: int
    age: int
    camera_tracks: dict[str, int]  # camera_id -> local_track_id
    zone: str | None = None

    @property
    def camera_ids(self) -> list[str]:
        return sorted(self.camera_tracks)

    def to_record(
        self,
        tick_idx: int,
        timestamp_s: float,
        wall_time_utc: datetime | None = None,
    ) -> dict[str, Any]:
        return {
            "tick_idx": int(tick_idx),
            "timestamp_s": round(float(timestamp_s), 4),
            "wall_time_utc": wall_time_utc,
            "global_track_id": int(self.global_track_id),
            "class_id": int(self.class_id),
            "class_name": str(self.class_name),
            "world_x": round(float(self.world_x), 4),
            "world_y": round(float(self.world_y), 4),
            "world_vx": round(float(self.world_vx), 4),
            "world_vy": round(float(self.world_vy), 4),
            "cov_xx": round(float(self.cov_xx), 5),
            "cov_xy": round(float(self.cov_xy), 5),
            "cov_yy": round(float(self.cov_yy), 5),
            "confidence": round(float(self.confidence), 4),
            "hits": int(self.hits),
            "age": int(self.age),
            "num_cameras": len(self.camera_tracks),
            "camera_ids": json.dumps(self.camera_ids),
            "zone": self.zone,
        }


# ---------------------------------------------------------------------------
# Pure-Python reference implementation (exact parity with rust/src/multicam.rs)
# ---------------------------------------------------------------------------


def _inv_2x2(a: float, b: float, d: float) -> tuple[float, float, float]:
    det = max(a * d - b * b, 1e-12)
    inv = 1.0 / det
    return d * inv, -b * inv, a * inv


def _mahalanobis_sq(dx: float, dy: float, sxx: float, sxy: float, syy: float) -> float:
    ixx, ixy, iyy = _inv_2x2(sxx, sxy, syy)
    return max(0.0, dx * (ixx * dx + ixy * dy) + dy * (ixy * dx + iyy * dy))


def _fuse_measurements_py(obs: list[tuple[Any, ...]]) -> tuple[float, float, float, float, float]:
    lxx = lxy = lyy = ex = ey = 0.0
    for o in obs:
        ixx, ixy, iyy = _inv_2x2(o[6], o[7], o[8])
        lxx += ixx
        lxy += ixy
        lyy += iyy
        ex += ixx * o[4] + ixy * o[5]
        ey += ixy * o[4] + iyy * o[5]
    rxx, rxy, ryy = _inv_2x2(lxx, lxy, lyy)
    return rxx * ex + rxy * ey, rxy * ex + ryy * ey, rxx, rxy, ryy


def _norm_vec_py(v: list[float] | None) -> list[float] | None:
    if not v:
        return None
    nsq = sum(x * x for x in v)
    if not math.isfinite(nsq) or nsq <= 1e-12:
        return None
    inv = 1.0 / math.sqrt(nsq)
    return [x * inv for x in v]


def _cos_dist_py(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 1.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return max(0.0, min(2.0, 1.0 - dot))


def _solve_lap_py(
    cost: np.ndarray, max_cost: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    nr, nc = cost.shape
    if nr == 0 or nc == 0:
        return [], list(range(nr)), list(range(nc))
    big = max_cost + 1e6
    pad = np.full((nr, nc + nr), big, dtype=np.float64)
    finite = np.isfinite(cost) & (cost <= max_cost)
    pad[:, :nc] = np.where(finite, cost, big)
    pad[np.arange(nr), nc + np.arange(nr)] = math.nextafter(max_cost, math.inf)
    r_ind, c_ind = linear_sum_assignment(pad)
    matches: list[tuple[int, int]] = []
    matched_r: set[int] = set()
    matched_c: set[int] = set()
    for r, c in zip(r_ind.tolist(), c_ind.tolist(), strict=True):
        if c < nc and finite[r, c]:
            matches.append((r, c))
            matched_r.add(r)
            matched_c.add(c)
    ur = [r for r in range(nr) if r not in matched_r]
    uc = [c for c in range(nc) if c not in matched_c]
    return matches, ur, uc


class _PyWorldTarget:
    __slots__ = (
        "global_id",
        "class_id",
        "mean",
        "cov",
        "last_timestamp_s",
        "hits",
        "age",
        "missed_s",
        "confidence",
        "embedding",
        "camera_links",
        "last_camera_tracks",
    )

    def __init__(
        self,
        global_id: int,
        class_id: int,
        timestamp_s: float,
        obs: list[tuple[Any, ...]],
        init_vel_var: float,
    ) -> None:
        zx, zy, rxx, rxy, ryy = _fuse_measurements_py(obs)
        self.global_id = global_id
        self.class_id = class_id
        self.mean = np.array([zx, zy, 0.0, 0.0], dtype=np.float64)
        self.cov = np.array(
            [
                [rxx, rxy, 0.0, 0.0],
                [rxy, ryy, 0.0, 0.0],
                [0.0, 0.0, init_vel_var, 0.0],
                [0.0, 0.0, 0.0, init_vel_var],
            ],
            dtype=np.float64,
        )
        self.last_timestamp_s = timestamp_s
        self.hits = 1
        self.age = 1
        self.missed_s = 0.0
        self.camera_links: dict[int, tuple[int, int]] = {}
        self.last_camera_tracks: dict[int, int] = {}
        max_conf = 0.0
        emb_sum: list[float] | None = None
        for o in obs:
            self.camera_links[o[0]] = (o[1], o[2])
            self.last_camera_tracks[o[0]] = o[2]
            if o[9] > max_conf:
                max_conf = o[9]
            if o[10] is not None:
                w = max(0.1, min(1.0, o[9]))
                if emb_sum is None:
                    emb_sum = [v * w for v in o[10]]
                elif len(emb_sum) == len(o[10]):
                    emb_sum = [a + b * w for a, b in zip(emb_sum, o[10], strict=True)]
        self.confidence = max_conf
        self.embedding = _norm_vec_py(emb_sum)

    def predict(self, dt: float, q_accel: float) -> None:
        if dt <= 0.0:
            return
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.mean = F @ self.mean
        q2 = q_accel * q_accel
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        q11 = 0.25 * dt4 * q2
        q13 = 0.5 * dt3 * q2
        q33 = dt2 * q2
        Q = np.array(
            [
                [q11, 0.0, q13, 0.0],
                [0.0, q11, 0.0, q13],
                [q13, 0.0, q33, 0.0],
                [0.0, q13, 0.0, q33],
            ],
            dtype=np.float64,
        )
        self.cov = F @ self.cov @ F.T + Q

    def update_fused(
        self, timestamp_s: float, obs: list[tuple[Any, ...]], emb_alpha: float
    ) -> None:
        zx, zy, rxx, rxy, ryy = _fuse_measurements_py(obs)
        R = np.array([[rxx, rxy], [rxy, ryy]], dtype=np.float64)
        S = self.cov[:2, :2] + R
        ixx, ixy, iyy = _inv_2x2(float(S[0, 0]), float(S[0, 1]), float(S[1, 1]))
        S_inv = np.array([[ixx, ixy], [ixy, iyy]], dtype=np.float64)
        K = self.cov[:, :2] @ S_inv
        innov = np.array([zx - float(self.mean[0]), zy - float(self.mean[1])], dtype=np.float64)
        self.mean = self.mean + K @ innov
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        ikh = np.eye(4, dtype=np.float64) - K @ H
        new_p = ikh @ self.cov @ ikh.T + K @ R @ K.T
        self.cov = 0.5 * (new_p + new_p.T)
        self.last_timestamp_s = timestamp_s
        self.hits += 1
        self.age += 1
        self.missed_s = 0.0
        self.last_camera_tracks.clear()
        max_conf = 0.0
        emb_sum: list[float] | None = None
        for o in obs:
            self.camera_links[o[0]] = (o[1], o[2])
            self.last_camera_tracks[o[0]] = o[2]
            if o[9] > max_conf:
                max_conf = o[9]
            if o[10] is not None:
                w = max(0.1, min(1.0, o[9]))
                if emb_sum is None:
                    emb_sum = [v * w for v in o[10]]
                elif len(emb_sum) == len(o[10]):
                    emb_sum = [a + b * w for a, b in zip(emb_sum, o[10], strict=True)]
        self.confidence = max_conf
        new_e = _norm_vec_py(emb_sum)
        if new_e is not None:
            if self.embedding is not None and len(self.embedding) == len(new_e):
                blended = [
                    emb_alpha * p + (1.0 - emb_alpha) * n
                    for p, n in zip(self.embedding, new_e, strict=True)
                ]
                self.embedding = _norm_vec_py(blended)
            else:
                self.embedding = new_e


class _PyWorldFusion:
    """Pure-Python reference mirroring ``rust/src/multicam.rs::NativeWorldFusion``."""

    def __init__(
        self,
        max_mahalanobis: float = 9.21,
        max_dist_m: float = 1.5,
        reid_weight: float = 0.35,
        max_reid_dist: float = 0.45,
        max_age_s: float = 2.0,
        min_hits: int = 2,
        process_noise_accel: float = 1.5,
        init_vel_var: float = 2.0,
        continuity_bonus: float = 0.08,
        emb_alpha: float = 0.85,
    ) -> None:
        self.max_mahalanobis = float(max_mahalanobis)
        self.max_dist_m = float(max_dist_m)
        self.reid_weight = float(reid_weight)
        self.max_reid_dist = float(max_reid_dist)
        self.max_age_s = float(max_age_s)
        self.min_hits = int(min_hits)
        self.process_noise_accel = float(process_noise_accel)
        self.init_vel_var = float(init_vel_var)
        self.continuity_bonus = float(continuity_bonus)
        self.emb_alpha = float(emb_alpha)
        self.next_id = 1
        self.targets: list[_PyWorldTarget] = []

    def reset(self) -> None:
        self.next_id = 1
        self.targets.clear()

    def update(
        self, timestamp_s: float, raw_observations: list[tuple[Any, ...]]
    ) -> list[tuple[Any, ...]]:
        obs: list[tuple[Any, ...]] = []
        for r in raw_observations:
            obs.append(
                (
                    int(r[0]),
                    int(r[1]),
                    int(r[2]),
                    int(r[3]),
                    float(r[4]),
                    float(r[5]),
                    max(1e-4, float(r[6])),
                    float(r[7]),
                    max(1e-4, float(r[8])),
                    float(r[9]),
                    _norm_vec_py(r[10]),
                )
            )
        obs.sort(key=lambda o: (o[0], o[1], o[2]))

        dt_by_target: list[float] = []
        for t in self.targets:
            dt = max(0.0, float(timestamp_s) - t.last_timestamp_s)
            dt_by_target.append(dt)
            t.predict(dt, self.process_noise_accel)

        by_cam: dict[int, list[int]] = defaultdict(list)
        for idx, o in enumerate(obs):
            by_cam[o[0]].append(idx)

        def _target_obs_cost(t: _PyWorldTarget, o: tuple[Any, ...]) -> float | None:
            if t.class_id != o[3]:
                return None
            dx = o[4] - float(t.mean[0])
            dy = o[5] - float(t.mean[1])
            if math.hypot(dx, dy) > self.max_dist_m:
                return None
            d2 = _mahalanobis_sq(
                dx,
                dy,
                float(t.cov[0, 0]) + o[6],
                float(t.cov[0, 1]) + o[7],
                float(t.cov[1, 1]) + o[8],
            )
            if d2 > self.max_mahalanobis:
                return None
            geom_cost = d2 / self.max_mahalanobis
            c = geom_cost
            if t.embedding is not None and o[10] is not None:
                cdist = _cos_dist_py(t.embedding, o[10])
                if cdist > self.max_reid_dist:
                    return None
                c = (1.0 - self.reid_weight) * geom_cost + self.reid_weight * (
                    cdist / self.max_reid_dist
                )
            if t.camera_links.get(o[0]) == (o[1], o[2]):
                c = max(0.0, c - self.continuity_bonus)
            return c if c <= 1.0 else None

        def _pair_obs_compatible(o: tuple[Any, ...], prev: tuple[Any, ...]) -> bool:
            dx = o[4] - prev[4]
            dy = o[5] - prev[5]
            if math.hypot(dx, dy) > self.max_dist_m:
                return False
            d2 = _mahalanobis_sq(dx, dy, o[6] + prev[6], o[7] + prev[7], o[8] + prev[8])
            if d2 > self.max_mahalanobis:
                return False
            return not (
                o[10] is not None
                and prev[10] is not None
                and _cos_dist_py(o[10], prev[10]) > self.max_reid_dist * 1.5
            )

        n_targets = len(self.targets)
        assigned: list[list[tuple[float, int]]] = [[] for _ in range(n_targets)]
        unmatched: list[int] = []

        if n_targets > 0:
            for cam_idx in sorted(by_cam):
                cam_obs_idxs = by_cam[cam_idx]
                nc = len(cam_obs_idxs)
                cost = np.full((n_targets, nc), np.inf, dtype=np.float64)
                for ti, t in enumerate(self.targets):
                    for ci, oi in enumerate(cam_obs_idxs):
                        c = _target_obs_cost(t, obs[oi])
                        if c is not None:
                            cost[ti, ci] = c
                matches, _, uc = _solve_lap_py(cost, 1.0)
                for ti, ci in matches:
                    assigned[ti].append((float(cost[ti, ci]), cam_obs_idxs[ci]))
                for ci in uc:
                    unmatched.append(cam_obs_idxs[ci])
        else:
            unmatched.extend(range(len(obs)))

        # Step 2b: Pairwise cross-camera mutual-compatibility gate matching rust/src/multicam.rs.
        accepted: list[list[int]] = [[] for _ in range(n_targets)]
        rejected: list[int] = []
        for ti, cands in enumerate(assigned):
            if len(cands) <= 1:
                accepted[ti] = [oi for _, oi in cands]
                continue
            cands.sort(key=lambda item: (item[0], obs[item[1]][0], obs[item[1]][2]))
            clique: list[int] = []
            for _, oi in cands:
                o = obs[oi]
                if all(_pair_obs_compatible(o, obs[oj]) for oj in clique):
                    clique.append(oi)
                else:
                    rejected.append(oi)
            accepted[ti] = clique

        # Step 2c: Retry Step 2b-rejected observations against compatible existing targets whose
        # camera slot is free before falling through to new target birth.
        if rejected and n_targets > 0:
            rejected.sort()
            retry_pairs: list[tuple[float, int, int, int]] = []
            for oi in rejected:
                o = obs[oi]
                for ti, t in enumerate(self.targets):
                    if any(obs[oj][0] == o[0] for oj in accepted[ti]):
                        continue
                    c = _target_obs_cost(t, o)
                    if c is not None and all(_pair_obs_compatible(o, obs[oj]) for oj in accepted[ti]):
                        retry_pairs.append((c, oi, t.global_id, ti))
            retry_pairs.sort(key=lambda item: (item[0], item[1], item[2]))
            reassigned = [False] * len(obs)
            for _c, oi, _gid, ti in retry_pairs:
                if reassigned[oi]:
                    continue
                o = obs[oi]
                if any(obs[oj][0] == o[0] for oj in accepted[ti]):
                    continue
                if all(_pair_obs_compatible(o, obs[oj]) for oj in accepted[ti]):
                    accepted[ti].append(oi)
                    reassigned[oi] = True
            for oi in rejected:
                if not reassigned[oi]:
                    unmatched.append(oi)
        unmatched.sort()

        keep: list[_PyWorldTarget] = []
        for ti, t in enumerate(self.targets):
            if accepted[ti]:
                t.update_fused(float(timestamp_s), [obs[oi] for oi in accepted[ti]], self.emb_alpha)
                keep.append(t)
            else:
                t.last_camera_tracks.clear()
                t.missed_s += dt_by_target[ti]
                t.age += 1
                t.last_timestamp_s = float(timestamp_s)
                max_miss = self.max_age_s if t.hits >= self.min_hits else min(self.max_age_s, 0.5)
                if t.missed_s <= max_miss:
                    keep.append(t)
        self.targets = keep

        if unmatched:
            m = len(unmatched)
            valid_pair: dict[tuple[int, int], float] = {}
            edges: list[tuple[float, int, int, int, int]] = []
            for a in range(m):
                oa = obs[unmatched[a]]
                for b in range(a + 1, m):
                    ob = obs[unmatched[b]]
                    if oa[0] == ob[0] or oa[3] != ob[3]:
                        continue
                    dx = oa[4] - ob[4]
                    dy = oa[5] - ob[5]
                    if math.hypot(dx, dy) > self.max_dist_m:
                        continue
                    d2 = _mahalanobis_sq(dx, dy, oa[6] + ob[6], oa[7] + ob[7], oa[8] + ob[8])
                    if d2 > self.max_mahalanobis:
                        continue
                    geom_cost = d2 / self.max_mahalanobis
                    c = geom_cost
                    if oa[10] is not None and ob[10] is not None:
                        cdist = _cos_dist_py(oa[10], ob[10])
                        if cdist > self.max_reid_dist:
                            continue
                        c = (1.0 - self.reid_weight) * geom_cost + self.reid_weight * (
                            cdist / self.max_reid_dist
                        )
                    if c <= 1.0:
                        valid_pair[(a, b)] = c
                        valid_pair[(b, a)] = c
                        edges.append((c, oa[0], ob[0], a, b))
            edges.sort()

            cluster_of = list(range(m))
            members: list[list[int]] = [[i] for i in range(m)]
            cams_of: list[set[int]] = [{obs[unmatched[i]][0]} for i in range(m)]
            for _, _, _, a, b in edges:
                ra, rb = cluster_of[a], cluster_of[b]
                if ra == rb or not cams_of[ra].isdisjoint(cams_of[rb]):
                    continue
                if not all((u, v) in valid_pair for u in members[ra] for v in members[rb]):
                    continue
                dst, src = (ra, rb) if ra < rb else (rb, ra)
                for u in members[src]:
                    cluster_of[u] = dst
                members[dst].extend(members[src])
                members[src].clear()
                cams_of[dst].update(cams_of[src])
                cams_of[src].clear()

            clusters = [g for g in members if g]
            clusters.sort(
                key=lambda g: min((obs[unmatched[i]][0], obs[unmatched[i]][1], obs[unmatched[i]][2]) for i in g)
            )
            for grp in clusters:
                refs = [obs[unmatched[i]] for i in grp]
                gid = self.next_id
                self.next_id += 1
                self.targets.append(
                    _PyWorldTarget(gid, refs[0][3], float(timestamp_s), refs, self.init_vel_var)
                )

        out: list[tuple[Any, ...]] = []
        for t in self.targets:
            if not t.last_camera_tracks:
                continue
            if not (t.hits >= self.min_hits or len(t.last_camera_tracks) >= 2):
                continue
            cam_tracks = sorted(t.last_camera_tracks.items())
            out.append(
                (
                    t.global_id,
                    t.class_id,
                    (float(t.mean[0]), float(t.mean[1]), float(t.mean[2]), float(t.mean[3])),
                    (float(t.cov[0, 0]), float(t.cov[0, 1]), float(t.cov[1, 1])),
                    t.confidence,
                    t.hits,
                    t.age,
                    cam_tracks,
                )
            )
        out.sort(key=lambda row: row[0])
        return out


class WorldFusionTracker:
    """Multi-camera world-space tracker backed by Rust ``NativeWorldFusion`` (Python fallback)."""

    def __init__(
        self,
        *,
        max_mahalanobis: float = 9.21,
        max_dist_m: float = 1.5,
        reid_weight: float = 0.35,
        max_reid_dist: float = 0.45,
        max_age_s: float = 2.0,
        min_hits: int = 2,
        process_noise_accel: float = 1.5,
        init_vel_var: float = 2.0,
        continuity_bonus: float = 0.08,
        emb_alpha: float = 0.85,
        zones: Sequence[DwellZone] = (),
    ) -> None:
        self.zones = list(zones)
        native = native_module()
        if native is not None and hasattr(native, "NativeWorldFusion"):
            self._engine: Any = native.NativeWorldFusion(
                max_mahalanobis=max_mahalanobis,
                max_dist_m=max_dist_m,
                reid_weight=reid_weight,
                max_reid_dist=max_reid_dist,
                max_age_s=max_age_s,
                min_hits=min_hits,
                process_noise_accel=process_noise_accel,
                init_vel_var=init_vel_var,
                continuity_bonus=continuity_bonus,
                emb_alpha=emb_alpha,
            )
            self.backend = "rust"
        else:
            self._engine = _PyWorldFusion(
                max_mahalanobis=max_mahalanobis,
                max_dist_m=max_dist_m,
                reid_weight=reid_weight,
                max_reid_dist=max_reid_dist,
                max_age_s=max_age_s,
                min_hits=min_hits,
                process_noise_accel=process_noise_accel,
                init_vel_var=init_vel_var,
                continuity_bonus=continuity_bonus,
                emb_alpha=emb_alpha,
            )
            self.backend = "python"
        self._cam_to_idx: dict[str, int] = {}
        self._idx_to_cam: dict[int, str] = {}
        self._class_names: dict[int, str] = {}

    def _cam_index(self, camera_id: str) -> int:
        idx = self._cam_to_idx.get(camera_id)
        if idx is None:
            idx = len(self._cam_to_idx)
            self._cam_to_idx[camera_id] = idx
            self._idx_to_cam[idx] = camera_id
        return idx

    def _locate_zone(self, wx: float, wy: float) -> str | None:
        for z in self.zones:
            if z.contains(wx, wy):
                return z.name
        return None

    def reset(self) -> None:
        self._engine.reset()

    def update(
        self, timestamp_s: float, observations: Sequence[WorldObservation]
    ) -> list[WorldTrack]:
        # Pre-register camera IDs in sorted order so camera index assignment is deterministic.
        for cid in sorted({o.camera_id for o in observations}):
            self._cam_index(cid)
        raw: list[tuple[Any, ...]] = []
        for o in observations:
            self._class_names.setdefault(o.class_id, o.class_name)
            emb_list = (
                [float(v) for v in np.asarray(o.embedding, dtype=np.float64).ravel().tolist()]
                if o.embedding is not None
                else None
            )
            raw.append(
                (
                    self._cam_index(o.camera_id),
                    int(o.generation),
                    int(o.local_track_id),
                    int(o.class_id),
                    float(o.world_x),
                    float(o.world_y),
                    float(o.cov_xx),
                    float(o.cov_xy),
                    float(o.cov_yy),
                    float(o.confidence),
                    emb_list,
                )
            )
        rows = self._engine.update(float(timestamp_s), raw)
        out: list[WorldTrack] = []
        for gid, cls_id, (wx, wy, vx, vy), (cxx, cxy, cyy), conf, hits, age, cam_pairs in rows:
            cam_tracks = {self._idx_to_cam[int(cidx)]: int(lid) for cidx, lid in cam_pairs}
            out.append(
                WorldTrack(
                    global_track_id=int(gid),
                    class_id=int(cls_id),
                    class_name=self._class_names.get(int(cls_id), "object"),
                    world_x=float(wx),
                    world_y=float(wy),
                    world_vx=float(vx),
                    world_vy=float(vy),
                    cov_xx=float(cxx),
                    cov_xy=float(cxy),
                    cov_yy=float(cyy),
                    confidence=float(conf),
                    hits=int(hits),
                    age=int(age),
                    camera_tracks=cam_tracks,
                    zone=self._locate_zone(float(wx), float(wy)),
                )
            )
        return out


# ---------------------------------------------------------------------------
# PR 3: MultiCameraPipeline
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class CameraSpec:
    """Configuration for one calibrated camera in :class:`MultiCameraPipeline`."""

    id: str
    source: str | Path | int
    homography: FloorplanHomography | str | Path
    time_offset_s: float = 0.0
    floor_error_m: float | None = None
    capture_factory: CaptureFactory | None = None

    def resolved_homography(self) -> FloorplanHomography:
        hom = (
            FloorplanHomography.from_json(self.homography)
            if isinstance(self.homography, (str, Path))
            else self.homography.fresh()
        )
        if self.floor_error_m is not None:
            hom.floor_error_m = float(self.floor_error_m)
        return hom


@dataclass(slots=True)
class MultiCameraSummary:
    """Aggregate summary for a completed or stopped multi-camera run."""

    cameras: list[str]
    model: str
    tracker: str
    fusion_backend: str
    device: str
    ticks: int
    total_world_observations: int
    total_camera_observations: int
    unique_global_tracks: int
    elapsed_s: float
    anonymize_mode: str = "none"
    zone_dwell_totals_s: dict[str, float] = field(default_factory=dict)
    world_line_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    output_files: dict[str, str] = field(default_factory=dict)
    start_wall_time_utc: str | None = None
    stream_health: dict[str, dict[str, Any]] = field(default_factory=dict)
    avg_tick_dt_s: float | None = None
    # Per camera file that stopped decoding before its listed duration: ``{"read_s", "expected_s"}``.
    sources_ended_early: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "mode": "multi",
            "cameras": list(self.cameras),
            "model": self.model,
            "tracker": self.tracker,
            "fusion_backend": self.fusion_backend,
            "device": self.device,
            "ticks": self.ticks,
            "total_world_observations": self.total_world_observations,
            "total_camera_observations": self.total_camera_observations,
            "unique_global_tracks": self.unique_global_tracks,
            "elapsed_s": round(self.elapsed_s, 3),
            "anonymize_mode": self.anonymize_mode,
            "zone_dwell_totals_s": {k: round(v, 2) for k, v in self.zone_dwell_totals_s.items()},
            "world_line_counts": self.world_line_counts,
            "output_files": self.output_files,
            "start_wall_time_utc": self.start_wall_time_utc,
            "stream_health": self.stream_health,
        }
        if self.avg_tick_dt_s is not None:
            out["avg_tick_dt_s"] = round(float(self.avg_tick_dt_s), 5)
        if self.sources_ended_early:
            out["sources_ended_early"] = self.sources_ended_early
        return out


class MultiCameraPipeline:
    """Synchronized multi-camera tracking and world-space sensor fusion pipeline."""

    def __init__(
        self,
        cameras: Sequence[CameraSpec],
        *,
        model: str | Path | None = None,
        precision: Precision = "fp32",
        tracker: str = "bytetrack",
        use_cmc: bool = False,
        device: str = "auto",
        threshold: float = 0.45,
        classes: Sequence[str] | None = ("person",),
        reid: ReidBackend = "none",
        vlm: VlmBackend | None = None,
        anonymize: AnonymizeMode = "none",
        zones: Sequence[DwellZone] = (),
        world_lines: Sequence[CountingLine] = (),
        sync_tolerance_s: float = 0.08,
        pixel_sigma: float = 4.0,
        max_mahalanobis: float = 9.21,
        max_dist_m: float = 1.5,
        reid_weight: float = 0.35,
        max_age_s: float = 2.0,
        min_hits: int = 2,
        detector: Detector | None = None,
        detector_by_camera: dict[str, Detector] | None = None,
        tracker_factory: Callable[[], Tracker] | None = None,
        reid_embedder: ReidEmbedder | None = None,
        vlm_embedder: VlmEmbedder | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        if not cameras:
            raise ValueError("MultiCameraPipeline requires at least one CameraSpec.")
        cam_ids = [c.id for c in cameras]
        if len(set(cam_ids)) != len(cam_ids):
            raise ValueError(f"Camera IDs must be unique, got {cam_ids}.")
        self.cameras = list(cameras)
        self.homographies = {c.id: c.resolved_homography() for c in self.cameras}
        self.width_m = max(h.width_m for h in self.homographies.values())
        self.height_m = max(h.height_m for h in self.homographies.values())

        merged_zones: dict[str, DwellZone] = {}
        for h in self.homographies.values():
            for z in h.zones:
                merged_zones.setdefault(z.name, z)
        for z in zones:
            merged_zones[z.name] = z
        self.zones = list(merged_zones.values())
        self.world_lines = list(world_lines)
        LineCounter(self.world_lines)  # validate unique names early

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
            create_tracker(tracker, use_cmc=self.use_cmc)
        self.threshold = float(threshold)
        self._allowed = _allowed_classes(classes)
        self.anonymize_mode: AnonymizeMode = anonymize
        self.sync_tolerance_s = float(sync_tolerance_s)
        self.pixel_sigma = float(pixel_sigma)
        self.fusion_kwargs = {
            "max_mahalanobis": float(max_mahalanobis),
            "max_dist_m": float(max_dist_m),
            "reid_weight": float(reid_weight),
            "max_age_s": float(max_age_s),
            "min_hits": int(min_hits),
        }

        self.detector_by_camera = dict(detector_by_camera or {})
        self.detector = (
            detector
            if detector is not None or self.detector_by_camera
            else create_detector(
                model=self.model_name,
                precision=precision,
                device=device,
                threshold=min(0.15, threshold, max(0.10, threshold * 0.35)),
                classes=sorted(self._allowed) if self._allowed else None,
                cache_dir=cache_dir,
            )
        )
        self.reid_backend: ReidBackend = reid_embedder.backend if reid_embedder else reid
        self.vlm_backend: VlmBackend = vlm_embedder.backend if vlm_embedder else (vlm or "none")
        self.reid_embedder = reid_embedder or (
            ReidEmbedder(backend=self.reid_backend, device=device, cache_dir=cache_dir)
            if self.reid_backend != "none"
            else None
        )
        self.vlm_embedder = vlm_embedder or (
            create_vlm_embedder(self.vlm_backend, device=device, cache_dir=cache_dir)
            if self.vlm_backend != "none"
            else None
        )

    @classmethod
    def from_config(
        cls,
        config_path: str | Path,
        **overrides: Any,
    ) -> MultiCameraPipeline:
        """Load a multi-camera configuration JSON file.

        Expected shape::

            {
              "cameras": [
                {"id": "cam0", "source": "cam0.mp4", "homography": "cam0_hom.json", "time_offset_s": 0.0}
              ],
              "zones": [{"name": "lobby", "polygon": [[0,0],[5,0],[5,5],[0,5]]}],
              "world_lines": [{"name": "door", "start": [2.0, 0.0], "end": [2.0, 5.0]}]
            }
        """
        cfg_path = Path(config_path)
        base = cfg_path.parent
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        cams: list[CameraSpec] = []
        for entry in data["cameras"]:
            src = entry["source"]
            if isinstance(src, str) and not _is_live_source(src) and not Path(src).is_absolute():
                cand = base / src
                if cand.exists():
                    src = str(cand)
            hom = entry["homography"]
            if isinstance(hom, str) and not Path(hom).is_absolute():
                hom = str(base / hom)
            cams.append(
                CameraSpec(
                    id=str(entry["id"]),
                    source=src,
                    homography=hom,
                    time_offset_s=float(entry.get("time_offset_s", 0.0)),
                    floor_error_m=(
                        None
                        if entry.get("floor_error_m") is None
                        else float(entry["floor_error_m"])
                    ),
                )
            )
        zones = [
            DwellZone(
                name=str(z["name"]),
                polygon=[(float(p[0]), float(p[1])) for p in z["polygon"]],
                color=str(z.get("color", "#38bdf8")),
            )
            for z in data.get("zones", [])
        ]
        world_lines = [
            CountingLine(
                name=str(ln["name"]),
                start=(float(ln["start"][0]), float(ln["start"][1])),
                end=(float(ln["end"][0]), float(ln["end"][1])),
            )
            for ln in data.get("world_lines", [])
        ]
        kwargs: dict[str, Any] = {
            "zones": zones,
            "world_lines": world_lines,
        }
        for key in (
            "model",
            "precision",
            "tracker",
            "device",
            "threshold",
            "reid",
            "vlm",
            "anonymize",
            "sync_tolerance_s",
            "max_dist_m",
            "reid_weight",
            "max_age_s",
            "min_hits",
        ):
            if key in data and key not in overrides:
                kwargs[key] = data[key]
        kwargs.update({k: v for k, v in overrides.items() if v is not None})
        return cls(cams, **kwargs)

    def _detector_for(self, cam_id: str) -> Detector:
        det = self.detector_by_camera.get(cam_id, self.detector)
        assert det is not None
        return det

    def _new_local_tracker(self, frame_dt: float) -> Tracker:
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

    def _render_world_floorplan(
        self,
        out_path: Path,
        trajectories: dict[int, list[tuple[float, float]]],
        zone_dwell: dict[str, float],
        *,
        canvas_size: tuple[int, int] = (900, 700),
    ) -> Path:
        cw, ch = canvas_size
        canvas = np.full((ch, cw, 3), (15, 20, 30), dtype=np.uint8)
        heat = np.zeros((100, 100), dtype=np.float32)
        for pts in trajectories.values():
            for wx, wy in pts:
                gx = int(np.clip((wx / max(self.width_m, 1e-3)) * 99, 0, 99))
                gy = int(np.clip((wy / max(self.height_m, 1e-3)) * 99, 0, 99))
                heat[gy, gx] += 1.0
        for mx in range(int(self.width_m) + 1):
            px = int((mx / max(self.width_m, 1e-3)) * (cw - 1))
            cv2.line(canvas, (px, 0), (px, ch), (30, 38, 54), 1)
        for my in range(int(self.height_m) + 1):
            py = int((my / max(self.height_m, 1e-3)) * (ch - 1))
            cv2.line(canvas, (0, py), (cw, py), (30, 38, 54), 1)
        if float(heat.max()) > 0:
            blur = cv2.GaussianBlur(heat, (11, 11), 0)
            norm = np.clip((blur / max(float(blur.max()), 1e-6)) * 255.0, 0, 255).astype(np.uint8)
            resized = cv2.resize(norm, (cw, ch), interpolation=cv2.INTER_CUBIC)
            colored = cv2.applyColorMap(resized, cv2.COLORMAP_INFERNO)
            mask = (resized > 15).astype(np.float32)[:, :, None] * 0.55
            canvas = np.clip(canvas * (1.0 - mask) + colored * mask, 0, 255).astype(np.uint8)

        def to_px(wx: float, wy: float) -> tuple[int, int]:
            return (
                int(np.clip((wx / max(self.width_m, 1e-3)) * (cw - 1), 0, cw - 1)),
                int(np.clip((wy / max(self.height_m, 1e-3)) * (ch - 1), 0, ch - 1)),
            )

        for zone in self.zones:
            pts = np.array([to_px(x, y) for x, y in zone.polygon], dtype=np.int32)
            if len(pts) >= 3:
                overlay = canvas.copy()
                cv2.fillPoly(overlay, [pts], (60, 120, 180))
                canvas = cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0)
                cv2.polylines(canvas, [pts], True, (110, 210, 255), 2, cv2.LINE_AA)
                cx, cy = int(pts[:, 0].mean()), int(pts[:, 1].mean())
                cv2.putText(
                    canvas,
                    f"{zone.name} ({zone_dwell.get(zone.name, 0.0):.1f}s)",
                    (max(6, cx - 40), max(20, cy)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (230, 245, 255),
                    1,
                    cv2.LINE_AA,
                )

        for ln in self.world_lines:
            cv2.line(canvas, to_px(*ln.start), to_px(*ln.end), (0, 215, 255), 2, cv2.LINE_AA)

        palette = [
            (92, 214, 148),
            (250, 173, 72),
            (140, 130, 255),
            (110, 235, 255),
            (255, 130, 210),
        ]
        for gid, pts in trajectories.items():
            if len(pts) < 2:
                continue
            px_pts = np.array([to_px(x, y) for x, y in pts], dtype=np.int32)
            cv2.polylines(canvas, [px_pts], False, palette[gid % len(palette)], 2, cv2.LINE_AA)
            cv2.circle(canvas, tuple(px_pts[-1]), 4, (255, 255, 255), -1, cv2.LINE_AA)

        cv2.putText(
            canvas,
            f"Trackflow Multi-Cam Floorplan ({len(self.cameras)} cams · {self.width_m:.1f}m x {self.height_m:.1f}m)",
            (14, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (225, 235, 245),
            1,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(out_path), canvas)
        return out_path

    def run(
        self,
        *,
        output_dir: str | Path | None = None,
        max_frames: int | None = None,
        fps: float | None = None,
        roll_seconds: float | None = None,
        max_segments: int | None = None,
        max_duration_s: float | None = None,
        read_timeout_s: float = 5.0,
    ) -> MultiCameraSummary:
        """Run synchronized multi-camera tracking, world fusion, and artifact export."""
        t_start = time.perf_counter()
        start_wall_utc = _utc_iso()
        is_live = any(
            _is_live_source(c.source) or c.capture_factory is not None for c in self.cameras
        )
        effective_roll_seconds = (
            roll_seconds if roll_seconds is not None else (60.0 if is_live else None)
        )
        bounded_live = is_live or effective_roll_seconds is not None

        with contextlib.ExitStack() as stack:
            out_dir = stack.enter_context(_run_directory(output_dir))
            stop = stack.enter_context(_stop_on_interrupt())

            fusion = WorldFusionTracker(zones=self.zones, **self.fusion_kwargs)
            world_counter = LineCounter(self.world_lines) if self.world_lines else None
            zone_dwell: dict[str, float] = {z.name: 0.0 for z in self.zones}
            world_trajs: OrderedDict[int, deque[tuple[float, float]]] = OrderedDict()
            global_cards: dict[int, TrackCard] = {}
            retired_global_cards = 0
            vlm_sums: dict[int, np.ndarray] = {}
            all_events: deque[dict[str, Any]] = deque(maxlen=500 if bounded_live else None)

            def _save_global_cards_snapshot() -> None:
                payload = {
                    "reid_backend": self.reid_backend,
                    "vlm_backend": self.vlm_backend,
                    "query": None,
                    "query_threshold": QUERY_THRESHOLDS.get(self.vlm_backend, 0.22),
                    "reid_merges": 0,
                    "cards": [
                        c.to_dict(include_embedding=True)
                        for c in sorted(global_cards.values(), key=lambda c: c.track_id)
                    ],
                }
                _atomic_write_text(out_dir / "track_cards.json", json.dumps(payload, indent=2))

            # Set up Parquet writers (rolling atomic segments or single-file Parquet).
            world_rolling: RollingObservationWriter | None = None
            cam_rolling: RollingObservationWriter | None = None
            world_pq: pq.ParquetWriter | None = None
            cam_pq: pq.ParquetWriter | None = None
            world_batch: list[dict[str, Any]] = []
            cam_batch: list[dict[str, Any]] = []

            if effective_roll_seconds is not None:
                world_rolling = RollingObservationWriter(
                    out_dir,
                    schema=WORLD_TRACKS_SCHEMA,
                    roll_seconds=effective_roll_seconds,
                    max_segments=max_segments,
                    table_prefix="world_tracks",
                    mode="multi",
                    source=",".join(c.id for c in self.cameras),
                    anonymize_mode=self.anonymize_mode,
                    extra_manifest={"cameras": [c.id for c in self.cameras]},
                )
                cam_rolling = RollingObservationWriter(
                    out_dir / "camera_segments",
                    schema=CAMERA_TRACKS_SCHEMA,
                    roll_seconds=effective_roll_seconds,
                    max_segments=max_segments,
                    table_prefix="camera_tracks",
                    mode="multi",
                    source=",".join(c.id for c in self.cameras),
                    anonymize_mode=self.anonymize_mode,
                )
            else:
                world_pq = stack.enter_context(
                    pq.ParquetWriter(
                        out_dir / "world_tracks.parquet", WORLD_TRACKS_SCHEMA, compression="snappy"
                    )
                )
                cam_pq = stack.enter_context(
                    pq.ParquetWriter(
                        out_dir / "camera_tracks.parquet", CAMERA_TRACKS_SCHEMA, compression="snappy"
                    )
                )

            def _flush_batches() -> None:
                if world_batch and world_pq is not None:
                    world_pq.write_table(pa.Table.from_pylist(world_batch, schema=WORLD_TRACKS_SCHEMA))
                    world_batch.clear()
                if cam_batch and cam_pq is not None:
                    cam_pq.write_table(pa.Table.from_pylist(cam_batch, schema=CAMERA_TRACKS_SCHEMA))
                    cam_batch.clear()

            stack.callback(_flush_batches)

            # Open per-camera frame iterators (offline files or supervised live streams).
            supervisors: dict[str, StreamSupervisor] = {}
            iters: dict[str, Any] = {}
            file_clocks: dict[str, tuple[MediaClock, float]] = {}
            frames_read: dict[str, int] = defaultdict(int)
            trackers: dict[str, Tracker] = {}
            cam_offsets = {c.id: c.time_offset_s for c in self.cameras}
            live_cam_specs = [
                c for c in self.cameras if _is_live_source(c.source) or c.capture_factory is not None
            ]
            max_live_offset = max((c.time_offset_s for c in live_cam_specs), default=0.0)
            min_live_offset = min((c.time_offset_s for c in live_cam_specs), default=0.0)
            configured_lag_spread = max(0.0, max_live_offset - min_live_offset)
            live_queue_cap = max(
                4,
                min(
                    128,
                    int(math.ceil((configured_lag_spread + self.sync_tolerance_s) * (fps or 30.0)))
                    + 4,
                ),
            )
            eof_cams: set[str] = set()
            next_items: dict[str, tuple[int, float, datetime, np.ndarray, int, bool] | None] = {
                c.id: None for c in self.cameras
            }
            live_clock_origin = time.monotonic()

            for cam in self.cameras:
                if is_live or cam.capture_factory is not None:
                    cam_live = _is_live_source(cam.source) or cam.capture_factory is not None
                    sup = stack.enter_context(
                        StreamSupervisor(
                            cam.source,
                            fps=fps,
                            open_timeout_s=read_timeout_s,
                            read_timeout_s=read_timeout_s,
                            queue_size=live_queue_cap if cam_live else 4,
                            drop_oldest=cam_live,
                            reconnect=cam_live,
                            is_live=cam_live,
                            max_frames=None if cam_live else max_frames,
                            max_duration_s=max_duration_s,
                            capture_factory=cam.capture_factory,
                            stop_event=stop,
                        )
                    )
                    sup.start()
                    supervisors[cam.id] = sup
                    trackers[cam.id] = self._new_local_tracker(1.0 / (fps or 30.0))
                else:
                    clock = MediaClock()
                    gen, rate, _, _, _ = _iter_frames(
                        cam.source, max_frames=max_frames, fps=fps, clock=clock
                    )
                    file_clocks[cam.id] = (clock, 1.0 / rate)
                    stack.callback(gen.close)
                    iters[cam.id] = (gen, cam.time_offset_s)
                    trackers[cam.id] = self._new_local_tracker(1.0 / max(rate, 1e-3))

            def _try_pull(
                cam_id: str, *, wait_s: float = 0.0
            ) -> tuple[int, float, datetime, np.ndarray, int, bool] | None:
                if cam_id in eof_cams:
                    return None
                if cam_id in supervisors:
                    sup = supervisors[cam_id]
                    status, sf = sup.get(timeout_s=wait_s)
                    if status == "eof":
                        eof_cams.add(cam_id)
                        return None
                    if status != "frame" or sf is None:
                        return None
                    # Use one shared capture clock across all live supervisors so per-camera
                    # startup skew never shifts timestamps against each other.
                    base_ts = (
                        (sf.capture_monotonic_s - live_clock_origin)
                        if sup.is_live
                        else sf.timestamp_s
                    )
                    return (
                        sf.frame_idx,
                        base_ts + cam_offsets[cam_id],
                        sf.wall_time_utc,
                        sf.frame_bgr,
                        sf.generation,
                        sf.epoch_reset,
                    )
                gen, offset_s = iters[cam_id]
                try:
                    f_idx, ts_s, frame_bgr = next(gen)
                except StopIteration:
                    eof_cams.add(cam_id)
                    return None
                frames_read[cam_id] += 1
                return (
                    int(f_idx),
                    float(ts_s) + offset_s,
                    datetime.now(timezone.utc),
                    frame_bgr,
                    1,
                    False,
                )

            def _cam_is_active_live(cid: str) -> bool:
                if cid in eof_cams or cid not in supervisors:
                    return False
                sup = supervisors[cid]
                if not sup.is_live:
                    return False
                h = sup.health()
                return h.connected or (h.last_disconnect_reason is None and h.reconnect_count == 0)

            # Prime offline iterators synchronously; live supervisors use bounded non-blocking waits
            # so one offline/reconnecting camera never blocks healthy cameras.
            for cam in self.cameras:
                if cam.id not in supervisors:
                    next_items[cam.id] = _try_pull(cam.id)

            ticks = 0
            total_world_obs = 0
            total_cam_obs = 0
            total_tick_dt_s = 0.0
            prev_tick_ts: float | None = None
            prev_tick_wall: datetime | None = None
            # When each live camera's last processed frame was captured, on the shared clock.
            last_capture_s: dict[str, float] = defaultdict(float)
            # As in single-camera runs, a live camera silent for longer than this was offline.
            offline_after_s = max(2.0, 1.5 / fps) if fps else 2.0
            sync_wait_s = min(0.02, max(0.002, self.sync_tolerance_s * 0.5))

            while not stop.is_set():
                if max_duration_s is not None and (time.perf_counter() - t_start) >= max_duration_s:
                    break
                # Poll any live cameras that don't yet have a buffered frame (non-blocking).
                for cam in self.cameras:
                    if cam.id in supervisors and next_items[cam.id] is None and cam.id not in eof_cams:
                        next_items[cam.id] = _try_pull(cam.id, wait_s=0.0)

                # Discard genuinely stale live frames older than the already-committed fusion window.
                if prev_tick_ts is not None and supervisors:
                    stale_cutoff = prev_tick_ts - self.sync_tolerance_s
                    for cam in self.cameras:
                        if cam.id not in supervisors:
                            continue
                        drains = 0
                        while (
                            next_items[cam.id] is not None
                            and next_items[cam.id][1] < stale_cutoff
                            and drains < 8
                        ):
                            next_items[cam.id] = _try_pull(cam.id, wait_s=0.0)
                            drains += 1
                        if next_items[cam.id] is not None and next_items[cam.id][1] < stale_cutoff:
                            next_items[cam.id] = None

                available = {cid: item for cid, item in next_items.items() if item is not None}
                if not available:
                    if len(eof_cams) >= len(self.cameras):
                        break
                    # Wait briefly on the first non-EOF live camera until any stream produces a frame.
                    for cam in self.cameras:
                        if cam.id in supervisors and cam.id not in eof_cams:
                            next_items[cam.id] = _try_pull(cam.id, wait_s=0.01)
                            if next_items[cam.id] is not None:
                                break
                    continue

                # Watermark holdback for lagging live cameras (negative time_offset_s relative to
                # faster cameras): keep faster cameras buffered until either every lagging camera
                # has delivered a frame or the wall-clock watermark passes raw_tick_ts.
                if supervisors and configured_lag_spread > 0.0:
                    active_live = [c.id for c in self.cameras if _cam_is_active_live(c.id)]
                    max_active_off = max((cam_offsets[cid] for cid in active_live), default=0.0)
                    missing_lagging = [
                        cid
                        for cid in active_live
                        if next_items[cid] is None and cam_offsets[cid] < max_active_off
                    ]
                    if missing_lagging:
                        raw_min = min(item[1] for item in available.values())
                        now_rel = time.monotonic() - live_clock_origin
                        watermark = min(
                            now_rel + cam_offsets[cid] - self.sync_tolerance_s
                            for cid in missing_lagging
                        )
                        if raw_min > watermark:
                            hold_s = min(0.02, max(0.002, raw_min - watermark))
                            hold_deadline = time.monotonic() + hold_s
                            for cid in missing_lagging:
                                rem = hold_deadline - time.monotonic()
                                if rem <= 0.0:
                                    break
                                next_items[cid] = _try_pull(cid, wait_s=rem)
                            continue

                # Give connected sibling live cameras ONE shared bounded deadline to arrive for
                # the same tick; skip currently disconnected cameras so they never throttle healthy ones.
                if supervisors:
                    wait_deadline = time.monotonic() + sync_wait_s
                    for cam in self.cameras:
                        if cam.id not in supervisors or next_items[cam.id] is not None or cam.id in eof_cams:
                            continue
                        if not supervisors[cam.id].health().connected:
                            continue
                        rem = wait_deadline - time.monotonic()
                        if rem <= 0.0:
                            break
                        pulled = _try_pull(cam.id, wait_s=rem)
                        if (
                            pulled is not None
                            and prev_tick_ts is not None
                            and pulled[1] < prev_tick_ts - self.sync_tolerance_s
                        ):
                            pulled = None
                        next_items[cam.id] = pulled
                    available = {cid: item for cid, item in next_items.items() if item is not None}

                # Select frames strictly within sync_tolerance_s of the earliest eligible capture
                # timestamp (raw_tick_ts), and clamp only the published monotonic fusion timestamp.
                raw_tick_ts = min(item[1] for item in available.values())
                tick_ts = raw_tick_ts if prev_tick_ts is None else max(prev_tick_ts, raw_tick_ts)
                tick_wall = min(item[2] for item in available.values())
                if prev_tick_wall is not None:
                    # A camera with a time offset can deliver an older frame after a newer tick.
                    # Rows must never fall before ``closed_through_utc``.
                    tick_wall = max(tick_wall, prev_tick_wall)
                prev_tick_wall = tick_wall
                tick_dt = (
                    1.0 / (fps or 30.0)
                    if prev_tick_ts is None
                    else min(max(tick_ts - prev_tick_ts, 1e-6), 2.0)
                )
                prev_tick_ts = tick_ts
                total_tick_dt_s += tick_dt

                # Collect all cameras whose current frame falls within sync_tolerance_s of raw_tick_ts.
                obs_list: list[WorldObservation] = []
                cam_frames_this_tick: dict[str, np.ndarray] = {}
                for cam in self.cameras:
                    item = next_items.get(cam.id)
                    if item is None or item[1] > raw_tick_ts + self.sync_tolerance_s:
                        continue
                    f_idx, c_ts, _c_wt, frame_bgr, gen_id, epoch_reset = item
                    if world_rolling is not None:
                        after_gap = False
                        if cam.id in supervisors and supervisors[cam.id].is_live:
                            captured_s = c_ts - cam_offsets[cam.id]
                            after_gap = captured_s - last_capture_s[cam.id] > offline_after_s
                            last_capture_s[cam.id] = captured_s
                        world_rolling.record_camera_frame(cam.id, tick_wall, after_gap=after_gap)
                    cam_frames_this_tick[cam.id] = frame_bgr
                    local_trk = trackers[cam.id]
                    if epoch_reset and hasattr(local_trk, "reset"):
                        local_trk.reset()

                    raw_dets = self._detector_for(cam.id).detect(frame_bgr)
                    targets = (
                        raw_dets
                        if self._allowed is None
                        else [d for d in raw_dets if _class_key(d.class_name) in self._allowed]
                    )
                    if self.reid_embedder is not None and targets:
                        people = [d for d in targets if d.class_name.lower() == "person"]
                        if people:
                            embs = self.reid_embedder.encode_images(
                                [_crop(frame_bgr, d.bbox) for d in people]
                            )
                            for d, e in zip(people, embs, strict=True):
                                d.embedding = e
                    local_tracks = local_trk.update(targets, frame_bgr=frame_bgr)

                    # Extract Re-ID embeddings per local track when embedder is active.
                    track_embs: list[np.ndarray | None] = [None] * len(local_tracks)
                    if self.reid_embedder is not None and local_tracks:
                        crops = [
                            _crop(frame_bgr, tr.bbox) if tr.class_name.lower() == "person" else None
                            for tr in local_tracks
                        ]
                        if any(c is not None for c in crops):
                            track_embs = self.reid_embedder.encode_images(crops)

                    hom = self.homographies[cam.id]
                    for tr, emb in zip(local_tracks, track_embs, strict=True):
                        proj = hom.project_with_covariance(
                            tr.foot_point, pixel_sigma=self.pixel_sigma
                        )
                        if proj is None:
                            continue
                        (wx, wy), (cxx, cxy, cyy) = proj
                        obs_list.append(
                            WorldObservation(
                                camera_id=cam.id,
                                local_track_id=int(tr.track_id),
                                class_id=int(tr.class_id),
                                class_name=str(tr.class_name),
                                world_x=wx,
                                world_y=wy,
                                cov_xx=cxx,
                                cov_xy=cxy,
                                cov_yy=cyy,
                                confidence=float(tr.confidence),
                                generation=gen_id,
                                embedding=emb,
                                bbox=tr.bbox,
                                frame_idx=f_idx,
                            )
                        )
                    # Advance this camera (offline: pull next synchronously; live: clear slot for non-blocking poll).
                    next_items[cam.id] = None if cam.id in supervisors else _try_pull(cam.id)

                world_tracks = fusion.update(tick_ts, obs_list)
                # Build (cam_id, local_id) -> (global_id, zone) lookup for camera_tracks.
                local_to_global: dict[tuple[str, int], tuple[int, str | None]] = {}
                for wt in world_tracks:
                    for cid, lid in wt.camera_tracks.items():
                        local_to_global[(cid, lid)] = (wt.global_track_id, wt.zone)

                    if wt.zone is not None:
                        zone_dwell[wt.zone] = zone_dwell.get(wt.zone, 0.0) + tick_dt
                    traj = world_trajs.get(wt.global_track_id)
                    if traj is None:
                        traj = deque(maxlen=128 if bounded_live else None)
                        world_trajs[wt.global_track_id] = traj
                    else:
                        world_trajs.move_to_end(wt.global_track_id)
                    traj.append((wt.world_x, wt.world_y))
                    if bounded_live:
                        while len(world_trajs) > 512:
                            world_trajs.popitem(last=False)

                    wrec = wt.to_record(ticks, tick_ts, tick_wall)
                    total_world_obs += 1
                    if world_rolling is not None:
                        if world_rolling.append_track(wrec):
                            _save_global_cards_snapshot()
                            world_rolling.write_manifest(
                                live=True,
                                health={cid: sup.health().to_dict() for cid, sup in supervisors.items()},
                                line_counts=world_counter.counts if world_counter else {},
                                zone_dwell_totals_s=zone_dwell,
                            )
                    else:
                        world_batch.append(wrec)
                        if len(world_batch) >= 1024:
                            _flush_batches()

                    # Update global track card (respecting anonymize_mode: never write crops when anonymized).
                    card = global_cards.get(wt.global_track_id)
                    if card is None:
                        card = TrackCard(
                            track_id=wt.global_track_id,
                            class_name=wt.class_name,
                            first_frame=ticks,
                            last_frame=ticks,
                            first_timestamp_s=tick_ts,
                            last_timestamp_s=tick_ts,
                            frame_count=1,
                            best_confidence=wt.confidence,
                            best_frame=ticks,
                            best_bbox=(wt.world_x, wt.world_y, wt.world_x, wt.world_y),
                        )
                        global_cards[wt.global_track_id] = card
                    else:
                        card.last_frame = ticks
                        card.last_timestamp_s = tick_ts
                        card.frame_count += 1
                        if wt.confidence > card.best_confidence:
                            card.best_confidence = wt.confidence
                            card.best_frame = ticks
                    if wt.zone is not None:
                        if wt.zone not in card.zones_visited:
                            card.zones_visited.append(wt.zone)
                        card.dwell_seconds[wt.zone] = card.dwell_seconds.get(wt.zone, 0.0) + tick_dt

                # Optional VLM embedding on first/best view for global track search.
                if self.vlm_embedder is not None and world_tracks:
                    obs_by_key = {(o.camera_id, o.local_track_id): o for o in obs_list}
                    for wt in world_tracks:
                        card = global_cards[wt.global_track_id]
                        if card.embedding is not None and card.frame_count % 30 != 0:
                            continue
                        best_o = max(
                            (
                                obs_by_key[(cid, lid)]
                                for cid, lid in wt.camera_tracks.items()
                                if (cid, lid) in obs_by_key
                            ),
                            key=lambda o: o.confidence,
                            default=None,
                        )
                        if best_o is not None and best_o.bbox is not None:
                            f_bgr = cam_frames_this_tick.get(best_o.camera_id)
                            crop = _crop(f_bgr, best_o.bbox) if f_bgr is not None else None
                            vemb = self.vlm_embedder.encode_image(crop) if crop is not None else None
                            if vemb is not None:
                                gid = wt.global_track_id
                                vlm_sums[gid] = vlm_sums.get(gid, 0.0) + vemb
                                unit = _l2_normalize(vlm_sums[gid])
                                card.embedding = [round(float(x), 5) for x in unit.tolist()]

                # Deduplicated world-space line counting (one fused position per global target).
                if world_counter is not None and world_tracks:
                    world_as_tracks = [
                        Track(
                            track_id=wt.global_track_id,
                            bbox=(wt.world_x, wt.world_y, wt.world_x, wt.world_y),
                            confidence=wt.confidence,
                            class_id=wt.class_id,
                            class_name=wt.class_name,
                        )
                        for wt in world_tracks
                    ]
                    for ev in world_counter.update(world_as_tracks, tick_ts):
                        ev_full = {"tick_idx": ticks, "timestamp_s": round(tick_ts, 3), **ev}
                        if world_rolling is not None:
                            ev_full["wall_time_utc"] = _utc_iso(tick_wall)
                        all_events.append(ev_full)
                        if world_rolling is not None:
                            world_rolling.append_event(ev_full)

                for o in obs_list:
                    mapped = local_to_global.get((o.camera_id, o.local_track_id))
                    gid_val = mapped[0] if mapped is not None else -1
                    z_val = mapped[1] if mapped is not None else None
                    x1, y1, x2, y2 = o.bbox or (0.0, 0.0, 0.0, 0.0)
                    crec = {
                        "tick_idx": int(ticks),
                        "frame_idx": int(o.frame_idx),
                        "timestamp_s": round(float(tick_ts), 4),
                        "wall_time_utc": tick_wall,
                        "camera_id": o.camera_id,
                        "generation": int(o.generation),
                        "local_track_id": int(o.local_track_id),
                        "global_track_id": int(gid_val),
                        "class_id": int(o.class_id),
                        "class_name": o.class_name,
                        "confidence": round(float(o.confidence), 4),
                        "x1": round(float(x1), 2),
                        "y1": round(float(y1), 2),
                        "x2": round(float(x2), 2),
                        "y2": round(float(y2), 2),
                        "world_x": round(float(o.world_x), 4),
                        "world_y": round(float(o.world_y), 4),
                        "zone": z_val,
                    }
                    total_cam_obs += 1
                    if cam_rolling is not None:
                        cam_rolling.append_track(crec)
                    else:
                        cam_batch.append(crec)
                        if len(cam_batch) >= 1024:
                            _flush_batches()

                if world_rolling is not None and cam_rolling is not None:
                    world_rolling.mark_complete(tick_wall)
                    cam_rolling.mark_complete(tick_wall)
                ticks += 1
                if bounded_live and ticks % 60 == 0:
                    if world_counter is not None:
                        world_counter.prune_inactive(tick_ts, max_idle_s=60.0)
                    cutoff_tick = ticks - 600
                    evict_gids = [
                        gid for gid, c in global_cards.items() if c.last_frame < cutoff_tick
                    ]
                    if len(global_cards) - len(evict_gids) > 1024:
                        overflow = len(global_cards) - len(evict_gids) - 1024
                        evict_set = set(evict_gids)
                        oldest = sorted(
                            (c.last_frame, gid)
                            for gid, c in global_cards.items()
                            if gid not in evict_set
                        )
                        evict_gids.extend(gid for _, gid in oldest[:overflow])
                    if evict_gids:
                        evicted_dicts: list[dict[str, Any]] = []
                        for gid in sorted(set(evict_gids)):
                            c_ev = global_cards.pop(gid, None)
                            vlm_sums.pop(gid, None)
                            if c_ev is not None:
                                retired_global_cards += 1
                                evicted_dicts.append(c_ev.to_dict(include_embedding=True))
                        if evicted_dicts and world_rolling is not None:
                            world_rolling.append_retired_cards(evicted_dicts)
                    if world_rolling is not None and world_rolling.maybe_rotate(
                        health={cid: sup.health().to_dict() for cid, sup in supervisors.items()},
                        line_counts=world_counter.counts if world_counter else {},
                        zone_dwell_totals_s=zone_dwell,
                    ):
                        _save_global_cards_snapshot()
                    if cam_rolling is not None:
                        cam_rolling.maybe_rotate()
                if max_frames is not None and ticks >= max_frames:
                    break

            _flush_batches()
            health_map = {cid: sup.health().to_dict() for cid, sup in supervisors.items()}
            output_files: dict[str, str] = {}
            if world_rolling is not None:
                mpath = world_rolling.close(
                    health=health_map,
                    line_counts=world_counter.counts if world_counter else {},
                    zone_dwell_totals_s=zone_dwell,
                )
                output_files["manifest"] = str(mpath)
                assert cam_rolling is not None
                cam_rolling.close()
            else:
                output_files["world_tracks"] = str(out_dir / "world_tracks.parquet")
                output_files["camera_tracks"] = str(out_dir / "camera_tracks.parquet")

            fp_png = self._render_world_floorplan(
                out_dir / "floorplan.png",
                {gid: list(pts) for gid, pts in world_trajs.items()},
                zone_dwell,
            )
            output_files["floorplan"] = str(fp_png)

            events_path = out_dir / "events.json"
            _atomic_write_text(events_path, json.dumps(list(all_events), indent=2))
            output_files["events"] = str(events_path)

            _save_global_cards_snapshot()
            output_files["track_cards"] = str(out_dir / "track_cards.json")

            ended_early: dict[str, dict[str, float]] = {}
            for cam in self.cameras:
                sup = supervisors.get(cam.id)
                if sup is not None:
                    if sup.end_reason != "source_ended" or cam.capture_factory is not None:
                        continue
                    clock, frame_s = sup.media_clock, 1.0 / (fps or 30.0)
                elif cam.id in eof_cams and frames_read[cam.id] != max_frames:
                    clock, frame_s = file_clocks[cam.id]
                else:
                    continue
                if clock.last_s is None:
                    continue
                gap = source_ended_early(cam.source, clock.last_s + frame_s)
                if gap is not None:
                    ended_early[cam.id] = gap

            elapsed_s = max(time.perf_counter() - t_start, 1e-6)
            summary = MultiCameraSummary(
                cameras=[c.id for c in self.cameras],
                model=self.model_name,
                tracker=self.tracker_name,
                fusion_backend=fusion.backend,
                device=getattr(self.detector, "active_provider", "custom"),
                ticks=ticks,
                total_world_observations=total_world_obs,
                total_camera_observations=total_cam_obs,
                unique_global_tracks=retired_global_cards + len(global_cards),
                elapsed_s=elapsed_s,
                anonymize_mode=self.anonymize_mode,
                zone_dwell_totals_s=zone_dwell,
                world_line_counts=world_counter.counts if world_counter else {},
                output_files=output_files,
                start_wall_time_utc=start_wall_utc,
                stream_health=health_map,
                sources_ended_early=ended_early,
                avg_tick_dt_s=(total_tick_dt_s / max(1, ticks)) if ticks > 0 else None,
            )
            summary_path = out_dir / "summary.json"
            summary.output_files["summary"] = str(summary_path)
            _atomic_write_text(summary_path, json.dumps(summary.to_dict(), indent=2))
            return summary


__all__ = [
    "CAMERA_TRACKS_SCHEMA",
    "CameraSpec",
    "MultiCameraPipeline",
    "MultiCameraSummary",
    "WORLD_TRACKS_SCHEMA",
    "WorldFusionTracker",
    "WorldObservation",
    "WorldTrack",
    "cosine_similarity",
]
