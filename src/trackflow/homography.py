"""4-point floorplan homography calibration, bird's-eye projection, heatmaps, and dwell zones."""

from __future__ import annotations

import json
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(slots=True)
class DwellZone:
    """Named polygon in top-down floorplan coordinates."""

    name: str
    polygon: list[tuple[float, float]]
    color: str = "#38bdf8"

    def contains(self, x: float, y: float) -> bool:
        pts = np.array(self.polygon, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.pointPolygonTest(pts, (float(x), float(y)), False) >= 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "polygon": [[round(float(x), 3), round(float(y), 3)] for x, y in self.polygon],
            "color": self.color,
        }


@dataclass
class FloorplanHomography:
    """Maps 2D camera ground points onto a top-down bird's-eye floorplan via 4-point homography."""

    image_points: list[tuple[float, float]]
    world_points: list[tuple[float, float]]
    width_m: float = 10.0
    height_m: float = 10.0
    zones: list[DwellZone] = field(default_factory=list)
    max_trajectory_points: int | None = None
    max_trajectories: int | None = None
    floor_error_m: float = 0.35
    valid_bounds: tuple[float, float, float, float] | None = None
    _matrix_override: np.ndarray | None = field(default=None, repr=False)
    _matrix: np.ndarray = field(init=False, repr=False)
    _heatmap: np.ndarray = field(init=False, repr=False)
    _trajectories: OrderedDict[int, deque[tuple[float, float]]] = field(
        default_factory=OrderedDict, repr=False
    )
    zone_dwell_totals_s: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not all(np.isfinite(v) and v > 0 for v in (self.width_m, self.height_m)):
            raise ValueError("Floorplan width and height must be positive and finite.")
        if not np.isfinite(self.floor_error_m) or self.floor_error_m < 0:
            raise ValueError("floor_error_m must be finite and nonnegative.")
        if self._matrix_override is not None:
            mat = np.asarray(self._matrix_override, dtype=np.float64)
            if mat.shape != (3, 3) or not np.isfinite(mat).all() or abs(float(np.linalg.det(mat))) < 1e-12:
                raise ValueError("Homography matrix must be a finite invertible 3x3 array.")
            self._matrix = mat
        else:
            if len(self.image_points) != 4 or len(self.world_points) != 4:
                raise ValueError(
                    "FloorplanHomography requires exactly 4 image_points and 4 world_points."
                )
            src = np.array(self.image_points, dtype=np.float32)
            dst = np.array(self.world_points, dtype=np.float32)
            for points in (src, dst):
                if points.shape != (4, 2) or not np.isfinite(points).all():
                    raise ValueError("Calibration points must be finite x, y pairs.")
                if any(
                    cv2.contourArea(points[list(triple)]) == 0 for triple in combinations(range(4), 3)
                ):
                    raise ValueError(
                        "Calibration needs four distinct points with no three on the same line."
                    )
            self._matrix = cv2.getPerspectiveTransform(src, dst)
        self._heatmap = np.zeros((100, 100), dtype=np.float32)
        for z in self.zones:
            self.zone_dwell_totals_s.setdefault(z.name, 0.0)

    @classmethod
    def from_matrix(
        cls,
        matrix: np.ndarray | list[list[float]],
        *,
        width_m: float = 10.0,
        height_m: float = 10.0,
        zones: list[DwellZone] | None = None,
        floor_error_m: float = 0.35,
        valid_bounds: tuple[float, float, float, float] | None = None,
    ) -> FloorplanHomography:
        """Build a :class:`FloorplanHomography` directly from a calibrated 3x3 matrix."""
        mat = np.asarray(matrix, dtype=np.float64)
        return cls(
            image_points=[],
            world_points=[],
            width_m=float(width_m),
            height_m=float(height_m),
            zones=list(zones or []),
            floor_error_m=float(floor_error_m),
            valid_bounds=valid_bounds,
            _matrix_override=mat,
        )

    def fresh(
        self,
        *,
        max_trajectory_points: int | None = None,
        max_trajectories: int | None = None,
    ) -> FloorplanHomography:
        """Reuse this calibration for an independent stream with empty trajectories and dwell totals."""
        return FloorplanHomography(
            self.image_points,
            self.world_points,
            self.width_m,
            self.height_m,
            self.zones,
            max_trajectory_points=(
                self.max_trajectory_points
                if max_trajectory_points is None
                else max_trajectory_points
            ),
            max_trajectories=(
                self.max_trajectories if max_trajectories is None else max_trajectories
            ),
            floor_error_m=self.floor_error_m,
            valid_bounds=self.valid_bounds,
            _matrix_override=self._matrix.copy() if self._matrix_override is not None else None,
        )

    @classmethod
    def from_json(cls, path: str | Path) -> FloorplanHomography:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        zones = [
            DwellZone(
                name=str(z["name"]),
                polygon=[(float(p[0]), float(p[1])) for p in z["polygon"]],
                color=str(z.get("color", "#38bdf8")),
            )
            for z in data.get("zones", [])
        ]
        floor_error_m = float(data.get("floor_error_m", 0.35))
        vb_raw = data.get("valid_bounds")
        valid_bounds = (
            (float(vb_raw[0]), float(vb_raw[1]), float(vb_raw[2]), float(vb_raw[3]))
            if isinstance(vb_raw, list) and len(vb_raw) == 4
            else None
        )
        if "matrix" in data and data["matrix"] is not None:
            return cls.from_matrix(
                data["matrix"],
                width_m=float(data.get("width_m", 10.0)),
                height_m=float(data.get("height_m", 10.0)),
                zones=zones,
                floor_error_m=floor_error_m,
                valid_bounds=valid_bounds,
            )
        img_pts = [(float(p[0]), float(p[1])) for p in data["image_points"]]
        wld_pts = [(float(p[0]), float(p[1])) for p in data["world_points"]]
        width_m = float(data.get("width_m", max(p[0] for p in wld_pts) or 10.0))
        height_m = float(data.get("height_m", max(p[1] for p in wld_pts) or 10.0))
        return cls(
            image_points=img_pts,
            world_points=wld_pts,
            width_m=width_m,
            height_m=height_m,
            zones=zones,
            floor_error_m=floor_error_m,
            valid_bounds=valid_bounds,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "image_points": [
                [round(float(x), 2), round(float(y), 2)] for x, y in self.image_points
            ],
            "world_points": [
                [round(float(x), 3), round(float(y), 3)] for x, y in self.world_points
            ],
            "width_m": round(float(self.width_m), 3),
            "height_m": round(float(self.height_m), 3),
            "zones": [z.to_dict() for z in self.zones],
        }
        if self._matrix_override is not None:
            out["matrix"] = [[float(v) for v in row] for row in self._matrix.tolist()]
        if self.floor_error_m != 0.35:
            out["floor_error_m"] = round(float(self.floor_error_m), 4)
        if self.valid_bounds is not None:
            out["valid_bounds"] = [round(float(v), 3) for v in self.valid_bounds]
        return out

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def project(self, image_xy: tuple[float, float]) -> tuple[float, float]:
        """Project a single 2D image pixel point (e.g. foot point) into floorplan (x, y)."""
        pt = np.array([[[float(image_xy[0]), float(image_xy[1])]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, self._matrix)[0, 0]
        return (float(out[0]), float(out[1]))

    def project_with_covariance(
        self,
        image_xy: tuple[float, float],
        *,
        pixel_sigma: float = 4.0,
        margin_m: float = 5.0,
    ) -> tuple[tuple[float, float], tuple[float, float, float]] | None:
        """Project ``image_xy`` to world meters with 2x2 covariance ``(cxx, cxy, cyy)``.

        Combines analytical homography Jacobian propagation of ``pixel_sigma`` with the
        per-camera ``floor_error_m`` residual floor so biased or far-field views cannot
        over-dominate fusion. Returns ``None`` for unstable near-horizon or out-of-bounds
        projections.
        """
        u, v = float(image_xy[0]), float(image_xy[1])
        h = self._matrix
        w = h[2, 0] * u + h[2, 1] * v + h[2, 2]
        if not np.isfinite(w) or abs(float(w)) < 1e-4:
            return None
        wx = float((h[0, 0] * u + h[0, 1] * v + h[0, 2]) / w)
        wy = float((h[1, 0] * u + h[1, 1] * v + h[1, 2]) / w)
        if not (np.isfinite(wx) and np.isfinite(wy)):
            return None

        bounds = self.valid_bounds or (
            -margin_m,
            -margin_m,
            self.width_m + margin_m,
            self.height_m + margin_m,
        )
        if wx < bounds[0] or wx > bounds[2] or wy < bounds[1] or wy > bounds[3]:
            return None

        inv_w = 1.0 / float(w)
        j00 = (float(h[0, 0]) - wx * float(h[2, 0])) * inv_w
        j01 = (float(h[0, 1]) - wx * float(h[2, 1])) * inv_w
        j10 = (float(h[1, 0]) - wy * float(h[2, 0])) * inv_w
        j11 = (float(h[1, 1]) - wy * float(h[2, 1])) * inv_w

        sp2 = max(0.25, float(pixel_sigma)) ** 2
        floor2 = float(self.floor_error_m) ** 2
        cxx = (j00 * j00 + j01 * j01) * sp2 + floor2
        cxy = (j00 * j10 + j01 * j11) * sp2
        cyy = (j10 * j10 + j11 * j11) * sp2 + floor2
        # Clamp extreme far-field variances so matrix inversion stays well-conditioned.
        max_var = 25.0
        if not (np.isfinite(cxx) and np.isfinite(cxy) and np.isfinite(cyy)):
            return None
        cxx = min(max(cxx, 1e-4), max_var)
        cyy = min(max(cyy, 1e-4), max_var)
        max_cov = 0.99 * float(np.sqrt(cxx * cyy))
        cxy = float(np.clip(cxy, -max_cov, max_cov))
        return (wx, wy), (cxx, cxy, cyy)

    def calibrate_floor_error(
        self,
        held_out_image_points: list[tuple[float, float]],
        held_out_world_points: list[tuple[float, float]],
        *,
        min_floor_m: float = 0.15,
    ) -> float:
        """Estimate and update ``floor_error_m`` from held-out landmark reprojection RMS error."""
        if len(held_out_image_points) != len(held_out_world_points) or not held_out_image_points:
            raise ValueError("Need at least one held-out (image, world) landmark pair.")
        sq_errs = []
        for ipt, wpt in zip(held_out_image_points, held_out_world_points, strict=True):
            px, py = self.project(ipt)
            sq_errs.append((px - wpt[0]) ** 2 + (py - wpt[1]) ** 2)
        rms = float(np.sqrt(np.mean(sq_errs)))
        self.floor_error_m = max(float(min_floor_m), rms)
        return self.floor_error_m

    def locate_zone(self, world_xy: tuple[float, float]) -> str | None:
        for zone in self.zones:
            if zone.contains(world_xy[0], world_xy[1]):
                return zone.name
        return None

    def record(
        self,
        track_id: int,
        world_xy: tuple[float, float],
        zone: str | None,
        dt_s: float = 0.0,
    ) -> None:
        """Accumulate a projected track point into trajectories, heatmap, and dwell totals."""
        wx, wy = world_xy
        traj = self._trajectories.get(track_id)
        if traj is None:
            traj = deque(maxlen=self.max_trajectory_points)
            self._trajectories[track_id] = traj
        else:
            self._trajectories.move_to_end(track_id)
        traj.append((wx, wy))
        if self.max_trajectories is not None:
            while len(self._trajectories) > self.max_trajectories:
                self._trajectories.popitem(last=False)

        gx = int(
            np.clip(
                (wx / max(self.width_m, 1e-3)) * (self._heatmap.shape[1] - 1),
                0,
                self._heatmap.shape[1] - 1,
            )
        )
        gy = int(
            np.clip(
                (wy / max(self.height_m, 1e-3)) * (self._heatmap.shape[0] - 1),
                0,
                self._heatmap.shape[0] - 1,
            )
        )
        self._heatmap[gy, gx] += 1.0

        if zone is not None:
            self.zone_dwell_totals_s[zone] = self.zone_dwell_totals_s.get(zone, 0.0) + max(
                0.0, dt_s
            )

    def relabel_track(self, src_track_id: int, dst_track_id: int) -> None:
        """Fold previously recorded trajectory points from ``src_track_id`` into ``dst_track_id``."""
        if src_track_id == dst_track_id:
            return
        pts = self._trajectories.pop(src_track_id, None)
        if pts:
            traj = self._trajectories.get(dst_track_id)
            if traj is None:
                traj = deque(maxlen=self.max_trajectory_points)
                self._trajectories[dst_track_id] = traj
            else:
                self._trajectories.move_to_end(dst_track_id)
            traj.extend(pts)

    def observe(
        self,
        track_id: int,
        foot_xy: tuple[float, float],
        dt_s: float = 0.0,
    ) -> tuple[tuple[float, float], str | None]:
        """Project a track observation, accumulate heatmap & dwell metrics, and return (world_xy, zone)."""
        world_xy = self.project(foot_xy)
        zone = self.locate_zone(world_xy)
        self.record(track_id, world_xy, zone, dt_s=dt_s)
        return world_xy, zone

    def render_floorplan(
        self, out_path: str | Path, canvas_size: tuple[int, int] = (800, 600)
    ) -> Path:
        """Render a high-contrast bird's-eye floorplan PNG with heatmap, dwell zones, and trajectories."""
        cw, ch = canvas_size
        canvas = np.full((ch, cw, 3), (15, 20, 30), dtype=np.uint8)

        # Draw grid lines (1-meter spacing)
        for mx in range(int(self.width_m) + 1):
            px = int((mx / max(self.width_m, 1e-3)) * (cw - 1))
            cv2.line(canvas, (px, 0), (px, ch), (30, 38, 54), 1)
        for my in range(int(self.height_m) + 1):
            py = int((my / max(self.height_m, 1e-3)) * (ch - 1))
            cv2.line(canvas, (0, py), (cw, py), (30, 38, 54), 1)

        # Overlay smoothed density heatmap
        if float(self._heatmap.max()) > 0:
            heat = cv2.GaussianBlur(self._heatmap, (11, 11), 0)
            norm = np.clip((heat / max(float(heat.max()), 1e-6)) * 255.0, 0, 255).astype(np.uint8)
            resized = cv2.resize(norm, (cw, ch), interpolation=cv2.INTER_CUBIC)
            colored = cv2.applyColorMap(resized, cv2.COLORMAP_INFERNO)
            mask = (resized > 15).astype(np.float32)[:, :, None] * 0.55
            canvas = np.clip(canvas * (1.0 - mask) + colored * mask, 0, 255).astype(np.uint8)

        def to_px(wx: float, wy: float) -> tuple[int, int]:
            x = int(np.clip((wx / max(self.width_m, 1e-3)) * (cw - 1), 0, cw - 1))
            y = int(np.clip((wy / max(self.height_m, 1e-3)) * (ch - 1), 0, ch - 1))
            return (x, y)

        # Draw dwell zones
        for zone in self.zones:
            pts = np.array([to_px(x, y) for x, y in zone.polygon], dtype=np.int32)
            if len(pts) >= 3:
                overlay = canvas.copy()
                cv2.fillPoly(overlay, [pts], (60, 120, 180))
                canvas = cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0)
                cv2.polylines(canvas, [pts], True, (110, 210, 255), 2, cv2.LINE_AA)
                cx, cy = int(pts[:, 0].mean()), int(pts[:, 1].mean())
                dwell = self.zone_dwell_totals_s.get(zone.name, 0.0)
                cv2.putText(
                    canvas,
                    f"{zone.name} ({dwell:.1f}s)",
                    (max(6, cx - 40), max(20, cy)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (230, 245, 255),
                    1,
                    cv2.LINE_AA,
                )

        # Draw trajectories
        palette = [
            (92, 214, 148),
            (250, 173, 72),
            (140, 130, 255),
            (110, 235, 255),
            (255, 130, 210),
        ]
        for tid, pts in self._trajectories.items():
            if len(pts) < 2:
                continue
            color = palette[tid % len(palette)]
            px_pts = np.array([to_px(x, y) for x, y in pts], dtype=np.int32)
            cv2.polylines(canvas, [px_pts], False, color, 2, cv2.LINE_AA)
            cv2.circle(canvas, tuple(px_pts[-1]), 4, (255, 255, 255), -1, cv2.LINE_AA)

        cv2.putText(
            canvas,
            f"Trackflow Bird's-Eye Floorplan ({self.width_m:.1f}m x {self.height_m:.1f}m)",
            (14, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (225, 235, 245),
            1,
            cv2.LINE_AA,
        )
        out = Path(out_path)
        cv2.imwrite(str(out), canvas)
        return out
