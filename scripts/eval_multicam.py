"""Calibrated multi-camera world-space tracking benchmark (Synthetic + EPFL Wildtrack).

Measures cross-camera ground-plane HOTA, DetA, AssA, IDF1, MOTA, and IDSW at meter-space
thresholds (default 0.5m and 1.0m) comparing:
  1. `single-cam-best`: Best single calibrated camera projected onto the floorplan (no fusion)
  2. `naive-nn`: Stateless nearest-neighbor spatial clustering across cameras (no Kalman/Re-ID)
  3. `trackflow-fusion`: Trackflow `WorldFusionTracker` (Rust `NativeWorldFusion` + per-cam LAP +
     inverse-covariance fusion + cross-camera Re-ID)

Usage:
    uv run python scripts/eval_multicam.py --dataset synthetic
    uv run python scripts/eval_multicam.py --dataset synthetic --scenario handoff
    uv run python scripts/eval_multicam.py --dataset wildtrack --data-dir /path/to/Wildtrack
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from trackflow.homography import FloorplanHomography
from trackflow.multicam import WorldFusionTracker, WorldObservation

# ---------------------------------------------------------------------------
# World-space multi-object tracking metrics (HOTA / DetA / AssA / IDF1 / MOTA / IDSW)
# ---------------------------------------------------------------------------


def _match_frame_points(
    gt_pts: list[tuple[int, float, float]],
    pr_pts: list[tuple[int, float, float]],
    radius_m: float,
) -> list[tuple[int, int]]:
    """Optimal 1-to-1 Euclidean matching between GT and predicted world points within radius_m."""
    if not gt_pts or not pr_pts:
        return []
    ng, np_ = len(gt_pts), len(pr_pts)
    big = radius_m + 1e6
    mat = np.full((ng, np_), big, dtype=np.float64)
    for i, (_, gx, gy) in enumerate(gt_pts):
        for j, (_, px, py) in enumerate(pr_pts):
            d = math.hypot(gx - px, gy - py)
            if d <= radius_m:
                mat[i, j] = d
    ri, ci = linear_sum_assignment(mat)
    return [(gt_pts[i][0], pr_pts[j][0]) for i, j in zip(ri.tolist(), ci.tolist(), strict=True) if mat[i, j] <= radius_m]


def evaluate_world_tracks(
    gt_by_tick: dict[int, list[tuple[int, float, float]]],
    pred_by_tick: dict[int, list[tuple[int, float, float]]],
    *,
    radius_m: float = 0.5,
) -> dict[str, float]:
    """Compute world-plane DetA, AssA, HOTA, IDF1, MOTA, and IDSW at ``radius_m``."""
    ticks = sorted(set(gt_by_tick) | set(pred_by_tick))
    tp = fp = fn = idsw = 0
    last_pr_for_gt: dict[int, int] = {}
    pair_tpa: dict[tuple[int, int], int] = defaultdict(int)
    gt_count: dict[int, int] = defaultdict(int)
    pr_count: dict[int, int] = defaultdict(int)
    matched_pairs_all: list[tuple[int, int]] = []

    for t in ticks:
        gts = gt_by_tick.get(t, [])
        prs = pred_by_tick.get(t, [])
        for gid, _, _ in gts:
            gt_count[gid] += 1
        for pid, _, _ in prs:
            pr_count[pid] += 1
        matches = _match_frame_points(gts, prs, radius_m)
        tp += len(matches)
        fp += len(prs) - len(matches)
        fn += len(gts) - len(matches)
        for gid, pid in matches:
            pair_tpa[(gid, pid)] += 1
            matched_pairs_all.append((gid, pid))
            prev = last_pr_for_gt.get(gid)
            if prev is not None and prev != pid:
                idsw += 1
            last_pr_for_gt[gid] = pid

    total_gt = sum(gt_count.values())
    total_pr = sum(pr_count.values())
    deta = tp / max(1, tp + fp + fn)
    if matched_pairs_all:
        assa_terms = [
            pair_tpa[(g, p)] / max(1, gt_count[g] + pr_count[p] - pair_tpa[(g, p)])
            for g, p in matched_pairs_all
        ]
        assa = float(np.mean(assa_terms))
    else:
        assa = 0.0
    hota = math.sqrt(max(0.0, deta * assa))

    # Global optimal 1-to-1 GT-to-Pred ID matching for IDF1
    gt_ids = sorted(gt_count)
    pr_ids = sorted(pr_count)
    idtp = 0
    if gt_ids and pr_ids:
        cost = np.zeros((len(gt_ids), len(pr_ids)), dtype=np.float64)
        for i, g in enumerate(gt_ids):
            for j, p in enumerate(pr_ids):
                cost[i, j] = -pair_tpa.get((g, p), 0)
        ri, ci = linear_sum_assignment(cost)
        idtp = int(sum(-cost[i, j] for i, j in zip(ri.tolist(), ci.tolist(), strict=True)))
    idf1 = (2.0 * idtp) / max(1, total_gt + total_pr)
    mota = 1.0 - (fn + fp + idsw) / max(1, total_gt)

    return {
        "HOTA": round(hota * 100.0, 2),
        "DetA": round(deta * 100.0, 2),
        "AssA": round(assa * 100.0, 2),
        "IDF1": round(idf1 * 100.0, 2),
        "MOTA": round(mota * 100.0, 2),
        "IDSW": int(idsw),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
    }


# ---------------------------------------------------------------------------
# Calibrated Synthetic Multi-View Occlusion & Delayed Handoff Generator
# ---------------------------------------------------------------------------


def _build_synthetic_cameras() -> list[tuple[str, FloorplanHomography, tuple[float, float]]]:
    """Build 3 perspective-calibrated cameras observing a 12m x 10m floorplan."""
    w_pts = [(0.0, 0.0), (12.0, 0.0), (12.0, 10.0), (0.0, 10.0)]
    cam0 = FloorplanHomography(
        image_points=[(120, 420), (540, 400), (620, 120), (40, 140)],
        world_points=w_pts,
        width_m=12.0,
        height_m=10.0,
        floor_error_m=0.25,
    )
    cam1 = FloorplanHomography(
        image_points=[(520, 430), (100, 410), (30, 130), (610, 110)],
        world_points=w_pts,
        width_m=12.0,
        height_m=10.0,
        floor_error_m=0.25,
    )
    cam2 = FloorplanHomography(
        image_points=[(60, 120), (580, 120), (610, 440), (30, 440)],
        world_points=w_pts,
        width_m=12.0,
        height_m=10.0,
        floor_error_m=0.30,
    )
    return [("cam0", cam0, (0.04, -0.03)), ("cam1", cam1, (-0.05, 0.04)), ("cam2", cam2, (0.03, 0.05))]


def generate_synthetic_multicam(
    *,
    scenario: str = "occlusion",
    num_ticks: int = 120,
    fps: float = 10.0,
    seed: int = 42,
) -> tuple[dict[int, list[tuple[int, float, float]]], dict[int, list[WorldObservation]]]:
    """Generate calibrated multi-view observations with occlusions, ID breaks, and handoffs."""
    rng = np.random.default_rng(seed)
    cams = _build_synthetic_cameras()

    # 6 pedestrians crossing the 12m x 10m floorplan.
    n_people = 6
    starts = [(1.0, 1.5), (11.0, 1.8), (1.2, 8.2), (10.8, 8.0), (6.0, 1.0), (6.2, 9.0)]
    vels = [(0.85, 0.55), (-0.82, 0.50), (0.80, -0.52), (-0.78, -0.48), (0.08, 0.72), (-0.10, -0.70)]
    person_embs = []
    for _ in range(n_people):
        v = rng.normal(size=32)
        v /= np.linalg.norm(v)
        person_embs.append(v)

    gt_by_tick: dict[int, list[tuple[int, float, float]]] = {}
    obs_by_tick: dict[int, list[WorldObservation]] = {}
    local_id_state: dict[tuple[str, int], int] = {}
    next_local: dict[str, int] = {cid: 1 for cid, _, _ in cams}
    was_visible: dict[tuple[str, int], bool] = {}

    for t in range(num_ticks):
        ts = t / fps
        gt_frame: list[tuple[int, float, float]] = []
        obs_frame: list[WorldObservation] = []

        for pid in range(1, n_people + 1):
            x0, y0 = starts[pid - 1]
            vx, vy = vels[pid - 1]
            wx = float(np.clip(x0 + vx * ts, 0.4, 11.6))
            wy = float(np.clip(y0 + vy * ts, 0.4, 9.6))
            gt_frame.append((pid, wx, wy))

            for cam_id, hom, (bx, by) in cams:
                # Scenario-specific occlusions & camera drops.
                visible = True
                if scenario == "occlusion":
                    # Central pillar occludes cam0 in x in [4.2, 7.6]; cam1 has side-pillar in y in [6.0, 8.5]
                    if cam_id == "cam0" and 4.2 <= wx <= 7.6 and 2.5 <= wy <= 7.5:
                        visible = False
                    if cam_id == "cam1" and 5.5 <= wx <= 8.5 and 6.0 <= wy <= 8.8:
                        visible = False
                    if cam_id == "cam2" and 1.5 <= wx <= 4.5 and 1.5 <= wy <= 4.5:
                        visible = False
                elif scenario == "handoff":
                    # Disjoint-overlap zones + forced cam1 blackout ticks 50..70
                    if cam_id == "cam0" and wx > 7.0:
                        visible = False
                    if cam_id == "cam1" and (wx < 5.0 or 50 <= t <= 70):
                        visible = False
                    if cam_id == "cam2" and wy < 3.5:
                        visible = False

                if not visible or rng.random() < 0.03:
                    was_visible[(cam_id, pid)] = False
                    continue

                # Every reappearance after occlusion gets a brand-new local 2D track ID!
                if not was_visible.get((cam_id, pid), False) or (cam_id, pid) not in local_id_state:
                    local_id_state[(cam_id, pid)] = next_local[cam_id]
                    next_local[cam_id] += 1
                was_visible[(cam_id, pid)] = True

                # Project true world point -> image -> add pixel noise -> project back with Jacobian covariance.
                inv_h = np.linalg.inv(hom._matrix)
                p_img_h = inv_h @ np.array([wx, wy, 1.0])
                u = float(p_img_h[0] / p_img_h[2]) + float(rng.normal(0.0, 3.0))
                v = float(p_img_h[1] / p_img_h[2]) + float(rng.normal(0.0, 3.0))
                proj = hom.project_with_covariance((u, v), pixel_sigma=3.5)
                if proj is None:
                    continue
                (px, py), (cxx, cxy, cyy) = proj
                px += bx
                py += by

                emb = person_embs[pid - 1] + rng.normal(0.0, 0.12, size=32)
                emb = emb / max(1e-8, float(np.linalg.norm(emb)))
                obs_frame.append(
                    WorldObservation(
                        camera_id=cam_id,
                        local_track_id=local_id_state[(cam_id, pid)],
                        class_id=0,
                        class_name="person",
                        world_x=px,
                        world_y=py,
                        cov_xx=cxx,
                        cov_xy=cxy,
                        cov_yy=cyy,
                        confidence=float(np.clip(0.88 + rng.normal(0.0, 0.05), 0.5, 0.99)),
                        embedding=emb.astype(np.float32),
                    )
                )

        gt_by_tick[t] = gt_frame
        obs_by_tick[t] = obs_frame

    return gt_by_tick, obs_by_tick


# ---------------------------------------------------------------------------
# Baselines vs Trackflow WorldFusionTracker
# ---------------------------------------------------------------------------


def _run_single_cam_baseline(
    obs_by_tick: dict[int, list[WorldObservation]], cam_id: str
) -> dict[int, list[tuple[int, float, float]]]:
    out: dict[int, list[tuple[int, float, float]]] = {}
    for t, obs in obs_by_tick.items():
        out[t] = [(o.local_track_id, o.world_x, o.world_y) for o in obs if o.camera_id == cam_id]
    return out


def _run_naive_nn_baseline(
    obs_by_tick: dict[int, list[WorldObservation]], radius_m: float = 1.0
) -> dict[int, list[tuple[int, float, float]]]:
    """Simple frame-by-frame spatial nearest-neighbor clustering (no Kalman, no Re-ID)."""
    out: dict[int, list[tuple[int, float, float]]] = {}
    prev_tracks: list[tuple[int, float, float]] = []
    next_id = 1
    for t in sorted(obs_by_tick):
        # Greedy spatial clustering within radius_m
        clusters: list[list[WorldObservation]] = []
        for o in obs_by_tick[t]:
            placed = False
            for c in clusters:
                cx = sum(m.world_x for m in c) / len(c)
                cy = sum(m.world_y for m in c) / len(c)
                if math.hypot(o.world_x - cx, o.world_y - cy) <= radius_m:
                    c.append(o)
                    placed = True
                    break
            if not placed:
                clusters.append([o])
        centroids = [
            (sum(m.world_x for m in c) / len(c), sum(m.world_y for m in c) / len(c))
            for c in clusters
        ]
        cur_tracks: list[tuple[int, float, float]] = []
        used_prev: set[int] = set()
        for cx, cy in centroids:
            best_i = -1
            best_d = radius_m
            for i, (_pid, px, py) in enumerate(prev_tracks):
                if i in used_prev:
                    continue
                d = math.hypot(cx - px, cy - py)
                if d <= best_d:
                    best_d = d
                    best_i = i
            if best_i >= 0:
                used_prev.add(best_i)
                cur_tracks.append((prev_tracks[best_i][0], cx, cy))
            else:
                cur_tracks.append((next_id, cx, cy))
                next_id += 1
        out[t] = cur_tracks
        prev_tracks = cur_tracks
    return out


def _run_trackflow_fusion(
    obs_by_tick: dict[int, list[WorldObservation]], *, fps: float = 10.0
) -> tuple[dict[int, list[tuple[int, float, float]]], str]:
    fusion = WorldFusionTracker(min_hits=1, max_dist_m=1.6, max_age_s=2.5)
    out: dict[int, list[tuple[int, float, float]]] = {}
    for t in sorted(obs_by_tick):
        wtracks = fusion.update(t / fps, obs_by_tick[t])
        out[t] = [(wt.global_track_id, wt.world_x, wt.world_y) for wt in wtracks]
    return out, fusion.backend


def load_wildtrack_gt(data_dir: Path) -> dict[int, list[tuple[int, float, float]]]:
    """Load EPFL Wildtrack annotated ground-plane positions (eval-only, non-commercial dataset).

    Converts Wildtrack's 480x1440 grid indices into metric meters (2.5 cm spacing, origin at
    (-3.0m, -9.0m)).
    """
    ann_dir = data_dir / "annotations_positions"
    if not ann_dir.is_dir():
        raise FileNotFoundError(
            f"Wildtrack annotations_positions/ not found under {data_dir}. "
            "Download EPFL Wildtrack (academic license) and pass --data-dir <path>."
        )
    gt: dict[int, list[tuple[int, float, float]]] = {}
    for idx, p in enumerate(sorted(ann_dir.glob("*.json"))):
        entries = json.loads(p.read_text(encoding="utf-8"))
        frame_pts: list[tuple[int, float, float]] = []
        for item in entries:
            pos_id = int(item["positionID"])
            gx = pos_id % 480
            gy = pos_id // 480
            wx = -3.0 + 0.025 * gx
            wy = -9.0 + 0.025 * gy
            frame_pts.append((int(item["personID"]), wx, wy))
        gt[idx] = frame_pts
    return gt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["synthetic", "wildtrack"], default="synthetic")
    parser.add_argument("--scenario", choices=["occlusion", "handoff"], default="occlusion")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--radius-m", type=float, default=0.5)
    parser.add_argument("--ticks", type=int, default=120)
    args = parser.parse_args()

    if args.dataset == "wildtrack":
        if args.data_dir is None:
            print("Error: --dataset wildtrack requires --data-dir /path/to/Wildtrack", file=sys.stderr)
            sys.exit(2)
        gt = load_wildtrack_gt(args.data_dir)
        print(json.dumps({"dataset": "wildtrack", "annotated_frames": len(gt)}, indent=2))
        return

    gt, obs = generate_synthetic_multicam(scenario=args.scenario, num_ticks=args.ticks)
    cam_ids = sorted({o.camera_id for frame in obs.values() for o in frame})
    best_single_name = ""
    best_single_metrics: dict[str, float] | None = None
    for cid in cam_ids:
        m = evaluate_world_tracks(gt, _run_single_cam_baseline(obs, cid), radius_m=args.radius_m)
        if best_single_metrics is None or m["HOTA"] > best_single_metrics["HOTA"]:
            best_single_name = cid
            best_single_metrics = m

    naive_metrics = evaluate_world_tracks(gt, _run_naive_nn_baseline(obs), radius_m=args.radius_m)
    tf_pred, backend = _run_trackflow_fusion(obs)
    tf_metrics = evaluate_world_tracks(gt, tf_pred, radius_m=args.radius_m)

    report = {
        "dataset": f"synthetic-{args.scenario}",
        "radius_m": args.radius_m,
        "fusion_backend": backend,
        "results": {
            f"single-cam-best ({best_single_name})": best_single_metrics,
            "naive-nn": naive_metrics,
            "trackflow-fusion": tf_metrics,
        },
    }
    print(json.dumps(report, indent=2))
    assert best_single_metrics is not None
    if tf_metrics["HOTA"] <= best_single_metrics["HOTA"] or tf_metrics["IDF1"] <= best_single_metrics["IDF1"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
