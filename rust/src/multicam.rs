//! Native Rust multi-camera world-space sensor fusion (`NativeWorldFusion`).
//!
//! Performs deterministic, camera-order-invariant multi-view fusion on a shared 2D floorplan:
//! 1. Predict all active 4-state `[X, Y, vX, vY]` constant-velocity world targets to `timestamp_s`.
//! 2. Solve one 1-to-1 LAP (`crate::lap::solve_lap`) per camera against the common predicted state,
//!    structurally enforcing <= 1 observation per camera per global target.
//! 3. Update each matched global target simultaneously across all assigned camera views using
//!    inverse-covariance (Information Filter) weighting + Joseph-form Kalman update.
//! 4. Cluster remaining unmatched cross-camera observations with hard same-camera must-not-link
//!    and complete-linkage gating to spawn fused multi-view births.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use pyo3::prelude::*;

use crate::lap::solve_lap;

#[inline]
fn inv_2x2(a: f64, b: f64, d: f64) -> (f64, f64, f64) {
    let det = (a * d - b * b).max(1e-12);
    let inv = 1.0 / det;
    (d * inv, -b * inv, a * inv)
}

#[inline]
fn mahalanobis_sq(dx: f64, dy: f64, sxx: f64, sxy: f64, syy: f64) -> f64 {
    let (ixx, ixy, iyy) = inv_2x2(sxx, sxy, syy);
    (dx * (ixx * dx + ixy * dy) + dy * (ixy * dx + iyy * dy)).max(0.0)
}

fn fuse_measurements(obs: &[&ObsInput]) -> (f64, f64, f64, f64, f64) {
    let mut lxx = 0.0_f64;
    let mut lxy = 0.0_f64;
    let mut lyy = 0.0_f64;
    let mut ex = 0.0_f64;
    let mut ey = 0.0_f64;
    for o in obs {
        let (ixx, ixy, iyy) = inv_2x2(o.cov_xx, o.cov_xy, o.cov_yy);
        lxx += ixx;
        lxy += ixy;
        lyy += iyy;
        ex += ixx * o.world_x + ixy * o.world_y;
        ey += ixy * o.world_x + iyy * o.world_y;
    }
    let (rxx, rxy, ryy) = inv_2x2(lxx, lxy, lyy);
    let zx = rxx * ex + rxy * ey;
    let zy = rxy * ex + ryy * ey;
    (zx, zy, rxx, rxy, ryy)
}

fn l2_normalize(v: &[f64]) -> Option<Vec<f64>> {
    let norm_sq: f64 = v.iter().map(|x| x * x).sum();
    if !norm_sq.is_finite() || norm_sq <= 1e-12 {
        return None;
    }
    let inv = 1.0 / norm_sq.sqrt();
    Some(v.iter().map(|x| x * inv).collect())
}

fn cosine_dist(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 1.0;
    }
    let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    (1.0 - dot).clamp(0.0, 2.0)
}

#[derive(Clone)]
struct ObsInput {
    camera_idx: i64,
    generation: i64,
    local_track_id: i64,
    class_id: i64,
    world_x: f64,
    world_y: f64,
    cov_xx: f64,
    cov_xy: f64,
    cov_yy: f64,
    confidence: f64,
    embedding: Option<Vec<f64>>,
}

#[derive(Clone)]
struct WorldTarget {
    global_id: i64,
    class_id: i64,
    mean: [f64; 4],      // [X, Y, vX, vY]
    cov: [[f64; 4]; 4],  // 4x4 symmetric SPD
    last_timestamp_s: f64,
    hits: i64,
    age: i64,
    missed_s: f64,
    confidence: f64,
    embedding: Option<Vec<f64>>,
    camera_links: HashMap<i64, (i64, i64)>, // camera_idx -> (generation, local_track_id)
    last_camera_tracks: BTreeMap<i64, i64>, // camera_idx -> local_track_id on latest tick
}

impl WorldTarget {
    fn new(
        global_id: i64,
        class_id: i64,
        timestamp_s: f64,
        obs: &[&ObsInput],
        init_vel_var: f64,
    ) -> Self {
        let (zx, zy, rxx, rxy, ryy) = fuse_measurements(obs);
        let mut cov = [[0.0_f64; 4]; 4];
        cov[0][0] = rxx;
        cov[0][1] = rxy;
        cov[1][0] = rxy;
        cov[1][1] = ryy;
        cov[2][2] = init_vel_var;
        cov[3][3] = init_vel_var;

        let mut camera_links = HashMap::new();
        let mut last_camera_tracks = BTreeMap::new();
        let mut max_conf = 0.0_f64;
        let mut emb_sum: Option<Vec<f64>> = None;
        for o in obs {
            camera_links.insert(o.camera_idx, (o.generation, o.local_track_id));
            last_camera_tracks.insert(o.camera_idx, o.local_track_id);
            if o.confidence > max_conf {
                max_conf = o.confidence;
            }
            if let Some(ref e) = o.embedding {
                let w = o.confidence.clamp(0.1, 1.0);
                match &mut emb_sum {
                    None => emb_sum = Some(e.iter().map(|v| v * w).collect()),
                    Some(acc) if acc.len() == e.len() => {
                        for (a, b) in acc.iter_mut().zip(e.iter()) {
                            *a += b * w;
                        }
                    }
                    _ => {}
                }
            }
        }
        let embedding = emb_sum.and_then(|v| l2_normalize(&v));
        Self {
            global_id,
            class_id,
            mean: [zx, zy, 0.0, 0.0],
            cov,
            last_timestamp_s: timestamp_s,
            hits: 1,
            age: 1,
            missed_s: 0.0,
            confidence: max_conf,
            embedding,
            camera_links,
            last_camera_tracks,
        }
    }

    fn predict(&mut self, dt: f64, q_accel: f64) {
        if dt <= 0.0 {
            return;
        }
        self.mean[0] += self.mean[2] * dt;
        self.mean[1] += self.mean[3] * dt;

        // P' = F P F^T + Q
        let p = self.cov;
        let mut fp = [[0.0_f64; 4]; 4];
        for j in 0..4 {
            fp[0][j] = p[0][j] + dt * p[2][j];
            fp[1][j] = p[1][j] + dt * p[3][j];
            fp[2][j] = p[2][j];
            fp[3][j] = p[3][j];
        }
        let mut out = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            out[i][0] = fp[i][0] + dt * fp[i][2];
            out[i][1] = fp[i][1] + dt * fp[i][3];
            out[i][2] = fp[i][2];
            out[i][3] = fp[i][3];
        }
        let q2 = q_accel * q_accel;
        let dt2 = dt * dt;
        let dt3 = dt2 * dt;
        let dt4 = dt2 * dt2;
        let q11 = 0.25 * dt4 * q2;
        let q13 = 0.5 * dt3 * q2;
        let q33 = dt2 * q2;
        out[0][0] += q11;
        out[0][2] += q13;
        out[2][0] += q13;
        out[2][2] += q33;
        out[1][1] += q11;
        out[1][3] += q13;
        out[3][1] += q13;
        out[3][3] += q33;
        self.cov = out;
    }

    fn update_fused(&mut self, timestamp_s: f64, obs: &[&ObsInput], emb_alpha: f64) {
        let (zx, zy, rxx, rxy, ryy) = fuse_measurements(obs);
        let sxx = self.cov[0][0] + rxx;
        let sxy = self.cov[0][1] + rxy;
        let syy = self.cov[1][1] + ryy;
        let (ixx, ixy, iyy) = inv_2x2(sxx, sxy, syy);

        // K = P[:, 0..2] @ S^{-1} (4x2)
        let mut k = [[0.0_f64; 2]; 4];
        for i in 0..4 {
            let p0 = self.cov[i][0];
            let p1 = self.cov[i][1];
            k[i][0] = p0 * ixx + p1 * ixy;
            k[i][1] = p0 * ixy + p1 * iyy;
        }
        let rx = zx - self.mean[0];
        let ry = zy - self.mean[1];
        for i in 0..4 {
            self.mean[i] += k[i][0] * rx + k[i][1] * ry;
        }

        // Joseph-form covariance update: P = (I - KH) P (I - KH)^T + K R K^T
        let mut ikh = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            ikh[i][i] = 1.0;
            ikh[i][0] -= k[i][0];
            ikh[i][1] -= k[i][1];
        }
        let mut tmp = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                let mut s = 0.0;
                for m in 0..4 {
                    s += ikh[i][m] * self.cov[m][j];
                }
                tmp[i][j] = s;
            }
        }
        let mut new_p = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                let mut s = 0.0;
                for m in 0..4 {
                    s += tmp[i][m] * ikh[j][m];
                }
                let kr0 = k[i][0] * rxx + k[i][1] * rxy;
                let kr1 = k[i][0] * rxy + k[i][1] * ryy;
                s += kr0 * k[j][0] + kr1 * k[j][1];
                new_p[i][j] = s;
            }
        }
        for i in 0..4 {
            for j in (i + 1)..4 {
                let avg = 0.5 * (new_p[i][j] + new_p[j][i]);
                new_p[i][j] = avg;
                new_p[j][i] = avg;
            }
        }
        self.cov = new_p;
        self.last_timestamp_s = timestamp_s;
        self.hits += 1;
        self.age += 1;
        self.missed_s = 0.0;

        self.last_camera_tracks.clear();
        let mut max_conf = 0.0_f64;
        let mut emb_sum: Option<Vec<f64>> = None;
        for o in obs {
            self.camera_links
                .insert(o.camera_idx, (o.generation, o.local_track_id));
            self.last_camera_tracks.insert(o.camera_idx, o.local_track_id);
            if o.confidence > max_conf {
                max_conf = o.confidence;
            }
            if let Some(ref e) = o.embedding {
                let w = o.confidence.clamp(0.1, 1.0);
                match &mut emb_sum {
                    None => emb_sum = Some(e.iter().map(|v| v * w).collect()),
                    Some(acc) if acc.len() == e.len() => {
                        for (a, b) in acc.iter_mut().zip(e.iter()) {
                            *a += b * w;
                        }
                    }
                    _ => {}
                }
            }
        }
        self.confidence = max_conf;
        if let Some(new_e) = emb_sum.and_then(|v| l2_normalize(&v)) {
            match &self.embedding {
                Some(prev) if prev.len() == new_e.len() => {
                    let blended: Vec<f64> = prev
                        .iter()
                        .zip(new_e.iter())
                        .map(|(p, n)| emb_alpha * p + (1.0 - emb_alpha) * n)
                        .collect();
                    self.embedding = l2_normalize(&blended);
                }
                _ => self.embedding = Some(new_e),
            }
        }
    }
}

/// Output tuple per active world track:
/// `(global_id, class_id, (x, y, vx, vy), (cov_xx, cov_xy, cov_yy),
///   confidence, hits, age, camera_tracks)`
type WorldTrackTuple = (
    i64,
    i64,
    (f64, f64, f64, f64),
    (f64, f64, f64),
    f64,
    i64,
    i64,
    Vec<(i64, i64)>,
);

/// Raw observation tuple passed from Python:
/// `(camera_idx, generation, local_track_id, class_id, world_x, world_y,
///   cov_xx, cov_xy, cov_yy, confidence, optional_embedding)`
type ObsTuple = (
    i64,
    i64,
    i64,
    i64,
    f64,
    f64,
    f64,
    f64,
    f64,
    f64,
    Option<Vec<f64>>,
);

#[pyclass]
pub struct NativeWorldFusion {
    max_mahalanobis: f64,
    max_dist_m: f64,
    reid_weight: f64,
    max_reid_dist: f64,
    max_age_s: f64,
    min_hits: i64,
    process_noise_accel: f64,
    init_vel_var: f64,
    continuity_bonus: f64,
    emb_alpha: f64,
    next_id: i64,
    targets: Vec<WorldTarget>,
}

#[pymethods]
impl NativeWorldFusion {
    #[new]
    #[pyo3(signature = (
        max_mahalanobis = 9.21,
        max_dist_m = 1.5,
        reid_weight = 0.35,
        max_reid_dist = 0.45,
        max_age_s = 2.0,
        min_hits = 2,
        process_noise_accel = 1.5,
        init_vel_var = 2.0,
        continuity_bonus = 0.08,
        emb_alpha = 0.85,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        max_mahalanobis: f64,
        max_dist_m: f64,
        reid_weight: f64,
        max_reid_dist: f64,
        max_age_s: f64,
        min_hits: i64,
        process_noise_accel: f64,
        init_vel_var: f64,
        continuity_bonus: f64,
        emb_alpha: f64,
    ) -> Self {
        Self {
            max_mahalanobis,
            max_dist_m,
            reid_weight,
            max_reid_dist,
            max_age_s,
            min_hits,
            process_noise_accel,
            init_vel_var,
            continuity_bonus,
            emb_alpha,
            next_id: 1,
            targets: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.next_id = 1;
        self.targets.clear();
    }

    fn update(
        &mut self,
        timestamp_s: f64,
        raw_observations: Vec<ObsTuple>,
    ) -> PyResult<Vec<WorldTrackTuple>> {
        let mut obs: Vec<ObsInput> = Vec::with_capacity(raw_observations.len());
        for row in raw_observations {
            let emb = row.10.and_then(|v| l2_normalize(&v));
            obs.push(ObsInput {
                camera_idx: row.0,
                generation: row.1,
                local_track_id: row.2,
                class_id: row.3,
                world_x: row.4,
                world_y: row.5,
                cov_xx: row.6.max(1e-4),
                cov_xy: row.7,
                cov_yy: row.8.max(1e-4),
                confidence: row.9,
                embedding: emb,
            });
        }
        // Sort deterministically by (camera_idx, generation, local_track_id) so input ordering
        // never perturbs association or birth IDs.
        obs.sort_by_key(|o| (o.camera_idx, o.generation, o.local_track_id));

        // Step 1: Predict all active global targets to the common timestamp.
        let mut dt_by_target: Vec<f64> = Vec::with_capacity(self.targets.len());
        for t in &mut self.targets {
            let dt = (timestamp_s - t.last_timestamp_s).max(0.0);
            dt_by_target.push(dt);
            t.predict(dt, self.process_noise_accel);
        }

        // Group observations by camera_idx.
        let mut by_cam: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
        for (idx, o) in obs.iter().enumerate() {
            by_cam.entry(o.camera_idx).or_default().push(idx);
        }

        let target_obs_cost = |t: &WorldTarget, o: &ObsInput| -> Option<f64> {
            if t.class_id != o.class_id {
                return None;
            }
            let dx = o.world_x - t.mean[0];
            let dy = o.world_y - t.mean[1];
            if dx.hypot(dy) > self.max_dist_m {
                return None;
            }
            let d2 = mahalanobis_sq(
                dx,
                dy,
                t.cov[0][0] + o.cov_xx,
                t.cov[0][1] + o.cov_xy,
                t.cov[1][1] + o.cov_yy,
            );
            if d2 > self.max_mahalanobis {
                return None;
            }
            let geom_cost = d2 / self.max_mahalanobis;
            let mut c = geom_cost;
            if let (Some(ref te), Some(ref oe)) = (&t.embedding, &o.embedding) {
                let cdist = cosine_dist(te, oe);
                if cdist > self.max_reid_dist {
                    return None;
                }
                c = (1.0 - self.reid_weight) * geom_cost
                    + self.reid_weight * (cdist / self.max_reid_dist);
            }
            if t.camera_links.get(&o.camera_idx).copied() == Some((o.generation, o.local_track_id))
            {
                c = (c - self.continuity_bonus).max(0.0);
            }
            if c <= 1.0 { Some(c) } else { None }
        };

        let pair_obs_compatible = |o: &ObsInput, prev: &ObsInput| -> bool {
            let dx = o.world_x - prev.world_x;
            let dy = o.world_y - prev.world_y;
            if dx.hypot(dy) > self.max_dist_m {
                return false;
            }
            let d2 = mahalanobis_sq(
                dx,
                dy,
                o.cov_xx + prev.cov_xx,
                o.cov_xy + prev.cov_xy,
                o.cov_yy + prev.cov_yy,
            );
            if d2 > self.max_mahalanobis {
                return false;
            }
            // Two single-frame noisy crops have ~sqrt(2) higher variance than crop-vs-EMA.
            if let (Some(ref ea), Some(ref eb)) = (&o.embedding, &prev.embedding) {
                if cosine_dist(ea, eb) > self.max_reid_dist * 1.5 {
                    return false;
                }
            }
            true
        };

        // Step 2: Independent per-camera 1-to-1 LAP against the same predicted state.
        let n_targets = self.targets.len();
        let mut assigned_to_target: Vec<Vec<(f64, usize)>> = vec![Vec::new(); n_targets];
        let mut unmatched_obs: Vec<usize> = Vec::new();

        if n_targets > 0 {
            for cam_obs_idxs in by_cam.values() {
                let nc = cam_obs_idxs.len();
                let mut cost = vec![f64::INFINITY; n_targets * nc];
                for (ti, t) in self.targets.iter().enumerate() {
                    let row_base = ti * nc;
                    for (ci, &oi) in cam_obs_idxs.iter().enumerate() {
                        if let Some(c) = target_obs_cost(t, &obs[oi]) {
                            cost[row_base + ci] = c;
                        }
                    }
                }
                let (matches, _ur, uc) = solve_lap(&cost, n_targets, nc, 1.0)
                    .unwrap_or_else(|_| (Vec::new(), (0..n_targets).collect(), (0..nc).collect()));
                for (ti, ci) in matches {
                    assigned_to_target[ti].push((cost[ti * nc + ci], cam_obs_idxs[ci]));
                }
                for ci in uc {
                    unmatched_obs.push(cam_obs_idxs[ci]);
                }
            }
        } else {
            unmatched_obs.extend(0..obs.len());
        }

        // Step 2b: Pairwise cross-camera mutual-compatibility gate across views matched to the
        // same target (prevents fusing two distinct people > max_dist_m apart via their midpoint).
        let mut accepted_for_target: Vec<Vec<usize>> = vec![Vec::new(); n_targets];
        let mut rejected_obs: Vec<usize> = Vec::new();
        for (ti, mut cands) in assigned_to_target.into_iter().enumerate() {
            if cands.len() <= 1 {
                accepted_for_target[ti] = cands.into_iter().map(|(_, oi)| oi).collect();
                continue;
            }
            cands.sort_by(|a, b| {
                let oa = &obs[a.1];
                let ob = &obs[b.1];
                a.0.total_cmp(&b.0)
                    .then_with(|| oa.camera_idx.cmp(&ob.camera_idx))
                    .then_with(|| oa.local_track_id.cmp(&ob.local_track_id))
            });
            let mut clique: Vec<usize> = Vec::with_capacity(cands.len());
            for (_c, oi) in cands {
                let o = &obs[oi];
                if clique.iter().all(|&oj| pair_obs_compatible(o, &obs[oj])) {
                    clique.push(oi);
                } else {
                    rejected_obs.push(oi);
                }
            }
            accepted_for_target[ti] = clique;
        }

        // Step 2c: Retry Step 2b-rejected observations against compatible existing targets whose
        // camera slot is free before falling through to new target birth.
        if !rejected_obs.is_empty() && n_targets > 0 {
            rejected_obs.sort_unstable();
            let mut retry_pairs: Vec<(f64, usize, i64, usize)> = Vec::new();
            for &oi in &rejected_obs {
                let o = &obs[oi];
                for (ti, t) in self.targets.iter().enumerate() {
                    if accepted_for_target[ti]
                        .iter()
                        .any(|&oj| obs[oj].camera_idx == o.camera_idx)
                    {
                        continue;
                    }
                    if let Some(c) = target_obs_cost(t, o) {
                        if accepted_for_target[ti]
                            .iter()
                            .all(|&oj| pair_obs_compatible(o, &obs[oj]))
                        {
                            retry_pairs.push((c, oi, t.global_id, ti));
                        }
                    }
                }
            }
            retry_pairs.sort_by(|a, b| {
                a.0.total_cmp(&b.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            let mut reassigned: Vec<bool> = vec![false; obs.len()];
            for (_c, oi, _gid, ti) in retry_pairs {
                if reassigned[oi] {
                    continue;
                }
                let o = &obs[oi];
                if accepted_for_target[ti]
                    .iter()
                    .any(|&oj| obs[oj].camera_idx == o.camera_idx)
                {
                    continue;
                }
                if accepted_for_target[ti]
                    .iter()
                    .all(|&oj| pair_obs_compatible(o, &obs[oj]))
                {
                    accepted_for_target[ti].push(oi);
                    reassigned[oi] = true;
                }
            }
            for oi in rejected_obs {
                if !reassigned[oi] {
                    unmatched_obs.push(oi);
                }
            }
        }
        unmatched_obs.sort_unstable();

        // Step 3: Simultaneous inverse-covariance update for matched targets; age unmatched ones.
        let mut keep_targets: Vec<WorldTarget> = Vec::with_capacity(self.targets.len());
        for (ti, mut t) in self.targets.drain(..).enumerate() {
            let obs_idxs = &accepted_for_target[ti];
            if !obs_idxs.is_empty() {
                let refs: Vec<&ObsInput> = obs_idxs.iter().map(|&oi| &obs[oi]).collect();
                t.update_fused(timestamp_s, &refs, self.emb_alpha);
                keep_targets.push(t);
            } else {
                t.last_camera_tracks.clear();
                t.missed_s += dt_by_target[ti];
                t.age += 1;
                t.last_timestamp_s = timestamp_s;
                let max_miss = if t.hits >= self.min_hits {
                    self.max_age_s
                } else {
                    self.max_age_s.min(0.5)
                };
                if t.missed_s <= max_miss {
                    keep_targets.push(t);
                }
            }
        }
        self.targets = keep_targets;

        // Step 4: Cross-camera complete-linkage clustering for unmatched observations (births).
        if !unmatched_obs.is_empty() {
            let m = unmatched_obs.len();
            let mut valid_pair: HashMap<(usize, usize), f64> = HashMap::new();
            let mut edges: Vec<(f64, i64, i64, usize, usize)> = Vec::new();
            for a in 0..m {
                let oa = &obs[unmatched_obs[a]];
                for b in (a + 1)..m {
                    let ob = &obs[unmatched_obs[b]];
                    if oa.camera_idx == ob.camera_idx || oa.class_id != ob.class_id {
                        continue;
                    }
                    let dx = oa.world_x - ob.world_x;
                    let dy = oa.world_y - ob.world_y;
                    let dist = dx.hypot(dy);
                    if dist > self.max_dist_m {
                        continue;
                    }
                    let d2 = mahalanobis_sq(
                        dx,
                        dy,
                        oa.cov_xx + ob.cov_xx,
                        oa.cov_xy + ob.cov_xy,
                        oa.cov_yy + ob.cov_yy,
                    );
                    if d2 > self.max_mahalanobis {
                        continue;
                    }
                    let geom_cost = d2 / self.max_mahalanobis;
                    let mut c = geom_cost;
                    if let (Some(ref ea), Some(ref eb)) = (&oa.embedding, &ob.embedding) {
                        let cdist = cosine_dist(ea, eb);
                        if cdist > self.max_reid_dist {
                            continue;
                        }
                        c = (1.0 - self.reid_weight) * geom_cost
                            + self.reid_weight * (cdist / self.max_reid_dist);
                    }
                    if c <= 1.0 {
                        valid_pair.insert((a, b), c);
                        valid_pair.insert((b, a), c);
                        edges.push((c, oa.camera_idx, ob.camera_idx, a, b));
                    }
                }
            }
            edges.sort_by(|x, y| {
                x.0.total_cmp(&y.0)
                    .then_with(|| x.1.cmp(&y.1))
                    .then_with(|| x.2.cmp(&y.2))
                    .then_with(|| x.3.cmp(&y.3))
                    .then_with(|| x.4.cmp(&y.4))
            });

            let mut cluster_of: Vec<usize> = (0..m).collect();
            let mut members: Vec<Vec<usize>> = (0..m).map(|i| vec![i]).collect();
            let mut cams_of: Vec<BTreeSet<i64>> = (0..m)
                .map(|i| {
                    let mut s = BTreeSet::new();
                    s.insert(obs[unmatched_obs[i]].camera_idx);
                    s
                })
                .collect();

            for (_c, _ca, _cb, a, b) in edges {
                let ra = cluster_of[a];
                let rb = cluster_of[b];
                if ra == rb {
                    continue;
                }
                // Hard same-camera must-not-link constraint.
                if !cams_of[ra].is_disjoint(&cams_of[rb]) {
                    continue;
                }
                // Complete-linkage check: every cross-cluster pair must be mutually gated.
                let mut all_ok = true;
                'outer: for &u in &members[ra] {
                    for &v in &members[rb] {
                        if !valid_pair.contains_key(&(u, v)) {
                            all_ok = false;
                            break 'outer;
                        }
                    }
                }
                if !all_ok {
                    continue;
                }
                let (dst, src) = if ra < rb { (ra, rb) } else { (rb, ra) };
                let moved = std::mem::take(&mut members[src]);
                for &u in &moved {
                    cluster_of[u] = dst;
                }
                members[dst].extend(moved);
                let moved_cams = std::mem::take(&mut cams_of[src]);
                cams_of[dst].extend(moved_cams);
            }

            let mut clusters: Vec<Vec<usize>> =
                members.into_iter().filter(|g| !g.is_empty()).collect();
            clusters.sort_by_key(|g| {
                g.iter()
                    .map(|&i| {
                        let o = &obs[unmatched_obs[i]];
                        (o.camera_idx, o.generation, o.local_track_id)
                    })
                    .min()
                    .unwrap()
            });

            for grp in clusters {
                let refs: Vec<&ObsInput> = grp.iter().map(|&i| &obs[unmatched_obs[i]]).collect();
                let gid = self.next_id;
                self.next_id += 1;
                let cls_id = refs[0].class_id;
                self.targets.push(WorldTarget::new(
                    gid,
                    cls_id,
                    timestamp_s,
                    &refs,
                    self.init_vel_var,
                ));
            }
        }

        // Step 5: Emit confirmed targets observed on this tick (plus single-view confirmed births
        // if min_hits <= 1, or multi-view fused births immediately when seen by >= 2 cameras).
        let mut out: Vec<WorldTrackTuple> = Vec::new();
        for t in &self.targets {
            if t.last_camera_tracks.is_empty() {
                continue;
            }
            let confirmed = t.hits >= self.min_hits || t.last_camera_tracks.len() >= 2;
            if !confirmed {
                continue;
            }
            let cam_tracks: Vec<(i64, i64)> = t
                .last_camera_tracks
                .iter()
                .map(|(&c, &lid)| (c, lid))
                .collect();
            out.push((
                t.global_id,
                t.class_id,
                (t.mean[0], t.mean[1], t.mean[2], t.mean[3]),
                (t.cov[0][0], t.cov[0][1], t.cov[1][1]),
                t.confidence,
                t.hits,
                t.age,
                cam_tracks,
            ));
        }
        out.sort_by_key(|row| row.0);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simultaneous_two_cam_birth_fuses_to_single_global_id() {
        let mut fusion = NativeWorldFusion::new(9.21, 1.5, 0.35, 0.45, 2.0, 2, 1.5, 2.0, 0.08, 0.85);
        let obs = vec![
            (0, 1, 10, 0, 5.0, 4.0, 0.16, 0.0, 0.16, 0.9, None),
            (1, 1, 20, 0, 5.2, 4.1, 0.16, 0.0, 0.16, 0.85, None),
        ];
        let tracks = fusion.update(0.0, obs).unwrap();
        assert_eq!(tracks.len(), 1);
        assert_eq!(tracks[0].0, 1);
        assert!((tracks[0].2 .0 - 5.1).abs() < 1e-6);
        assert_eq!(tracks[0].7, vec![(0, 10), (1, 20)]);
    }

    #[test]
    fn same_camera_observations_never_merge() {
        let mut fusion = NativeWorldFusion::new(9.21, 1.5, 0.35, 0.45, 2.0, 1, 1.5, 2.0, 0.08, 0.85);
        let obs = vec![
            (0, 1, 1, 0, 5.0, 4.0, 0.25, 0.0, 0.25, 0.9, None),
            (0, 1, 2, 0, 5.05, 4.02, 0.25, 0.0, 0.25, 0.9, None),
        ];
        let tracks = fusion.update(0.0, obs).unwrap();
        assert_eq!(tracks.len(), 2);
    }

    #[test]
    fn camera_occlusion_resolved_geometrically_by_second_camera() {
        let mut fusion = NativeWorldFusion::new(9.21, 1.5, 0.35, 0.45, 2.0, 1, 1.5, 2.0, 0.08, 0.85);
        // Frame 0..4: both cameras see person walking along x = 2 + 1.0*t
        for step in 0..5 {
            let t = step as f64 * 0.1;
            let x = 2.0 + 1.0 * t;
            let tracks = fusion
                .update(
                    t,
                    vec![
                        (0, 1, 1, 0, x, 3.0, 0.16, 0.0, 0.16, 0.9, None),
                        (1, 1, 5, 0, x + 0.05, 3.02, 0.16, 0.0, 0.16, 0.9, None),
                    ],
                )
                .unwrap();
            assert_eq!(tracks.len(), 1);
            assert_eq!(tracks[0].0, 1);
        }
        // Frame 5..9: Camera 0 occluded (drops person); Camera 1 keeps global ID 1 alive!
        for step in 5..10 {
            let t = step as f64 * 0.1;
            let x = 2.0 + 1.0 * t;
            let tracks = fusion
                .update(t, vec![(1, 1, 5, 0, x, 3.0, 0.16, 0.0, 0.16, 0.9, None)])
                .unwrap();
            assert_eq!(tracks.len(), 1);
            assert_eq!(tracks[0].0, 1);
        }
        // Frame 10: Camera 0 re-acquires with a NEW local ID 99 -> geometrically re-attaches to global ID 1!
        let tracks = fusion
            .update(
                1.0,
                vec![
                    (0, 1, 99, 0, 3.0, 3.0, 0.16, 0.0, 0.16, 0.9, None),
                    (1, 1, 5, 0, 3.02, 3.01, 0.16, 0.0, 0.16, 0.9, None),
                ],
            )
            .unwrap();
        assert_eq!(tracks.len(), 1);
        assert_eq!(tracks[0].0, 1);
        assert_eq!(tracks[0].7, vec![(0, 99), (1, 5)]);
    }
}
