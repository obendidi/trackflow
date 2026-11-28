//! Native 1-call-per-frame Rust engine for NonLinearTracker (`nltrack`).

use std::collections::{HashMap, HashSet, VecDeque};

use pyo3::prelude::*;
use pyo3::types::PyList;

use crate::iou::{box_expand, box_hmiou, box_ioa, box_iou};
use crate::kalman::{Box4, XywhKalmanFilter};
use crate::lap::assign_similarity;
use crate::trackers::{
    check_switch_event, events_to_py, extract_detections, extract_warp, tracks_to_py, DetIn,
    EventRec, TrackOut,
};

#[inline(always)]
fn direction(a: Box4, b: Box4) -> [f64; 2] {
    let dx = 0.5 * ((b[0] + b[2]) - (a[0] + a[2]));
    let dy = 0.5 * ((b[1] + b[3]) - (a[1] + a[3]));
    let norm = dy.hypot(dx);
    if norm < 1.0 {
        [0.0, 0.0]
    } else {
        [dy / norm, dx / norm]
    }
}

#[inline(always)]
fn warp_box(b: Box4, rot: [[f64; 2]; 2], trans: [f64; 2], scale: f64) -> Box4 {
    let ox = (b[0] + b[2]) * 0.5;
    let oy = (b[1] + b[3]) * 0.5;
    let cx = rot[0][0] * ox + rot[0][1] * oy + trans[0];
    let cy = rot[1][0] * ox + rot[1][1] * oy + trans[1];
    let hw = ((b[2] - b[0]) * scale * 0.5).max(0.5);
    let hh = ((b[3] - b[1]) * scale * 0.5).max(0.5);
    [cx - hw, cy - hh, cx + hw, cy + hh]
}

#[inline(always)]
fn expanded_pair_iou_hmiou(t: &Box4, d: &Box4, exp: f64) -> (f64, f64) {
    let tw = t[2] - t[0];
    let th = t[3] - t[1];
    let dw = d[2] - d[0];
    let dh = d[3] - d[1];

    let tx1 = t[0] - exp * tw;
    let ty1 = t[1] - exp * th;
    let tx2 = t[2] + exp * tw;
    let ty2 = t[3] + exp * th;

    let dx1 = d[0] - exp * dw;
    let dy1 = d[1] - exp * dh;
    let dx2 = d[2] + exp * dw;
    let dy2 = d[3] + exp * dh;

    let iw = (tx2.min(dx2) - tx1.max(dx1)).max(0.0);
    let ih = (ty2.min(dy2) - ty1.max(dy1)).max(0.0);
    let inter = iw * ih;
    let area_t = (tx2 - tx1).max(0.0) * (ty2 - ty1).max(0.0);
    let area_d = (dx2 - dx1).max(0.0) * (dy2 - dy1).max(0.0);
    let iou = inter / (area_t + area_d - inter).max(1e-6);

    let v_inter = (t[3].min(d[3]) - t[1].max(d[1])).max(0.0);
    let v_union = (t[3].max(d[3]) - t[1].min(d[1])).max(1e-6);
    let hmiou = iou * (0.75 + 0.25 * (v_inter / v_union));
    (iou, hmiou)
}

fn mutual_best_assign(
    sim: &[f64],
    valid: &[bool],
    n: usize,
    m: usize,
) -> (Vec<(usize, usize)>, Vec<usize>, Vec<usize>) {
    if n == 0 || m == 0 {
        return (Vec::new(), (0..n).collect(), (0..m).collect());
    }
    let mut row_alive = vec![true; n];
    let mut col_alive = vec![true; m];
    let mut matches: Vec<(usize, usize)> = Vec::new();

    let mut sub_r = Vec::with_capacity(n);
    let mut sub_c = Vec::with_capacity(m);
    let mut row_best_c = Vec::with_capacity(n);
    let mut row_best_v = Vec::with_capacity(n);
    let mut col_best_r = Vec::with_capacity(m);
    let mut col_best_v = Vec::with_capacity(m);

    loop {
        sub_r.clear();
        for (i, &alive) in row_alive.iter().enumerate() {
            if alive {
                sub_r.push(i);
            }
        }
        sub_c.clear();
        for (j, &alive) in col_alive.iter().enumerate() {
            if alive {
                sub_c.push(j);
            }
        }
        if sub_r.is_empty() || sub_c.is_empty() {
            break;
        }
        let nr = sub_r.len();
        let nc = sub_c.len();
        row_best_c.clear();
        row_best_c.resize(nr, 0);
        row_best_v.clear();
        row_best_v.resize(nr, f64::NEG_INFINITY);
        col_best_r.clear();
        col_best_r.resize(nc, 0);
        col_best_v.clear();
        col_best_v.resize(nc, f64::NEG_INFINITY);

        for (rl, &r) in sub_r.iter().enumerate() {
            let base = r * m;
            for (cl, &c) in sub_c.iter().enumerate() {
                let idx = base + c;
                let v = if valid[idx] {
                    sim[idx]
                } else {
                    f64::NEG_INFINITY
                };
                if v > row_best_v[rl] {
                    row_best_v[rl] = v;
                    row_best_c[rl] = cl;
                }
                if v > col_best_v[cl] {
                    col_best_v[cl] = v;
                    col_best_r[cl] = rl;
                }
            }
        }

        let mut found = false;
        for rl in 0..nr {
            if !row_best_v[rl].is_finite() {
                continue;
            }
            let cl = row_best_c[rl];
            if col_best_r[cl] == rl {
                let r_idx = sub_r[rl];
                let c_idx = sub_c[cl];
                matches.push((r_idx, c_idx));
                row_alive[r_idx] = false;
                col_alive[c_idx] = false;
                found = true;
            }
        }
        if !found {
            break;
        }
    }

    let mut rem_r: Vec<usize> = (0..n).filter(|&i| row_alive[i]).collect();
    let mut rem_c: Vec<usize> = (0..m).filter(|&j| col_alive[j]).collect();
    if !rem_r.is_empty() && !rem_c.is_empty() {
        let nr = rem_r.len();
        let nc = rem_c.len();
        let mut sub_sim = Vec::with_capacity(nr * nc);
        let mut sub_val = Vec::with_capacity(nr * nc);
        for &r in &rem_r {
            let base = r * m;
            for &c in &rem_c {
                sub_sim.push(sim[base + c]);
                sub_val.push(valid[base + c]);
            }
        }
        let (sub_m, left_r, left_c) = assign_similarity(&sub_sim, &sub_val, nr, nc);
        for (ri, ci) in sub_m {
            matches.push((rem_r[ri], rem_c[ci]));
        }
        rem_r = left_r.into_iter().map(|i| rem_r[i]).collect();
        rem_c = left_c.into_iter().map(|j| rem_c[j]).collect();
    }
    (matches, rem_r, rem_c)
}

#[derive(Clone)]
struct NlMotion {
    kf: XywhKalmanFilter,
    delta_t: i64,
    vel_damp: f64,
    observations: Vec<(i64, Box4)>,
    last_observation: Box4,
    direction: [f64; 2],
    frozen: Option<([f64; 8], [[f64; 8]; 8])>,
    missed: i64,
}

impl NlMotion {
    fn new(bbox: Box4, delta_t: i64, vel_damp: f64) -> Self {
        Self {
            kf: XywhKalmanFilter::new(bbox, true, 0.03),
            delta_t,
            vel_damp,
            observations: vec![(0, bbox)],
            last_observation: bbox,
            direction: [0.0, 0.0],
            frozen: None,
            missed: 0,
        }
    }

    #[inline(always)]
    fn bbox(&self) -> Box4 {
        self.kf.bbox()
    }

    #[inline(always)]
    fn predict(&mut self, is_lost: bool) {
        if is_lost {
            self.kf.mean[4] *= self.vel_damp;
            self.kf.mean[5] *= self.vel_damp;
            self.kf.mean[6] = 0.0;
            self.kf.mean[7] = 0.0;
        }
        self.kf.predict();
    }

    fn apply_camera_warp(&mut self, warp: &[[f64; 3]; 2]) {
        let rot = [[warp[0][0], warp[0][1]], [warp[1][0], warp[1][1]]];
        let trans = [warp[0][2], warp[1][2]];
        let det = rot[0][0] * rot[1][1] - rot[0][1] * rot[1][0];
        let scale = det.abs().sqrt();
        if scale <= 1e-6 {
            return;
        }
        self.kf.apply_camera_warp(warp);
        if let Some((mut fm, fc)) = self.frozen {
            let mx0 = rot[0][0] * fm[0] + rot[0][1] * fm[1] + trans[0];
            let mx1 = rot[1][0] * fm[0] + rot[1][1] * fm[1] + trans[1];
            fm[0] = mx0;
            fm[1] = mx1;
            fm[2] *= scale;
            fm[3] *= scale;
            let vx0 = rot[0][0] * fm[4] + rot[0][1] * fm[5];
            let vx1 = rot[1][0] * fm[4] + rot[1][1] * fm[5];
            fm[4] = vx0;
            fm[5] = vx1;
            fm[6] *= scale;
            fm[7] *= scale;

            let mut tmp = [[0.0_f64; 8]; 8];
            for col in 0..8 {
                tmp[0][col] = rot[0][0] * fc[0][col] + rot[0][1] * fc[1][col];
                tmp[1][col] = rot[1][0] * fc[0][col] + rot[1][1] * fc[1][col];
                tmp[2][col] = scale * fc[2][col];
                tmp[3][col] = scale * fc[3][col];
                tmp[4][col] = rot[0][0] * fc[4][col] + rot[0][1] * fc[5][col];
                tmp[5][col] = rot[1][0] * fc[4][col] + rot[1][1] * fc[5][col];
                tmp[6][col] = scale * fc[6][col];
                tmp[7][col] = scale * fc[7][col];
            }
            let mut new_fc = [[0.0_f64; 8]; 8];
            for row in 0..8 {
                new_fc[row][0] = tmp[row][0] * rot[0][0] + tmp[row][1] * rot[0][1];
                new_fc[row][1] = tmp[row][0] * rot[1][0] + tmp[row][1] * rot[1][1];
                new_fc[row][2] = tmp[row][2] * scale;
                new_fc[row][3] = tmp[row][3] * scale;
                new_fc[row][4] = tmp[row][4] * rot[0][0] + tmp[row][5] * rot[0][1];
                new_fc[row][5] = tmp[row][4] * rot[1][0] + tmp[row][5] * rot[1][1];
                new_fc[row][6] = tmp[row][6] * scale;
                new_fc[row][7] = tmp[row][7] * scale;
            }
            self.frozen = Some((fm, new_fc));
        }
        if self.direction[0].hypot(self.direction[1]) > 1e-6 {
            let vx = rot[0][0] * self.direction[1] + rot[0][1] * self.direction[0];
            let vy = rot[1][0] * self.direction[1] + rot[1][1] * self.direction[0];
            let vn = vx.hypot(vy);
            if vn > 1e-6 {
                self.direction = [vy / vn, vx / vn];
            }
        }
        self.last_observation = warp_box(self.last_observation, rot, trans, scale);
        for (_, b) in &mut self.observations {
            *b = warp_box(*b, rot, trans, scale);
        }
    }

    #[inline(always)]
    fn reference_observation(&self, age: i64) -> Box4 {
        for dt in (1..=self.delta_t).rev() {
            let target = age - dt;
            if let Some(&(_, b)) = self.observations.iter().find(|&&(a, _)| a == target) {
                return b;
            }
        }
        self.last_observation
    }

    #[inline(always)]
    fn miss(&mut self) {
        if self.frozen.is_none() {
            self.frozen = Some((self.kf.mean, self.kf.cov));
        }
        self.missed += 1;
    }

    fn update(&mut self, bbox: Box4, age: i64, confidence: f64) {
        let ref_obs = self.reference_observation(age);
        self.direction = direction(ref_obs, bbox);
        if let Some((fm, fc)) = self.frozen.take() {
            self.kf.mean = fm;
            self.kf.cov = fc;
            let gap = self.missed + 1;
            self.missed = 0;
            let [x0a, y0a, x0b, y0b] = self.last_observation;
            let [x1a, y1a, x1b, y1b] = bbox;
            for step in 1..=gap {
                let f = step as f64 / gap as f64;
                let interp = [
                    x0a + f * (x1a - x0a),
                    y0a + f * (y1a - y0a),
                    x0b + f * (x1b - x0b),
                    y0b + f * (y1b - y0b),
                ];
                let step_conf = if step == gap {
                    confidence
                } else {
                    confidence.min(0.85)
                };
                self.kf.update(interp, step_conf);
                if step < gap {
                    self.kf.predict();
                }
            }
        } else {
            self.kf.update(bbox, confidence);
        }
        self.last_observation = bbox;
        if let Some(slot) = self.observations.iter_mut().find(|(a, _)| *a == age) {
            slot.1 = bbox;
        } else {
            self.observations.push((age, bbox));
        }
        let oldest = age + 1 - self.delta_t;
        self.observations.retain(|&(a, _)| a >= oldest);
    }
}

struct NlTrack {
    uid: i64,
    motion: NlMotion,
    confidence: f64,
    class_id: i64,
    class_name: String,
    start_frame: i64,
    peak_height: f64,
    track_id: i64,
    is_activated: bool,
    age: i64,
    hits: i64,
    high_hits: i64,
    time_since_update: i64,
    is_tracked: bool,
    recovered_now: bool,
    bank_has_clean: bool,
    emb_bank: VecDeque<Vec<f64>>,
    bank_size: usize,
    emb_ema: Option<Vec<f64>>,
}

impl NlTrack {
    fn update_embedding(&mut self, emb: Option<&[f64]>, ovl: f64, clean_ovl_thresh: f64) {
        let Some(e) = emb else { return };
        let norm = e.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm <= 1e-6 {
            return;
        }
        let inv = 1.0 / norm;
        let unit: Vec<f64> = e.iter().map(|x| x * inv).collect();
        if ovl <= clean_ovl_thresh {
            if !self.bank_has_clean {
                self.emb_bank.clear();
                self.bank_has_clean = true;
                self.emb_ema = Some(unit.clone());
            } else if let Some(ref mut ema) = self.emb_ema {
                let mut bn2 = 0.0;
                for (c, &u) in ema.iter_mut().zip(unit.iter()) {
                    let v = 0.90 * *c + 0.10 * u;
                    *c = v;
                    bn2 += v * v;
                }
                let binv = 1.0 / bn2.sqrt().max(1e-6);
                for c in ema.iter_mut() {
                    *c *= binv;
                }
            } else {
                self.emb_ema = Some(unit.clone());
            }
            if self.bank_size > 0 {
                if self.emb_bank.len() == self.bank_size {
                    self.emb_bank.pop_front();
                }
                self.emb_bank.push_back(unit);
            }
        } else if self.emb_bank.is_empty() {
            if self.bank_size > 0 {
                self.emb_bank.push_back(unit.clone());
            }
            self.emb_ema = Some(unit);
        }
    }

    fn to_out(&self, coasting: bool) -> TrackOut {
        TrackOut {
            track_id: self.track_id,
            bbox: self.motion.bbox(),
            confidence: self.confidence,
            class_id: self.class_id,
            class_name: self.class_name.clone(),
            age: self.age,
            hits: self.hits,
            recovered: self.recovered_now && !coasting,
            coasting,
        }
    }
}

#[inline(always)]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut i = 0usize;
    while i + 4 <= n {
        unsafe {
            s0 += *a.get_unchecked(i) * *b.get_unchecked(i);
            s1 += *a.get_unchecked(i + 1) * *b.get_unchecked(i + 1);
            s2 += *a.get_unchecked(i + 2) * *b.get_unchecked(i + 2);
            s3 += *a.get_unchecked(i + 3) * *b.get_unchecked(i + 3);
        }
        i += 4;
    }
    let mut s = (s0 + s1) + (s2 + s3);
    while i < n {
        s += unsafe { *a.get_unchecked(i) * *b.get_unchecked(i) };
        i += 1;
    }
    s
}

/// 4x4 register-tiled SIMD-friendly `A @ B^T` on contiguous f32 row-major matrices:
/// `a` is `[na, k]`, `b` is `[nb, k]`, returns `[na, nb]` f32.
fn gemm_nt_f32(a: &[f32], b: &[f32], na: usize, nb: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; na * nb];
    if na == 0 || nb == 0 || k == 0 {
        return out;
    }
    // 4x4 microkernel: keeps 4 rows of A and 4 rows of B in registers, breaking FMA latency chains.
    let na4 = na & !3;
    let nb4 = nb & !3;
    for i in (0..na4).step_by(4) {
        let a0 = &a[i * k..(i + 1) * k];
        let a1 = &a[(i + 1) * k..(i + 2) * k];
        let a2 = &a[(i + 2) * k..(i + 3) * k];
        let a3 = &a[(i + 3) * k..(i + 4) * k];
        for j in (0..nb4).step_by(4) {
            let b0 = &b[j * k..(j + 1) * k];
            let b1 = &b[(j + 1) * k..(j + 2) * k];
            let b2 = &b[(j + 2) * k..(j + 3) * k];
            let b3 = &b[(j + 3) * k..(j + 4) * k];
            let (mut c00, mut c01, mut c02, mut c03) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
            let (mut c10, mut c11, mut c12, mut c13) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
            let (mut c20, mut c21, mut c22, mut c23) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
            let (mut c30, mut c31, mut c32, mut c33) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
            for p in 0..k {
                let (av0, av1, av2, av3) = unsafe {
                    (
                        *a0.get_unchecked(p),
                        *a1.get_unchecked(p),
                        *a2.get_unchecked(p),
                        *a3.get_unchecked(p),
                    )
                };
                let (bv0, bv1, bv2, bv3) = unsafe {
                    (
                        *b0.get_unchecked(p),
                        *b1.get_unchecked(p),
                        *b2.get_unchecked(p),
                        *b3.get_unchecked(p),
                    )
                };
                c00 += av0 * bv0; c01 += av0 * bv1; c02 += av0 * bv2; c03 += av0 * bv3;
                c10 += av1 * bv0; c11 += av1 * bv1; c12 += av1 * bv2; c13 += av1 * bv3;
                c20 += av2 * bv0; c21 += av2 * bv1; c22 += av2 * bv2; c23 += av2 * bv3;
                c30 += av3 * bv0; c31 += av3 * bv1; c32 += av3 * bv2; c33 += av3 * bv3;
            }
            out[i * nb + j] = c00; out[i * nb + j + 1] = c01; out[i * nb + j + 2] = c02; out[i * nb + j + 3] = c03;
            out[(i + 1) * nb + j] = c10; out[(i + 1) * nb + j + 1] = c11; out[(i + 1) * nb + j + 2] = c12; out[(i + 1) * nb + j + 3] = c13;
            out[(i + 2) * nb + j] = c20; out[(i + 2) * nb + j + 1] = c21; out[(i + 2) * nb + j + 2] = c22; out[(i + 2) * nb + j + 3] = c23;
            out[(i + 3) * nb + j] = c30; out[(i + 3) * nb + j + 1] = c31; out[(i + 3) * nb + j + 2] = c32; out[(i + 3) * nb + j + 3] = c33;
        }
        for j in nb4..nb {
            let bj = &b[j * k..(j + 1) * k];
            let (mut c0, mut c1, mut c2, mut c3) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
            for p in 0..k {
                let bv = unsafe { *bj.get_unchecked(p) };
                unsafe {
                    c0 += *a0.get_unchecked(p) * bv;
                    c1 += *a1.get_unchecked(p) * bv;
                    c2 += *a2.get_unchecked(p) * bv;
                    c3 += *a3.get_unchecked(p) * bv;
                }
            }
            out[i * nb + j] = c0;
            out[(i + 1) * nb + j] = c1;
            out[(i + 2) * nb + j] = c2;
            out[(i + 3) * nb + j] = c3;
        }
    }
    for i in na4..na {
        let ai = &a[i * k..(i + 1) * k];
        for j in 0..nb {
            let bj = &b[j * k..(j + 1) * k];
            let mut s0 = 0.0_f32;
            let mut s1 = 0.0_f32;
            let mut s2 = 0.0_f32;
            let mut s3 = 0.0_f32;
            let mut p = 0usize;
            while p + 4 <= k {
                unsafe {
                    s0 += *ai.get_unchecked(p) * *bj.get_unchecked(p);
                    s1 += *ai.get_unchecked(p + 1) * *bj.get_unchecked(p + 1);
                    s2 += *ai.get_unchecked(p + 2) * *bj.get_unchecked(p + 2);
                    s3 += *ai.get_unchecked(p + 3) * *bj.get_unchecked(p + 3);
                }
                p += 4;
            }
            let mut s = (s0 + s1) + (s2 + s3);
            while p < k {
                s += unsafe { *ai.get_unchecked(p) * *bj.get_unchecked(p) };
                p += 1;
            }
            out[i * nb + j] = s;
        }
    }
    out
}

#[pyclass]
pub struct NativeNonLinearTracker {
    track_high_thresh: f64,
    track_low_thresh: f64,
    new_track_thresh: f64,
    track_buffer: i64,
    iou_buffer: f64,
    vel_damp: f64,
    delta_t: i64,
    inertia: f64,
    bank_size: usize,
    clean_ovl_thresh: f64,
    emb_weight: f64,
    softmax_temp: f64,
    null_std: f64,
    margin_weight: f64,
    ema_blend: f64,
    occ_exp_max: f64,
    occ_exp_rate: f64,
    active_iou_gate: f64,
    lost_iou_gate: f64,
    reid_active_iou_gate: f64,
    reid_rescue_z: f64,
    reid_rescue_margin: f64,
    reid_rescue_max_disp: f64,
    active_low_iou: f64,
    lost_low_max_tsu: i64,
    lost_low_iou: f64,
    lost_low_conf: f64,
    stage2_min_rel_height: f64,
    stage2_high_frac: f64,
    tai_iou_thresh: f64,
    spawn_overlap_thresh: f64,
    duplicate_iou: f64,
    min_confirm_hits: i64,

    next_id: i64,
    next_uid: i64,
    frame_id: i64,
    tracks: Vec<NlTrack>,
    bg_count: f64,
    bg_mean: f64,
    bg_m2: f64,
}

impl NativeNonLinearTracker {
    #[inline]
    fn bg_mean_std(&self) -> (f64, f64) {
        let var = (self.bg_m2 / self.bg_count.max(1.0)).max(0.06 * 0.06);
        (self.bg_mean, var.sqrt())
    }

    #[inline]
    fn stage2_eligible(&self, tr: &NlTrack, med_h: f64) -> bool {
        if self.stage2_min_rel_height <= 0.0 || med_h <= 0.0 {
            return true;
        }
        if tr.peak_height >= self.stage2_min_rel_height * med_h {
            return true;
        }
        (tr.high_hits as f64 / tr.hits.max(1) as f64) >= self.stage2_high_frac
    }

    fn update_bg_stats(
        &mut self,
        d_emb: &[Vec<f64>],
        d_has: &[bool],
        high_dets: &[&DetIn],
        det_iou: &[f64],
    ) {
        let m = high_dets.len();
        if m < 2 || d_has.iter().filter(|&&x| x).count() < 2 {
            return;
        }
        let mut vals: Vec<f64> = Vec::new();
        for i in 0..m {
            if !d_has[i] {
                continue;
            }
            for j in (i + 1)..m {
                if !d_has[j] || high_dets[i].class_id != high_dets[j].class_id {
                    continue;
                }
                if det_iou[i * m + j] < 0.30 {
                    vals.push(dot(&d_emb[i], &d_emb[j]));
                }
            }
        }
        if vals.is_empty() {
            return;
        }
        if self.bg_count > 4000.0 {
            let scale = 4000.0 / self.bg_count;
            self.bg_count *= scale;
            self.bg_m2 *= scale;
        }
        let batch_n = vals.len() as f64;
        let batch_mean = vals.iter().sum::<f64>() / batch_n;
        let batch_m2: f64 = vals.iter().map(|&v| (v - batch_mean) * (v - batch_mean)).sum();
        let delta = batch_mean - self.bg_mean;
        let new_count = self.bg_count + batch_n;
        self.bg_mean += delta * (batch_n / new_count);
        self.bg_m2 += batch_m2 + delta * delta * (self.bg_count * batch_n / new_count);
        self.bg_count = new_count;
    }

    fn activate_track(&mut self, tr_idx: usize, events: &mut Vec<EventRec>) {
        let tid = self.next_id;
        self.next_id += 1;
        self.tracks[tr_idx].is_activated = true;
        self.tracks[tr_idx].track_id = tid;
        let bbox = self.tracks[tr_idx].motion.bbox();
        let cid = self.tracks[tr_idx].class_id;
        events.push(EventRec::Started(tid));
        let recently_lost: Vec<(i64, Box4)> = self
            .tracks
            .iter()
            .filter(|t| !t.is_tracked && t.class_id == cid && t.is_activated && t.time_since_update <= 5)
            .map(|t| (t.track_id, t.motion.bbox()))
            .collect();
        if let Some(sw) = check_switch_event(tid, bbox, &recently_lost) {
            events.push(sw);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn associate_stage1(
        &self,
        pool_idxs: &[usize],
        high_dets: &[&DetIn],
        d_emb: &[Vec<f64>],
        d_has: &[bool],
        dim: usize,
    ) -> (Vec<(usize, usize)>, Vec<usize>, Vec<usize>) {
        let n = pool_idxs.len();
        let m = high_dets.len();
        if n == 0 || m == 0 {
            return (Vec::new(), (0..n).collect(), (0..m).collect());
        }

        let mut spatial_hmiou = vec![0.0_f64; n * m];
        let mut gate_iou = vec![0.0_f64; n * m];
        let mut ocm = vec![0.0_f64; n * m];
        let mut same_class = vec![false; n * m];
        let mut is_lost = vec![false; n];
        let mut tsu = vec![0i64; n];
        let mut pred_boxes = Vec::with_capacity(n);
        let mut last_boxes = Vec::with_capacity(n);

        for (pi, &ti) in pool_idxs.iter().enumerate() {
            let tr = &self.tracks[ti];
            let pb = tr.motion.bbox();
            let lb = tr.motion.last_observation;
            pred_boxes.push(pb);
            last_boxes.push(lb);
            tsu[pi] = tr.time_since_update;
            let lost = tr.time_since_update >= 2;
            is_lost[pi] = lost;
            let occ_exp = if lost {
                self.iou_buffer + self.occ_exp_max.min(self.occ_exp_rate * tr.time_since_update as f64)
            } else {
                self.iou_buffer
            };

            let ref_box = tr.motion.reference_observation(tr.age);
            let ref_cx = 0.5 * (ref_box[0] + ref_box[2]);
            let ref_cy = 0.5 * (ref_box[1] + ref_box[3]);
            let vel = tr.motion.direction;
            let has_vel = self.inertia > 0.0
                && vel[0].hypot(vel[1]) > 0.5
                && tr.time_since_update <= 3;

            let base = pi * m;
            for (dj, det) in high_dets.iter().enumerate() {
                same_class[base + dj] = tr.class_id == det.class_id;
                let (piou, phm) = expanded_pair_iou_hmiou(&pb, &det.bbox, self.iou_buffer);
                if lost {
                    let (liou, lhm) = expanded_pair_iou_hmiou(&lb, &det.bbox, self.iou_buffer);
                    let raw_hm = phm.max(lhm);
                    let raw_iou = piou.max(liou);
                    if self.occ_exp_max > 0.0 {
                        let (ep_iou, ep_hm) = expanded_pair_iou_hmiou(&pb, &det.bbox, occ_exp);
                        let (el_iou, el_hm) = expanded_pair_iou_hmiou(&lb, &det.bbox, occ_exp);
                        spatial_hmiou[base + dj] = raw_hm.max(0.85 * ep_hm.max(el_hm));
                        gate_iou[base + dj] = raw_iou.max(ep_iou).max(el_iou);
                    } else {
                        spatial_hmiou[base + dj] = raw_hm;
                        gate_iou[base + dj] = raw_iou;
                    }
                } else {
                    spatial_hmiou[base + dj] = phm;
                    gate_iou[base + dj] = piou;
                }
                if has_vel {
                    let dcx = 0.5 * (det.bbox[0] + det.bbox[2]);
                    let dcy = 0.5 * (det.bbox[1] + det.bbox[3]);
                    let ddx = dcx - ref_cx;
                    let ddy = dcy - ref_cy;
                    let norm = ddx.hypot(ddy) + 1e-6;
                    let cos_v = (vel[0] * (ddy / norm) + vel[1] * (ddx / norm)).clamp(-1.0, 1.0);
                    let agreement = (std::f64::consts::FRAC_PI_2 - cos_v.acos().abs()) / std::f64::consts::PI;
                    ocm[base + dj] = agreement * self.inertia * det.confidence;
                }
            }
        }

        // Appearance scores
        let mut app_sim = vec![0.0_f64; n * m];
        let mut p_dual = vec![0.0_f64; n * m];
        let mut z_ghost = vec![0.0_f64; n * m];
        let mut margin = vec![0.0_f64; n * m];
        let mut has_pair = vec![false; n * m];
        let mut any_pair = false;

        if dim > 0 && d_has.iter().any(|&x| x) {
            // Pack valid track bank & EMA embeddings plus valid detection embeddings into flat
            // contiguous f32 buffers for cache-tiled GEMM.
            let mut valid_d_idx: Vec<usize> = Vec::with_capacity(m);
            let mut d_flat: Vec<f32> = Vec::new();
            for dj in 0..m {
                if d_has[dj] {
                    valid_d_idx.push(dj);
                    d_flat.extend(d_emb[dj].iter().map(|&x| x as f32));
                }
            }
            let mv = valid_d_idx.len();

            let mut t_pi_list: Vec<usize> = Vec::with_capacity(n);
            let mut bank_ranges: Vec<(usize, usize)> = Vec::with_capacity(n);
            let mut bank_flat: Vec<f32> = Vec::new();
            let mut ema_flat: Vec<f32> = Vec::new();
            let mut bank_count = 0usize;

            for (pi, &ti) in pool_idxs.iter().enumerate() {
                let tr = &self.tracks[ti];
                if tr.emb_bank.is_empty() {
                    continue;
                }
                let start_b = bank_count;
                let mut last_valid: Option<&[f64]> = None;
                for v in &tr.emb_bank {
                    if v.len() == dim {
                        bank_flat.extend(v.iter().map(|&x| x as f32));
                        bank_count += 1;
                        last_valid = Some(v.as_slice());
                    }
                }
                if bank_count == start_b {
                    continue;
                }
                t_pi_list.push(pi);
                bank_ranges.push((start_b, bank_count));
                if self.ema_blend > 0.0 {
                    let ema_ref = tr
                        .emb_ema
                        .as_deref()
                        .filter(|e| e.len() == dim)
                        .unwrap_or_else(|| last_valid.unwrap());
                    ema_flat.extend(ema_ref.iter().map(|&x| x as f32));
                }
            }

            let mut max_cos = vec![-1.0_f64; n * m];
            if !t_pi_list.is_empty() && mv > 0 {
                let raw_sims = gemm_nt_f32(&bank_flat, &d_flat, bank_count, mv, dim);
                let ema_sims = if self.ema_blend > 0.0 {
                    gemm_nt_f32(&ema_flat, &d_flat, t_pi_list.len(), mv, dim)
                } else {
                    Vec::new()
                };
                for (ti_l, (&pi, &(b0, b1))) in
                    t_pi_list.iter().zip(bank_ranges.iter()).enumerate()
                {
                    let base = pi * m;
                    for (dj_l, &dj) in valid_d_idx.iter().enumerate() {
                        let mut best = f32::NEG_INFINITY;
                        for b_row in b0..b1 {
                            let s = unsafe { *raw_sims.get_unchecked(b_row * mv + dj_l) };
                            if s > best {
                                best = s;
                            }
                        }
                        let blended = if self.ema_blend > 0.0 {
                            let es = unsafe { *ema_sims.get_unchecked(ti_l * mv + dj_l) };
                            (1.0 - self.ema_blend) * (best as f64) + self.ema_blend * (es as f64)
                        } else {
                            best as f64
                        };
                        max_cos[base + dj] = blended;
                        if same_class[base + dj] {
                            has_pair[base + dj] = true;
                            any_pair = true;
                        }
                    }
                }
            }

            if any_pair {
                let (bg_mean, bg_std) = self.bg_mean_std();
                let c_null = bg_mean + self.null_std * bg_std;
                let inv_t = 1.0 / self.softmax_temp.max(1e-3);
                let null_logit = c_null * inv_t;

                // Row softmax + row margin
                let mut p_row = vec![0.0_f64; n * m];
                let mut m_row = vec![0.0_f64; n * m];
                for pi in 0..n {
                    let base = pi * m;
                    let mut rmax = null_logit;
                    let mut top1 = c_null;
                    let mut top2 = f64::NEG_INFINITY;
                    for dj in 0..m {
                        let idx = base + dj;
                        if has_pair[idx] {
                            let mc = max_cos[idx];
                            let lg = mc * inv_t;
                            if lg > rmax {
                                rmax = lg;
                            }
                            if mc >= top1 {
                                top2 = top1;
                                top1 = mc;
                            } else if mc > top2 {
                                top2 = mc;
                            }
                        } else {
                            let lg = -1e9_f64;
                            if lg > rmax {
                                rmax = lg;
                            }
                            if -1e9_f64 >= top1 {
                                top2 = top1;
                                top1 = -1e9_f64;
                            } else if -1e9_f64 > top2 {
                                top2 = -1e9_f64;
                            }
                        }
                    }
                    let mut rsum = (null_logit - rmax).exp();
                    for dj in 0..m {
                        let idx = base + dj;
                        let lg = if has_pair[idx] { max_cos[idx] * inv_t } else { -1e9 };
                        let e = (lg - rmax).exp();
                        rsum += e;
                        if has_pair[idx] {
                            p_row[idx] = e;
                        }
                    }
                    let denom = rsum.max(1e-12);
                    for dj in 0..m {
                        let idx = base + dj;
                        if has_pair[idx] {
                            p_row[idx] /= denom;
                            let mc = max_cos[idx];
                            let best_other = if mc >= top1 - 1e-12 { top2 } else { top1 };
                            m_row[idx] = (mc - best_other).max(0.0);
                        }
                    }
                }

                // Col softmax + col margin
                let mut p_col = vec![0.0_f64; n * m];
                let mut m_col = vec![0.0_f64; n * m];
                for dj in 0..m {
                    let mut cmax = null_logit;
                    let mut top1 = c_null;
                    let mut top2 = f64::NEG_INFINITY;
                    for pi in 0..n {
                        let idx = pi * m + dj;
                        if has_pair[idx] {
                            let mc = max_cos[idx];
                            let lg = mc * inv_t;
                            if lg > cmax {
                                cmax = lg;
                            }
                            if mc >= top1 {
                                top2 = top1;
                                top1 = mc;
                            } else if mc > top2 {
                                top2 = mc;
                            }
                        } else {
                            let lg = -1e9_f64;
                            if lg > cmax {
                                cmax = lg;
                            }
                            if -1e9_f64 >= top1 {
                                top2 = top1;
                                top1 = -1e9_f64;
                            } else if -1e9_f64 > top2 {
                                top2 = -1e9_f64;
                            }
                        }
                    }
                    let mut csum = (null_logit - cmax).exp();
                    for pi in 0..n {
                        let idx = pi * m + dj;
                        let lg = if has_pair[idx] { max_cos[idx] * inv_t } else { -1e9 };
                        let e = (lg - cmax).exp();
                        csum += e;
                        if has_pair[idx] {
                            p_col[idx] = e;
                        }
                    }
                    let denom = csum.max(1e-12);
                    for pi in 0..n {
                        let idx = pi * m + dj;
                        if has_pair[idx] {
                            p_col[idx] /= denom;
                            let mc = max_cos[idx];
                            let best_other = if mc >= top1 - 1e-12 { top2 } else { top1 };
                            m_col[idx] = (mc - best_other).max(0.0);
                        }
                    }
                }

                let ghost_denom = (1.0 - bg_mean).max(0.12);
                for idx in 0..(n * m) {
                    if has_pair[idx] {
                        let pd = (p_row[idx] * p_col[idx]).max(0.0).sqrt();
                        let mg = (0.5 * (m_row[idx] + m_col[idx]) / bg_std).clamp(0.0, 1.5);
                        let zg = (max_cos[idx] - bg_mean) / bg_std;
                        let gn = ((max_cos[idx] - bg_mean) / ghost_denom).clamp(-0.5, 1.0);
                        p_dual[idx] = pd;
                        margin[idx] = mg;
                        z_ghost[idx] = zg;
                        app_sim[idx] = 0.55 * pd
                            + 0.30 * gn.max(0.0)
                            + self.margin_weight * mg
                            + 0.25 * gn.min(0.0);
                    }
                }
            }
        }

        let mut valid = vec![false; n * m];
        let mut sim = vec![0.0_f64; n * m];
        for pi in 0..n {
            let thresh = if is_lost[pi] {
                self.lost_iou_gate
            } else {
                self.active_iou_gate
            };
            let lb = last_boxes[pi];
            let pb = pred_boxes[pi];
            let t_h = (lb[3] - lb[1]).max(1.0);
            let t_w = (lb[2] - lb[0]).max(1.0);
            let t_scale = t_w.max(t_h);
            let max_disp = self
                .reid_rescue_max_disp
                .min((0.35 * tsu[pi] as f64).max(1.5))
                * t_scale;
            let pcx = 0.5 * (pb[0] + pb[2]);
            let pcy = 0.5 * (pb[1] + pb[3]);
            let lcx = 0.5 * (lb[0] + lb[2]);
            let lcy = 0.5 * (lb[1] + lb[3]);

            let base = pi * m;
            for (dj, det) in high_dets.iter().enumerate() {
                let idx = base + dj;
                let mut ok = same_class[idx] && gate_iou[idx] >= thresh;
                if !ok && any_pair && has_pair[idx] {
                    let d_h = (det.bbox[3] - det.bbox[1]).max(1.0);
                    let hr = d_h / t_h;
                    let h_ok = (0.55..=1.80).contains(&hr);
                    let reid_strong = z_ghost[idx] >= self.reid_rescue_z
                        && (margin[idx] >= self.reid_rescue_margin || p_dual[idx] >= 0.65);
                    if h_ok && reid_strong {
                        if is_lost[pi] {
                            let dcx = 0.5 * (det.bbox[0] + det.bbox[2]);
                            let dcy = 0.5 * (det.bbox[1] + det.bbox[3]);
                            let dp = (dcx - pcx).hypot(dcy - pcy);
                            let dl = (dcx - lcx).hypot(dcy - lcy);
                            if dp.min(dl) <= max_disp {
                                ok = true;
                            }
                        } else if gate_iou[idx] >= self.reid_active_iou_gate {
                            ok = true;
                        }
                    }
                }
                valid[idx] = ok;
                if ok {
                    let s = spatial_hmiou[idx] + ocm[idx] + self.emb_weight * app_sim[idx];
                    sim[idx] = s.max(1e-4);
                }
            }
        }
        mutual_best_assign(&sim, &valid, n, m)
    }

    fn remove_duplicates(&mut self, updated: &HashSet<i64>) {
        let tracked: Vec<usize> = self
            .tracks
            .iter()
            .enumerate()
            .filter(|(_, t)| t.is_tracked && updated.contains(&t.uid))
            .map(|(i, _)| i)
            .collect();
        let lost: Vec<usize> = self
            .tracks
            .iter()
            .enumerate()
            .filter(|(_, t)| !t.is_tracked)
            .map(|(i, _)| i)
            .collect();
        if tracked.is_empty() || lost.is_empty() {
            return;
        }
        let t_boxes: Vec<Box4> = tracked.iter().map(|&i| self.tracks[i].motion.bbox()).collect();
        let l_boxes: Vec<Box4> = lost.iter().map(|&i| self.tracks[i].motion.bbox()).collect();
        let mut drop_uids: HashSet<i64> = HashSet::new();
        for (p, &ti) in tracked.iter().enumerate() {
            let a = &self.tracks[ti];
            for (q, &li) in lost.iter().enumerate() {
                let b = &self.tracks[li];
                if a.class_id != b.class_id {
                    continue;
                }
                if box_iou(&t_boxes[p], &l_boxes[q]) > self.duplicate_iou {
                    if a.is_activated
                        || (self.frame_id - a.start_frame) >= (self.frame_id - b.start_frame)
                    {
                        drop_uids.insert(b.uid);
                    } else {
                        drop_uids.insert(a.uid);
                    }
                }
            }
        }
        if !drop_uids.is_empty() {
            self.tracks.retain(|t| !drop_uids.contains(&t.uid));
        }
    }
}

#[pymethods]
impl NativeNonLinearTracker {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        track_high_thresh = 0.5,
        track_low_thresh = 0.15,
        new_track_thresh = 0.55,
        track_buffer = 60,
        iou_buffer = 0.0,
        vel_damp = 0.90,
        delta_t = 3,
        inertia = 0.15,
        bank_size = 15,
        clean_ovl_thresh = 0.40,
        emb_weight = 3.5,
        softmax_temp = 0.13,
        null_std = 1.0,
        margin_weight = 0.25,
        ema_blend = 0.50,
        occ_exp_max = 0.20,
        occ_exp_rate = 0.03,
        active_iou_gate = 0.20,
        lost_iou_gate = 0.18,
        reid_active_iou_gate = 0.05,
        reid_rescue_z = 1.3,
        reid_rescue_margin = 0.25,
        reid_rescue_max_disp = 8.0,
        active_low_iou = 0.50,
        lost_low_max_tsu = 14,
        lost_low_iou = 0.60,
        lost_low_conf = 0.20,
        stage2_min_rel_height = 0.52,
        stage2_high_frac = 0.92,
        tai_iou_thresh = 0.55,
        spawn_overlap_thresh = 0.80,
        duplicate_iou = 0.85,
        min_confirm_hits = 4,
    ))]
    pub fn new(
        track_high_thresh: f64,
        track_low_thresh: f64,
        new_track_thresh: f64,
        track_buffer: i64,
        iou_buffer: f64,
        vel_damp: f64,
        delta_t: i64,
        inertia: f64,
        bank_size: usize,
        clean_ovl_thresh: f64,
        emb_weight: f64,
        softmax_temp: f64,
        null_std: f64,
        margin_weight: f64,
        ema_blend: f64,
        occ_exp_max: f64,
        occ_exp_rate: f64,
        active_iou_gate: f64,
        lost_iou_gate: f64,
        reid_active_iou_gate: f64,
        reid_rescue_z: f64,
        reid_rescue_margin: f64,
        reid_rescue_max_disp: f64,
        active_low_iou: f64,
        lost_low_max_tsu: i64,
        lost_low_iou: f64,
        lost_low_conf: f64,
        stage2_min_rel_height: f64,
        stage2_high_frac: f64,
        tai_iou_thresh: f64,
        spawn_overlap_thresh: f64,
        duplicate_iou: f64,
        min_confirm_hits: i64,
    ) -> Self {
        Self {
            track_high_thresh,
            track_low_thresh,
            new_track_thresh,
            track_buffer,
            iou_buffer,
            vel_damp,
            delta_t,
            inertia,
            bank_size,
            clean_ovl_thresh,
            emb_weight,
            softmax_temp,
            null_std,
            margin_weight,
            ema_blend,
            occ_exp_max,
            occ_exp_rate,
            active_iou_gate,
            lost_iou_gate,
            reid_active_iou_gate,
            reid_rescue_z,
            reid_rescue_margin,
            reid_rescue_max_disp,
            active_low_iou,
            lost_low_max_tsu,
            lost_low_iou,
            lost_low_conf,
            stage2_min_rel_height,
            stage2_high_frac,
            tai_iou_thresh,
            spawn_overlap_thresh,
            duplicate_iou,
            min_confirm_hits,
            next_id: 1,
            next_uid: 1,
            frame_id: 0,
            tracks: Vec::new(),
            bg_count: 10.0,
            bg_mean: 0.55,
            bg_m2: 10.0 * (0.12 * 0.12),
        }
    }

    pub fn reset(&mut self) {
        self.next_id = 1;
        self.next_uid = 1;
        self.frame_id = 0;
        self.tracks.clear();
        self.bg_count = 10.0;
        self.bg_mean = 0.55;
        self.bg_m2 = 10.0 * (0.12 * 0.12);
    }

    #[pyo3(signature = (detections, iou_buffer = None, warp = None))]
    pub fn update<'py>(
        &mut self,
        py: Python<'py>,
        detections: &Bound<'py, PyAny>,
        iou_buffer: Option<f64>,
        warp: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyList>)> {
        if let Some(buf) = iou_buffer {
            self.iou_buffer = buf;
        }
        let dets = extract_detections(py, detections, true)?;
        let warp_mat = extract_warp(py, warp)?;

        self.frame_id += 1;
        let mut events: Vec<EventRec> = Vec::new();

        for tr in &mut self.tracks {
            tr.recovered_now = false;
            tr.motion.predict(!tr.is_tracked);
            tr.age += 1;
            tr.time_since_update += 1;
        }

        if let Some(w) = warp_mat {
            let det = w[0][0] * w[1][1] - w[0][1] * w[1][0];
            let scale = det.abs().sqrt();
            for tr in &mut self.tracks {
                tr.motion.apply_camera_warp(&w);
                if scale > 1e-6 {
                    tr.peak_height *= scale;
                }
            }
        }

        let high_dets: Vec<&DetIn> = dets
            .iter()
            .filter(|d| d.confidence >= self.track_high_thresh)
            .collect();
        let low_dets: Vec<&DetIn> = dets
            .iter()
            .filter(|d| d.confidence >= self.track_low_thresh && d.confidence < self.track_high_thresh)
            .collect();

        // Pairwise high-det IoU + max same-class overlap
        let mh = high_dets.len();
        let mut det_iou = vec![0.0_f64; mh * mh];
        let mut high_ovl = vec![0.0_f64; mh];
        for i in 0..mh {
            det_iou[i * mh + i] = 1.0;
            for j in (i + 1)..mh {
                let v = box_iou(&high_dets[i].bbox, &high_dets[j].bbox);
                det_iou[i * mh + j] = v;
                det_iou[j * mh + i] = v;
                if high_dets[i].class_id == high_dets[j].class_id {
                    if v > high_ovl[i] {
                        high_ovl[i] = v;
                    }
                    if v > high_ovl[j] {
                        high_ovl[j] = v;
                    }
                }
            }
        }

        // Unit-normalize high detection embeddings
        let dim = high_dets
            .iter()
            .find_map(|d| d.embedding.as_ref().map(|v| v.len()))
            .unwrap_or(0);
        let mut d_emb: Vec<Vec<f64>> = Vec::with_capacity(mh);
        let mut d_has: Vec<bool> = vec![false; mh];
        if dim > 0 {
            for (j, d) in high_dets.iter().enumerate() {
                if let Some(ref e) = d.embedding {
                    if e.len() == dim {
                        let norm = e.iter().map(|x| x * x).sum::<f64>().sqrt();
                        if norm > 1e-6 {
                            let inv = 1.0 / norm;
                            d_emb.push(e.iter().map(|x| x * inv).collect());
                            d_has[j] = true;
                            continue;
                        }
                    }
                }
                d_emb.push(vec![0.0_f64; dim]);
            }
            self.update_bg_stats(&d_emb, &d_has, &high_dets, &det_iou);
        }

        let mut confirmed: Vec<usize> = Vec::new();
        let mut lost: Vec<usize> = Vec::new();
        let mut unconfirmed: Vec<usize> = Vec::new();
        for (i, tr) in self.tracks.iter().enumerate() {
            if !tr.is_activated {
                unconfirmed.push(i);
            } else if tr.is_tracked {
                confirmed.push(i);
            } else {
                lost.push(i);
            }
        }
        let mut pool_idxs = Vec::with_capacity(confirmed.len() + lost.len());
        pool_idxs.extend_from_slice(&confirmed);
        pool_idxs.extend_from_slice(&lost);
        let mut updated: HashSet<i64> = HashSet::new();

        // Stage 1: confirmed + lost <-> high_dets
        let (matches, u_pool, u_high) =
            self.associate_stage1(&pool_idxs, &high_dets, &d_emb, &d_has, dim);
        for (pi, di) in matches {
            let ti = pool_idxs[pi];
            let was_lost = !self.tracks[ti].is_tracked;
            if was_lost {
                self.tracks[ti].recovered_now = true;
                events.push(EventRec::Recovered(self.tracks[ti].track_id));
            }
            self.tracks[ti].is_tracked = true;
            let ovl = high_ovl[di];
            let det = high_dets[di];
            // Apply detection without borrowing self mutably twice
            let clean_ovl = self.clean_ovl_thresh;
            let tr = &mut self.tracks[ti];
            tr.motion.update(det.bbox, tr.age, det.confidence);
            tr.confidence = det.confidence;
            tr.class_id = det.class_id;
            tr.class_name = det.class_name.clone();
            tr.high_hits += 1;
            let dh = det.bbox[3] - det.bbox[1];
            if dh > tr.peak_height {
                tr.peak_height = dh;
            }
            tr.hits += 1;
            tr.time_since_update = 0;
            tr.update_embedding(det.embedding.as_deref(), ovl, clean_ovl);
            updated.insert(tr.uid);
        }

        // Per-class median height of confirmed tracks (at their current boxes)
        let mut heights_by_cls: HashMap<i64, Vec<f64>> = HashMap::new();
        for &ci in &confirmed {
            let b = self.tracks[ci].motion.bbox();
            heights_by_cls
                .entry(self.tracks[ci].class_id)
                .or_default()
                .push(b[3] - b[1]);
        }
        let mut med_h_by_cls: HashMap<i64, f64> = HashMap::new();
        for (cid, mut hs) in heights_by_cls {
            if hs.len() >= 3 {
                hs.sort_by(|a, b| a.total_cmp(b));
                let mid = hs.len() / 2;
                let med = if hs.len() % 2 == 1 {
                    hs[mid]
                } else {
                    0.5 * (hs[mid - 1] + hs[mid])
                };
                med_h_by_cls.insert(cid, med);
            }
        }

        // Stage 2a: remaining active tracks <-> low_dets
        let rem_tracked: Vec<usize> = u_pool
            .iter()
            .map(|&p| pool_idxs[p])
            .filter(|&ti| {
                let tr = &self.tracks[ti];
                tr.is_tracked
                    && self.stage2_eligible(tr, *med_h_by_cls.get(&tr.class_id).unwrap_or(&0.0))
            })
            .collect();
        let mut used_low: HashSet<usize> = HashSet::new();
        if !rem_tracked.is_empty() && !low_dets.is_empty() {
            let nr = rem_tracked.len();
            let nc = low_dets.len();
            let mut hmiou_m = vec![0.0_f64; nr * nc];
            let mut val_m = vec![false; nr * nc];
            for (r, &ti) in rem_tracked.iter().enumerate() {
                let tb = self.tracks[ti].motion.bbox();
                let tcls = self.tracks[ti].class_id;
                for (c, det) in low_dets.iter().enumerate() {
                    let iou = box_iou(&tb, &det.bbox);
                    hmiou_m[r * nc + c] = box_hmiou(&tb, &det.bbox, iou);
                    val_m[r * nc + c] = tcls == det.class_id && iou >= self.active_low_iou;
                }
            }
            let (low_matches, _, _) = assign_similarity(&hmiou_m, &val_m, nr, nc);
            for (r, c) in low_matches {
                let ti = rem_tracked[r];
                let det = low_dets[c];
                let tr = &mut self.tracks[ti];
                tr.motion.update(det.bbox, tr.age, det.confidence);
                tr.confidence = det.confidence;
                tr.hits += 1;
                tr.time_since_update = 0;
                updated.insert(tr.uid);
                used_low.insert(c);
            }
        }

        // Stage 2b: guarded low-score recovery for recently lost tracks
        if self.lost_low_max_tsu > 0 {
            let rem_lost_rec: Vec<usize> = u_pool
                .iter()
                .map(|&p| pool_idxs[p])
                .filter(|&ti| {
                    let tr = &self.tracks[ti];
                    !tr.is_tracked
                        && tr.time_since_update >= 2
                        && tr.time_since_update <= self.lost_low_max_tsu
                        && self.stage2_eligible(tr, *med_h_by_cls.get(&tr.class_id).unwrap_or(&0.0))
                })
                .collect();
            let rem_low_idx: Vec<usize> = (0..low_dets.len())
                .filter(|i| !used_low.contains(i) && low_dets[*i].confidence >= self.lost_low_conf)
                .collect();
            if !rem_lost_rec.is_empty() && !rem_low_idx.is_empty() {
                let mut upd_by_cls: HashMap<i64, Vec<Box4>> = HashMap::new();
                for tr in &self.tracks {
                    if updated.contains(&tr.uid) {
                        upd_by_cls.entry(tr.class_id).or_default().push(tr.motion.bbox());
                    }
                }
                let nc = rem_low_idx.len();
                let mut low_ok = vec![true; nc];
                for (j, &li) in rem_low_idx.iter().enumerate() {
                    let det = low_dets[li];
                    if let Some(same_upd) = upd_by_cls.get(&det.class_id) {
                        for ub in same_upd {
                            if box_ioa(&det.bbox, ub) >= 0.70 || box_iou(&det.bbox, ub) >= 0.55 {
                                low_ok[j] = false;
                                break;
                            }
                        }
                    }
                }
                if low_ok.iter().any(|&x| x) {
                    let nr = rem_lost_rec.len();
                    let mut hm_dual = vec![0.0_f64; nr * nc];
                    let mut val_rec = vec![false; nr * nc];
                    for (r, &ti) in rem_lost_rec.iter().enumerate() {
                        let pb = self.tracks[ti].motion.bbox();
                        let lb = self.tracks[ti].motion.last_observation;
                        let t_h = (lb[3] - lb[1]).max(1.0);
                        let tcls = self.tracks[ti].class_id;
                        for (c, &li) in rem_low_idx.iter().enumerate() {
                            let det = low_dets[li];
                            let ip = box_iou(&pb, &det.bbox);
                            let il = box_iou(&lb, &det.bbox);
                            let hp = box_hmiou(&pb, &det.bbox, ip);
                            let hl = box_hmiou(&lb, &det.bbox, il);
                            hm_dual[r * nc + c] = hp.max(hl);
                            let d_h = (det.bbox[3] - det.bbox[1]).max(1.0);
                            let hr = d_h / t_h;
                            val_rec[r * nc + c] = tcls == det.class_id
                                && low_ok[c]
                                && (0.65..=1.55).contains(&hr)
                                && ip.max(il) >= self.lost_low_iou;
                        }
                    }
                    let (rec_matches, _, _) = assign_similarity(&hm_dual, &val_rec, nr, nc);
                    for (r, c) in rec_matches {
                        let ti = rem_lost_rec[r];
                        let det = low_dets[rem_low_idx[c]];
                        let tid = self.tracks[ti].track_id;
                        self.tracks[ti].recovered_now = true;
                        self.tracks[ti].is_tracked = true;
                        events.push(EventRec::Recovered(tid));
                        let tr = &mut self.tracks[ti];
                        tr.motion.update(det.bbox, tr.age, det.confidence);
                        tr.confidence = det.confidence;
                        tr.hits += 1;
                        tr.time_since_update = 0;
                        updated.insert(tr.uid);
                    }
                }
            }
        }

        // Stage 3: unconfirmed <-> leftover high_dets
        let mut rem_high_idx = u_high;
        if !unconfirmed.is_empty() && !rem_high_idx.is_empty() {
            let nr = unconfirmed.len();
            let nc = rem_high_idx.len();
            let mut u_hm = vec![0.0_f64; nr * nc];
            let mut u_val = vec![false; nr * nc];
            for (r, &ti) in unconfirmed.iter().enumerate() {
                let ub = self.tracks[ti].motion.bbox();
                let ube = box_expand(&ub, self.iou_buffer);
                let tcls = self.tracks[ti].class_id;
                for (c, &di) in rem_high_idx.iter().enumerate() {
                    let db = high_dets[di].bbox;
                    let dbe = box_expand(&db, self.iou_buffer);
                    let iou = box_iou(&ube, &dbe);
                    u_hm[r * nc + c] = box_hmiou(&ub, &db, iou);
                    u_val[r * nc + c] = tcls == high_dets[di].class_id && iou >= 0.30;
                }
            }
            let (un_matches, _, u_rem_local) = assign_similarity(&u_hm, &u_val, nr, nc);
            let mut to_activate = Vec::new();
            for (r, c) in un_matches {
                let ti = unconfirmed[r];
                let orig_idx = rem_high_idx[c];
                let det = high_dets[orig_idx];
                let ovl = high_ovl[orig_idx];
                let clean_ovl = self.clean_ovl_thresh;
                let tr = &mut self.tracks[ti];
                tr.motion.update(det.bbox, tr.age, det.confidence);
                tr.confidence = det.confidence;
                tr.class_id = det.class_id;
                tr.class_name = det.class_name.clone();
                tr.high_hits += 1;
                let dh = det.bbox[3] - det.bbox[1];
                if dh > tr.peak_height {
                    tr.peak_height = dh;
                }
                tr.hits += 1;
                tr.time_since_update = 0;
                tr.update_embedding(det.embedding.as_deref(), ovl, clean_ovl);
                updated.insert(tr.uid);
                if tr.hits >= self.min_confirm_hits {
                    to_activate.push(ti);
                }
            }
            for ti in to_activate {
                self.activate_track(ti, &mut events);
            }
            rem_high_idx = u_rem_local.into_iter().map(|i| rem_high_idx[i]).collect();
        }

        // Lost transitions, ORU miss snapshots, expiry, drop unmatched unconfirmed
        let mut surviving: Vec<NlTrack> = Vec::with_capacity(self.tracks.len());
        let old_tracks = std::mem::take(&mut self.tracks);
        for mut tr in old_tracks {
            if updated.contains(&tr.uid) {
                surviving.push(tr);
                continue;
            }
            if !tr.is_activated {
                continue;
            }
            if tr.is_tracked {
                tr.is_tracked = false;
                events.push(EventRec::Lost(tr.track_id));
            }
            tr.motion.miss();
            if tr.time_since_update <= self.track_buffer {
                surviving.push(tr);
            } else {
                events.push(EventRec::Ended(tr.track_id));
            }
        }
        self.tracks = surviving;

        // Spawn new tracks with TAI duplicate-spawn blocking
        let mut occupied: HashMap<i64, Vec<Box4>> = HashMap::new();
        for tr in &self.tracks {
            if updated.contains(&tr.uid) {
                occupied.entry(tr.class_id).or_default().push(tr.motion.bbox());
            }
        }
        let mut higher_leftovers: HashMap<i64, Vec<Box4>> = HashMap::new();
        rem_high_idx.sort_by(|&a, &b| {
            high_dets[b]
                .confidence
                .total_cmp(&high_dets[a].confidence)
        });

        for idx in rem_high_idx {
            let det = high_dets[idx];
            if det.confidence < self.new_track_thresh {
                higher_leftovers.entry(det.class_id).or_default().push(det.bbox);
                continue;
            }
            let mut blocked = false;
            if let Some(same_occ) = occupied.get(&det.class_id) {
                for ob in same_occ {
                    if box_iou(&det.bbox, ob) >= self.tai_iou_thresh
                        || box_ioa(&det.bbox, ob) >= self.spawn_overlap_thresh
                    {
                        blocked = true;
                        break;
                    }
                }
            }
            if !blocked {
                if let Some(same_left) = higher_leftovers.get(&det.class_id) {
                    for lb in same_left {
                        if box_iou(&det.bbox, lb) >= self.tai_iou_thresh {
                            blocked = true;
                            break;
                        }
                    }
                }
            }
            if blocked {
                higher_leftovers.entry(det.class_id).or_default().push(det.bbox);
                continue;
            }

            let uid = self.next_uid;
            self.next_uid += 1;
            let mut tr = NlTrack {
                uid,
                motion: NlMotion::new(det.bbox, self.delta_t, self.vel_damp),
                confidence: det.confidence,
                class_id: det.class_id,
                class_name: det.class_name.clone(),
                start_frame: self.frame_id,
                peak_height: det.bbox[3] - det.bbox[1],
                track_id: 0,
                is_activated: false,
                age: 1,
                hits: 1,
                high_hits: 1,
                time_since_update: 0,
                is_tracked: true,
                recovered_now: false,
                bank_has_clean: false,
                emb_bank: VecDeque::with_capacity(self.bank_size),
                bank_size: self.bank_size,
                emb_ema: None,
            };
            tr.update_embedding(det.embedding.as_deref(), high_ovl[idx], self.clean_ovl_thresh);
            let tr_box = tr.motion.bbox();
            self.tracks.push(tr);
            let new_idx = self.tracks.len() - 1;
            updated.insert(uid);
            occupied.entry(det.class_id).or_default().push(tr_box);
            higher_leftovers.entry(det.class_id).or_default().push(det.bbox);
            if self.frame_id == 1 {
                self.activate_track(new_idx, &mut events);
            }
        }

        self.remove_duplicates(&updated);

        let outputs: Vec<TrackOut> = self
            .tracks
            .iter()
            .filter(|t| t.is_activated && updated.contains(&t.uid))
            .map(|t| t.to_out(false))
            .collect();
        let py_tracks = tracks_to_py(py, outputs)?;
        let py_events = events_to_py(py, &events)?;
        Ok((py_tracks, py_events))
    }

    #[pyo3(signature = (max_frames = 3))]
    pub fn coasting_tracks<'py>(
        &self,
        py: Python<'py>,
        max_frames: i64,
    ) -> PyResult<Bound<'py, PyList>> {
        let out: Vec<TrackOut> = self
            .tracks
            .iter()
            .filter(|t| t.is_activated && !t.is_tracked && t.time_since_update <= max_frames)
            .map(|t| t.to_out(true))
            .collect();
        tracks_to_py(py, out)
    }
}
