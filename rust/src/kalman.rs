//! Unrolled, allocation-free Kalman filters for ByteTrack, BoT-SORT, BoostTrack, and OC-SORT.

use std::collections::BTreeMap;

pub type Box4 = [f64; 4];

const STD_POS: f64 = 1.0 / 20.0;
const STD_VEL: f64 = 1.0 / 160.0;
const SP2: f64 = STD_POS * STD_POS;
const SV2: f64 = STD_VEL * STD_VEL;

/// Solve 4x4 SPD linear system `S * X = B` for `N` right-hand-side rows `B[r][0..4]`
/// using Cholesky factorization `L * L^T = S`. Returns `X` with shape `[N][4]`.
#[inline(always)]
fn solve_spd_4x4<const N: usize>(s: &[[f64; 4]; 4], rhs: &[[f64; 4]; N]) -> [[f64; 4]; N] {
    let mut l = [[0.0_f64; 4]; 4];
    for i in 0..4 {
        for j in 0..=i {
            let mut sum = s[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                l[i][j] = sum.max(1e-18).sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    let mut out = [[0.0_f64; 4]; N];
    for r in 0..N {
        let mut y = [0.0_f64; 4];
        for i in 0..4 {
            let mut sum = rhs[r][i];
            for k in 0..i {
                sum -= l[i][k] * y[k];
            }
            y[i] = sum / l[i][i];
        }
        for i in (0..4).rev() {
            let mut sum = y[i];
            for k in (i + 1)..4 {
                sum -= l[k][i] * out[r][k];
            }
            out[r][i] = sum / l[i][i];
        }
    }
    out
}

// ============================================================================
// 1. ByteTrack 8-state [cx, cy, a, h, vx, vy, va, vh] Kalman filter
// ============================================================================

#[derive(Clone)]
pub struct KalmanBoxFilter {
    pub mean: [f64; 8],
    pub cov: [[f64; 8]; 8],
}

impl KalmanBoxFilter {
    pub fn new(bbox: Box4) -> Self {
        let w = (bbox[2] - bbox[0]).max(1.0);
        let h = (bbox[3] - bbox[1]).max(1.0);
        let cx = bbox[0] + 0.5 * w;
        let cy = bbox[1] + 0.5 * h;
        let a = w / h;
        let mean = [cx, cy, a, h, 0.0, 0.0, 0.0, 0.0];

        let hs = h.max(10.0);
        let std = [
            2.0 * STD_POS * hs,
            2.0 * STD_POS * hs,
            1e-2,
            2.0 * STD_POS * hs,
            10.0 * STD_VEL * hs,
            10.0 * STD_VEL * hs,
            1e-5,
            10.0 * STD_VEL * hs,
        ];
        let mut cov = [[0.0_f64; 8]; 8];
        for i in 0..8 {
            cov[i][i] = std[i] * std[i];
        }
        Self { mean, cov }
    }

    #[inline(always)]
    pub fn bbox(&self) -> Box4 {
        let cx = self.mean[0];
        let cy = self.mean[1];
        let a = self.mean[2].max(0.05);
        let h = self.mean[3].max(1.0);
        let w = a * h;
        [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h]
    }

    #[inline(always)]
    pub fn predict(&mut self) {
        let hs = self.mean[3].max(10.0);
        let std = [
            STD_POS * hs,
            STD_POS * hs,
            1e-2,
            STD_POS * hs,
            STD_VEL * hs,
            STD_VEL * hs,
            1e-5,
            STD_VEL * hs,
        ];
        for i in 0..4 {
            self.mean[i] += self.mean[i + 4];
        }
        if self.mean[3] < 1.0 {
            self.mean[3] = 1.0;
            self.mean[7] = 0.0;
        }
        let mut new_pp = [[0.0_f64; 4]; 4];
        let mut new_pv = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                new_pv[i][j] = self.cov[i][j + 4] + self.cov[i + 4][j + 4];
                new_pp[i][j] = self.cov[i][j]
                    + self.cov[i][j + 4]
                    + self.cov[j][i + 4]
                    + self.cov[i + 4][j + 4];
            }
        }
        for i in 0..4 {
            for j in 0..4 {
                self.cov[i][j] = new_pp[i][j];
                self.cov[i][j + 4] = new_pv[i][j];
                self.cov[i + 4][j] = new_pv[j][i];
            }
        }
        for i in 0..8 {
            self.cov[i][i] += std[i] * std[i];
        }
    }

    #[inline(always)]
    pub fn update(&mut self, bbox: Box4) {
        let w = (bbox[2] - bbox[0]).max(1.0);
        let h = (bbox[3] - bbox[1]).max(1.0);
        let meas = [bbox[0] + 0.5 * w, bbox[1] + 0.5 * h, w / h, h];
        let hs = self.mean[3].max(10.0);
        let r_diag = [
            (STD_POS * hs) * (STD_POS * hs),
            (STD_POS * hs) * (STD_POS * hs),
            1e-2,
            (STD_POS * hs) * (STD_POS * hs),
        ];

        let mut s = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                s[i][j] = self.cov[i][j];
            }
            s[i][i] += r_diag[i];
        }
        let mut rhs = [[0.0_f64; 4]; 8];
        for i in 0..8 {
            for j in 0..4 {
                rhs[i][j] = self.cov[i][j];
            }
        }
        let gain = solve_spd_4x4(&s, &rhs);
        let innov = [
            meas[0] - self.mean[0],
            meas[1] - self.mean[1],
            meas[2] - self.mean[2],
            meas[3] - self.mean[3],
        ];
        for i in 0..8 {
            let mut d = 0.0;
            for k in 0..4 {
                d += gain[i][k] * innov[k];
            }
            self.mean[i] += d;
        }
        // cov = cov - gain @ S @ gain^T
        let mut gs = [[0.0_f64; 4]; 8];
        for i in 0..8 {
            for j in 0..4 {
                let mut sum = 0.0;
                for k in 0..4 {
                    sum += gain[i][k] * s[k][j];
                }
                gs[i][j] = sum;
            }
        }
        for i in 0..8 {
            for j in 0..8 {
                let mut sub = 0.0;
                for k in 0..4 {
                    sub += gs[i][k] * gain[j][k];
                }
                self.cov[i][j] -= sub;
            }
        }
    }
}

// ============================================================================
// 2. BoT-SORT & BoostTrack 8-state [cx, cy, w, h, vx, vy, vw, vh] NSA Kalman
// ============================================================================

#[derive(Clone)]
pub struct XywhKalmanFilter {
    pub mean: [f64; 8],
    pub cov: [[f64; 8]; 8],
    pub height_scaled: bool,
    pub min_nsa: f64,
}

impl XywhKalmanFilter {
    pub fn new(bbox: Box4, height_scaled: bool, min_nsa: f64) -> Self {
        let w = (bbox[2] - bbox[0]).max(1.0);
        let h = (bbox[3] - bbox[1]).max(1.0);
        let mean = [bbox[0] + 0.5 * w, bbox[1] + 0.5 * h, w, h, 0.0, 0.0, 0.0, 0.0];
        let mut kf = Self {
            mean,
            cov: [[0.0_f64; 8]; 8],
            height_scaled,
            min_nsa,
        };
        let sc = kf.size_scales();
        for i in 0..4 {
            let p = 2.0 * STD_POS * sc[i];
            let v = 10.0 * STD_VEL * sc[i];
            kf.cov[i][i] = p * p;
            kf.cov[i + 4][i + 4] = v * v;
        }
        kf
    }

    #[inline(always)]
    pub fn size_scales(&self) -> [f64; 4] {
        let w = self.mean[2].max(1.0);
        let mut h = self.mean[3].max(1.0);
        if self.height_scaled {
            h = h.max(10.0);
            [h, h, w.max(0.35 * h).max(10.0), h]
        } else {
            [w, h, w, h]
        }
    }

    #[inline(always)]
    pub fn measurement_var(&self) -> [f64; 4] {
        let sc = self.size_scales();
        [
            SP2 * sc[0] * sc[0],
            SP2 * sc[1] * sc[1],
            SP2 * sc[2] * sc[2],
            SP2 * sc[3] * sc[3],
        ]
    }

    #[inline(always)]
    pub fn bbox(&self) -> Box4 {
        let cx = self.mean[0];
        let cy = self.mean[1];
        let w = self.mean[2].max(1.0);
        let h = self.mean[3].max(1.0);
        [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h]
    }

    #[inline(always)]
    pub fn predict(&mut self) {
        let sc = self.size_scales();
        for i in 0..4 {
            self.mean[i] += self.mean[i + 4];
        }
        if self.mean[2] < 1.0 {
            self.mean[2] = 1.0;
            self.mean[6] = 0.0;
        }
        if self.mean[3] < 1.0 {
            self.mean[3] = 1.0;
            self.mean[7] = 0.0;
        }
        let mut new_pp = [[0.0_f64; 4]; 4];
        let mut new_pv = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                new_pv[i][j] = self.cov[i][j + 4] + self.cov[i + 4][j + 4];
                new_pp[i][j] = self.cov[i][j]
                    + self.cov[i][j + 4]
                    + self.cov[j][i + 4]
                    + self.cov[i + 4][j + 4];
            }
        }
        for i in 0..4 {
            for j in 0..4 {
                self.cov[i][j] = new_pp[i][j];
                self.cov[i][j + 4] = new_pv[i][j];
                self.cov[i + 4][j] = new_pv[j][i];
            }
        }
        for i in 0..4 {
            self.cov[i][i] += SP2 * sc[i] * sc[i];
            self.cov[i + 4][i + 4] += SV2 * sc[i] * sc[i];
        }
    }

    #[inline(always)]
    pub fn update(&mut self, bbox: Box4, confidence: f64) {
        let mv = self.measurement_var();
        let nsa = self.min_nsa.max(1e-4).max(1.0 - confidence);
        let mut s = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                s[i][j] = self.cov[i][j];
            }
            s[i][i] += mv[i] * nsa;
        }
        let mut rhs = [[0.0_f64; 4]; 8];
        for i in 0..8 {
            for j in 0..4 {
                rhs[i][j] = self.cov[i][j];
            }
        }
        let gain = solve_spd_4x4(&s, &rhs);

        let bw = (bbox[2] - bbox[0]).max(1e-3);
        let bh = (bbox[3] - bbox[1]).max(1e-3);
        let innov = [
            bbox[0] + 0.5 * bw - self.mean[0],
            bbox[1] + 0.5 * bh - self.mean[1],
            bw - self.mean[2],
            bh - self.mean[3],
        ];
        for i in 0..8 {
            let mut d = 0.0;
            for k in 0..4 {
                d += gain[i][k] * innov[k];
            }
            self.mean[i] += d;
        }
        let mut gs = [[0.0_f64; 4]; 8];
        for i in 0..8 {
            for j in 0..4 {
                let mut sum = 0.0;
                for k in 0..4 {
                    sum += gain[i][k] * s[k][j];
                }
                gs[i][j] = sum;
            }
        }
        for i in 0..8 {
            for j in 0..8 {
                let mut sub = 0.0;
                for k in 0..4 {
                    sub += gs[i][k] * gain[j][k];
                }
                self.cov[i][j] -= sub;
            }
        }
        if self.mean[2] < 1.0 {
            self.mean[2] = 1.0;
        }
        if self.mean[3] < 1.0 {
            self.mean[3] = 1.0;
        }
    }

    pub fn apply_camera_warp(&mut self, warp: &[[f64; 3]; 2]) {
        let r00 = warp[0][0];
        let r01 = warp[0][1];
        let r10 = warp[1][0];
        let r11 = warp[1][1];
        let tx = warp[0][2];
        let ty = warp[1][2];
        let det = r00 * r11 - r01 * r10;
        let scale = det.abs().sqrt();

        let (mx, my) = (self.mean[0], self.mean[1]);
        self.mean[0] = r00 * mx + r01 * my + tx;
        self.mean[1] = r10 * mx + r11 * my + ty;
        self.mean[2] *= scale;
        self.mean[3] *= scale;

        let (vx, vy) = (self.mean[4], self.mean[5]);
        self.mean[4] = r00 * vx + r01 * vy;
        self.mean[5] = r10 * vx + r11 * vy;
        self.mean[6] *= scale;
        self.mean[7] *= scale;

        // tmp = T @ P
        let mut tmp = [[0.0_f64; 8]; 8];
        for j in 0..8 {
            tmp[0][j] = r00 * self.cov[0][j] + r01 * self.cov[1][j];
            tmp[1][j] = r10 * self.cov[0][j] + r11 * self.cov[1][j];
            tmp[2][j] = scale * self.cov[2][j];
            tmp[3][j] = scale * self.cov[3][j];
            tmp[4][j] = r00 * self.cov[4][j] + r01 * self.cov[5][j];
            tmp[5][j] = r10 * self.cov[4][j] + r11 * self.cov[5][j];
            tmp[6][j] = scale * self.cov[6][j];
            tmp[7][j] = scale * self.cov[7][j];
        }
        // cov = tmp @ T^T
        for i in 0..8 {
            self.cov[i][0] = tmp[i][0] * r00 + tmp[i][1] * r01;
            self.cov[i][1] = tmp[i][0] * r10 + tmp[i][1] * r11;
            self.cov[i][2] = tmp[i][2] * scale;
            self.cov[i][3] = tmp[i][3] * scale;
            self.cov[i][4] = tmp[i][4] * r00 + tmp[i][5] * r01;
            self.cov[i][5] = tmp[i][4] * r10 + tmp[i][5] * r11;
            self.cov[i][6] = tmp[i][6] * scale;
            self.cov[i][7] = tmp[i][7] * scale;
        }
    }
}

// ============================================================================
// 3. OC-SORT 7-state [cx, cy, area, ratio, vx, vy, vs] + ORU + OCM motion model
// ============================================================================

#[inline(always)]
pub fn direction_unit(a: Box4, b: Box4) -> [f64; 2] {
    let dx = 0.5 * ((b[0] + b[2]) - (a[0] + a[2]));
    let dy = 0.5 * ((b[1] + b[3]) - (a[1] + a[3]));
    let inv = 1.0 / (dy.hypot(dx) + 1e-6);
    [dy * inv, dx * inv]
}

#[inline(always)]
fn box_to_z(b: Box4) -> [f64; 4] {
    let w = (b[2] - b[0]).max(1e-3);
    let h = (b[3] - b[1]).max(1e-3);
    [b[0] + 0.5 * w, b[1] + 0.5 * h, w * h, w / h]
}

#[inline(always)]
fn z_to_box(x: &[f64; 7]) -> Box4 {
    let area = x[2].max(1e-6);
    let ratio = x[3].max(1e-6);
    let w = (area * ratio).sqrt();
    let h = area / w;
    let cx = x[0];
    let cy = x[1];
    [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h]
}

const OC_Q_DIAG: [f64; 7] = [1.0, 1.0, 1.0, 1.0, 1e-2, 1e-2, 1e-4];
const OC_R_DIAG: [f64; 4] = [1.0, 1.0, 10.0, 10.0];

#[derive(Clone)]
pub struct OcSortMotion {
    pub x: [f64; 7],
    pub p: [[f64; 7]; 7],
    pub delta_t: i64,
    pub observations: BTreeMap<i64, Box4>,
    pub last_observation: Box4,
    pub direction: [f64; 2],
    pub frozen: Option<([f64; 7], [[f64; 7]; 7])>,
    pub missed: i64,
}

impl OcSortMotion {
    pub fn new(box4: Box4, delta_t: i64) -> Self {
        let z = box_to_z(box4);
        let x = [z[0], z[1], z[2], z[3], 0.0, 0.0, 0.0];
        let mut p = [[0.0_f64; 7]; 7];
        p[0][0] = 10.0;
        p[1][1] = 10.0;
        p[2][2] = 10.0;
        p[3][3] = 10.0;
        p[4][4] = 1e4;
        p[5][5] = 1e4;
        p[6][6] = 1e4;
        let mut obs = BTreeMap::new();
        obs.insert(0, box4);
        Self {
            x,
            p,
            delta_t,
            observations: obs,
            last_observation: box4,
            direction: [0.0, 0.0],
            frozen: None,
            missed: 0,
        }
    }

    #[inline(always)]
    pub fn bbox(&self) -> Box4 {
        z_to_box(&self.x)
    }

    #[inline(always)]
    fn step_predict(&mut self) {
        self.x[0] += self.x[4];
        self.x[1] += self.x[5];
        self.x[2] += self.x[6];
        // F has 1s on diag and F[0][4]=F[1][5]=F[2][6]=1.
        let mut fp = self.p;
        for j in 0..7 {
            fp[0][j] = self.p[0][j] + self.p[4][j];
            fp[1][j] = self.p[1][j] + self.p[5][j];
            fp[2][j] = self.p[2][j] + self.p[6][j];
        }
        let mut out = fp;
        for i in 0..7 {
            out[i][0] = fp[i][0] + fp[i][4];
            out[i][1] = fp[i][1] + fp[i][5];
            out[i][2] = fp[i][2] + fp[i][6];
        }
        for i in 0..7 {
            out[i][i] += OC_Q_DIAG[i];
        }
        self.p = out;
    }

    #[inline(always)]
    pub fn predict(&mut self) {
        if self.x[6] + self.x[2] <= 0.0 {
            self.x[6] = 0.0;
        }
        self.step_predict();
    }

    #[inline(always)]
    fn correct(&mut self, z: [f64; 4]) {
        let mut s = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                s[i][j] = self.p[i][j];
            }
            s[i][i] += OC_R_DIAG[i];
        }
        let mut rhs = [[0.0_f64; 4]; 7];
        for i in 0..7 {
            for j in 0..4 {
                rhs[i][j] = self.p[i][j];
            }
        }
        let gain = solve_spd_4x4(&s, &rhs);
        let innov = [
            z[0] - self.x[0],
            z[1] - self.x[1],
            z[2] - self.x[2],
            z[3] - self.x[3],
        ];
        for i in 0..7 {
            let mut d = 0.0;
            for k in 0..4 {
                d += gain[i][k] * innov[k];
            }
            self.x[i] += d;
        }
        // Joseph form: I_KH @ P @ I_KH^T + K @ R @ K^T
        let mut ikh = [[0.0_f64; 7]; 7];
        for i in 0..7 {
            ikh[i][i] = 1.0;
            for j in 0..4 {
                ikh[i][j] -= gain[i][j];
            }
        }
        let mut tmp = [[0.0_f64; 7]; 7];
        for i in 0..7 {
            for j in 0..7 {
                let mut sum = 0.0;
                for k in 0..7 {
                    sum += ikh[i][k] * self.p[k][j];
                }
                tmp[i][j] = sum;
            }
        }
        let mut new_p = [[0.0_f64; 7]; 7];
        for i in 0..7 {
            for j in 0..7 {
                let mut sum = 0.0;
                for k in 0..7 {
                    sum += tmp[i][k] * ikh[j][k];
                }
                for k in 0..4 {
                    sum += gain[i][k] * OC_R_DIAG[k] * gain[j][k];
                }
                new_p[i][j] = sum;
            }
        }
        self.p = new_p;
    }

    pub fn reference_observation(&self, age: i64) -> Box4 {
        for dt in (1..=self.delta_t).rev() {
            if let Some(&obs) = self.observations.get(&(age - dt)) {
                return obs;
            }
        }
        self.last_observation
    }

    pub fn miss(&mut self) {
        if self.frozen.is_none() {
            self.frozen = Some((self.x, self.p));
        }
        self.missed += 1;
    }

    pub fn update(&mut self, box4: Box4, age: i64) {
        self.direction = direction_unit(self.reference_observation(age), box4);
        if let Some((fx, fp)) = self.frozen.take() {
            self.x = fx;
            self.p = fp;
            let gap = self.missed + 1;
            self.missed = 0;
            let start = self.last_observation;
            let w0 = start[2] - start[0];
            let h0 = start[3] - start[1];
            let w1 = box4[2] - box4[0];
            let h1 = box4[3] - box4[1];
            let c0x = 0.5 * (start[0] + start[2]);
            let c0y = 0.5 * (start[1] + start[3]);
            let c1x = 0.5 * (box4[0] + box4[2]);
            let c1y = 0.5 * (box4[1] + box4[3]);
            for step in 1..=gap {
                let f = (step as f64) / (gap as f64);
                let cx = c0x + f * (c1x - c0x);
                let cy = c0y + f * (c1y - c0y);
                let w = (w0 + f * (w1 - w0)).max(1e-3);
                let h = (h0 + f * (h1 - h0)).max(1e-3);
                self.correct([cx, cy, w * h, w / h]);
                if step < gap {
                    self.step_predict();
                }
            }
        } else {
            self.correct(box_to_z(box4));
        }
        self.last_observation = box4;
        self.observations.insert(age, box4);
        let oldest = age + 1 - self.delta_t;
        self.observations.retain(|&a, _| a >= oldest);
    }

    pub fn compensate(&mut self, warp: &[[f64; 3]; 2], area_scale: f64, scale: f64) {
        let r00 = warp[0][0];
        let r01 = warp[0][1];
        let r10 = warp[1][0];
        let r11 = warp[1][1];
        let tx = warp[0][2];
        let ty = warp[1][2];

        let apply_x = |x: &mut [f64; 7]| {
            let (x0, x1) = (x[0], x[1]);
            x[0] = r00 * x0 + r01 * x1 + tx;
            x[1] = r10 * x0 + r11 * x1 + ty;
            x[2] *= area_scale;
            let (x4, x5) = (x[4], x[5]);
            x[4] = r00 * x4 + r01 * x5;
            x[5] = r10 * x4 + r11 * x5;
            x[6] *= area_scale;
        };
        let apply_p = |p: &mut [[f64; 7]; 7]| {
            let mut tmp = [[0.0_f64; 7]; 7];
            for j in 0..7 {
                tmp[0][j] = r00 * p[0][j] + r01 * p[1][j];
                tmp[1][j] = r10 * p[0][j] + r11 * p[1][j];
                tmp[2][j] = area_scale * p[2][j];
                tmp[3][j] = p[3][j];
                tmp[4][j] = r00 * p[4][j] + r01 * p[5][j];
                tmp[5][j] = r10 * p[4][j] + r11 * p[5][j];
                tmp[6][j] = area_scale * p[6][j];
            }
            for i in 0..7 {
                p[i][0] = tmp[i][0] * r00 + tmp[i][1] * r01;
                p[i][1] = tmp[i][0] * r10 + tmp[i][1] * r11;
                p[i][2] = tmp[i][2] * area_scale;
                p[i][3] = tmp[i][3];
                p[i][4] = tmp[i][4] * r00 + tmp[i][5] * r01;
                p[i][5] = tmp[i][4] * r10 + tmp[i][5] * r11;
                p[i][6] = tmp[i][6] * area_scale;
            }
        };

        apply_x(&mut self.x);
        apply_p(&mut self.p);
        if let Some((ref mut fx, ref mut fp)) = self.frozen {
            apply_x(fx);
            apply_p(fp);
        }
        let dx = self.direction[1];
        let dy = self.direction[0];
        let ndx = (r00 * dx + r01 * dy) / scale;
        let ndy = (r10 * dx + r11 * dy) / scale;
        self.direction = [ndy, ndx];

        let move_box = |b: Box4| -> Box4 {
            let cx0 = 0.5 * (b[0] + b[2]);
            let cy0 = 0.5 * (b[1] + b[3]);
            let cx = r00 * cx0 + r01 * cy0 + tx;
            let cy = r10 * cx0 + r11 * cy0 + ty;
            let hw = (b[2] - b[0]) * scale * 0.5;
            let hh = (b[3] - b[1]) * scale * 0.5;
            [cx - hw, cy - hh, cx + hw, cy + hh]
        };
        self.last_observation = move_box(self.last_observation);
        for b in self.observations.values_mut() {
            *b = move_box(*b);
        }
    }
}
