//! Pure-Rust ByteTrack and BoT-SORT core engine shared between Python (PyO3) and Browser (WASM).

use crate::core_types::{blend_unit_emb, check_switch_event, DetIn, EventRec, TrackOut};
use crate::iou::{box_expand, box_ioa, box_iou};
use crate::kalman::{Box4, KalmanBoxFilter, XywhKalmanFilter};
use crate::lap::solve_lap;

#[derive(Clone)]
enum ByteOrBotKf {
    Byte(KalmanBoxFilter),
    Bot(XywhKalmanFilter),
}

impl ByteOrBotKf {
    #[inline(always)]
    fn bbox(&self) -> Box4 {
        match self {
            Self::Byte(k) => k.bbox(),
            Self::Bot(k) => k.bbox(),
        }
    }
    #[inline(always)]
    fn predict(&mut self) {
        match self {
            Self::Byte(k) => k.predict(),
            Self::Bot(k) => k.predict(),
        }
    }
    #[inline(always)]
    fn update(&mut self, bbox: Box4, conf: f64) {
        match self {
            Self::Byte(k) => k.update(bbox),
            Self::Bot(k) => k.update(bbox, conf),
        }
    }
    #[inline(always)]
    fn mean(&self) -> [f64; 8] {
        match self {
            Self::Byte(k) => k.mean,
            Self::Bot(k) => k.mean,
        }
    }
    #[inline(always)]
    fn set_mean_idx(&mut self, idx: usize, val: f64) {
        match self {
            Self::Byte(k) => k.mean[idx] = val,
            Self::Bot(k) => k.mean[idx] = val,
        }
    }
    fn apply_camera_warp(&mut self, warp: &[[f64; 3]; 2]) {
        if let Self::Bot(k) = self {
            k.apply_camera_warp(warp);
        }
    }
}

#[derive(Clone)]
struct ByteTrackState {
    #[allow(dead_code)]
    uid: i64,
    track_id: i64,
    kf: ByteOrBotKf,
    confidence: f64,
    class_id: i64,
    class_name: String,
    start_frame: i64,
    is_activated: bool,
    age: i64,
    hits: i64,
    time_since_update: i64,
    is_lost: bool,
    recovered_now: bool,
    embedding: Option<Vec<f64>>,
}

pub struct ByteBotCore {
    pub is_botsort: bool,
    pub track_high_thresh: f64,
    pub track_low_thresh: f64,
    pub new_track_thresh: f64,
    pub match_thresh: f64,
    pub second_match_thresh: f64,
    pub unconfirmed_match_thresh: f64,
    pub track_buffer: i64,
    pub spawn_overlap_thresh: f64,
    pub duplicate_iou: f64,
    pub proximity_thresh: f64,
    pub appearance_thresh: f64,
    next_id: i64,
    next_uid: i64,
    frame_id: i64,
    tracks: Vec<ByteTrackState>,
}

impl ByteBotCore {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        is_botsort: bool,
        track_high_thresh: f64,
        track_low_thresh: f64,
        new_track_thresh: f64,
        match_thresh: f64,
        second_match_thresh: f64,
        unconfirmed_match_thresh: f64,
        track_buffer: i64,
        spawn_overlap_thresh: f64,
        duplicate_iou: f64,
        proximity_thresh: f64,
        appearance_thresh: f64,
    ) -> Self {
        Self {
            is_botsort,
            track_high_thresh,
            track_low_thresh,
            new_track_thresh,
            match_thresh,
            second_match_thresh,
            unconfirmed_match_thresh,
            track_buffer,
            spawn_overlap_thresh,
            duplicate_iou,
            proximity_thresh,
            appearance_thresh,
            next_id: 1,
            next_uid: 1,
            frame_id: 0,
            tracks: Vec::with_capacity(64),
        }
    }

    pub fn reset(&mut self) {
        self.next_id = 1;
        self.next_uid = 1;
        self.frame_id = 0;
        self.tracks.clear();
    }

    pub fn set_thresholds(&mut self, high: f64, low: f64, new_track: f64) {
        self.track_high_thresh = high;
        self.track_low_thresh = low;
        self.new_track_thresh = new_track;
    }

    pub fn unique_count(&self) -> i64 {
        self.next_id - 1
    }

    pub fn track_means(&self) -> Vec<(i64, Vec<f64>, bool, i64, i64)> {
        self.tracks
            .iter()
            .map(|t| {
                (
                    t.track_id,
                    t.kf.mean().to_vec(),
                    t.is_lost,
                    t.time_since_update,
                    t.class_id,
                )
            })
            .collect()
    }

    fn activate_track(&mut self, ti: usize, events: &mut Vec<EventRec>) {
        let tid = self.next_id;
        self.next_id += 1;
        let t_box = self.tracks[ti].kf.bbox();
        let t_cls = self.tracks[ti].class_id;
        self.tracks[ti].is_activated = true;
        self.tracks[ti].track_id = tid;
        events.push(EventRec::Started(tid));
        let recently_lost: Vec<(i64, Box4)> = self
            .tracks
            .iter()
            .filter(|t| t.is_lost && t.class_id == t_cls && t.is_activated && t.time_since_update <= 5)
            .map(|t| (t.track_id, t.kf.bbox()))
            .collect();
        if let Some(sw) = check_switch_event(tid, t_box, &recently_lost) {
            events.push(sw);
        }
    }

    pub fn update(
        &mut self,
        dets: &[DetIn],
        iou_buffer: f64,
        warp_mat: Option<[[f64; 3]; 2]>,
    ) -> (Vec<TrackOut>, Vec<EventRec>) {
        self.frame_id += 1;
        let mut events: Vec<EventRec> = Vec::new();

        // BoT-SORT zeros width velocity (mean[6]) after brief occlusion (>5 missed frames).
        if self.is_botsort {
            for tr in &mut self.tracks {
                if tr.is_lost && tr.time_since_update > 5 {
                    tr.kf.set_mean_idx(6, 0.0);
                }
            }
        }

        // 1. Predict every track.
        for t in &mut self.tracks {
            t.recovered_now = false;
            if t.is_lost {
                t.kf.set_mean_idx(7, 0.0);
            }
            t.kf.predict();
            t.age += 1;
            t.time_since_update += 1;
        }

        // Optional CMC warp (BoT-SORT).
        if let Some(ref w) = warp_mat {
            for t in &mut self.tracks {
                t.kf.apply_camera_warp(w);
            }
        }

        let mut high_idx: Vec<usize> = Vec::with_capacity(dets.len());
        let mut low_idx: Vec<usize> = Vec::with_capacity(dets.len());
        for (i, d) in dets.iter().enumerate() {
            if d.confidence >= self.track_high_thresh {
                high_idx.push(i);
            } else if d.confidence >= self.track_low_thresh {
                low_idx.push(i);
            }
        }

        let mut pool_idx: Vec<usize> = Vec::with_capacity(self.tracks.len());
        let mut unconf_idx: Vec<usize> = Vec::new();
        for (i, t) in self.tracks.iter().enumerate() {
            if t.is_activated && !t.is_lost {
                pool_idx.push(i);
            }
        }
        for (i, t) in self.tracks.iter().enumerate() {
            if t.is_lost {
                pool_idx.push(i);
            } else if !t.is_activated {
                unconf_idx.push(i);
            }
        }

        let mut updated = vec![false; self.tracks.len()];

        // 2. First-stage association (IoU [+ BoT-SORT appearance fusion]).
        let (matches1, u_pool, u_high) = if !pool_idx.is_empty() && !high_idx.is_empty() {
            let np = pool_idx.len();
            let nh = high_idx.len();
            let mut cost = vec![1.0_f64; np * nh];

            let use_emb = self.is_botsort
                && pool_idx.iter().any(|&ti| self.tracks[ti].embedding.is_some())
                && high_idx.iter().any(|&di| dets[di].embedding.is_some());

            let mut d_unit: Vec<Option<Vec<f64>>> = Vec::new();
            let mut emb_dim = 0usize;
            if use_emb {
                emb_dim = pool_idx
                    .iter()
                    .find_map(|&ti| self.tracks[ti].embedding.as_ref().map(|v| v.len()))
                    .unwrap_or(0);
                d_unit.reserve(nh);
                for &di in &high_idx {
                    if let Some(ref e) = dets[di].embedding {
                        if e.len() == emb_dim {
                            let nrm = e.iter().map(|x| x * x).sum::<f64>().sqrt();
                            if nrm > 1e-6 {
                                let inv = 1.0 / nrm;
                                d_unit.push(Some(e.iter().map(|x| x * inv).collect()));
                                continue;
                            }
                        }
                    }
                    d_unit.push(None);
                }
            }

            let d_exp: Vec<Box4> = high_idx
                .iter()
                .map(|&di| box_expand(&dets[di].bbox, iou_buffer))
                .collect();

            for (pi, &ti) in pool_idx.iter().enumerate() {
                let tb = box_expand(&self.tracks[ti].kf.bbox(), iou_buffer);
                let tcls = self.tracks[ti].class_id;
                let temb = self.tracks[ti].embedding.as_deref();
                for (hi, &di) in high_idx.iter().enumerate() {
                    if tcls != dets[di].class_id {
                        cost[pi * nh + hi] = f64::INFINITY;
                        continue;
                    }
                    let iou_dist = 1.0 - box_iou(&tb, &d_exp[hi]);
                    let mut cval = iou_dist;
                    if use_emb && iou_dist <= self.proximity_thresh {
                        if let (Some(te), Some(Some(de))) = (temb, d_unit.get(hi)) {
                            if te.len() == emb_dim {
                                let mut dot = 0.0;
                                for k in 0..emb_dim {
                                    dot += unsafe { *te.get_unchecked(k) * *de.get_unchecked(k) };
                                }
                                let ed = (0.5 * (1.0 - dot)).clamp(0.0, 1.0);
                                if ed <= self.appearance_thresh && ed < cval {
                                    cval = ed;
                                }
                            }
                        }
                    }
                    cost[pi * nh + hi] = cval;
                }
            }
            solve_lap(&cost, np, nh, self.match_thresh).unwrap_or_else(|_| {
                (Vec::new(), (0..np).collect(), (0..nh).collect())
            })
        } else {
            (
                Vec::new(),
                (0..pool_idx.len()).collect(),
                (0..high_idx.len()).collect(),
            )
        };

        for (pi, hi) in matches1 {
            let ti = pool_idx[pi];
            let di = high_idx[hi];
            let tr = &mut self.tracks[ti];
            if tr.is_lost {
                tr.recovered_now = true;
                events.push(EventRec::Recovered(tr.track_id));
            }
            tr.is_lost = false;
            tr.kf.update(dets[di].bbox, dets[di].confidence);
            tr.confidence = dets[di].confidence;
            tr.class_id = dets[di].class_id;
            tr.class_name = dets[di].class_name.clone();
            tr.hits += 1;
            tr.time_since_update = 0;
            if self.is_botsort {
                blend_unit_emb(&mut tr.embedding, dets[di].embedding.as_deref(), 0.9);
            }
            updated[ti] = true;
        }

        // 3. Second association: remaining tracked tracks <-> low-score detections (IoU only).
        let rem_tracked: Vec<usize> = u_pool
            .iter()
            .map(|&pi| pool_idx[pi])
            .filter(|&ti| !self.tracks[ti].is_lost)
            .collect();
        if !rem_tracked.is_empty() && !low_idx.is_empty() {
            let nr = rem_tracked.len();
            let nl = low_idx.len();
            let mut cost = vec![1.0_f64; nr * nl];
            for (ri, &ti) in rem_tracked.iter().enumerate() {
                let tb = self.tracks[ti].kf.bbox();
                let tcls = self.tracks[ti].class_id;
                for (li, &di) in low_idx.iter().enumerate() {
                    if tcls != dets[di].class_id {
                        cost[ri * nl + li] = f64::INFINITY;
                    } else {
                        cost[ri * nl + li] = 1.0 - box_iou(&tb, &dets[di].bbox);
                    }
                }
            }
            if let Ok((m2, _, _)) = solve_lap(&cost, nr, nl, self.second_match_thresh) {
                for (ri, li) in m2 {
                    let ti = rem_tracked[ri];
                    let di = low_idx[li];
                    let tr = &mut self.tracks[ti];
                    tr.kf.update(dets[di].bbox, dets[di].confidence);
                    tr.confidence = dets[di].confidence;
                    tr.hits += 1;
                    tr.time_since_update = 0;
                    if self.is_botsort {
                        blend_unit_emb(&mut tr.embedding, dets[di].embedding.as_deref(), 0.9);
                    }
                    updated[ti] = true;
                }
            }
        }

        // 4. Unconfirmed tracks <-> remaining high-score detections.
        let rem_high: Vec<usize> = u_high.iter().map(|&hi| high_idx[hi]).collect();
        let u_rem = if !unconf_idx.is_empty() && !rem_high.is_empty() {
            let nu = unconf_idx.len();
            let nh = rem_high.len();
            let mut cost = vec![1.0_f64; nu * nh];

            let use_emb = self.is_botsort
                && unconf_idx.iter().any(|&ti| self.tracks[ti].embedding.is_some())
                && rem_high.iter().any(|&di| dets[di].embedding.is_some());
            let mut d_unit: Vec<Option<Vec<f64>>> = Vec::new();
            let mut emb_dim = 0usize;
            if use_emb {
                emb_dim = unconf_idx
                    .iter()
                    .find_map(|&ti| self.tracks[ti].embedding.as_ref().map(|v| v.len()))
                    .unwrap_or(0);
                for &di in &rem_high {
                    if let Some(ref e) = dets[di].embedding {
                        if e.len() == emb_dim {
                            let nrm = e.iter().map(|x| x * x).sum::<f64>().sqrt();
                            if nrm > 1e-6 {
                                let inv = 1.0 / nrm;
                                d_unit.push(Some(e.iter().map(|x| x * inv).collect()));
                                continue;
                            }
                        }
                    }
                    d_unit.push(None);
                }
            }
            let d_exp: Vec<Box4> = rem_high
                .iter()
                .map(|&di| box_expand(&dets[di].bbox, iou_buffer))
                .collect();

            for (ui, &ti) in unconf_idx.iter().enumerate() {
                let tb = box_expand(&self.tracks[ti].kf.bbox(), iou_buffer);
                let tcls = self.tracks[ti].class_id;
                let temb = self.tracks[ti].embedding.as_deref();
                for (hi, &di) in rem_high.iter().enumerate() {
                    if tcls != dets[di].class_id {
                        cost[ui * nh + hi] = f64::INFINITY;
                        continue;
                    }
                    let iou_dist = 1.0 - box_iou(&tb, &d_exp[hi]);
                    let mut cval = iou_dist;
                    if use_emb && iou_dist <= self.proximity_thresh {
                        if let (Some(te), Some(Some(de))) = (temb, d_unit.get(hi)) {
                            if te.len() == emb_dim {
                                let mut dot = 0.0;
                                for k in 0..emb_dim {
                                    dot += unsafe { *te.get_unchecked(k) * *de.get_unchecked(k) };
                                }
                                let ed = (0.5 * (1.0 - dot)).clamp(0.0, 1.0);
                                if ed <= self.appearance_thresh && ed < cval {
                                    cval = ed;
                                }
                            }
                        }
                    }
                    cost[ui * nh + hi] = cval;
                }
            }
            let (m3, _, u_r) = solve_lap(&cost, nu, nh, self.unconfirmed_match_thresh)
                .unwrap_or_else(|_| (Vec::new(), (0..nu).collect(), (0..nh).collect()));
            for (ui, hi) in m3 {
                let ti = unconf_idx[ui];
                let di = rem_high[hi];
                {
                    let tr = &mut self.tracks[ti];
                    tr.kf.update(dets[di].bbox, dets[di].confidence);
                    tr.confidence = dets[di].confidence;
                    tr.class_id = dets[di].class_id;
                    tr.class_name = dets[di].class_name.clone();
                    tr.hits += 1;
                    tr.time_since_update = 0;
                    if self.is_botsort {
                        blend_unit_emb(&mut tr.embedding, dets[di].embedding.as_deref(), 0.9);
                    }
                    updated[ti] = true;
                }
                self.activate_track(ti, &mut events);
            }
            u_r
        } else {
            (0..rem_high.len()).collect()
        };

        // 5. Lost transitions, expiry, and removal of unmatched unconfirmed.
        let mut surviving: Vec<ByteTrackState> = Vec::with_capacity(self.tracks.len());
        let mut surv_updated: Vec<bool> = Vec::with_capacity(self.tracks.len());
        for (i, mut tr) in self.tracks.drain(..).enumerate() {
            if updated[i] {
                surviving.push(tr);
                surv_updated.push(true);
                continue;
            }
            if !tr.is_activated {
                continue;
            }
            if !tr.is_lost {
                tr.is_lost = true;
                events.push(EventRec::Lost(tr.track_id));
            }
            if tr.time_since_update <= self.track_buffer {
                surviving.push(tr);
                surv_updated.push(false);
            } else {
                events.push(EventRec::Ended(tr.track_id));
            }
        }
        self.tracks = surviving;

        // 6. Spawn new tracks from leftover high-score detections.
        let mut occ: Vec<(i64, Box4)> = Vec::new();
        for (i, t) in self.tracks.iter().enumerate() {
            if surv_updated[i] {
                occ.push((t.class_id, t.kf.bbox()));
            }
        }
        let mut leftovers: Vec<usize> = u_rem.iter().map(|&k| rem_high[k]).collect();
        leftovers.sort_by(|&a, &b| dets[b].confidence.total_cmp(&dets[a].confidence));

        for di in leftovers {
            if dets[di].confidence < self.new_track_thresh {
                continue;
            }
            let db = dets[di].bbox;
            let dcls = dets[di].class_id;
            if occ
                .iter()
                .any(|(c, ob)| *c == dcls && box_ioa(&db, ob) >= self.spawn_overlap_thresh)
            {
                continue;
            }
            let kf = if self.is_botsort {
                ByteOrBotKf::Bot(XywhKalmanFilter::new(db, false, 0.0))
            } else {
                ByteOrBotKf::Byte(KalmanBoxFilter::new(db))
            };
            let mut tr = ByteTrackState {
                uid: self.next_uid,
                track_id: 0,
                kf,
                confidence: dets[di].confidence,
                class_id: dcls,
                class_name: dets[di].class_name.clone(),
                start_frame: self.frame_id,
                is_activated: false,
                age: 1,
                hits: 1,
                time_since_update: 0,
                is_lost: false,
                recovered_now: false,
                embedding: None,
            };
            self.next_uid += 1;
            if self.is_botsort {
                blend_unit_emb(&mut tr.embedding, dets[di].embedding.as_deref(), 0.9);
            }
            let tb = tr.kf.bbox();
            self.tracks.push(tr);
            surv_updated.push(true);
            occ.push((dcls, tb));
            if self.frame_id == 1 {
                let idx = self.tracks.len() - 1;
                self.activate_track(idx, &mut events);
            }
        }

        // 7. Remove tracked/lost duplicates.
        let mut drop = vec![false; self.tracks.len()];
        for i in 0..self.tracks.len() {
            if self.tracks[i].is_lost {
                continue;
            }
            let bi = self.tracks[i].kf.bbox();
            for j in 0..self.tracks.len() {
                if !self.tracks[j].is_lost || self.tracks[i].class_id != self.tracks[j].class_id {
                    continue;
                }
                if box_iou(&bi, &self.tracks[j].kf.bbox()) > self.duplicate_iou {
                    if self.tracks[i].is_activated
                        || (self.frame_id - self.tracks[i].start_frame)
                            > (self.frame_id - self.tracks[j].start_frame)
                    {
                        drop[j] = true;
                    } else {
                        drop[i] = true;
                    }
                }
            }
        }

        let mut kept = Vec::with_capacity(self.tracks.len());
        let mut out_tracks = Vec::with_capacity(self.tracks.len());
        for (i, t) in self.tracks.drain(..).enumerate() {
            if !drop[i] {
                if t.is_activated && surv_updated[i] {
                    out_tracks.push(TrackOut {
                        track_id: t.track_id,
                        bbox: t.kf.bbox(),
                        confidence: t.confidence,
                        class_id: t.class_id,
                        class_name: t.class_name.clone(),
                        age: t.age,
                        hits: t.hits,
                        recovered: t.recovered_now,
                        coasting: false,
                    });
                }
                kept.push(t);
            }
        }
        self.tracks = kept;
        out_tracks.sort_by_key(|t| t.track_id);
        (out_tracks, events)
    }

    pub fn coasting_tracks(&self, max_frames: i64) -> Vec<TrackOut> {
        let mut out = Vec::new();
        for t in &self.tracks {
            if t.is_activated && t.is_lost && t.time_since_update <= max_frames {
                out.push(TrackOut {
                    track_id: t.track_id,
                    bbox: t.kf.bbox(),
                    confidence: t.confidence,
                    class_id: t.class_id,
                    class_name: t.class_name.clone(),
                    age: t.age,
                    hits: t.hits,
                    recovered: false,
                    coasting: true,
                });
            }
        }
        out.sort_by_key(|t| t.track_id);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(x1: f64, y1: f64, x2: f64, y2: f64, conf: f64) -> DetIn {
        DetIn {
            bbox: [x1, y1, x2, y2],
            confidence: conf,
            class_id: 0,
            class_name: "person".to_string(),
            embedding: None,
        }
    }

    #[test]
    fn byte_core_keeps_id_across_low_conf_dip_and_occlusion() {
        let mut tr = ByteBotCore::new(
            false, 0.45, 0.15, 0.50, 0.8, 0.5, 0.7, 30, 0.8, 0.85, 0.5, 0.25,
        );
        let (t1, _) = tr.update(&[det(10.0, 20.0, 50.0, 120.0, 0.9)], 0.0, None);
        assert_eq!(t1.len(), 1);
        assert_eq!(t1[0].track_id, 1);
        // Low-conf dip
        let (t2, _) = tr.update(&[det(12.0, 20.0, 52.0, 120.0, 0.25)], 0.0, None);
        assert_eq!(t2.len(), 1);
        assert_eq!(t2[0].track_id, 1);
        // 1 missed frame -> coasting
        let (t3, _) = tr.update(&[], 0.0, None);
        assert!(t3.is_empty());
        assert_eq!(tr.coasting_tracks(3).len(), 1);
        // Recover
        let (t4, _) = tr.update(&[det(16.0, 20.0, 56.0, 120.0, 0.85)], 0.0, None);
        assert_eq!(t4.len(), 1);
        assert_eq!(t4[0].track_id, 1);
        assert!(t4[0].recovered);
        assert_eq!(tr.unique_count(), 1);
    }
}
