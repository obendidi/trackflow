//! Coarse-grained 1-call-per-frame PyO3 bindings for ByteTrack, BoT-SORT, OC-SORT, and BoostTrack++.

use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::byte_core::ByteBotCore;
use crate::core_types::{blend_unit_emb, check_switch_event, DetIn, EventRec, TrackOut};
use crate::interop::{borrow_float_array, get_cache, FloatSlice};
use crate::iou::{box_expand, box_hmiou, box_ioa, box_iou};
use crate::kalman::{Box4, OcSortMotion, XywhKalmanFilter};
use crate::lap::assign_similarity;

// ============================================================================
// Shared Detection Extraction & Track / Event Output Builders
// ============================================================================

pub(crate) fn extract_detections(
    py: Python<'_>,
    dets_obj: &Bound<'_, PyAny>,
    want_emb: bool,
) -> PyResult<Vec<DetIn>> {
    let cache = get_cache(py)?;
    let mut out = Vec::new();
    for item in dets_obj.try_iter()? {
        let d = item?;
        let bbox_tup: (f64, f64, f64, f64) = d.getattr(intern!(py, "bbox"))?.extract()?;
        let confidence: f64 = d.getattr(intern!(py, "confidence"))?.extract()?;
        let class_id: i64 = d.getattr(intern!(py, "class_id"))?.extract()?;
        let class_name: String = d.getattr(intern!(py, "class_name"))?.extract()?;
        let embedding = if want_emb {
            let e_obj = d.getattr(intern!(py, "embedding"))?;
            if e_obj.is_none() {
                None
            } else {
                let arr = borrow_float_array(py, &e_obj, cache)?;
                let v: Vec<f64> = match arr.as_slice() {
                    FloatSlice::F32(s) => s.iter().map(|&x| x as f64).collect(),
                    FloatSlice::F64(s) => s.to_vec(),
                };
                Some(v)
            }
        } else {
            None
        };
        out.push(DetIn {
            bbox: [bbox_tup.0, bbox_tup.1, bbox_tup.2, bbox_tup.3],
            confidence,
            class_id,
            class_name,
            embedding,
        });
    }
    Ok(out)
}

pub(crate) fn extract_warp(
    py: Python<'_>,
    warp_obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<[[f64; 3]; 2]>> {
    let Some(obj) = warp_obj else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    let cache = get_cache(py)?;
    let arr = borrow_float_array(py, obj, cache)?;
    let mut w = [[0.0_f64; 3]; 2];
    match arr.as_slice() {
        FloatSlice::F64(s) if s.len() >= 6 => {
            w[0] = [s[0], s[1], s[2]];
            w[1] = [s[3], s[4], s[5]];
        }
        FloatSlice::F32(s) if s.len() >= 6 => {
            w[0] = [s[0] as f64, s[1] as f64, s[2] as f64];
            w[1] = [s[3] as f64, s[4] as f64, s[5] as f64];
        }
        _ => return Ok(None),
    }
    Ok(Some(w))
}

pub(crate) fn events_to_py<'py>(py: Python<'py>, events: &[EventRec]) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for ev in events {
        let d = PyDict::new(py);
        match *ev {
            EventRec::Started(tid) => {
                d.set_item("type", "track_started")?;
                d.set_item("track_id", tid)?;
            }
            EventRec::Recovered(tid) => {
                d.set_item("type", "track_recovered")?;
                d.set_item("track_id", tid)?;
            }
            EventRec::Lost(tid) => {
                d.set_item("type", "track_lost")?;
                d.set_item("track_id", tid)?;
            }
            EventRec::Ended(tid) => {
                d.set_item("type", "track_ended")?;
                d.set_item("track_id", tid)?;
            }
            EventRec::Switch {
                new_id,
                prev_id,
                iou,
            } => {
                d.set_item("type", "possible_id_switch")?;
                d.set_item("new_track_id", new_id)?;
                d.set_item("previous_track_id", prev_id)?;
                d.set_item("iou", (iou * 1000.0).round() / 1000.0)?;
            }
        }
        out.append(d)?;
    }
    Ok(out)
}

pub(crate) fn tracks_to_py<'py>(py: Python<'py>, mut tracks: Vec<TrackOut>) -> PyResult<Bound<'py, PyList>> {
    tracks.sort_by_key(|t| t.track_id);
    let cache = get_cache(py)?;
    let cls = cache.track_cls.bind(py);
    let out = PyList::empty(py);
    for t in tracks {
        let bbox = PyTuple::new(py, t.bbox)?;
        let obj = cls.call1((
            t.track_id,
            bbox,
            t.confidence,
            t.class_id,
            t.class_name,
            t.age,
            t.hits,
            t.recovered,
            t.coasting,
        ))?;
        out.append(obj)?;
    }
    Ok(out)
}

// ============================================================================
// 1. NativeByteTracker & NativeBotSortTracker (delegates to byte_core::ByteBotCore)
// ============================================================================

#[pyclass]
pub struct NativeByteBotTracker {
    core: ByteBotCore,
}

#[pymethods]
impl NativeByteBotTracker {
    #[new]
    #[pyo3(signature = (
        is_botsort,
        track_high_thresh = 0.5,
        track_low_thresh = 0.15,
        new_track_thresh = 0.55,
        match_thresh = 0.8,
        second_match_thresh = 0.5,
        unconfirmed_match_thresh = 0.7,
        track_buffer = 30,
        spawn_overlap_thresh = 0.8,
        duplicate_iou = 0.85,
        proximity_thresh = 0.5,
        appearance_thresh = 0.25,
    ))]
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
            core: ByteBotCore::new(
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
            ),
        }
    }

    pub fn reset(&mut self) {
        self.core.reset();
    }

    pub fn track_means(&self) -> Vec<(i64, Vec<f64>, bool, i64, i64)> {
        self.core.track_means()
    }

    #[pyo3(signature = (detections, iou_buffer = 0.0, warp = None))]
    pub fn update<'py>(
        &mut self,
        py: Python<'py>,
        detections: &Bound<'py, PyAny>,
        iou_buffer: f64,
        warp: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyList>)> {
        let dets = extract_detections(py, detections, self.core.is_botsort)?;
        let warp_mat = if self.core.is_botsort {
            extract_warp(py, warp)?
        } else {
            None
        };
        let (out_tracks, events) = self.core.update(&dets, iou_buffer, warp_mat);
        Ok((tracks_to_py(py, out_tracks)?, events_to_py(py, &events)?))
    }

    #[pyo3(signature = (max_frames = 3))]
    pub fn coasting_tracks<'py>(
        &self,
        py: Python<'py>,
        max_frames: i64,
    ) -> PyResult<Bound<'py, PyList>> {
        let out = self.core.coasting_tracks(max_frames);
        tracks_to_py(py, out)
    }
}

// ============================================================================
// 2. NativeOcSortTracker
// ============================================================================

#[derive(Clone)]
struct OcSortTrack {
    #[allow(dead_code)]
    uid: i64,
    motion: OcSortMotion,
    class_id: i64,
    class_name: String,
    confidence: f64,
    bbox: Box4,
    track_id: i64,
    age: i64,
    hits: i64,
    hit_streak: i64,
    time_since_update: i64,
    reported: bool,
    recovering: bool,
    recovered_now: bool,
}

#[pyclass]
pub struct NativeOcSortTracker {
    det_thresh: f64,
    new_track_thresh: f64,
    low_thresh: f64,
    iou_threshold: f64,
    track_buffer: i64,
    min_hits: i64,
    delta_t: i64,
    inertia: f64,
    use_byte: bool,
    next_id: i64,
    next_uid: i64,
    frame_id: i64,
    tracks: Vec<OcSortTrack>,
}

#[inline(always)]
fn pair_hm_soft_iou(a: &Box4, b: &Box4) -> (f64, f64) {
    let raw = box_iou(a, b);
    let ae = box_expand(a, 0.15);
    let be = box_expand(b, 0.15);
    let buf = box_iou(&ae, &be);
    let soft = 0.5 * (raw + buf);
    (soft, box_hmiou(a, b, soft))
}

#[pymethods]
impl NativeOcSortTracker {
    #[new]
    #[pyo3(signature = (
        det_thresh = 0.5,
        new_track_thresh = 0.55,
        low_thresh = 0.1,
        iou_threshold = 0.3,
        max_age = 30,
        min_hits = 3,
        delta_t = 3,
        inertia = 0.2,
        use_byte = true,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        det_thresh: f64,
        new_track_thresh: f64,
        low_thresh: f64,
        iou_threshold: f64,
        max_age: i64,
        min_hits: i64,
        delta_t: i64,
        inertia: f64,
        use_byte: bool,
    ) -> Self {
        Self {
            det_thresh,
            new_track_thresh,
            low_thresh,
            iou_threshold,
            track_buffer: max_age,
            min_hits,
            delta_t,
            inertia,
            use_byte,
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

    #[pyo3(signature = (detections, iou_buffer = 0.0, warp = None))]
    pub fn update<'py>(
        &mut self,
        py: Python<'py>,
        detections: &Bound<'py, PyAny>,
        iou_buffer: f64,
        warp: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyList>)> {
        let dets = extract_detections(py, detections, false)?;
        let warp_mat = extract_warp(py, warp)?;

        self.frame_id += 1;
        let mut events: Vec<EventRec> = Vec::new();

        if let Some(ref w) = warp_mat {
            let area_scale = w[0][0] * w[0][0] + w[0][1] * w[0][1];
            if area_scale > 1e-6 {
                let scale = area_scale.sqrt();
                for t in &mut self.tracks {
                    t.motion.compensate(w, area_scale, scale);
                }
            }
        }

        // Predict all tracks
        for tr in &mut self.tracks {
            tr.recovered_now = false;
            tr.reported = false;
            tr.motion.predict();
            tr.age += 1;
            if tr.time_since_update > 0 {
                tr.hit_streak = 0;
            }
            tr.time_since_update += 1;
        }

        let confirmed_idx: Vec<usize> = (0..self.tracks.len())
            .filter(|&i| self.tracks[i].track_id > 0)
            .collect();
        let tentative_idx: Vec<usize> = (0..self.tracks.len())
            .filter(|&i| self.tracks[i].track_id == 0)
            .collect();
        let high_idx: Vec<usize> = (0..dets.len())
            .filter(|&i| dets[i].confidence >= self.det_thresh)
            .collect();

        let mut u_trk: Vec<usize> = (0..confirmed_idx.len()).collect();
        let mut u_det: Vec<usize> = (0..high_idx.len()).collect();

        // 1. High-score detections <-> confirmed predicted boxes (HMIoU + OCM momentum)
        if !confirmed_idx.is_empty() && !high_idx.is_empty() {
            let nt = confirmed_idx.len();
            let nd = high_idx.len();
            let mut sim = vec![0.0_f64; nt * nd];
            let mut valid = vec![false; nt * nd];

            let d_exp: Vec<Box4> = high_idx
                .iter()
                .map(|&di| box_expand(&dets[di].bbox, iou_buffer))
                .collect();
            let d_centers: Vec<[f64; 2]> = high_idx
                .iter()
                .map(|&di| {
                    let b = dets[di].bbox;
                    [0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])]
                })
                .collect();

            for (ti_l, &ti) in confirmed_idx.iter().enumerate() {
                let t = &self.tracks[ti];
                let tb_exp = box_expand(&t.motion.bbox(), iou_buffer);
                let ref_obs = t.motion.reference_observation(t.age);
                let rcx = 0.5 * (ref_obs[0] + ref_obs[2]);
                let rcy = 0.5 * (ref_obs[1] + ref_obs[3]);
                let vel = t.motion.direction; // (dy, dx)
                for (di_l, &di) in high_idx.iter().enumerate() {
                    let (soft_iou, hm_cost) = pair_hm_soft_iou(&tb_exp, &d_exp[di_l]);
                    let ok = soft_iou >= self.iou_threshold && t.class_id == dets[di].class_id;
                    valid[ti_l * nd + di_l] = ok;
                    if ok {
                        let dx = d_centers[di_l][0] - rcx;
                        let dy = d_centers[di_l][1] - rcy;
                        let norm = dx.hypot(dy) + 1e-6;
                        let cos = (vel[0] * (dy / norm) + vel[1] * (dx / norm)).clamp(-1.0, 1.0);
                        let agree = (std::f64::consts::FRAC_PI_2 - cos.acos().abs())
                            / std::f64::consts::PI;
                        sim[ti_l * nd + di_l] = hm_cost + agree * self.inertia * dets[di].confidence;
                    }
                }
            }
            let (matches, ut, ud) = assign_similarity(&sim, &valid, nt, nd);
            for (ti_l, di_l) in matches {
                let ti = confirmed_idx[ti_l];
                let di = high_idx[di_l];
                Self::match_track(&mut self.tracks[ti], &dets[di]);
            }
            u_trk = ut;
            u_det = ud;
        }

        // 2. OCR: remaining high-score dets <-> last observed boxes
        if !u_det.is_empty() && !u_trk.is_empty() {
            let nt = u_trk.len();
            let nd = u_det.len();
            let mut sim = vec![0.0_f64; nt * nd];
            let mut valid = vec![false; nt * nd];
            for (r, &ti_l) in u_trk.iter().enumerate() {
                let t = &self.tracks[confirmed_idx[ti_l]];
                let lo = t.motion.last_observation;
                for (c, &di_l) in u_det.iter().enumerate() {
                    let d = &dets[high_idx[di_l]];
                    let (soft_iou, hm) = pair_hm_soft_iou(&lo, &d.bbox);
                    let ok = soft_iou >= self.iou_threshold && t.class_id == d.class_id;
                    valid[r * nd + c] = ok;
                    if ok {
                        sim[r * nd + c] = hm;
                    }
                }
            }
            let (matches, left_t, left_d) = assign_similarity(&sim, &valid, nt, nd);
            for (r, c) in matches {
                let ti = confirmed_idx[u_trk[r]];
                let di = high_idx[u_det[c]];
                Self::match_track(&mut self.tracks[ti], &dets[di]);
            }
            u_trk = left_t.into_iter().map(|i| u_trk[i]).collect();
            u_det = left_d.into_iter().map(|i| u_det[i]).collect();
        }

        // 3. Low-score ByteTrack recovery
        if self.use_byte && !u_trk.is_empty() {
            let active: Vec<usize> = u_trk
                .iter()
                .copied()
                .filter(|&ti_l| {
                    let t = &self.tracks[confirmed_idx[ti_l]];
                    t.track_id > 0 && t.time_since_update == 1
                })
                .collect();
            let low_idx: Vec<usize> = (0..dets.len())
                .filter(|&i| dets[i].confidence >= self.low_thresh && dets[i].confidence < self.det_thresh)
                .collect();
            if !active.is_empty() && !low_idx.is_empty() {
                let nt = active.len();
                let nd = low_idx.len();
                let mut sim = vec![0.0_f64; nt * nd];
                let mut valid = vec![false; nt * nd];
                for (r, &ti_l) in active.iter().enumerate() {
                    let t = &self.tracks[confirmed_idx[ti_l]];
                    let tb = t.motion.bbox();
                    for (c, &di) in low_idx.iter().enumerate() {
                        let iou = box_iou(&tb, &dets[di].bbox);
                        let ok = iou >= self.iou_threshold && iou >= 0.5 && t.class_id == dets[di].class_id;
                        valid[r * nd + c] = ok;
                        if ok {
                            sim[r * nd + c] = iou;
                        }
                    }
                }
                let (matches, _, _) = assign_similarity(&sim, &valid, nt, nd);
                for (r, c) in matches {
                    let ti = confirmed_idx[active[r]];
                    let di = low_idx[c];
                    Self::match_track(&mut self.tracks[ti], &dets[di]);
                }
            }
        }

        // 4. Tentative tracks <-> remaining high-score dets
        if !tentative_idx.is_empty() && !u_det.is_empty() {
            let nt = tentative_idx.len();
            let nd = u_det.len();
            let mut sim = vec![0.0_f64; nt * nd];
            let mut valid = vec![false; nt * nd];
            for (r, &ti) in tentative_idx.iter().enumerate() {
                let t = &self.tracks[ti];
                let tb = t.motion.bbox();
                for (c, &di_l) in u_det.iter().enumerate() {
                    let d = &dets[high_idx[di_l]];
                    let (soft_iou, hm) = pair_hm_soft_iou(&tb, &d.bbox);
                    let ok = soft_iou >= self.iou_threshold && t.class_id == d.class_id;
                    valid[r * nd + c] = ok;
                    if ok {
                        sim[r * nd + c] = hm;
                    }
                }
            }
            let (matches, _, left_d) = assign_similarity(&sim, &valid, nt, nd);
            for (r, c) in matches {
                let ti = tentative_idx[r];
                let di = high_idx[u_det[c]];
                Self::match_track(&mut self.tracks[ti], &dets[di]);
            }
            u_det = left_d.into_iter().map(|i| u_det[i]).collect();
        }

        for &ti_l in &u_trk {
            let ti = confirmed_idx[ti_l];
            if self.tracks[ti].time_since_update > 0 {
                self.tracks[ti].motion.miss();
            }
        }

        // Drop missed tentative tracks
        self.tracks.retain(|t| t.track_id > 0 || t.time_since_update == 0);

        // Spawn leftovers
        let mut taken: Vec<(i64, Box4)> = self
            .tracks
            .iter()
            .filter(|t| t.time_since_update == 0)
            .map(|t| (t.class_id, t.bbox))
            .collect();
        let mut leftovers: Vec<usize> = u_det.iter().map(|&di_l| high_idx[di_l]).collect();
        leftovers.sort_by(|&a, &b| dets[b].confidence.total_cmp(&dets[a].confidence));
        for di in leftovers {
            let d = &dets[di];
            if d.confidence < self.new_track_thresh {
                continue;
            }
            if taken
                .iter()
                .any(|(c, tb)| *c == d.class_id && box_ioa(&d.bbox, tb) >= 0.8)
            {
                continue;
            }
            let uid = self.next_uid;
            self.next_uid += 1;
            self.tracks.push(OcSortTrack {
                uid,
                motion: OcSortMotion::new(d.bbox, self.delta_t),
                class_id: d.class_id,
                class_name: d.class_name.clone(),
                confidence: d.confidence,
                bbox: d.bbox,
                track_id: 0,
                age: 0,
                hits: 1,
                hit_streak: 0,
                time_since_update: 0,
                reported: false,
                recovering: false,
                recovered_now: false,
            });
            taken.push((d.class_id, d.bbox));
        }

        let out_tracks = self.finish_frame(&mut events);
        Ok((tracks_to_py(py, out_tracks)?, events_to_py(py, &events)?))
    }

    #[pyo3(signature = (max_frames = 3))]
    pub fn coasting_tracks<'py>(
        &self,
        py: Python<'py>,
        max_frames: i64,
    ) -> PyResult<Bound<'py, PyList>> {
        let mut out = Vec::new();
        for t in &self.tracks {
            if t.track_id > 0 && !t.reported && t.time_since_update <= max_frames {
                out.push(TrackOut {
                    track_id: t.track_id,
                    bbox: t.motion.bbox(),
                    confidence: t.confidence,
                    class_id: t.class_id,
                    class_name: t.class_name.clone(),
                    age: t.age + 1,
                    hits: t.hits,
                    recovered: false,
                    coasting: true,
                });
            }
        }
        tracks_to_py(py, out)
    }
}

impl NativeOcSortTracker {
    fn match_track(tr: &mut OcSortTrack, det: &DetIn) {
        tr.motion.update(det.bbox, tr.age);
        if tr.track_id > 0 && tr.time_since_update > 1 {
            tr.recovering = true;
        }
        tr.time_since_update = 0;
        tr.hits += 1;
        tr.hit_streak += 1;
        tr.confidence = det.confidence;
        tr.bbox = det.bbox;
    }

    fn finish_frame(&mut self, events: &mut Vec<EventRec>) -> Vec<TrackOut> {
        let n = self.tracks.len();
        for i in 0..n {
            let reported = self.tracks[i].time_since_update == 0
                && (self.tracks[i].hit_streak >= self.min_hits || self.frame_id <= self.min_hits);
            self.tracks[i].reported = reported;
            if !reported {
                continue;
            }
            if self.tracks[i].recovering {
                self.tracks[i].recovering = false;
                self.tracks[i].recovered_now = true;
                events.push(EventRec::Recovered(self.tracks[i].track_id));
            }
            if self.tracks[i].track_id == 0 {
                let tid = self.next_id;
                self.next_id += 1;
                self.tracks[i].track_id = tid;
                events.push(EventRec::Started(tid));
                let t_box = self.tracks[i].bbox;
                let t_cls = self.tracks[i].class_id;
                let recently_lost: Vec<(i64, Box4)> = self
                    .tracks
                    .iter()
                    .filter(|t| {
                        t.track_id > 0
                            && t.class_id == t_cls
                            && (1..=5).contains(&t.time_since_update)
                    })
                    .map(|t| (t.track_id, t.motion.bbox()))
                    .collect();
                if let Some(sw) = check_switch_event(tid, t_box, &recently_lost) {
                    events.push(sw);
                }
            }
        }

        let mut outputs = Vec::new();
        let mut surviving = Vec::with_capacity(n);
        for tr in self.tracks.drain(..) {
            if tr.reported {
                outputs.push(TrackOut {
                    track_id: tr.track_id,
                    bbox: tr.bbox,
                    confidence: tr.confidence,
                    class_id: tr.class_id,
                    class_name: tr.class_name.clone(),
                    age: tr.age + 1,
                    hits: tr.hits,
                    recovered: tr.recovered_now,
                    coasting: false,
                });
            } else if tr.track_id > 0 && tr.time_since_update == 1 && !tr.recovering {
                events.push(EventRec::Lost(tr.track_id));
            }
            if tr.time_since_update > self.track_buffer {
                if tr.track_id > 0 {
                    events.push(EventRec::Ended(tr.track_id));
                }
                continue;
            }
            surviving.push(tr);
        }
        self.tracks = surviving;
        outputs
    }
}

// ============================================================================
// 3. NativeBoostTracker (BoostTrack++)
// ============================================================================

const MAHALANOBIS_LIMIT: f64 = 13.2767;

#[derive(Clone)]
struct BoostTrack {
    #[allow(dead_code)]
    uid: i64,
    motion: XywhKalmanFilter,
    class_id: i64,
    class_name: String,
    confidence: f64,
    bbox: Box4,
    track_id: i64,
    age: i64,
    hits: i64,
    hit_streak: i64,
    time_since_update: i64,
    reported: bool,
    recovering: bool,
    recovered_now: bool,
    embedding: Option<Vec<f64>>,
}

#[pyclass]
pub struct NativeBoostTracker {
    det_thresh: f64,
    new_track_thresh: f64,
    iou_threshold: f64,
    track_buffer: i64,
    min_hits: i64,
    lambda_iou: f64,
    lambda_mhd: f64,
    lambda_shape: f64,
    lambda_emb: f64,
    dlo_boost: bool,
    duo_boost: bool,
    next_id: i64,
    next_uid: i64,
    frame_id: i64,
    tracks: Vec<BoostTrack>,
}

#[inline(always)]
fn shape_sim(d: &Box4, t: &Box4) -> f64 {
    let dw = d[2] - d[0];
    let dh = d[3] - d[1];
    let tw = t[2] - t[0];
    let th = t[3] - t[1];
    (-((dw - tw).abs() / dw.max(tw).max(1e-6) + (dh - th).abs() / dh.max(th).max(1e-6))).exp()
}

#[inline(always)]
fn soft_buf_iou(d: &Box4, t: &Box4, tconf: f64) -> f64 {
    let grow = (1.0 - tconf).min(0.75);
    let dw = d[2] - d[0];
    let dh = d[3] - d[1];
    let tw = t[2] - t[0];
    let th = t[3] - t[1];
    let db = [
        d[0] - dw * grow * 0.25,
        d[1] - dh * grow * 0.25,
        d[2] + dw * grow * 0.25,
        d[3] + dh * grow * 0.25,
    ];
    let tb = [
        t[0] - tw * grow * 0.5,
        t[1] - th * grow * 0.5,
        t[2] + tw * grow * 0.5,
        t[3] + th * grow * 0.5,
    ];
    let iw = (db[2].min(tb[2]) - db[0].max(tb[0])).max(0.0);
    let ih = (db[3].min(tb[3]) - db[1].max(tb[1])).max(0.0);
    let inter = iw * ih;
    let ad = (db[2] - db[0]) * (db[3] - db[1]);
    let at = (tb[2] - tb[0]) * (tb[3] - tb[1]);
    inter / (ad + at - inter).max(1e-6)
}

#[inline(always)]
fn mhd_pair(d: &DetIn, t: &BoostTrack) -> f64 {
    if d.class_id != t.class_id {
        return f64::INFINITY;
    }
    let w = (d.bbox[2] - d.bbox[0]).max(1.0);
    let h = (d.bbox[3] - d.bbox[1]).max(1.0);
    let z = [d.bbox[0] + 0.5 * w, d.bbox[1] + 0.5 * h, w, h];
    let nsa = (1.0 - d.confidence.min(0.95)).max(0.1);
    let r_base = t.motion.measurement_var();
    let mut dist = 0.0;
    for k in 0..4 {
        let diff = z[k] - t.motion.mean[k];
        let sd = (t.motion.cov[k][k] + nsa * r_base[k]).max(1e-6);
        dist += (diff * diff) / sd;
    }
    dist
}

fn mhd_similarity_matrix(mhd: &[f64], nd: usize, nt: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; nd * nt];
    for c in 0..nt {
        let mut sum_w = 0.0_f64;
        for r in 0..nd {
            let d = mhd[r * nt + c];
            let w = (MAHALANOBIS_LIMIT - d.min(MAHALANOBIS_LIMIT)).exp();
            out[r * nt + c] = w;
            sum_w += w;
        }
        let inv = 1.0 / sum_w;
        for r in 0..nd {
            if mhd[r * nt + c] > MAHALANOBIS_LIMIT {
                out[r * nt + c] = 0.0;
            } else {
                out[r * nt + c] *= inv;
            }
        }
    }
    out
}

#[pymethods]
impl NativeBoostTracker {
    #[new]
    #[pyo3(signature = (
        det_thresh = 0.5,
        new_track_thresh = 0.55,
        iou_threshold = 0.3,
        max_age = 30,
        min_hits = 3,
        lambda_iou = 0.5,
        lambda_mhd = 0.25,
        lambda_shape = 0.25,
        dlo_boost = true,
        duo_boost = false,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        det_thresh: f64,
        new_track_thresh: f64,
        iou_threshold: f64,
        max_age: i64,
        min_hits: i64,
        lambda_iou: f64,
        lambda_mhd: f64,
        lambda_shape: f64,
        dlo_boost: bool,
        duo_boost: bool,
    ) -> Self {
        let lambda_emb = 1.5 * (1.0 + lambda_iou + lambda_shape + lambda_mhd);
        Self {
            det_thresh,
            new_track_thresh,
            iou_threshold,
            track_buffer: max_age,
            min_hits,
            lambda_iou,
            lambda_mhd,
            lambda_shape,
            lambda_emb,
            dlo_boost,
            duo_boost,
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

    #[pyo3(signature = (detections, iou_buffer = 0.0, warp = None))]
    pub fn update<'py>(
        &mut self,
        py: Python<'py>,
        detections: &Bound<'py, PyAny>,
        iou_buffer: f64,
        warp: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyList>)> {
        let dets = extract_detections(py, detections, true)?;
        let warp_mat = extract_warp(py, warp)?;

        self.frame_id += 1;
        let mut events: Vec<EventRec> = Vec::new();

        if let Some(ref w) = warp_mat {
            for tr in &mut self.tracks {
                tr.motion.apply_camera_warp(w);
            }
        }

        // Predict all tracks (zero resize velocity on missed tracks)
        for tr in &mut self.tracks {
            if tr.time_since_update > 0 {
                tr.motion.mean[6] = 0.0;
                tr.motion.mean[7] = 0.0;
            }
            tr.recovered_now = false;
            tr.reported = false;
            tr.motion.predict();
            tr.age += 1;
            if tr.time_since_update > 0 {
                tr.hit_streak = 0;
            }
            tr.time_since_update += 1;
        }

        let confirmed_idx: Vec<usize> = (0..self.tracks.len())
            .filter(|&i| self.tracks[i].track_id > 0)
            .collect();
        let unconf_idx: Vec<usize> = (0..self.tracks.len())
            .filter(|&i| self.tracks[i].track_id == 0)
            .collect();

        // DUO boost promotion
        let mut duo_promoted = vec![false; dets.len()];
        if self.duo_boost && self.frame_id > 1 && !dets.is_empty() && !self.tracks.is_empty() {
            let duo_floor = (self.det_thresh - 0.15).max(0.35);
            let mut cands = Vec::new();
            for (di, d) in dets.iter().enumerate() {
                if d.confidence < duo_floor || d.confidence >= self.det_thresh {
                    continue;
                }
                let mut min_mhd = f64::INFINITY;
                let mut max_iou = 0.0_f64;
                for t in &self.tracks {
                    let md = mhd_pair(d, t);
                    if md < min_mhd {
                        min_mhd = md;
                    }
                    let iou = box_iou(&d.bbox, &t.motion.bbox());
                    if iou > max_iou {
                        max_iou = iou;
                    }
                }
                if min_mhd > MAHALANOBIS_LIMIT && max_iou < 0.1 {
                    cands.push(di);
                }
            }
            for &i in &cands {
                let mut best_other = f64::NEG_INFINITY;
                for &j in &cands {
                    if i != j && box_iou(&dets[i].bbox, &dets[j].bbox) > 0.3 {
                        if dets[j].confidence > best_other {
                            best_other = dets[j].confidence;
                        }
                    }
                }
                if dets[i].confidence >= best_other {
                    duo_promoted[i] = true;
                }
            }
        }

        let mut high_idx = Vec::with_capacity(dets.len());
        let mut high_scores = Vec::with_capacity(dets.len());
        let mut high_duo = Vec::with_capacity(dets.len());
        let mut low_idx = Vec::with_capacity(dets.len());
        for (i, d) in dets.iter().enumerate() {
            if d.confidence >= self.det_thresh || duo_promoted[i] {
                high_idx.push(i);
                high_scores.push(if duo_promoted[i] {
                    self.det_thresh + 1e-4
                } else {
                    d.confidence
                });
                high_duo.push(duo_promoted[i]);
            } else {
                low_idx.push(i);
            }
        }

        let mut updated_boxes: Vec<(i64, Box4)> = Vec::new();
        let mut matched_uids = vec![false; self.tracks.len()];

        // Stage 1: confirmed tracks <-> high-score detections
        let (m1, u_det, u_conf) = self.associate_stage(
            &confirmed_idx,
            &high_idx,
            &high_scores,
            &dets,
            iou_buffer,
        );
        for (di_l, ti_l) in m1 {
            let ti = confirmed_idx[ti_l];
            let di = high_idx[di_l];
            self.apply_match(ti, &dets[di], high_scores[di_l], true, &mut updated_boxes);
            matched_uids[ti] = true;
        }

        // Stage 2: DLO low-score recovery
        let mut used_low = vec![false; dets.len()];
        if self.dlo_boost && !low_idx.is_empty() {
            let active_conf: Vec<usize> = u_conf
                .iter()
                .map(|&ti_l| confirmed_idx[ti_l])
                .filter(|&ti| self.tracks[ti].time_since_update == 1)
                .collect();
            let dlo_floor = (self.det_thresh * 0.5).min(0.15);
            let low_keep: Vec<usize> = low_idx
                .iter()
                .copied()
                .filter(|&i| dets[i].confidence >= dlo_floor)
                .collect();
            if !active_conf.is_empty() && !low_keep.is_empty() {
                let lm = self.associate_low(&active_conf, &low_keep, &dets);
                for (di_l, ti_l) in lm {
                    let ti = active_conf[ti_l];
                    let di = low_keep[di_l];
                    self.apply_match(ti, &dets[di], dets[di].confidence, false, &mut updated_boxes);
                    matched_uids[ti] = true;
                    used_low[di] = true;
                }
            }

            let recent_lost: Vec<usize> = u_conf
                .iter()
                .map(|&ti_l| confirmed_idx[ti_l])
                .filter(|&ti| !matched_uids[ti] && (2..=3).contains(&self.tracks[ti].time_since_update))
                .collect();
            let rec_keep: Vec<usize> = low_idx
                .iter()
                .copied()
                .filter(|&i| !used_low[i] && dets[i].confidence >= 0.30)
                .collect();
            if !recent_lost.is_empty() && !rec_keep.is_empty() {
                let nd = rec_keep.len();
                let nt = recent_lost.len();
                let mut mhd = vec![0.0_f64; nd * nt];
                let mut ious = vec![0.0_f64; nd * nt];
                let mut valid = vec![false; nd * nt];
                for (r, &di) in rec_keep.iter().enumerate() {
                    for (c, &ti) in recent_lost.iter().enumerate() {
                        let md = mhd_pair(&dets[di], &self.tracks[ti]);
                        let iou = box_iou(&dets[di].bbox, &self.tracks[ti].motion.bbox());
                        mhd[r * nt + c] = md;
                        ious[r * nt + c] = iou;
                        valid[r * nt + c] = iou >= 0.50 && md <= MAHALANOBIS_LIMIT;
                    }
                }
                let mhd_sim = mhd_similarity_matrix(&mhd, nd, nt);
                let mut sim = vec![0.0_f64; nd * nt];
                for (r, &di) in rec_keep.iter().enumerate() {
                    for (c, &ti) in recent_lost.iter().enumerate() {
                        let idx = r * nt + c;
                        sim[idx] = ious[idx]
                            + self.lambda_mhd * mhd_sim[idx]
                            + self.lambda_shape
                                * dets[di].confidence
                                * shape_sim(&dets[di].bbox, &self.tracks[ti].motion.bbox());
                    }
                }
                let (rm, _, _) = assign_similarity(&sim, &valid, nd, nt);
                for (di_l, ti_l) in rm {
                    let ti = recent_lost[ti_l];
                    let di = rec_keep[di_l];
                    self.apply_match(ti, &dets[di], dets[di].confidence, false, &mut updated_boxes);
                    matched_uids[ti] = true;
                    used_low[di] = true;
                }
            }
        }

        // Stage 3: unconfirmed tracks <-> leftover high-score detections
        let rem_high_idx: Vec<usize> = u_det.iter().map(|&di_l| high_idx[di_l]).collect();
        let rem_high_scores: Vec<f64> = u_det.iter().map(|&di_l| high_scores[di_l]).collect();
        let (un_m, u_rem_det, u_unconf) = self.associate_stage(
            &unconf_idx,
            &rem_high_idx,
            &rem_high_scores,
            &dets,
            iou_buffer,
        );
        for (di_l, ti_l) in un_m {
            let ti = unconf_idx[ti_l];
            let di = rem_high_idx[di_l];
            self.apply_match(ti, &dets[di], rem_high_scores[di_l], true, &mut updated_boxes);
            matched_uids[ti] = true;
        }

        if self.duo_boost && self.dlo_boost && !u_unconf.is_empty() && !low_idx.is_empty() {
            let rem_unconf: Vec<usize> = u_unconf
                .iter()
                .map(|&ti_l| unconf_idx[ti_l])
                .filter(|&ti| self.tracks[ti].time_since_update == 1)
                .collect();
            let dlo_floor = (self.det_thresh * 0.5).min(0.15);
            let low_keep: Vec<usize> = low_idx
                .iter()
                .copied()
                .filter(|&i| !used_low[i] && dets[i].confidence >= dlo_floor)
                .collect();
            if !rem_unconf.is_empty() && !low_keep.is_empty() {
                for (di_l, ti_l) in self.associate_low(&rem_unconf, &low_keep, &dets) {
                    let ti = rem_unconf[ti_l];
                    let di = low_keep[di_l];
                    self.apply_match(ti, &dets[di], dets[di].confidence, false, &mut updated_boxes);
                    matched_uids[ti] = true;
                }
            }
        }

        // Prune missed unconfirmed tracks
        let mut kept = Vec::with_capacity(self.tracks.len());
        for (i, t) in self.tracks.drain(..).enumerate() {
            if t.track_id > 0 || matched_uids[i] {
                kept.push(t);
            }
        }
        self.tracks = kept;

        // Spawn leftovers
        let mut leftovers: Vec<usize> = u_rem_det.iter().map(|&k| u_det[k]).collect();
        leftovers.sort_by(|&a, &b| high_scores[b].total_cmp(&high_scores[a]));
        for di_l in leftovers {
            let di = high_idx[di_l];
            let d = &dets[di];
            if !high_duo[di_l] && d.confidence < self.new_track_thresh {
                continue;
            }
            if updated_boxes
                .iter()
                .any(|(c, ub)| *c == d.class_id && box_ioa(&d.bbox, ub) >= 0.8)
            {
                continue;
            }
            let uid = self.next_uid;
            self.next_uid += 1;
            let mut tr = BoostTrack {
                uid,
                motion: XywhKalmanFilter::new(d.bbox, true, 0.03),
                class_id: d.class_id,
                class_name: d.class_name.clone(),
                confidence: d.confidence,
                bbox: d.bbox,
                track_id: 0,
                age: 0,
                hits: 1,
                hit_streak: 0,
                time_since_update: 0,
                reported: false,
                recovering: false,
                recovered_now: false,
                embedding: None,
            };
            blend_unit_emb(&mut tr.embedding, d.embedding.as_deref(), 0.0);
            self.tracks.push(tr);
            updated_boxes.push((d.class_id, d.bbox));
        }

        // Duplicate removal
        let mut drop = vec![false; self.tracks.len()];
        for i in 0..self.tracks.len() {
            if self.tracks[i].time_since_update != 0 {
                continue;
            }
            let bi = self.tracks[i].bbox;
            for j in 0..self.tracks.len() {
                if self.tracks[j].time_since_update == 0
                    || self.tracks[j].time_since_update > self.track_buffer
                    || self.tracks[i].class_id != self.tracks[j].class_id
                {
                    continue;
                }
                if box_iou(&bi, &self.tracks[j].motion.bbox()) > 0.85 {
                    if self.tracks[i].track_id > 0 || self.tracks[i].age >= self.tracks[j].age {
                        drop[j] = true;
                    } else {
                        drop[i] = true;
                    }
                }
            }
        }
        let mut after_dup = Vec::with_capacity(self.tracks.len());
        for (i, t) in self.tracks.drain(..).enumerate() {
            if !drop[i] {
                after_dup.push(t);
            }
        }
        self.tracks = after_dup;

        let out_tracks = self.finish_frame(&mut events);
        Ok((tracks_to_py(py, out_tracks)?, events_to_py(py, &events)?))
    }

    #[pyo3(signature = (max_frames = 3))]
    pub fn coasting_tracks<'py>(
        &self,
        py: Python<'py>,
        max_frames: i64,
    ) -> PyResult<Bound<'py, PyList>> {
        let mut out = Vec::new();
        for t in &self.tracks {
            if t.track_id > 0 && !t.reported && t.time_since_update <= max_frames {
                out.push(TrackOut {
                    track_id: t.track_id,
                    bbox: t.motion.bbox(),
                    confidence: t.confidence,
                    class_id: t.class_id,
                    class_name: t.class_name.clone(),
                    age: t.age + 1,
                    hits: t.hits,
                    recovered: false,
                    coasting: true,
                });
            }
        }
        tracks_to_py(py, out)
    }
}

impl NativeBoostTracker {
    #[inline(always)]
    fn track_conf(tr: &BoostTrack) -> f64 {
        if tr.age < 7 {
            0.9_f64.powi((7 - tr.age) as i32)
        } else {
            0.9_f64.powi((tr.time_since_update - 1) as i32)
        }
    }

    fn apply_match(
        &mut self,
        ti: usize,
        det: &DetIn,
        score: f64,
        blend_emb: bool,
        updated_boxes: &mut Vec<(i64, Box4)>,
    ) {
        let tr = &mut self.tracks[ti];
        tr.motion.update(det.bbox, det.confidence);
        let new_box = tr.motion.bbox();
        if tr.track_id > 0 && tr.time_since_update > 1 {
            tr.recovering = true;
        }
        tr.time_since_update = 0;
        tr.hits += 1;
        tr.hit_streak += 1;
        tr.confidence = det.confidence;
        tr.bbox = new_box;
        updated_boxes.push((tr.class_id, new_box));
        if blend_emb {
            let trust = (score - self.det_thresh) / (1.0 - self.det_thresh).max(1e-6);
            let alpha = 0.95 + 0.05 * (1.0 - trust);
            blend_unit_emb(&mut tr.embedding, det.embedding.as_deref(), alpha);
        }
    }

    fn associate_stage(
        &self,
        trk_idx: &[usize],
        det_idx: &[usize],
        scores: &[f64],
        dets: &[DetIn],
        iou_buffer: f64,
    ) -> (Vec<(usize, usize)>, Vec<usize>, Vec<usize>) {
        let nd = det_idx.len();
        let nt = trk_idx.len();
        if nd == 0 || nt == 0 {
            return (Vec::new(), (0..nd).collect(), (0..nt).collect());
        }

        let t_conf: Vec<f64> = trk_idx
            .iter()
            .map(|&ti| Self::track_conf(&self.tracks[ti]))
            .collect();
        let t_boxes: Vec<Box4> = trk_idx
            .iter()
            .map(|&ti| self.tracks[ti].motion.bbox())
            .collect();
        let t_exp: Vec<Box4> = t_boxes.iter().map(|b| box_expand(b, iou_buffer)).collect();
        let d_exp: Vec<Box4> = det_idx
            .iter()
            .map(|&di| box_expand(&dets[di].bbox, iou_buffer))
            .collect();

        let mut mhd = vec![0.0_f64; nd * nt];
        let mut ious = vec![0.0_f64; nd * nt];
        let mut sb_ious = vec![0.0_f64; nd * nt];
        let mut valid = vec![false; nd * nt];
        let low_iou_gate = self.iou_threshold.min(0.20);

        for (r, &di) in det_idx.iter().enumerate() {
            for (c, &ti) in trk_idx.iter().enumerate() {
                let idx = r * nt + c;
                let md = mhd_pair(&dets[di], &self.tracks[ti]);
                let iou = box_iou(&d_exp[r], &t_exp[c]);
                let sbi = soft_buf_iou(&d_exp[r], &t_exp[c], t_conf[c]);
                mhd[idx] = md;
                ious[idx] = iou;
                sb_ious[idx] = sbi;
                valid[idx] = sbi >= self.iou_threshold
                    || (sbi >= low_iou_gate && md <= MAHALANOBIS_LIMIT);
            }
        }

        let mhd_sim = mhd_similarity_matrix(&mhd, nd, nt);

        let emb_dim = trk_idx
            .iter()
            .find_map(|&ti| self.tracks[ti].embedding.as_ref().map(|v| v.len()))
            .unwrap_or(0);
        let use_emb = emb_dim > 0 && det_idx.iter().any(|&di| dets[di].embedding.is_some());

        let mut d_unit: Vec<Option<Vec<f64>>> = Vec::new();
        if use_emb {
            for &di in det_idx {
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

        let mut sim = vec![0.0_f64; nd * nt];
        for (r, &di) in det_idx.iter().enumerate() {
            let db = &dets[di].bbox;
            for (c, &ti) in trk_idx.iter().enumerate() {
                let idx = r * nt + c;
                let sbi = sb_ious[idx];
                let conf = if valid[idx] { scores[r] * t_conf[c] } else { 0.0 };
                let mut s = box_hmiou(db, &t_boxes[c], sbi)
                    + self.lambda_iou * conf * sbi
                    + self.lambda_mhd * mhd_sim[idx]
                    + self.lambda_shape * conf * shape_sim(db, &t_boxes[c]);
                if use_emb && !mhd[idx].is_infinite() && (valid[idx] || ious[idx] >= self.iou_threshold * 0.5) {
                    if let (Some(Some(de)), Some(ref te)) =
                        (d_unit.get(r), &self.tracks[ti].embedding)
                    {
                        if te.len() == emb_dim {
                            let mut s0 = 0.0_f64;
                            let mut s1 = 0.0_f64;
                            let mut s2 = 0.0_f64;
                            let mut s3 = 0.0_f64;
                            let mut k = 0usize;
                            while k + 4 <= emb_dim {
                                unsafe {
                                    s0 += *de.get_unchecked(k) * *te.get_unchecked(k);
                                    s1 += *de.get_unchecked(k + 1) * *te.get_unchecked(k + 1);
                                    s2 += *de.get_unchecked(k + 2) * *te.get_unchecked(k + 2);
                                    s3 += *de.get_unchecked(k + 3) * *te.get_unchecked(k + 3);
                                }
                                k += 4;
                            }
                            let mut dot = (s0 + s1) + (s2 + s3);
                            while k < emb_dim {
                                dot += unsafe { *de.get_unchecked(k) * *te.get_unchecked(k) };
                                k += 1;
                            }
                            s += self.lambda_emb * dot;
                            if ious[idx] >= self.iou_threshold * 0.5 && dot >= 0.75 {
                                valid[idx] = true;
                            }
                        }
                    }
                }
                if mhd[idx].is_infinite() {
                    valid[idx] = false;
                }
                sim[idx] = s;
            }
        }

        assign_similarity(&sim, &valid, nd, nt)
    }

    fn associate_low(
        &self,
        trk_idx: &[usize],
        det_idx: &[usize],
        dets: &[DetIn],
    ) -> Vec<(usize, usize)> {
        let nd = det_idx.len();
        let nt = trk_idx.len();
        if nd == 0 || nt == 0 {
            return Vec::new();
        }
        let mut mhd = vec![0.0_f64; nd * nt];
        let mut ious = vec![0.0_f64; nd * nt];
        let mut valid = vec![false; nd * nt];
        for (r, &di) in det_idx.iter().enumerate() {
            let sc = dets[di].confidence;
            for (c, &ti) in trk_idx.iter().enumerate() {
                let idx = r * nt + c;
                let md = mhd_pair(&dets[di], &self.tracks[ti]);
                let iou = box_iou(&dets[di].bbox, &self.tracks[ti].motion.bbox());
                mhd[idx] = md;
                ious[idx] = iou;
                valid[idx] =
                    !md.is_infinite() && (iou >= 0.45 || (iou >= 0.35 && md <= MAHALANOBIS_LIMIT && sc >= 0.25));
            }
        }
        let mhd_sim = mhd_similarity_matrix(&mhd, nd, nt);
        let mut sim = vec![0.0_f64; nd * nt];
        for (r, &di) in det_idx.iter().enumerate() {
            for (c, &ti) in trk_idx.iter().enumerate() {
                let idx = r * nt + c;
                sim[idx] = ious[idx]
                    + self.lambda_mhd * mhd_sim[idx]
                    + self.lambda_shape
                        * dets[di].confidence
                        * shape_sim(&dets[di].bbox, &self.tracks[ti].motion.bbox());
            }
        }
        assign_similarity(&sim, &valid, nd, nt).0
    }

    fn finish_frame(&mut self, events: &mut Vec<EventRec>) -> Vec<TrackOut> {
        let n = self.tracks.len();
        for i in 0..n {
            let reported = self.tracks[i].time_since_update == 0
                && (self.tracks[i].hit_streak >= self.min_hits || self.frame_id <= self.min_hits);
            self.tracks[i].reported = reported;
            if !reported {
                continue;
            }
            if self.tracks[i].recovering {
                self.tracks[i].recovering = false;
                self.tracks[i].recovered_now = true;
                events.push(EventRec::Recovered(self.tracks[i].track_id));
            }
            if self.tracks[i].track_id == 0 {
                let tid = self.next_id;
                self.next_id += 1;
                self.tracks[i].track_id = tid;
                events.push(EventRec::Started(tid));
                let t_box = self.tracks[i].bbox;
                let t_cls = self.tracks[i].class_id;
                let recently_lost: Vec<(i64, Box4)> = self
                    .tracks
                    .iter()
                    .filter(|t| {
                        t.track_id > 0
                            && t.class_id == t_cls
                            && (1..=5).contains(&t.time_since_update)
                    })
                    .map(|t| (t.track_id, t.motion.bbox()))
                    .collect();
                if let Some(sw) = check_switch_event(tid, t_box, &recently_lost) {
                    events.push(sw);
                }
            }
        }

        let mut outputs = Vec::new();
        let mut surviving = Vec::with_capacity(n);
        for tr in self.tracks.drain(..) {
            if tr.reported {
                outputs.push(TrackOut {
                    track_id: tr.track_id,
                    bbox: tr.bbox,
                    confidence: tr.confidence,
                    class_id: tr.class_id,
                    class_name: tr.class_name.clone(),
                    age: tr.age + 1,
                    hits: tr.hits,
                    recovered: tr.recovered_now,
                    coasting: false,
                });
            } else if tr.track_id > 0 && tr.time_since_update == 1 && !tr.recovering {
                events.push(EventRec::Lost(tr.track_id));
            }
            if tr.time_since_update > self.track_buffer {
                if tr.track_id > 0 {
                    events.push(EventRec::Ended(tr.track_id));
                }
                continue;
            }
            surviving.push(tr);
        }
        self.tracks = surviving;
        outputs
    }
}
