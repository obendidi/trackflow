//! PyO3 binding for NonLinearTracker (`nltrack`), delegating directly to `nl_core::NonLinearCore`.

use pyo3::prelude::*;
use pyo3::types::PyList;

use crate::nl_core::NonLinearCore;
use crate::trackers::{events_to_py, extract_detections, extract_warp, tracks_to_py};

#[pyclass]
pub struct NativeNonLinearTracker {
    core: NonLinearCore,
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
            core: NonLinearCore::new(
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
            ),
        }
    }

    pub fn reset(&mut self) {
        self.core.reset();
    }

    #[pyo3(signature = (detections, iou_buffer = None, warp = None))]
    pub fn update<'py>(
        &mut self,
        py: Python<'py>,
        detections: &Bound<'py, PyAny>,
        iou_buffer: Option<f64>,
        warp: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyList>)> {
        let dets = extract_detections(py, detections, true)?;
        let warp_mat = extract_warp(py, warp)?;
        let (outputs, events) = self.core.update(&dets, iou_buffer, warp_mat);
        Ok((tracks_to_py(py, outputs)?, events_to_py(py, &events)?))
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
