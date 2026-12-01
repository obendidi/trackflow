//! Native Rust/PyO3 accelerator module (`trackflow._native`) bundled into all Trackflow wheels.

mod detr;
mod image;
mod interop;
mod iou;
mod kalman;
mod lap;
mod multicam;
mod nltrack;
mod postproc;
mod trackers;

use pyo3::prelude::*;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(detr::postprocess_detr_outputs, m)?)?;
    m.add_function(wrap_pyfunction!(image::bgr_to_nchw_f32, m)?)?;
    m.add_function(wrap_pyfunction!(image::bgr_batch_to_nchw_f32, m)?)?;
    m.add_function(wrap_pyfunction!(iou::compute_iou_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(iou::compute_ioa_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(iou::compute_hmiou_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(iou::hm_soft_iou, m)?)?;
    m.add_function(wrap_pyfunction!(lap::linear_assignment, m)?)?;
    m.add_function(wrap_pyfunction!(postproc::compute_frame_overlaps, m)?)?;
    m.add_class::<trackers::NativeByteBotTracker>()?;
    m.add_class::<trackers::NativeOcSortTracker>()?;
    m.add_class::<trackers::NativeBoostTracker>()?;
    m.add_class::<nltrack::NativeNonLinearTracker>()?;
    m.add_class::<multicam::NativeWorldFusion>()?;
    Ok(())
}
