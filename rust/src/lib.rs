//! Trackflow native Rust core shared across Python (`trackflow._native`) and Browser (WASM).

pub mod byte_core;
pub mod core_types;
pub mod iou;
pub mod kalman;
pub mod lap;
pub mod nl_core;
pub mod postproc_core;

#[cfg(feature = "wasm")]
pub mod wasm_api;

#[cfg(feature = "python")]
mod detr;
#[cfg(feature = "python")]
mod image;
#[cfg(feature = "python")]
mod interop;
#[cfg(feature = "python")]
mod multicam;
#[cfg(feature = "python")]
mod nltrack;
#[cfg(feature = "python")]
mod postproc;
#[cfg(feature = "python")]
mod trackers;

#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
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
