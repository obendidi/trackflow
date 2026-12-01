//! PyO3 bindings for offline track post-processing kernels (delegates to `postproc_core`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::interop::{borrow_boxes_f64, get_cache};
use crate::postproc_core::compute_frame_overlaps_core;

fn borrow_1d_i64<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<(Option<Bound<'py, PyAny>>, usize, usize)> {
    let iface = obj.getattr("__array_interface__")?;
    let typestr: String = iface.get_item("typestr")?.extract()?;
    let strides: Option<Vec<isize>> = iface.get_item("strides")?.extract()?;
    let shape: Vec<usize> = iface.get_item("shape")?.extract()?;
    if shape.len() != 1 {
        return Err(PyValueError::new_err("expected 1D int64 array"));
    }
    if strides.is_none() && (typestr == "<i8" || typestr == "=i8") {
        let (ptr, _): (usize, bool) = iface.get_item("data")?.extract()?;
        return Ok((None, ptr, shape[0]));
    }
    let np = py.import("numpy")?;
    let contig = np
        .getattr("ascontiguousarray")?
        .call1((obj, np.getattr("int64")?))?;
    let iface2 = contig.getattr("__array_interface__")?;
    let (ptr, _): (usize, bool) = iface2.get_item("data")?.extract()?;
    let shape2: Vec<usize> = iface2.get_item("shape")?.extract()?;
    Ok((Some(contig), ptr, shape2[0]))
}

/// Fast Rust replacement for `trackflow.postprocess._compute_frame_overlaps`.
///
/// Returns `(max_ioa, max_iou, pair_overlaps)` with exact floating-point parity.
#[pyfunction]
pub fn compute_frame_overlaps<'py>(
    py: Python<'py>,
    frames_obj: &Bound<'py, PyAny>,
    tids_obj: &Bound<'py, PyAny>,
    boxes_obj: &Bound<'py, PyAny>,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Bound<'py, PyDict>)> {
    let cache = get_cache(py)?;
    let (_kf, f_ptr, nf) = borrow_1d_i64(py, frames_obj)?;
    let (_kt, t_ptr, nt) = borrow_1d_i64(py, tids_obj)?;
    let (_kb, b_ptr, nb) = borrow_boxes_f64(py, boxes_obj, cache)?;
    if nf != nt || nf != nb {
        return Err(PyValueError::new_err(
            "frames, tids, and boxes must have the same length",
        ));
    }
    let n = nf;
    let out_ioa = cache
        .np_empty
        .bind(py)
        .call1(((n,), cache.np_f64.bind(py)))?;
    let out_iou = cache
        .np_empty
        .bind(py)
        .call1(((n,), cache.np_f64.bind(py)))?;
    let (ioa_ptr, _): (usize, bool) = out_ioa
        .getattr("__array_interface__")?
        .get_item("data")?
        .extract()?;
    let (iou_ptr, _): (usize, bool) = out_iou
        .getattr("__array_interface__")?
        .get_item("data")?
        .extract()?;

    let pair_dict = PyDict::new(py);
    if n == 0 {
        return Ok((out_ioa.unbind(), out_iou.unbind(), pair_dict));
    }

    let frames = unsafe { std::slice::from_raw_parts(f_ptr as *const i64, n) };
    let tids = unsafe { std::slice::from_raw_parts(t_ptr as *const i64, n) };
    let boxes = unsafe { std::slice::from_raw_parts(b_ptr as *const f64, n * 4) };

    let (ioa_vec, iou_vec, pair_map) = compute_frame_overlaps_core(frames, tids, boxes);

    let max_ioa = unsafe { std::slice::from_raw_parts_mut(ioa_ptr as *mut f64, n) };
    let max_iou = unsafe { std::slice::from_raw_parts_mut(iou_ptr as *mut f64, n) };
    max_ioa.copy_from_slice(&ioa_vec);
    max_iou.copy_from_slice(&iou_vec);

    for (key, vals) in pair_map {
        let py_key = PyTuple::new(py, [key.0, key.1])?;
        let py_list = PyList::empty(py);
        for (fr, iou) in vals {
            py_list.append((fr, iou))?;
        }
        pair_dict.set_item(py_key, py_list)?;
    }

    Ok((out_ioa.unbind(), out_iou.unbind(), pair_dict))
}
