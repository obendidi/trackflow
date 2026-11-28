//! Native Rust acceleration kernels for offline track post-processing.

use std::collections::HashMap;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::interop::{borrow_boxes_f64, get_cache};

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

    let max_ioa = if n == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(ioa_ptr as *mut f64, n) }
    };
    let max_iou = if n == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(iou_ptr as *mut f64, n) }
    };
    max_ioa.fill(0.0);
    max_iou.fill(0.0);

    let pair_dict = PyDict::new(py);
    if n < 2 {
        return Ok((out_ioa.unbind(), out_iou.unbind(), pair_dict));
    }

    let frames = unsafe { std::slice::from_raw_parts(f_ptr as *const i64, n) };
    let tids = unsafe { std::slice::from_raw_parts(t_ptr as *const i64, n) };
    let boxes = unsafe { std::slice::from_raw_parts(b_ptr as *const f64, n * 4) };

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| frames[i]);

    let mut pair_map: HashMap<(i64, i64), Vec<(i64, f64)>> = HashMap::new();
    let mut areas: Vec<f64> = Vec::new();
    let mut start = 0usize;
    while start < n {
        let fr = frames[order[start]];
        let mut end = start + 1;
        while end < n && frames[order[end]] == fr {
            end += 1;
        }
        let c = end - start;
        if c >= 2 {
            let group = &order[start..end];
            areas.clear();
            areas.reserve(c);
            for &idx in group {
                let base = idx * 4;
                let a = ((boxes[base + 2] - boxes[base]) * (boxes[base + 3] - boxes[base + 1]))
                    .max(1e-9);
                areas.push(a);
            }
            for a in 0..c {
                let idx_a = group[a];
                let ba = idx_a * 4;
                let (ax1, ay1, ax2, ay2) = (boxes[ba], boxes[ba + 1], boxes[ba + 2], boxes[ba + 3]);
                let area_a = areas[a];
                let ta = tids[idx_a];
                for b in (a + 1)..c {
                    let idx_b = group[b];
                    let bb = idx_b * 4;
                    let iw = (ax2.min(boxes[bb + 2]) - ax1.max(boxes[bb])).max(0.0);
                    if iw <= 0.0 {
                        continue;
                    }
                    let ih = (ay2.min(boxes[bb + 3]) - ay1.max(boxes[bb + 1])).max(0.0);
                    if ih <= 0.0 {
                        continue;
                    }
                    let inter = iw * ih;
                    let area_b = areas[b];
                    let ioa_ab = inter / area_a;
                    let ioa_ba = inter / area_b;
                    let iou = inter / (area_a + area_b - inter).max(1e-9);
                    if ioa_ab > max_ioa[idx_a] {
                        max_ioa[idx_a] = ioa_ab;
                    }
                    if ioa_ba > max_ioa[idx_b] {
                        max_ioa[idx_b] = ioa_ba;
                    }
                    if iou > max_iou[idx_a] {
                        max_iou[idx_a] = iou;
                    }
                    if iou > max_iou[idx_b] {
                        max_iou[idx_b] = iou;
                    }
                    if iou >= 0.20 {
                        let tb = tids[idx_b];
                        if ta != tb {
                            let key = if ta < tb { (ta, tb) } else { (tb, ta) };
                            pair_map.entry(key).or_default().push((fr, iou));
                        }
                    }
                }
            }
        }
        start = end;
    }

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
