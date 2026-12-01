//! Pairwise IoU, IoA, HMIoU, and OC-SORT fused soft-HMIoU kernels.

#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
use crate::interop::{borrow_2d_f64, borrow_boxes_f64, empty_2d_f64, get_cache, np_max, np_min};

#[inline(always)]
pub fn box_iou(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = iw * ih;
    let aa = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let ab = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    inter / (aa + ab - inter).max(1e-6)
}

#[inline(always)]
pub fn box_ioa(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let aa = ((a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0)).max(1e-6);
    (iw * ih) / aa
}

#[inline(always)]
pub fn box_expand(b: &[f64; 4], scale: f64) -> [f64; 4] {
    if scale <= 0.0 {
        return *b;
    }
    let w = b[2] - b[0];
    let h = b[3] - b[1];
    [
        b[0] - scale * w,
        b[1] - scale * h,
        b[2] + scale * w,
        b[3] + scale * h,
    ]
}

#[inline(always)]
pub fn box_hmiou(a: &[f64; 4], b: &[f64; 4], iou: f64) -> f64 {
    let v_inter = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let v_union = (a[3].max(b[3]) - a[1].min(b[1])).max(1e-6);
    iou * (0.75 + 0.25 * (v_inter / v_union))
}

#[cfg(feature = "python")]
#[pyfunction]
pub fn compute_iou_matrix<'py>(
    py: Python<'py>,
    boxes_a: &Bound<'py, PyAny>,
    boxes_b: &Bound<'py, PyAny>,
) -> PyResult<Py<PyAny>> {
    let cache = get_cache(py)?;
    let (_ka, ptr_a, n) = borrow_boxes_f64(py, boxes_a, cache)?;
    let (_kb, ptr_b, m) = borrow_boxes_f64(py, boxes_b, cache)?;
    let (out_arr, ptr_out) = empty_2d_f64(py, n, m, cache)?;
    if n == 0 || m == 0 {
        return Ok(out_arr.unbind());
    }

    let a = unsafe { std::slice::from_raw_parts(ptr_a as *const f64, n * 4) };
    let b = unsafe { std::slice::from_raw_parts(ptr_b as *const f64, m * 4) };
    let out = unsafe { std::slice::from_raw_parts_mut(ptr_out as *mut f64, n * m) };

    let all_non_nan = a.iter().all(|v| !v.is_nan()) && b.iter().all(|v| !v.is_nan());
    if all_non_nan {
        let mut area_b = Vec::with_capacity(m);
        for j in 0..m {
            let base = j * 4;
            area_b.push((b[base + 2] - b[base]).max(0.0) * (b[base + 3] - b[base + 1]).max(0.0));
        }
        for i in 0..n {
            let ab = i * 4;
            let (ax1, ay1, ax2, ay2) = (a[ab], a[ab + 1], a[ab + 2], a[ab + 3]);
            let area_a = (ax2 - ax1).max(0.0) * (ay2 - ay1).max(0.0);
            let row = &mut out[i * m..(i + 1) * m];
            for j in 0..m {
                let bb = j * 4;
                let iw = (ax2.min(b[bb + 2]) - ax1.max(b[bb])).max(0.0);
                let ih = (ay2.min(b[bb + 3]) - ay1.max(b[bb + 1])).max(0.0);
                let inter = iw * ih;
                row[j] = inter / (area_a + area_b[j] - inter).max(1e-6);
            }
        }
    } else {
        let mut area_b = Vec::with_capacity(m);
        for j in 0..m {
            let base = j * 4;
            area_b.push(np_max(0.0, b[base + 2] - b[base]) * np_max(0.0, b[base + 3] - b[base + 1]));
        }
        for i in 0..n {
            let ab = i * 4;
            let (ax1, ay1, ax2, ay2) = (a[ab], a[ab + 1], a[ab + 2], a[ab + 3]);
            let area_a = np_max(0.0, ax2 - ax1) * np_max(0.0, ay2 - ay1);
            let row = &mut out[i * m..(i + 1) * m];
            for j in 0..m {
                let bb = j * 4;
                let iw = np_max(0.0, np_min(ax2, b[bb + 2]) - np_max(ax1, b[bb]));
                let ih = np_max(0.0, np_min(ay2, b[bb + 3]) - np_max(ay1, b[bb + 1]));
                let inter = iw * ih;
                row[j] = inter / np_max(area_a + area_b[j] - inter, 1e-6);
            }
        }
    }
    Ok(out_arr.unbind())
}

#[cfg(feature = "python")]
#[pyfunction]
pub fn compute_ioa_matrix<'py>(
    py: Python<'py>,
    boxes_a: &Bound<'py, PyAny>,
    boxes_b: &Bound<'py, PyAny>,
) -> PyResult<Py<PyAny>> {
    let cache = get_cache(py)?;
    let (_ka, ptr_a, n) = borrow_boxes_f64(py, boxes_a, cache)?;
    let (_kb, ptr_b, m) = borrow_boxes_f64(py, boxes_b, cache)?;
    let (out_arr, ptr_out) = empty_2d_f64(py, n, m, cache)?;
    if n == 0 || m == 0 {
        return Ok(out_arr.unbind());
    }

    let a = unsafe { std::slice::from_raw_parts(ptr_a as *const f64, n * 4) };
    let b = unsafe { std::slice::from_raw_parts(ptr_b as *const f64, m * 4) };
    let out = unsafe { std::slice::from_raw_parts_mut(ptr_out as *mut f64, n * m) };

    let all_non_nan = a.iter().all(|v| !v.is_nan()) && b.iter().all(|v| !v.is_nan());
    if all_non_nan {
        for i in 0..n {
            let ab = i * 4;
            let (ax1, ay1, ax2, ay2) = (a[ab], a[ab + 1], a[ab + 2], a[ab + 3]);
            let inv_area_a = 1.0 / ((ax2 - ax1).max(0.0) * (ay2 - ay1).max(0.0)).max(1e-6);
            let row = &mut out[i * m..(i + 1) * m];
            for j in 0..m {
                let bb = j * 4;
                let iw = (ax2.min(b[bb + 2]) - ax1.max(b[bb])).max(0.0);
                let ih = (ay2.min(b[bb + 3]) - ay1.max(b[bb + 1])).max(0.0);
                row[j] = (iw * ih) * inv_area_a;
            }
        }
    } else {
        for i in 0..n {
            let ab = i * 4;
            let (ax1, ay1, ax2, ay2) = (a[ab], a[ab + 1], a[ab + 2], a[ab + 3]);
            let area_a = np_max(np_max(0.0, ax2 - ax1) * np_max(0.0, ay2 - ay1), 1e-6);
            let row = &mut out[i * m..(i + 1) * m];
            for j in 0..m {
                let bb = j * 4;
                let iw = np_max(0.0, np_min(ax2, b[bb + 2]) - np_max(ax1, b[bb]));
                let ih = np_max(0.0, np_min(ay2, b[bb + 3]) - np_max(ay1, b[bb + 1]));
                row[j] = (iw * ih) / area_a;
            }
        }
    }
    Ok(out_arr.unbind())
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (boxes_a, boxes_b, iou = None))]
pub fn compute_hmiou_matrix<'py>(
    py: Python<'py>,
    boxes_a: &Bound<'py, PyAny>,
    boxes_b: &Bound<'py, PyAny>,
    iou: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let cache = get_cache(py)?;
    let (_ka, ptr_a, n) = borrow_boxes_f64(py, boxes_a, cache)?;
    let (_kb, ptr_b, m) = borrow_boxes_f64(py, boxes_b, cache)?;
    let (out_arr, ptr_out) = empty_2d_f64(py, n, m, cache)?;
    if n == 0 || m == 0 {
        return Ok(out_arr.unbind());
    }
    let a = unsafe { std::slice::from_raw_parts(ptr_a as *const f64, n * 4) };
    let b = unsafe { std::slice::from_raw_parts(ptr_b as *const f64, m * 4) };
    let out = unsafe { std::slice::from_raw_parts_mut(ptr_out as *mut f64, n * m) };

    if let Some(iou_obj) = iou {
        let (_ki, ptr_i, rn, rm) = borrow_2d_f64(py, iou_obj, cache)?;
        if rn != n || rm != m {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "iou shape must match (len(boxes_a), len(boxes_b))",
            ));
        }
        let iou_s = unsafe { std::slice::from_raw_parts(ptr_i as *const f64, n * m) };
        for i in 0..n {
            let (ay1, ay2) = (a[i * 4 + 1], a[i * 4 + 3]);
            let row = &mut out[i * m..(i + 1) * m];
            let irow = &iou_s[i * m..(i + 1) * m];
            for j in 0..m {
                let (by1, by2) = (b[j * 4 + 1], b[j * 4 + 3]);
                let vi = np_max(np_min(ay2, by2) - np_max(ay1, by1), 0.0);
                let vu = np_max(np_max(ay2, by2) - np_min(ay1, by1), 1e-6);
                row[j] = irow[j] * (0.75 + 0.25 * (vi / vu));
            }
        }
    } else {
        let mut area_b = Vec::with_capacity(m);
        for j in 0..m {
            let base = j * 4;
            area_b.push(np_max(0.0, b[base + 2] - b[base]) * np_max(0.0, b[base + 3] - b[base + 1]));
        }
        for i in 0..n {
            let ab = i * 4;
            let (ax1, ay1, ax2, ay2) = (a[ab], a[ab + 1], a[ab + 2], a[ab + 3]);
            let area_a = np_max(0.0, ax2 - ax1) * np_max(0.0, ay2 - ay1);
            let row = &mut out[i * m..(i + 1) * m];
            for j in 0..m {
                let bb = j * 4;
                let (bx1, by1, bx2, by2) = (b[bb], b[bb + 1], b[bb + 2], b[bb + 3]);
                let iw = np_max(0.0, np_min(ax2, bx2) - np_max(ax1, bx1));
                let ih = np_max(0.0, np_min(ay2, by2) - np_max(ay1, by1));
                let inter = iw * ih;
                let base_iou = inter / np_max(area_a + area_b[j] - inter, 1e-6);
                let vi = np_max(np_min(ay2, by2) - np_max(ay1, by1), 0.0);
                let vu = np_max(np_max(ay2, by2) - np_min(ay1, by1), 1e-6);
                row[j] = base_iou * (0.75 + 0.25 * (vi / vu));
            }
        }
    }
    Ok(out_arr.unbind())
}

#[cfg(feature = "python")]
#[pyfunction]
pub fn hm_soft_iou<'py>(
    py: Python<'py>,
    tracks: &Bound<'py, PyAny>,
    detections: &Bound<'py, PyAny>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let cache = get_cache(py)?;
    let (_ka, ptr_a, n) = borrow_boxes_f64(py, tracks, cache)?;
    let (_kb, ptr_b, m) = borrow_boxes_f64(py, detections, cache)?;
    let (out_soft_arr, ptr_soft) = empty_2d_f64(py, n, m, cache)?;
    let (out_hm_arr, ptr_hm) = empty_2d_f64(py, n, m, cache)?;
    if n == 0 || m == 0 {
        return Ok((out_soft_arr.unbind(), out_hm_arr.unbind()));
    }

    let a = unsafe { std::slice::from_raw_parts(ptr_a as *const f64, n * 4) };
    let b = unsafe { std::slice::from_raw_parts(ptr_b as *const f64, m * 4) };
    let out_soft = unsafe { std::slice::from_raw_parts_mut(ptr_soft as *mut f64, n * m) };
    let out_hm = unsafe { std::slice::from_raw_parts_mut(ptr_hm as *mut f64, n * m) };

    struct Prep {
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        area: f64,
        ex1: f64,
        ey1: f64,
        ex2: f64,
        ey2: f64,
        earea: f64,
    }
    let mut pb = Vec::with_capacity(m);
    for j in 0..m {
        let bb = j * 4;
        let (x1, y1, x2, y2) = (b[bb], b[bb + 1], b[bb + 2], b[bb + 3]);
        let (w, h) = (x2 - x1, y2 - y1);
        let (ex1, ey1, ex2, ey2) = (x1 - 0.15 * w, y1 - 0.15 * h, x2 + 0.15 * w, y2 + 0.15 * h);
        pb.push(Prep {
            x1,
            y1,
            x2,
            y2,
            area: np_max(0.0, w) * np_max(0.0, h),
            ex1,
            ey1,
            ex2,
            ey2,
            earea: np_max(0.0, ex2 - ex1) * np_max(0.0, ey2 - ey1),
        });
    }

    for i in 0..n {
        let ab = i * 4;
        let (ax1, ay1, ax2, ay2) = (a[ab], a[ab + 1], a[ab + 2], a[ab + 3]);
        let (aw, ah) = (ax2 - ax1, ay2 - ay1);
        let area_a = np_max(0.0, aw) * np_max(0.0, ah);
        let (aex1, aey1, aex2, aey2) = (
            ax1 - 0.15 * aw,
            ay1 - 0.15 * ah,
            ax2 + 0.15 * aw,
            ay2 + 0.15 * ah,
        );
        let earea_a = np_max(0.0, aex2 - aex1) * np_max(0.0, aey2 - aey1);
        let rs = &mut out_soft[i * m..(i + 1) * m];
        let rh = &mut out_hm[i * m..(i + 1) * m];
        for (j, bp) in pb.iter().enumerate() {
            let iw = np_max(0.0, np_min(ax2, bp.x2) - np_max(ax1, bp.x1));
            let ih = np_max(0.0, np_min(ay2, bp.y2) - np_max(ay1, bp.y1));
            let inter = iw * ih;
            let raw = inter / np_max(area_a + bp.area - inter, 1e-6);

            let eiw = np_max(0.0, np_min(aex2, bp.ex2) - np_max(aex1, bp.ex1));
            let eih = np_max(0.0, np_min(aey2, bp.ey2) - np_max(aey1, bp.ey1));
            let einter = eiw * eih;
            let buf = einter / np_max(earea_a + bp.earea - einter, 1e-6);

            let soft = (raw + buf) * 0.5;
            let vi = np_max(np_min(ay2, bp.y2) - np_max(ay1, bp.y1), 0.0);
            let vu = np_max(np_max(ay2, bp.y2) - np_min(ay1, bp.y1), 1e-6);
            rs[j] = soft;
            rh[j] = soft * (0.75 + 0.25 * (vi / vu));
        }
    }
    Ok((out_soft_arr.unbind(), out_hm_arr.unbind()))
}
