//! Fused DETR/RT-DETR/D-FINE/RF-DETR output postprocessing + class-aware NMS.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::interop::{borrow_float_array, get_cache, FloatSlice};

#[inline]
fn class_key(name: &str) -> String {
    let trimmed = name.trim().to_lowercase();
    match trimmed.as_str() {
        "motorbike" => "motorcycle".to_string(),
        "aeroplane" => "airplane".to_string(),
        "sofa" => "couch".to_string(),
        "pottedplant" => "potted plant".to_string(),
        "diningtable" => "dining table".to_string(),
        "tvmonitor" => "tv".to_string(),
        _ => trimmed,
    }
}

#[inline]
fn np_clip(v: f64, lo: f64, hi: f64) -> f64 {
    if v.is_nan() {
        v
    } else if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

struct Cand {
    score: f64,
    cid: i64,
    box_idx: usize,
}

struct KeptDet {
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    area: f64,
    score: f64,
    cid: i64,
    cname: String,
}

#[pyfunction]
#[pyo3(signature = (logits, pred_boxes, orig_hw, id2label, threshold = 0.45, allowed_classes = None, max_detections = 300, nms_iou = 0.65, softmax = false, min_box_size = 2.0))]
pub fn postprocess_detr_outputs<'py>(
    py: Python<'py>,
    logits: &Bound<'py, PyAny>,
    pred_boxes: &Bound<'py, PyAny>,
    orig_hw: (f64, f64),
    id2label: &Bound<'py, PyDict>,
    threshold: f64,
    allowed_classes: Option<&Bound<'py, PyAny>>,
    max_detections: i64,
    nms_iou: f64,
    softmax: bool,
    min_box_size: f64,
) -> PyResult<Bound<'py, PyList>> {
    let cache = get_cache(py)?;
    let lg_arr = borrow_float_array(py, logits, cache)?;
    let bx_arr = borrow_float_array(py, pred_boxes, cache)?;

    let (n, c) = match lg_arr.shape.as_slice() {
        [_, n, c] => (*n, *c),
        [n, c] => (*n, *c),
        _ => {
            return Err(PyValueError::new_err(
                "logits must have shape (N, C) or (1, N, C)",
            ));
        }
    };
    let (bn, b4) = match bx_arr.shape.as_slice() {
        [_, bn, b4] => (*bn, *b4),
        [bn, b4] => (*bn, *b4),
        _ => {
            return Err(PyValueError::new_err(
                "pred_boxes must have shape (N, 4) or (1, N, 4)",
            ));
        }
    };
    if bn != n || b4 != 4 {
        return Err(PyValueError::new_err(
            "pred_boxes shape does not match logits query count",
        ));
    }
    if n == 0 || c == 0 || (softmax && c <= 1) {
        return Ok(PyList::empty(py));
    }

    let lg_slice = lg_arr.as_slice();
    let bx_slice = bx_arr.as_slice();
    let mut cands: Vec<Cand> = Vec::with_capacity(n.min(64));

    let get_box = |q: usize| -> (f64, f64, f64, f64) {
        let base = q * 4;
        match bx_slice {
            FloatSlice::F32(s) => (
                s[base] as f64,
                s[base + 1] as f64,
                s[base + 2] as f64,
                s[base + 3] as f64,
            ),
            FloatSlice::F64(s) => (s[base], s[base + 1], s[base + 2], s[base + 3]),
        }
    };

    match lg_slice {
        FloatSlice::F32(ls) => {
            let eff_c = if softmax { c - 1 } else { c };
            for q in 0..n {
                let row = &ls[q * c..(q + 1) * c];
                let (cx, cy, w, h) = get_box(q);
                if !(cx.is_finite() && cy.is_finite() && w.is_finite() && h.is_finite()) {
                    continue;
                }
                if softmax {
                    let mut row_max = f32::NEG_INFINITY;
                    let mut has_nan = false;
                    for &v in row {
                        if v.is_nan() {
                            has_nan = true;
                            break;
                        }
                        if v > row_max {
                            row_max = v;
                        }
                    }
                    if has_nan {
                        continue;
                    }
                    let mut sum_exp = 0.0_f32;
                    let mut best_j = 0usize;
                    let mut best_exp = f32::NEG_INFINITY;
                    for j in 0..c {
                        let e = (row[j] - row_max).exp();
                        sum_exp += e;
                        if j < eff_c && e > best_exp {
                            best_exp = e;
                            best_j = j;
                        }
                    }
                    let score = (best_exp / sum_exp) as f64;
                    if score >= threshold {
                        cands.push(Cand {
                            score,
                            cid: best_j as i64,
                            box_idx: q,
                        });
                    }
                } else {
                    let mut best_j = 0usize;
                    let mut best_v = f32::NEG_INFINITY;
                    let mut has_nan = false;
                    for (j, &raw_v) in row.iter().enumerate() {
                        if raw_v.is_nan() {
                            has_nan = true;
                            break;
                        }
                        if raw_v > best_v {
                            best_v = raw_v;
                            best_j = j;
                        }
                    }
                    if has_nan {
                        continue;
                    }
                    let clamped = best_v.clamp(-60.0_f32, 60.0_f32);
                    let score = (1.0_f32 / (1.0_f32 + (-clamped).exp())) as f64;
                    if score >= threshold {
                        cands.push(Cand {
                            score,
                            cid: best_j as i64,
                            box_idx: q,
                        });
                    }
                }
            }
        }
        FloatSlice::F64(ls) => {
            let eff_c = if softmax { c - 1 } else { c };
            for q in 0..n {
                let row = &ls[q * c..(q + 1) * c];
                let (cx, cy, w, h) = get_box(q);
                if !(cx.is_finite() && cy.is_finite() && w.is_finite() && h.is_finite()) {
                    continue;
                }
                if softmax {
                    let mut row_max = f64::NEG_INFINITY;
                    let mut has_nan = false;
                    for &v in row {
                        if v.is_nan() {
                            has_nan = true;
                            break;
                        }
                        if v > row_max {
                            row_max = v;
                        }
                    }
                    if has_nan {
                        continue;
                    }
                    let mut sum_exp = 0.0_f64;
                    let mut best_j = 0usize;
                    let mut best_exp = f64::NEG_INFINITY;
                    for j in 0..c {
                        let e = (row[j] - row_max).exp();
                        sum_exp += e;
                        if j < eff_c && e > best_exp {
                            best_exp = e;
                            best_j = j;
                        }
                    }
                    let score = best_exp / sum_exp;
                    if score >= threshold {
                        cands.push(Cand {
                            score,
                            cid: best_j as i64,
                            box_idx: q,
                        });
                    }
                } else {
                    let mut best_j = 0usize;
                    let mut best_v = f64::NEG_INFINITY;
                    let mut has_nan = false;
                    for (j, &raw_v) in row.iter().enumerate() {
                        if raw_v.is_nan() {
                            has_nan = true;
                            break;
                        }
                        if raw_v > best_v {
                            best_v = raw_v;
                            best_j = j;
                        }
                    }
                    if has_nan {
                        continue;
                    }
                    let clamped = best_v.clamp(-60.0_f64, 60.0_f64);
                    let score = 1.0_f64 / (1.0_f64 + (-clamped).exp());
                    if score >= threshold {
                        cands.push(Cand {
                            score,
                            cid: best_j as i64,
                            box_idx: q,
                        });
                    }
                }
            }
        }
    }

    if cands.is_empty() {
        return Ok(PyList::empty(py));
    }

    cands.sort_by(|a, b| b.score.total_cmp(&a.score));

    let allowed_set: Option<std::collections::HashSet<String>> = match allowed_classes {
        Some(obj) => {
            let mut set = std::collections::HashSet::new();
            for item in obj.try_iter()? {
                let s: String = item?.extract()?;
                set.insert(s);
            }
            Some(set)
        }
        None => None,
    };

    let (orig_h, orig_w) = orig_hw;
    let do_nms = nms_iou > 0.0 && nms_iou < 1.0;
    let max_out: usize = if max_detections <= 0 {
        0
    } else {
        max_detections as usize
    };

    let mut kept: Vec<KeptDet> = Vec::with_capacity(cands.len().min(max_out.max(16)));

    for cand in cands {
        if kept.len() >= max_out && max_detections >= 0 {
            break;
        }
        let cname: String = match id2label.get_item(cand.cid)? {
            Some(v) => v.extract()?,
            None => cand.cid.to_string(),
        };
        if let Some(ref allowed) = allowed_set {
            let lower = cname.to_lowercase();
            if !allowed.contains(&lower) && !allowed.contains(&class_key(&cname)) {
                continue;
            }
        }

        let (cx, cy, w, h) = get_box(cand.box_idx);
        let max_coord = cx.max(cy).max(w).max(h);
        let (rx1, ry1, rx2, ry2) = if max_coord <= 2.0 {
            (
                (cx - 0.5 * w) * orig_w,
                (cy - 0.5 * h) * orig_h,
                (cx + 0.5 * w) * orig_w,
                (cy + 0.5 * h) * orig_h,
            )
        } else {
            (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)
        };

        let x1 = np_clip(rx1, 0.0, orig_w);
        let y1 = np_clip(ry1, 0.0, orig_h);
        let x2 = np_clip(rx2, 0.0, orig_w);
        let y2 = np_clip(ry2, 0.0, orig_h);

        if x2 - x1 < min_box_size || y2 - y1 < min_box_size {
            continue;
        }

        let area_a = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
        if do_nms {
            let mut duplicate = false;
            for prev in &kept {
                if prev.cid != cand.cid {
                    continue;
                }
                let iw = (x2.min(prev.x2) - x1.max(prev.x1)).max(0.0);
                let ih = (y2.min(prev.y2) - y1.max(prev.y1)).max(0.0);
                let inter = iw * ih;
                if inter <= 0.0 {
                    continue;
                }
                let iou = inter / (area_a + prev.area - inter).max(1e-6);
                if iou >= nms_iou {
                    duplicate = true;
                    break;
                }
            }
            if duplicate {
                continue;
            }
        }

        kept.push(KeptDet {
            x1,
            y1,
            x2,
            y2,
            area: area_a,
            score: cand.score,
            cid: cand.cid,
            cname,
        });
    }

    let det_cls = cache.detection_cls.bind(py);
    let out = PyList::empty(py);
    for d in kept {
        let bbox = PyTuple::new(py, [d.x1, d.y1, d.x2, d.y2])?;
        let obj = det_cls.call1((bbox, d.score, d.cid, d.cname))?;
        out.append(obj)?;
    }
    Ok(out)
}
