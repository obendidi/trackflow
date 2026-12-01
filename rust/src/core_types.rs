//! Pure-Rust shared tracker data types and helpers used by both PyO3 and WASM bindings.

use crate::iou::box_iou;
use crate::kalman::Box4;

#[derive(Clone, Debug)]
pub struct DetIn {
    pub bbox: Box4,
    pub confidence: f64,
    pub class_id: i64,
    pub class_name: String,
    pub embedding: Option<Vec<f64>>,
}

#[derive(Clone, Debug)]
pub struct TrackOut {
    pub track_id: i64,
    pub bbox: Box4,
    pub confidence: f64,
    pub class_id: i64,
    pub class_name: String,
    pub age: i64,
    pub hits: i64,
    pub recovered: bool,
    pub coasting: bool,
}

#[derive(Clone, Debug)]
pub enum EventRec {
    Started(i64),
    Recovered(i64),
    Lost(i64),
    Ended(i64),
    Switch {
        new_id: i64,
        prev_id: i64,
        iou: f64,
    },
}

pub fn check_switch_event(
    new_id: i64,
    bbox: Box4,
    recently_lost: &[(i64, Box4)],
) -> Option<EventRec> {
    if recently_lost.is_empty() {
        return None;
    }
    let mut best_iou = -1.0_f64;
    let mut best_prev = 0i64;
    for &(prev_id, prev_box) in recently_lost {
        let iou = box_iou(&bbox, &prev_box);
        if iou > best_iou {
            best_iou = iou;
            best_prev = prev_id;
        }
    }
    if best_iou < 0.25 {
        return None;
    }
    Some(EventRec::Switch {
        new_id,
        prev_id: best_prev,
        iou: best_iou,
    })
}

pub fn blend_unit_emb(cur: &mut Option<Vec<f64>>, emb: Option<&[f64]>, alpha: f64) {
    let Some(e) = emb else { return };
    let norm = e.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm <= 1e-6 {
        return;
    }
    let inv = 1.0 / norm;
    match cur {
        None => {
            *cur = Some(e.iter().map(|x| x * inv).collect());
        }
        Some(existing) => {
            let mut bnorm2 = 0.0;
            for (c, &u) in existing.iter_mut().zip(e.iter()) {
                let v = alpha * *c + (1.0 - alpha) * (u * inv);
                *c = v;
                bnorm2 += v * v;
            }
            let binv = 1.0 / bnorm2.sqrt().max(1e-6);
            for c in existing.iter_mut() {
                *c *= binv;
            }
        }
    }
}
