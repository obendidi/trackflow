//! Pure-Rust offline track post-processing engine (mirroring `src/trackflow/postprocess.py`).
//!
//! Used by both Python (`compute_frame_overlaps` in `postproc.rs`) and Browser WASM
//! (`postprocess_run` in `wasm_api.rs`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::lap::solve_lap;

const INTERP_MAX_GAP_S: f64 = 20.0 / 30.0;
const INTERP_ENDPOINT_CONF: f64 = 0.25;
const INTERP_SUPPORT_CONF: f64 = 0.40;
const INTERP_SUPPORT_WINDOW: usize = 5;
const INTERP_MIN_SUPPORT: usize = 3;
const INTERP_TRAVEL_BASE: f64 = 0.5;
const INTERP_TRAVEL_PER_FRAME: f64 = 0.08;
const INTERP_MAX_BIDIR: f64 = 0.80;
const INTERP_MAX_HEIGHT_RATIO: f64 = 1.6;
const INTERP_CONF_DECAY: f64 = 0.9;

const SMOOTH_SIGMA_LO_S: f64 = 1.0 / 30.0;
const SMOOTH_SIGMA_HI_S: f64 = 4.2 / 30.0;
const SMOOTH_MIN_FPS: f64 = 6.0;
const SMOOTH_V_SCALE: f64 = 0.65;
const SMOOTH_D_SCALE: f64 = 0.0150;
const SMOOTH_GATE: f64 = 0.15;

pub type PairOverlaps = HashMap<(i64, i64), Vec<(i64, f64)>>;

/// Pure-Rust implementation of `trackflow.postprocess._compute_frame_overlaps`.
pub fn compute_frame_overlaps_core(
    frames: &[i64],
    tids: &[i64],
    boxes: &[f64],
) -> (Vec<f64>, Vec<f64>, PairOverlaps) {
    let n = frames.len();
    let mut max_ioa = vec![0.0_f64; n];
    let mut max_iou = vec![0.0_f64; n];
    let mut pair_map: PairOverlaps = HashMap::new();
    if n < 2 {
        return (max_ioa, max_iou, pair_map);
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| frames[i]);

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

    (max_ioa, max_iou, pair_map)
}

#[derive(Clone)]
struct Tracklet {
    idx: usize,
    raw_id: i64,
    part_id: usize,
    class_id: i64,
    row_indices: Vec<usize>,
    frames: Vec<i64>,
    boxes: Vec<[f64; 4]>,
    confs: Vec<f64>,
    start_frame: i64,
    end_frame: i64,
    p_start: [f64; 2],
    v_start: [f64; 2],
    h_start: f64,
    n_start: usize,
    p_end: [f64; 2],
    v_end: [f64; 2],
    h_end: f64,
    n_end: usize,
    next_sibling_idx: isize,
    next_sibling_bonus: f64,
    next_sibling_soft: bool,
}

fn median_f64(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 1.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let m = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[m]
    } else {
        0.5 * (vals[m - 1] + vals[m])
    }
}

fn fit_edge_state(
    frames: &[i64],
    boxes: &[[f64; 4]],
    ioa: &[f64],
    from_end: bool,
    win: usize,
) -> ([f64; 2], [f64; 2], f64, usize) {
    let l = frames.len();
    let (lo, hi, f_edge) = if from_end {
        (l.saturating_sub(win), l, frames[l - 1])
    } else {
        (0, l.min(win), frames[0])
    };
    let fs = &frames[lo..hi];
    let bs = &boxes[lo..hi];
    let ios = &ioa[lo..hi];
    let n = fs.len();

    let mut hs: Vec<f64> = bs.iter().map(|b| b[3] - b[1]).collect();
    let h = median_f64(&mut hs).max(8.0);
    let pts: Vec<[f64; 2]> = bs
        .iter()
        .map(|b| [0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])])
        .collect();
    let edge_pt = if from_end { pts[n - 1] } else { pts[0] };

    if n < 2 || fs[n - 1] == fs[0] {
        return (edge_pt, [0.0, 0.0], h, 1);
    }

    let mut t = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    let mut sw = 0.0_f64;
    for i in 0..n {
        let ti = (fs[i] - f_edge) as f64;
        let wi = (-ti.abs() / 6.0).exp() * if ios[i] < 0.25 { 1.0 } else { 0.20 };
        t.push(ti);
        w.push(wi);
        sw += wi;
    }
    if sw <= 1e-8 {
        return (edge_pt, [0.0, 0.0], h, n);
    }

    let mut mt = 0.0_f64;
    for i in 0..n {
        mt += w[i] * t[i];
    }
    mt /= sw;

    let mut var_t = 0.0_f64;
    for i in 0..n {
        let dt = t[i] - mt;
        var_t += w[i] * dt * dt;
    }
    if var_t < 0.25 {
        return (edge_pt, [0.0, 0.0], h, n);
    }

    let mut mp = [0.0_f64; 2];
    for i in 0..n {
        mp[0] += w[i] * pts[i][0];
        mp[1] += w[i] * pts[i][1];
    }
    mp[0] /= sw;
    mp[1] /= sw;

    let mut vel = [0.0_f64; 2];
    for i in 0..n {
        let wdt = w[i] * (t[i] - mt);
        vel[0] += wdt * (pts[i][0] - mp[0]);
        vel[1] += wdt * (pts[i][1] - mp[1]);
    }
    vel[0] /= var_t;
    vel[1] /= var_t;

    let damp = ((n - 1) as f64 / 4.0).min(1.0);
    vel[0] *= damp;
    vel[1] *= damp;
    let speed = vel[0].hypot(vel[1]);
    let max_speed = 0.65 * h;
    if speed > max_speed {
        let scale = max_speed / speed;
        vel[0] *= scale;
        vel[1] *= scale;
    }

    let pos_fit = [mp[0] - vel[0] * mt, mp[1] - vel[1] * mt];
    let edge_ioa = if from_end { ios[n - 1] } else { ios[0] };
    let pos = if edge_ioa >= 0.25 && n >= 4 {
        [
            0.7 * pos_fit[0] + 0.3 * edge_pt[0],
            0.7 * pos_fit[1] + 0.3 * edge_pt[1],
        ]
    } else {
        [
            0.35 * pos_fit[0] + 0.65 * edge_pt[0],
            0.35 * pos_fit[1] + 0.65 * edge_pt[1],
        ]
    };
    (pos, vel, h, n)
}

#[allow(clippy::too_many_arguments)]
fn make_tracklet(
    idx: usize,
    raw_id: i64,
    part_id: usize,
    class_id: i64,
    seg_idxs: Vec<usize>,
    frames: &[i64],
    boxes: &[[f64; 4]],
    confs: &[f64],
    max_ioa: &[f64],
) -> Tracklet {
    let seg_f: Vec<i64> = seg_idxs.iter().map(|&i| frames[i]).collect();
    let seg_b: Vec<[f64; 4]> = seg_idxs.iter().map(|&i| boxes[i]).collect();
    let seg_c: Vec<f64> = seg_idxs.iter().map(|&i| confs[i]).collect();
    let seg_ioa: Vec<f64> = seg_idxs.iter().map(|&i| max_ioa[i]).collect();
    let f_start = seg_f[0];
    let f_end = seg_f[seg_f.len() - 1];
    let (p_start, v_start, h_start, n_start) = fit_edge_state(&seg_f, &seg_b, &seg_ioa, false, 12);
    let (p_end, v_end, h_end, n_end) = fit_edge_state(&seg_f, &seg_b, &seg_ioa, true, 12);
    Tracklet {
        idx,
        raw_id,
        part_id,
        class_id,
        row_indices: seg_idxs,
        frames: seg_f,
        boxes: seg_b,
        confs: seg_c,
        start_frame: f_start,
        end_frame: f_end,
        p_start,
        v_start,
        h_start,
        n_start,
        p_end,
        v_end,
        h_end,
        n_end,
        next_sibling_idx: -1,
        next_sibling_bonus: 0.0,
        next_sibling_soft: false,
    }
}

fn searchsorted_left(arr: &[i64], val: i64) -> usize {
    arr.partition_point(|&x| x < val)
}

fn searchsorted_right(arr: &[i64], val: i64) -> usize {
    arr.partition_point(|&x| x <= val)
}

fn add_split(
    splits: &mut HashMap<i64, BTreeMap<usize, (f64, bool)>>,
    tid: i64,
    k: usize,
    bonus: f64,
    is_soft: bool,
    length: usize,
    min_side: usize,
) {
    if k < min_side || length < k + min_side {
        return;
    }
    let entry = splits.entry(tid).or_default();
    match entry.get(&k) {
        None => {
            entry.insert(k, (bonus, is_soft));
        }
        Some(&(prev_b, prev_soft)) => {
            if (!is_soft && prev_soft) || (is_soft == prev_soft && bonus < prev_b) {
                entry.insert(k, (bonus, is_soft));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn detect_split_points(
    raw_tracks: &BTreeMap<i64, Vec<usize>>,
    frames: &[i64],
    boxes: &[[f64; 4]],
    max_ioa: &[f64],
    max_iou: &[f64],
    pair_overlaps: &PairOverlaps,
    class_ids: Option<&[i64]>,
    frame_stride: i64,
    fps: f64,
    crossing_swaps: &mut Vec<(f64, usize, usize)>,
) -> HashMap<i64, Vec<(usize, f64, bool)>> {
    let mut splits: HashMap<i64, BTreeMap<usize, (f64, bool)>> = HashMap::new();
    let stride = frame_stride.max(1);
    let b_cross = 0.22_f64; // reid_trust == 0 -> b_junc = 0.20, b_cross = 0.22

    let spans: HashMap<i64, (i64, i64, usize)> = raw_tracks
        .iter()
        .map(|(&tid, idxs)| (tid, (frames[idxs[0]], frames[idxs[idxs.len() - 1]], idxs.len())))
        .collect();

    // Trigger A: Suspect internal gaps
    for (&tid, idxs) in raw_tracks {
        let l = idxs.len();
        if l < 4 {
            continue;
        }
        let fs: Vec<i64> = idxs.iter().map(|&i| frames[i]).collect();
        let bs: Vec<[f64; 4]> = idxs.iter().map(|&i| boxes[i]).collect();
        let ioas: Vec<f64> = idxs.iter().map(|&i| max_ioa[i]).collect();
        let ious: Vec<f64> = idxs.iter().map(|&i| max_iou[i]).collect();

        for k_val in 1..l {
            if fs[k_val] - fs[k_val - 1] < 2 * stride {
                continue;
            }
            if k_val < 2 || l - k_val < 2 {
                continue;
            }
            let df = (fs[k_val] - fs[k_val - 1]) as f64;
            let (p0, v0, h0, _) = fit_edge_state(&fs[..k_val], &bs[..k_val], &ioas[..k_val], true, 10);
            let (p1, v1, h1, _) = fit_edge_state(&fs[k_val..], &bs[k_val..], &ioas[k_val..], false, 10);
            let h = (0.5 * (h0 + h1)).max(12.0);
            let d_ep = (p1[0] - p0[0]).hypot(p1[1] - p0[1]) / h;
            let scale = (2.2 * fps).max(25.0);
            let tau = (0.5 * df) / (1.0 + (df / scale).powi(2));
            let d_bidir = ((p1[0] - v1[0] * tau) - (p0[0] + v0[0] * tau))
                .hypot((p1[1] - v1[1] * tau) - (p0[1] + v0[1] * tau))
                / h;
            let ov_gap = ious[k_val - 1].max(ious[k_val]);
            let d_break = d_bidir.min(d_ep);
            let extreme_teleport = d_break >= 0.85 || (d_break >= 0.5 && df >= 0.25 * fps);
            if extreme_teleport {
                add_split(&mut splits, tid, k_val, 0.0, false, l, 2);
            } else if d_bidir >= 0.30 || d_ep >= 0.35 + 0.03 * df {
                add_split(&mut splits, tid, k_val, 0.04, true, l, 2);
            } else if ov_gap >= 0.20 || df >= 3.0 {
                add_split(&mut splits, tid, k_val, 0.09, true, l, 2);
            }
        }
    }

    // Trigger C: Surviving 2-track crossing (Trigger B/D/E require calibrated Re-ID)
    let mut sorted_pairs: Vec<(&(i64, i64), &Vec<(i64, f64)>)> = pair_overlaps.iter().collect();
    sorted_pairs.sort_by_key(|(&k, _)| k);

    for (&(ta, tb), evs_raw) in sorted_pairs {
        let (Some(ia), Some(ib)) = (raw_tracks.get(&ta), raw_tracks.get(&tb)) else {
            continue;
        };
        if let Some(cids) = class_ids {
            if cids[ia[0]] != cids[ib[0]] {
                continue;
            }
        }
        let (sa0, sa1, la) = spans[&ta];
        let (sb0, sb1, lb) = spans[&tb];
        if la < 4 || lb < 4 || evs_raw.is_empty() {
            continue;
        }
        let mut evs = evs_raw.clone();
        evs.sort_by_key(|x| x.0);

        let mut episodes: Vec<Vec<(i64, f64)>> = vec![vec![evs[0]]];
        for &item in &evs[1..] {
            if item.0 - episodes.last().unwrap().last().unwrap().0 <= 6 * stride {
                episodes.last_mut().unwrap().push(item);
            } else {
                episodes.push(vec![item]);
            }
        }

        let fa: Vec<i64> = ia.iter().map(|&i| frames[i]).collect();
        let fb: Vec<i64> = ib.iter().map(|&i| frames[i]).collect();

        for ep in episodes {
            let ts = ep[0].0;
            let te = ep[ep.len() - 1].0;
            let mut peak_fr = ep[0].0;
            let mut peak_iou = ep[0].1;
            for &(fr, iou) in &ep[1..] {
                if iou > peak_iou {
                    peak_iou = iou;
                    peak_fr = fr;
                }
            }
            let ep_len = (te - ts) / stride + 1;
            if !(ep_len <= 30
                && peak_iou >= 0.30
                && sa0 < ts - 2 * stride
                && sa1 > te + 2 * stride
                && sb0 < ts - 2 * stride
                && sb1 > te + 2 * stride)
            {
                continue;
            }

            let gather_sides = |ids: &[usize], fs: &[i64]| -> (Vec<usize>, Vec<usize>) {
                let p0 = searchsorted_left(fs, ts - 12 * stride);
                let p1 = searchsorted_left(fs, ts);
                let pre: Vec<usize> = ids[p0..p1]
                    .iter()
                    .copied()
                    .filter(|&id| max_iou[id] < 0.2)
                    .collect();
                let q0 = searchsorted_left(fs, te + 1);
                let q1 = searchsorted_left(fs, te + 1 + 12 * stride);
                let post: Vec<usize> = ids[q0..q1]
                    .iter()
                    .copied()
                    .filter(|&id| max_iou[id] < 0.2)
                    .collect();
                (pre, post)
            };
            let (pre_a, post_a) = gather_sides(ia, &fa);
            let (pre_b, post_b) = gather_sides(ib, &fb);
            if pre_a.len().min(post_a.len()).min(pre_b.len()).min(post_b.len()) < 4 {
                continue;
            }

            let fit_side = |ids: &[usize], from_end: bool| -> ([f64; 2], [f64; 2], f64, i64) {
                let s_f: Vec<i64> = ids.iter().map(|&i| frames[i]).collect();
                let s_b: Vec<[f64; 4]> = ids.iter().map(|&i| boxes[i]).collect();
                let s_ioa: Vec<f64> = ids.iter().map(|&i| max_ioa[i]).collect();
                let (pos, vel, h, _) = fit_edge_state(&s_f, &s_b, &s_ioa, from_end, 12);
                let edge = if from_end {
                    s_f[s_f.len() - 1]
                } else {
                    s_f[0]
                };
                (pos, vel, h, edge)
            };
            let st_pre = [fit_side(&pre_a, true), fit_side(&pre_b, true)];
            let st_post = [fit_side(&post_a, false), fit_side(&post_b, false)];

            let mut costs = [[0.0_f64; 2]; 2];
            for a in 0..2 {
                let (p0, v0, h0, f0) = st_pre[a];
                for b in 0..2 {
                    let (p1, v1, h1, f1) = st_post[b];
                    let gap = (f1 - f0) as f64;
                    let dx = p1[0] - p0[0];
                    let dy = p1[1] - p0[1];
                    let h = 0.5 * (h0 + h1);
                    let e0 = (dx - gap * v0[0]).hypot(dy - gap * v0[1]);
                    let e1 = (dx - gap * v1[0]).hypot(dy - gap * v1[1]);
                    costs[a][b] = (e0 + e1) / (2.0 * h);
                }
            }
            let gain = (costs[0][0] - costs[0][1]).min(costs[1][1] - costs[1][0]);
            if gain <= 0.08 || costs[0][1].max(costs[1][0]) > 1.2 {
                continue;
            }
            let ka = searchsorted_right(&fa, peak_fr);
            let kb = searchsorted_right(&fb, peak_fr);
            add_split(&mut splits, ta, ka, b_cross, true, la, 4);
            add_split(&mut splits, tb, kb, b_cross, true, lb, 4);
            if ka >= 1 && kb >= 1 {
                crossing_swaps.push((gain, ia[ka - 1], ib[kb - 1]));
            }
        }
    }

    // Coalesce split points closer than 4 observations on the same track
    let mut out: HashMap<i64, Vec<(usize, f64, bool)>> = HashMap::new();
    for (tid, kmap) in splits {
        let mut merged: Vec<(usize, f64, bool)> = Vec::new();
        for (k, (b, is_soft)) in kmap {
            if let Some(last) = merged.last_mut() {
                if k < last.0 + 4 {
                    if (!is_soft && last.2) || (is_soft == last.2 && b < last.1) {
                        *last = (k, b, is_soft);
                    }
                    continue;
                }
            }
            merged.push((k, b, is_soft));
        }
        if !merged.is_empty() {
            out.insert(tid, merged);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn build_tracklets(
    raw_tracks: &BTreeMap<i64, Vec<usize>>,
    split_points: &HashMap<i64, Vec<(usize, f64, bool)>>,
    frames: &[i64],
    boxes: &[[f64; 4]],
    confs: &[f64],
    max_ioa: &[f64],
    class_ids: Option<&[i64]>,
) -> Vec<Tracklet> {
    let mut tracklets: Vec<Tracklet> = Vec::new();
    for (&tid, idxs) in raw_tracks {
        let l = idxs.len();
        let cls_id = class_ids.map_or(0, |c| c[idxs[0]]);
        let empty = Vec::new();
        let spts = split_points.get(&tid).unwrap_or(&empty);
        let mut bounds = Vec::with_capacity(spts.len() + 2);
        bounds.push(0usize);
        for &(k, _, _) in spts {
            bounds.push(k);
        }
        bounds.push(l);

        let first_tidx = tracklets.len();
        for p_i in 0..(bounds.len() - 1) {
            let lo = bounds[p_i];
            let hi = bounds[p_i + 1];
            if hi <= lo {
                continue;
            }
            let t = make_tracklet(
                tracklets.len(),
                tid,
                p_i,
                cls_id,
                idxs[lo..hi].to_vec(),
                frames,
                boxes,
                confs,
                max_ioa,
            );
            tracklets.push(t);
        }
        let n_parts = tracklets.len() - first_tidx;
        for p_i in 0..n_parts.saturating_sub(1) {
            let nxt_idx = tracklets[first_tidx + p_i + 1].idx as isize;
            let (bonus, soft) = (spts[p_i].1, spts[p_i].2);
            let t_cur = &mut tracklets[first_tidx + p_i];
            t_cur.next_sibling_idx = nxt_idx;
            t_cur.next_sibling_bonus = bonus;
            t_cur.next_sibling_soft = soft;
        }
    }
    tracklets
}

fn merge_chains(
    mut tracklets: Vec<Tracklet>,
    links: &HashMap<usize, usize>,
    frames: &[i64],
    boxes: &[[f64; 4]],
    confs: &[f64],
    max_ioa: &[f64],
) -> Vec<Tracklet> {
    if links.is_empty() {
        return tracklets;
    }
    let has_pred: HashSet<usize> = links.values().copied().collect();
    let mut new_tracklets: Vec<Tracklet> = Vec::with_capacity(tracklets.len());
    let mut visited: HashSet<usize> = HashSet::new();

    for i in 0..tracklets.len() {
        let tidx = tracklets[i].idx;
        if has_pred.contains(&tidx) || visited.contains(&tidx) {
            continue;
        }
        let mut chain: Vec<usize> = Vec::new();
        let mut cur = Some(tidx);
        while let Some(c) = cur {
            if visited.contains(&c) {
                break;
            }
            visited.insert(c);
            chain.push(c);
            cur = links.get(&c).copied();
        }
        if chain.len() == 1 {
            let mut nt = tracklets[chain[0]].clone();
            nt.idx = new_tracklets.len();
            nt.next_sibling_idx = -1;
            nt.next_sibling_bonus = 0.0;
            nt.next_sibling_soft = false;
            new_tracklets.push(nt);
            continue;
        }
        let mut row_idxs = Vec::new();
        for &c in &chain {
            row_idxs.extend_from_slice(&tracklets[c].row_indices);
        }
        let first = &tracklets[chain[0]];
        let nt = make_tracklet(
            new_tracklets.len(),
            first.raw_id,
            first.part_id,
            first.class_id,
            row_idxs,
            frames,
            boxes,
            confs,
            max_ioa,
        );
        new_tracklets.push(nt);
    }

    for t in &mut tracklets {
        if !visited.contains(&t.idx) {
            let mut nt = t.clone();
            nt.idx = new_tracklets.len();
            nt.next_sibling_idx = -1;
            nt.next_sibling_bonus = 0.0;
            nt.next_sibling_soft = false;
            new_tracklets.push(nt);
        }
    }
    new_tracklets
}

#[allow(clippy::too_many_arguments)]
fn stitch_pass(
    tracklets: &[Tracklet],
    fps: f64,
    max_gap_frames: i64,
    max_cost: f64,
    use_sibling_bonus: bool,
    margin_gate: f64,
    margin_apply_above: f64,
) -> HashMap<usize, usize> {
    let n = tracklets.len();
    if n < 2 {
        return HashMap::new();
    }
    let fps_safe = fps.max(1.0);
    let tau_mid_scale = (2.2 * fps_safe).max(25.0);
    let tau_slow_cap = 0.30 * fps_safe;

    let mut order_by_start: Vec<usize> = (0..n).collect();
    order_by_start.sort_by_key(|&i| tracklets[i].start_frame);
    let sorted_starts: Vec<i64> = order_by_start
        .iter()
        .map(|&i| tracklets[i].start_frame)
        .collect();

    let mut edges: HashMap<(usize, usize), f64> = HashMap::new();
    let mut active_src: BTreeSet<usize> = BTreeSet::new();
    let mut active_dst: BTreeSet<usize> = BTreeSet::new();

    for i in 0..n {
        let t_a = &tracklets[i];
        let f0 = t_a.end_frame;
        let lo = searchsorted_left(&sorted_starts, f0 + 1);
        let hi = searchsorted_right(&sorted_starts, f0 + max_gap_frames);
        if lo >= hi {
            continue;
        }
        let sib_j = if use_sibling_bonus {
            t_a.next_sibling_idx
        } else {
            -1
        };

        for &j in &order_by_start[lo..hi] {
            let t_b = &tracklets[j];
            if t_a.class_id != t_b.class_id {
                continue;
            }
            let dts = (t_b.start_frame - f0) as f64;
            let dt_s = dts / fps_safe;
            let h0 = t_a.h_end;
            let h1 = t_b.h_start;
            let h_ratio = (h0 / h1).max(h1 / h0);
            let hs = (0.5 * (h0 + h1)).max(12.0);

            let p0 = t_a.p_end;
            let v0 = t_a.v_end;
            let p1 = t_b.p_start;
            let v1 = t_b.v_start;
            let dp = [p1[0] - p0[0], p1[1] - p0[1]];
            let d_ep = dp[0].hypot(dp[1]) / hs;

            let tau_mid = (0.5 * dts) / (1.0 + (dts / tau_mid_scale).powi(2));
            let d_bidir = ((p1[0] - v1[0] * tau_mid) - (p0[0] + v0[0] * tau_mid))
                .hypot((p1[1] - v1[1] * tau_mid) - (p0[1] + v0[1] * tau_mid))
                / hs;

            let tau_slow = (0.5 * dts).min(tau_slow_cap);
            let d_slow = ((p1[0] - v1[0] * tau_slow) - (p0[0] + v0[0] * tau_slow))
                .hypot((p1[1] - v1[1] * tau_slow) - (p0[1] + v0[1] * tau_slow))
                / hs;
            let d_geom = d_bidir.min(d_slow + 0.15);

            let mut d_vel = 0.0_f64;
            if t_a.n_end >= 3 && t_b.n_start >= 3 && dts >= 2.0 {
                let v_avg = [dp[0] / dts, dp[1] / dts];
                let sc = dts.min(8.0) / hs;
                let dv0 = (v0[0] - v_avg[0]).hypot(v0[1] - v_avg[1]) * sc;
                let dv1 = (v1[0] - v_avg[0]).hypot(v1[1] - v_avg[1]) * sc;
                d_vel = 0.5 * (dv0 + dv1);
            } else if t_a.n_end >= 4 && t_b.n_start >= 4 && (dts - 1.0).abs() < 1e-12 {
                d_vel = (v1[0] - v0[0]).hypot(v1[1] - v0[1]) * 3.5 / hs;
            }

            let kin_scale = 1.0 + 0.30 * dt_s.sqrt();
            let mut cost = (0.82 * d_geom + 0.18 * d_ep.min(d_geom + 1.2)) / kin_scale
                + 0.22 * d_vel
                + 0.06 * (h0 / h1).ln().abs()
                + 0.06 * dt_s.ln_1p();

            let max_ep = 1.50 + 3.6 * dt_s;
            let max_geom = 1.05 + 1.25 * dt_s;
            let mut valid = h_ratio <= 2.3 && d_ep <= max_ep && d_geom <= max_geom;

            if sib_j >= 0 && j == sib_j as usize {
                cost -= t_a.next_sibling_bonus;
                if t_a.next_sibling_soft {
                    valid = true;
                    if cost > max_cost - 0.02 {
                        cost = max_cost - 0.02;
                    }
                }
            }

            if valid && cost < max_cost {
                active_src.insert(i);
                active_dst.insert(j);
                edges.insert((i, j), cost);
            }
        }
    }

    if edges.is_empty() {
        return HashMap::new();
    }

    let src_list: Vec<usize> = active_src.into_iter().collect();
    let dst_list: Vec<usize> = active_dst.into_iter().collect();
    let src_pos: HashMap<usize, usize> = src_list.iter().enumerate().map(|(k, &u)| (u, k)).collect();
    let dst_pos: HashMap<usize, usize> = dst_list.iter().enumerate().map(|(k, &v)| (v, k)).collect();
    let nr = src_list.len();
    let nc = dst_list.len();
    let cols = nc + nr;

    let big = max_cost + 100.0;
    let mut mat = vec![big; nr * cols];
    for (&(u, v), &c) in &edges {
        mat[src_pos[&u] * cols + dst_pos[&v]] = c;
    }
    for r in 0..nr {
        mat[r * cols + nc + r] = max_cost;
    }

    let (matches, _, _) = solve_lap(&mat, nr, cols, big).unwrap_or_default();
    let mut links: HashMap<usize, usize> = HashMap::new();

    for (r_i, c_i) in matches {
        if c_i >= nc {
            continue;
        }
        let cost = mat[r_i * cols + c_i];
        if cost >= max_cost {
            continue;
        }
        let u = src_list[r_i];
        let v = dst_list[c_i];
        let is_sib = use_sibling_bonus && tracklets[u].next_sibling_idx == v as isize;
        if margin_gate > 0.0 && !is_sib && cost > margin_apply_above {
            let mut alt_row = big;
            for c in 0..nc {
                if c != c_i {
                    alt_row = alt_row.min(mat[r_i * cols + c]);
                }
            }
            let mut alt_col = big;
            for r in 0..nr {
                if r != r_i {
                    alt_col = alt_col.min(mat[r * cols + c_i]);
                }
            }
            if alt_row.min(alt_col) - cost < margin_gate {
                continue;
            }
        }
        links.insert(u, v);
    }

    if use_sibling_bonus {
        let mut used_dst: HashSet<usize> = links.values().copied().collect();
        for t in tracklets {
            if t.next_sibling_soft && t.next_sibling_idx >= 0 {
                let u = t.idx;
                let v = t.next_sibling_idx as usize;
                if !links.contains_key(&u) && !used_dst.contains(&v) {
                    links.insert(u, v);
                    used_dst.insert(v);
                }
            }
        }
    }

    links
}

fn side_velocity(frames: &[i64], pts: &[[f64; 2]]) -> [f64; 2] {
    let n = frames.len();
    if n < 2 {
        return [0.0, 0.0];
    }
    let nf = n as f64;
    let mf = frames.iter().map(|&f| f as f64).sum::<f64>() / nf;
    let mx = pts.iter().map(|p| p[0]).sum::<f64>() / nf;
    let my = pts.iter().map(|p| p[1]).sum::<f64>() / nf;
    let mut denom = 0.0_f64;
    let mut vx = 0.0_f64;
    let mut vy = 0.0_f64;
    for i in 0..n {
        let dt = frames[i] as f64 - mf;
        denom += dt * dt;
        vx += dt * (pts[i][0] - mx);
        vy += dt * (pts[i][1] - my);
    }
    if denom <= 0.0 {
        [0.0, 0.0]
    } else {
        [vx / denom, vy / denom]
    }
}

fn gated_interpolate(
    tracklets: &[Tracklet],
    fps: f64,
    frame_stride: i64,
    frame_width: Option<i32>,
    frame_height: Option<i32>,
) -> Vec<[f64; 7]> {
    let stride = frame_stride.max(1);
    let max_gap = ((INTERP_MAX_GAP_S * fps).round_ties_even() as i64).max(2 * stride);
    let win = INTERP_SUPPORT_WINDOW;
    let mut out: Vec<[f64; 7]> = Vec::new();

    for (idx_0, t) in tracklets.iter().enumerate() {
        let assigned_id = (idx_0 + 1) as f64;
        let l = t.frames.len();
        if l < 2 * INTERP_MIN_SUPPORT {
            continue;
        }
        let fr = &t.frames;
        for g in 0..(l - 1) {
            let f0 = fr[g];
            let f1 = fr[g + 1];
            let span = f1 - f0;
            if span <= stride || span - 1 > max_gap {
                continue;
            }
            let c0 = t.confs[g];
            let c1 = t.confs[g + 1];
            if c0.min(c1) < INTERP_ENDPOINT_CONF {
                continue;
            }
            let b_lo = (g + 1).saturating_sub(win);
            let a_hi = (g + 1 + win).min(l);
            let min_f = f0 - 2 * stride * win as i64;
            let max_f = f1 + 2 * stride * win as i64;

            let before: Vec<usize> = (b_lo..=g).filter(|&i| fr[i] >= min_f).collect();
            let after: Vec<usize> = ((g + 1)..a_hi).filter(|&i| fr[i] <= max_f).collect();
            if before.len() < INTERP_MIN_SUPPORT || after.len() < INTERP_MIN_SUPPORT {
                continue;
            }
            let mean_b = before.iter().map(|&i| t.confs[i]).sum::<f64>() / before.len() as f64;
            let mean_a = after.iter().map(|&i| t.confs[i]).sum::<f64>() / after.len() as f64;
            if mean_b < INTERP_SUPPORT_CONF || mean_a < INTERP_SUPPORT_CONF {
                continue;
            }

            let b0 = t.boxes[g];
            let b1 = t.boxes[g + 1];
            let h0 = b0[3] - b0[1];
            let h1 = b1[3] - b1[1];
            if h0 <= 1.0 || h1 <= 1.0 || h0.max(h1) / h0.min(h1) > INTERP_MAX_HEIGHT_RATIO {
                continue;
            }
            let hm = 0.5 * (h0 + h1);

            let pb: Vec<[f64; 2]> = before
                .iter()
                .map(|&i| {
                    let b = t.boxes[i];
                    [0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])]
                })
                .collect();
            let pa: Vec<[f64; 2]> = after
                .iter()
                .map(|&i| {
                    let b = t.boxes[i];
                    [0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])]
                })
                .collect();
            let fb_v: Vec<i64> = before.iter().map(|&i| fr[i]).collect();
            let fa_v: Vec<i64> = after.iter().map(|&i| fr[i]).collect();

            let p0 = *pb.last().unwrap();
            let p1 = pa[0];
            let span_f = span as f64;
            let travel = (p1[0] - p0[0]).hypot(p1[1] - p0[1]) / hm;
            if travel > INTERP_TRAVEL_BASE + INTERP_TRAVEL_PER_FRAME * span_f {
                continue;
            }
            let v0 = side_velocity(&fb_v, &pb);
            let v1 = side_velocity(&fa_v, &pa);
            let half = 0.5 * span_f;
            let bidir = ((p0[0] + v0[0] * half) - (p1[0] - v1[0] * half))
                .hypot((p0[1] + v0[1] * half) - (p1[1] - v1[1] * half))
                / hm;
            if bidir > INTERP_MAX_BIDIR {
                continue;
            }

            let w0 = b0[2] - b0[0];
            let w1 = b1[2] - b1[0];
            let fill_conf = c0.min(c1) * INTERP_CONF_DECAY;
            let mut f = f0 + stride;
            while f < f1 {
                let s = (f - f0) as f64 / span_f;
                let cx = p0[0] + s * (p1[0] - p0[0]);
                let cy = p0[1] + s * (p1[1] - p0[1]);
                let w = w0 + s * (w1 - w0);
                let h = h0 + s * (h1 - h0);
                let mut x1 = cx - 0.5 * w;
                let mut y1 = cy - 0.5 * h;
                let mut x2 = cx + 0.5 * w;
                let mut y2 = cy + 0.5 * h;
                if let Some(fw) = frame_width {
                    let fwf = fw as f64;
                    x1 = x1.clamp(0.0, fwf);
                    x2 = x2.clamp(0.0, fwf);
                }
                if let Some(fh) = frame_height {
                    let fhf = fh as f64;
                    y1 = y1.clamp(0.0, fhf);
                    y2 = y2.clamp(0.0, fhf);
                }
                if (x2 - x1) >= 1.0
                    && (y2 - y1) >= 1.0
                    && x1.is_finite()
                    && y1.is_finite()
                    && x2.is_finite()
                    && y2.is_finite()
                {
                    out.push([f as f64, assigned_id, x1, y1, x2, y2, fill_conf]);
                }
                f += stride;
            }
        }
    }
    out
}

/// Exact match for `scipy.ndimage.gaussian_filter1d(x, sigma, mode="nearest", truncate=4.0)`.
fn gaussian_kernel_1d(sigma: f64) -> Vec<f64> {
    let radius = (4.0 * sigma + 0.5) as isize;
    if radius <= 0 || sigma <= 0.0 {
        return vec![1.0];
    }
    let sigma2 = sigma * sigma;
    let mut k = Vec::with_capacity((2 * radius + 1) as usize);
    let mut sum = 0.0_f64;
    for r in -radius..=radius {
        let rf = r as f64;
        let v = (-0.5 * (rf * rf) / sigma2).exp();
        k.push(v);
        sum += v;
    }
    for v in &mut k {
        *v /= sum;
    }
    k
}

fn gaussian_filter1d_nearest(x: &[f64], sigma: f64) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let k = gaussian_kernel_1d(sigma);
    let rad = (k.len() / 2) as isize;
    let mut out = vec![0.0_f64; n];
    for i in 0..n {
        let mut acc = 0.0_f64;
        for (ki, &kv) in k.iter().enumerate() {
            let idx = (i as isize + ki as isize - rad).clamp(0, (n - 1) as isize) as usize;
            acc += x[idx] * kv;
        }
        out[i] = acc;
    }
    out
}

fn smooth_tracks(out: &mut [[f64; 7]], fps: f64, frame_stride: i64, is_interp: &[bool]) {
    let n = out.len();
    let stride = frame_stride.max(1);
    let fps_eff = fps / stride as f64;
    if fps_eff < SMOOTH_MIN_FPS || n == 0 {
        return;
    }
    let sigma_lo = (SMOOTH_SIGMA_LO_S * fps_eff).max(0.55);
    let sigma_hi = (SMOOTH_SIGMA_HI_S * fps_eff).max(1.80);

    // lexsort by (track_id, frame_idx)
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        out[a][1]
            .total_cmp(&out[b][1])
            .then_with(|| out[a][0].total_cmp(&out[b][0]))
    });

    let mut srt: Vec<[f64; 7]> = order.iter().map(|&i| out[i]).collect();
    let interp_srt: Vec<bool> = order.iter().map(|&i| is_interp[i]).collect();
    let fr: Vec<i64> = srt.iter().map(|r| r[0].round_ties_even() as i64).collect();

    let mut seg_starts = vec![0usize];
    for i in 1..n {
        if srt[i][1] != srt[i - 1][1] || (fr[i] - fr[i - 1]) != stride {
            seg_starts.push(i);
        }
    }
    seg_starts.push(n);

    let mut sm: Vec<[f64; 4]> = srt.iter().map(|r| [r[2], r[3], r[4], r[5]]).collect();

    for w in seg_starts.windows(2) {
        let (s, e) = (w[0], w[1]);
        let l = e - s;
        if l < 5 {
            continue;
        }
        let mut s_lo = [[Vec::new(), Vec::new(), Vec::new(), Vec::new()]][0].clone();
        let mut s_hi = [[Vec::new(), Vec::new(), Vec::new(), Vec::new()]][0].clone();
        for col in 0..4 {
            let col_v: Vec<f64> = (s..e).map(|i| srt[i][2 + col]).collect();
            s_lo[col] = gaussian_filter1d_nearest(&col_v, sigma_lo);
            s_hi[col] = gaussian_filter1d_nearest(&col_v, sigma_hi);
        }

        let mut edge_v = vec![0.0_f64; l];
        let mut d_hl = vec![0.0_f64; l];
        for i in 0..l {
            let h_ref = (s_lo[3][i] - s_lo[1][i]).max(1.0);
            let mut max_grad = 0.0_f64;
            let mut max_diff = 0.0_f64;
            for col in 0..4 {
                let g = if i == 0 {
                    s_lo[col][1] - s_lo[col][0]
                } else if i == l - 1 {
                    s_lo[col][l - 1] - s_lo[col][l - 2]
                } else {
                    0.5 * (s_lo[col][i + 1] - s_lo[col][i - 1])
                };
                max_grad = max_grad.max(g.abs());
                max_diff = max_diff.max((s_hi[col][i] - s_lo[col][i]).abs());
            }
            edge_v[i] = (max_grad / h_ref) * fps_eff;
            d_hl[i] = max_diff / h_ref;
        }

        let edge_v_loc = gaussian_filter1d_nearest(&edge_v, sigma_lo);
        let d_hl_loc = gaussian_filter1d_nearest(&d_hl, sigma_lo);

        let mut w_hi = vec![0.0_f64; l];
        for i in 0..l {
            let w_v = 1.0 / (1.0 + (edge_v_loc[i] / SMOOTH_V_SCALE).powi(4));
            let w_d = 1.0 / (1.0 + (d_hl_loc[i] / SMOOTH_D_SCALE).powi(4));
            w_hi[i] = w_v * w_d;
        }

        let seg_interp = &interp_srt[s..e];
        if seg_interp.iter().any(|&v| v) {
            for i in 0..l {
                let seam = seg_interp[i]
                    || (i + 1 < l && seg_interp[i + 1])
                    || (i > 0 && seg_interp[i - 1]);
                if seam {
                    let w_seam = 0.50
                        / (1.0 + (edge_v_loc[i] / (1.3 * SMOOTH_V_SCALE)).powi(4))
                        / (1.0 + (d_hl_loc[i] / (1.5 * SMOOTH_D_SCALE)).powi(4));
                    if w_seam > w_hi[i] {
                        w_hi[i] = w_seam;
                    }
                }
            }
        }

        for i in 0..l {
            let wh = w_hi[i];
            for col in 0..4 {
                sm[s + i][col] = (1.0 - wh) * s_lo[col][i] + wh * s_hi[col][i];
            }
        }
    }

    for i in 0..n {
        let raw = [srt[i][2], srt[i][3], srt[i][4], srt[i][5]];
        let sbox = sm[i];
        let h = (raw[3] - raw[1]).max(1.0);
        let st_raw = [
            0.5 * (raw[0] + raw[2]),
            0.5 * (raw[1] + raw[3]),
            raw[2] - raw[0],
            raw[3] - raw[1],
        ];
        let st_sm = [
            0.5 * (sbox[0] + sbox[2]),
            0.5 * (sbox[1] + sbox[3]),
            sbox[2] - sbox[0],
            sbox[3] - sbox[1],
        ];
        let dev = (0..4)
            .map(|k| (st_sm[k] - st_raw[k]).abs())
            .fold(0.0_f64, f64::max)
            / h;
        let nb = if dev <= SMOOTH_GATE { sbox } else { raw };
        if nb.iter().all(|v| v.is_finite()) && (nb[2] - nb[0]) >= 1.0 && (nb[3] - nb[1]) >= 1.0 {
            srt[i][2] = nb[0];
            srt[i][3] = nb[1];
            srt[i][4] = nb[2];
            srt[i][5] = nb[3];
        }
    }

    for (pos, &orig_idx) in order.iter().enumerate() {
        out[orig_idx] = srt[pos];
    }
}

pub struct PostprocessOut {
    pub rows: Vec<[f64; 7]>,
    pub source_row_indices: Vec<i64>,
    pub unique_tracks_before: usize,
    pub unique_tracks_after: usize,
    pub interpolated_rows: usize,
    pub merges: usize,
    pub splits: usize,
}

/// Pure-Rust kinematic offline post-processing matching `trackflow.postprocess._postprocess_tracks_core`
/// when `embeddings=None` and `cmc_warps=None`.
pub fn postprocess_tracks_core(
    rows: &[[f64; 7]],
    class_ids: Option<&[i64]>,
    fps: f64,
    frame_width: Option<i32>,
    frame_height: Option<i32>,
    frame_stride: i32,
) -> PostprocessOut {
    let n = rows.len();
    if n == 0 {
        return PostprocessOut {
            rows: Vec::new(),
            source_row_indices: Vec::new(),
            unique_tracks_before: 0,
            unique_tracks_after: 0,
            interpolated_rows: 0,
            merges: 0,
            splits: 0,
        };
    }

    let stride = frame_stride.max(1) as i64;
    let frames: Vec<i64> = rows.iter().map(|r| r[0].round_ties_even() as i64).collect();
    let tids: Vec<i64> = rows.iter().map(|r| r[1].round_ties_even() as i64).collect();
    let boxes: Vec<[f64; 4]> = rows.iter().map(|r| [r[2], r[3], r[4], r[5]]).collect();
    let confs: Vec<f64> = rows.iter().map(|r| r[6]).collect();

    let mut flat_boxes = Vec::with_capacity(n * 4);
    for b in &boxes {
        flat_boxes.extend_from_slice(b);
    }

    // Stage 0: Per-frame overlaps
    let (max_ioa, max_iou, pair_overlaps) =
        compute_frame_overlaps_core(&frames, &tids, &flat_boxes);

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| tids[a].cmp(&tids[b]).then_with(|| frames[a].cmp(&frames[b])));
    let mut raw_tracks: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for idx in order {
        raw_tracks.entry(tids[idx]).or_default().push(idx);
    }
    let unique_before = raw_tracks.len();

    // Stage 1: Suspect-transition track splitting
    let mut crossing_swaps: Vec<(f64, usize, usize)> = Vec::new();
    let split_points = detect_split_points(
        &raw_tracks,
        &frames,
        &boxes,
        &max_ioa,
        &max_iou,
        &pair_overlaps,
        class_ids,
        stride,
        fps,
        &mut crossing_swaps,
    );
    let mut tracklets = build_tracklets(
        &raw_tracks,
        &split_points,
        &frames,
        &boxes,
        &confs,
        &max_ioa,
        class_ids,
    );
    let n_splits: usize = split_points.values().map(|v| v.len()).sum();

    // Rewire intact crossing pairs, highest gain first
    let tails: HashMap<usize, usize> = tracklets
        .iter()
        .enumerate()
        .map(|(ti, t)| (*t.row_indices.last().unwrap(), ti))
        .collect();
    let mut paired: HashSet<usize> = HashSet::new();
    crossing_swaps.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
    });
    for &(_, ra, rb) in &crossing_swaps {
        if paired.contains(&ra) || paired.contains(&rb) {
            continue;
        }
        let (Some(&ia), Some(&ib)) = (tails.get(&ra), tails.get(&rb)) else {
            continue;
        };
        if ia == ib {
            continue;
        }
        if tracklets[ia].class_id != tracklets[ib].class_id
            || tracklets[ia].next_sibling_idx < 0
            || tracklets[ib].next_sibling_idx < 0
        {
            continue;
        }
        let sib_a = tracklets[ia].next_sibling_idx;
        let sib_b = tracklets[ib].next_sibling_idx;
        tracklets[ia].next_sibling_idx = sib_b;
        tracklets[ib].next_sibling_idx = sib_a;
        tracklets[ia].next_sibling_bonus = 1.0;
        tracklets[ib].next_sibling_bonus = 1.0;
        tracklets[ia].next_sibling_soft = true;
        tracklets[ib].next_sibling_soft = true;
        paired.insert(ra);
        paired.insert(rb);
    }

    // Stage 2, Pass 1: Local repair
    let p1_gap = ((0.9 * fps).round_ties_even() as i64).max(2 * stride);
    let links_p1 = stitch_pass(&tracklets, fps, p1_gap, 0.54, true, 0.06, 0.22);
    tracklets = merge_chains(tracklets, &links_p1, &frames, &boxes, &confs, &max_ioa);

    // Stage 2, Pass 2: Global long-range stitching
    let long_gap = ((3.2 * fps).round_ties_even() as i64).max(4 * stride);
    let links_p2 = stitch_pass(&tracklets, fps, long_gap, 0.54, false, 0.09, 0.22);
    if !links_p2.is_empty() {
        tracklets = merge_chains(tracklets, &links_p2, &frames, &boxes, &confs, &max_ioa);
    }

    // Reconstruct output rows with contiguous 1-based track IDs
    tracklets.sort_by_key(|t| (t.start_frame, t.raw_id, t.part_id));
    let mut out: Vec<[f64; 7]> = rows.to_vec();
    for (idx0, t) in tracklets.iter().enumerate() {
        let assigned = (idx0 + 1) as f64;
        for &ri in &t.row_indices {
            out[ri][1] = assigned;
        }
    }
    let mut src_idx: Vec<i64> = (0..n as i64).collect();

    // Stage 3: Strictly gated short-gap interpolation
    let interp_rows = gated_interpolate(&tracklets, fps, stride, frame_width, frame_height);
    let n_interp = interp_rows.len();
    let mut is_interp = vec![false; n];
    if n_interp > 0 {
        out.extend_from_slice(&interp_rows);
        is_interp.resize(n + n_interp, true);
        src_idx.resize(n + n_interp, -1);
    }

    // Stage 4: Adaptive two-scale Gaussian smoothing
    smooth_tracks(&mut out, fps, stride, &is_interp);

    // Final sort by (frame_idx, track_id)
    let mut out_order: Vec<usize> = (0..out.len()).collect();
    out_order.sort_by(|&a, &b| {
        out[a][0]
            .total_cmp(&out[b][0])
            .then_with(|| out[a][1].total_cmp(&out[b][1]))
    });
    let sorted_rows: Vec<[f64; 7]> = out_order.iter().map(|&i| out[i]).collect();
    let sorted_src: Vec<i64> = out_order.iter().map(|&i| src_idx[i]).collect();

    let raw_merges: usize = tracklets
        .iter()
        .map(|t| {
            let distinct: HashSet<i64> = t.row_indices.iter().map(|&ri| tids[ri]).collect();
            distinct.len().saturating_sub(1)
        })
        .sum();

    PostprocessOut {
        rows: sorted_rows,
        source_row_indices: sorted_src,
        unique_tracks_before: unique_before,
        unique_tracks_after: tracklets.len(),
        interpolated_rows: n_interp,
        merges: raw_merges,
        splits: n_splits,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn linear_rows(
        tid: i64,
        frames: &[i64],
        x0: f64,
        y0: f64,
        vx: f64,
        vy: f64,
    ) -> Vec<[f64; 7]> {
        frames
            .iter()
            .map(|&f| {
                let cx = x0 + vx * f as f64;
                let cy = y0 + vy * f as f64;
                [
                    f as f64,
                    tid as f64,
                    cx - 20.0,
                    cy - 50.0,
                    cx + 20.0,
                    cy + 50.0,
                    0.85,
                ]
            })
            .collect()
    }

    #[test]
    fn postprocess_core_stitches_and_interpolates() {
        let mut rows = linear_rows(1, &(0..15).collect::<Vec<_>>(), 40.0, 180.0, 5.0, 0.0);
        rows.extend(linear_rows(2, &(25..40).collect::<Vec<_>>(), 40.0, 180.0, 5.0, 0.0));
        let res = postprocess_tracks_core(&rows, None, 30.0, Some(640), Some(480), 1);
        assert_eq!(res.unique_tracks_before, 2);
        assert_eq!(res.unique_tracks_after, 1);
        assert_eq!(res.merges, 1);
        assert_eq!(res.interpolated_rows, 10);
    }

    #[test]
    fn postprocess_core_repairs_crossing_swap() {
        let mut rows = Vec::new();
        for f in 0..51 {
            let xa = 40.0 + 6.0 * f as f64;
            let xb = 340.0 - 6.0 * f as f64;
            let (ta, tb) = if f < 25 { (1.0, 2.0) } else { (2.0, 1.0) };
            rows.push([f as f64, ta, xa - 20.0, 100.0, xa + 20.0, 200.0, 0.9]);
            rows.push([f as f64, tb, xb - 20.0, 100.0, xb + 20.0, 200.0, 0.9]);
        }
        let res = postprocess_tracks_core(&rows, None, 30.0, Some(640), Some(480), 1);
        let f0: Vec<_> = res.rows.iter().filter(|r| (r[0] - 0.0).abs() < 1e-6).collect();
        let left_tid = f0
            .iter()
            .min_by(|a, b| a[2].total_cmp(&b[2]))
            .unwrap()[1];
        let f50 = res
            .rows
            .iter()
            .find(|r| (r[0] - 50.0).abs() < 1e-6 && (r[1] - left_tid).abs() < 1e-6)
            .unwrap();
        assert!(0.5 * (f50[2] + f50[4]) > 300.0);
    }
}
