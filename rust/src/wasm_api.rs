//! Zero-dependency WebAssembly C-ABI exports for Trackflow's shared Rust core.
//!
//! Compiled via `cargo build --release --target wasm32-unknown-unknown --features wasm`.
//! Exposes `ByteTracker`, `NonLinearTracker` (`nltrack`), and offline `postprocess` directly
//! over WASM linear memory using flat `f64`/`i32` buffers (no bundler or external CLI required).

use crate::byte_core::ByteBotCore;
use crate::core_types::{DetIn, TrackOut};
use crate::nl_core::NonLinearCore;
use crate::postproc_core::postprocess_tracks_core;

// ============================================================================
// Linear-memory buffer allocation helpers
// ============================================================================

#[no_mangle]
pub extern "C" fn wasm_alloc_f64(len: usize) -> *mut f64 {
    if len == 0 {
        return std::ptr::null_mut();
    }
    let mut buf = Vec::<f64>::with_capacity(len);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

#[no_mangle]
pub unsafe extern "C" fn wasm_free_f64(ptr: *mut f64, len: usize) {
    if !ptr.is_null() && len > 0 {
        drop(Vec::from_raw_parts(ptr, 0, len));
    }
}

#[no_mangle]
pub extern "C" fn wasm_alloc_i32(len: usize) -> *mut i32 {
    if len == 0 {
        return std::ptr::null_mut();
    }
    let mut buf = Vec::<i32>::with_capacity(len);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

#[no_mangle]
pub unsafe extern "C" fn wasm_free_i32(ptr: *mut i32, len: usize) {
    if !ptr.is_null() && len > 0 {
        drop(Vec::from_raw_parts(ptr, 0, len));
    }
}

// ============================================================================
// Shared detection unpacking & track packing (6 f64/det -> 10 f64/track)
// ============================================================================

unsafe fn unpack_dets(ptr: *const f64, n_dets: usize) -> Vec<DetIn> {
    if ptr.is_null() || n_dets == 0 {
        return Vec::new();
    }
    let slice = std::slice::from_raw_parts(ptr, n_dets * 6);
    let mut out = Vec::with_capacity(n_dets);
    for i in 0..n_dets {
        let b = i * 6;
        out.push(DetIn {
            bbox: [slice[b], slice[b + 1], slice[b + 2], slice[b + 3]],
            confidence: slice[b + 4],
            class_id: slice[b + 5] as i64,
            class_name: String::new(),
            embedding: None,
        });
    }
    out
}

fn pack_tracks(tracks: &[TrackOut], buf: &mut Vec<f64>) -> usize {
    buf.clear();
    buf.reserve(tracks.len() * 10);
    for t in tracks {
        let flags = (if t.recovered { 1 } else { 0 }) | (if t.coasting { 2 } else { 0 });
        buf.push(t.track_id as f64);
        buf.push(t.bbox[0]);
        buf.push(t.bbox[1]);
        buf.push(t.bbox[2]);
        buf.push(t.bbox[3]);
        buf.push(t.confidence);
        buf.push(t.class_id as f64);
        buf.push(t.age as f64);
        buf.push(t.hits as f64);
        buf.push(flags as f64);
    }
    tracks.len()
}

// ============================================================================
// ByteTracker WASM handle
// ============================================================================

pub struct ByteHandle {
    core: ByteBotCore,
    iou_buffer: f64,
    out_buf: Vec<f64>,
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn byte_new(
    high_thresh: f64,
    low_thresh: f64,
    new_track_thresh: f64,
    match_thresh: f64,
    second_match_thresh: f64,
    unconfirmed_match_thresh: f64,
    track_buffer: i32,
    spawn_overlap_thresh: f64,
    duplicate_iou: f64,
    iou_buffer: f64,
) -> *mut ByteHandle {
    let handle = ByteHandle {
        core: ByteBotCore::new(
            false,
            high_thresh,
            low_thresh,
            new_track_thresh,
            match_thresh,
            second_match_thresh,
            unconfirmed_match_thresh,
            track_buffer as i64,
            spawn_overlap_thresh,
            duplicate_iou,
            0.5,
            0.25,
        ),
        iou_buffer,
        out_buf: Vec::with_capacity(256),
    };
    Box::into_raw(Box::new(handle))
}

#[no_mangle]
pub unsafe extern "C" fn byte_free(ptr: *mut ByteHandle) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn byte_reset(ptr: *mut ByteHandle) {
    if let Some(h) = ptr.as_mut() {
        h.core.reset();
        h.out_buf.clear();
    }
}

#[no_mangle]
pub unsafe extern "C" fn byte_set_thresholds(
    ptr: *mut ByteHandle,
    high: f64,
    low: f64,
    new_track: f64,
) {
    if let Some(h) = ptr.as_mut() {
        h.core.set_thresholds(high, low, new_track);
    }
}

#[no_mangle]
pub unsafe extern "C" fn byte_set_iou_buffer(ptr: *mut ByteHandle, iou_buffer: f64) {
    if let Some(h) = ptr.as_mut() {
        h.iou_buffer = iou_buffer;
    }
}

#[no_mangle]
pub unsafe extern "C" fn byte_unique_count(ptr: *const ByteHandle) -> i32 {
    ptr.as_ref().map_or(0, |h| h.core.unique_count() as i32)
}

#[no_mangle]
pub unsafe extern "C" fn byte_update(
    ptr: *mut ByteHandle,
    dets_ptr: *const f64,
    n_dets: usize,
) -> usize {
    let Some(h) = ptr.as_mut() else {
        return 0;
    };
    let dets = unpack_dets(dets_ptr, n_dets);
    let (tracks, _) = h.core.update(&dets, h.iou_buffer, None);
    pack_tracks(&tracks, &mut h.out_buf)
}

#[no_mangle]
pub unsafe extern "C" fn byte_coasting(ptr: *mut ByteHandle, max_frames: i32) -> usize {
    let Some(h) = ptr.as_mut() else {
        return 0;
    };
    let tracks = h.core.coasting_tracks(max_frames as i64);
    pack_tracks(&tracks, &mut h.out_buf)
}

#[no_mangle]
pub unsafe extern "C" fn byte_out_ptr(ptr: *const ByteHandle) -> *const f64 {
    ptr.as_ref()
        .map_or(std::ptr::null(), |h| h.out_buf.as_ptr())
}

// ============================================================================
// NonLinearTracker (`nltrack`) WASM handle
// ============================================================================

pub struct NlHandle {
    core: NonLinearCore,
    out_buf: Vec<f64>,
}

#[no_mangle]
pub extern "C" fn nl_new(
    high_thresh: f64,
    low_thresh: f64,
    new_track_thresh: f64,
    track_buffer: i32,
    iou_buffer: f64,
) -> *mut NlHandle {
    let handle = NlHandle {
        core: NonLinearCore::with_defaults(
            high_thresh,
            low_thresh,
            new_track_thresh,
            track_buffer as i64,
            iou_buffer,
        ),
        out_buf: Vec::with_capacity(256),
    };
    Box::into_raw(Box::new(handle))
}

#[no_mangle]
pub unsafe extern "C" fn nl_free(ptr: *mut NlHandle) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn nl_reset(ptr: *mut NlHandle) {
    if let Some(h) = ptr.as_mut() {
        h.core.reset();
        h.out_buf.clear();
    }
}

#[no_mangle]
pub unsafe extern "C" fn nl_set_thresholds(
    ptr: *mut NlHandle,
    high: f64,
    low: f64,
    new_track: f64,
) {
    if let Some(h) = ptr.as_mut() {
        h.core.set_thresholds(high, low, new_track);
    }
}

#[no_mangle]
pub unsafe extern "C" fn nl_set_iou_buffer(ptr: *mut NlHandle, iou_buffer: f64) {
    if let Some(h) = ptr.as_mut() {
        h.core.iou_buffer = iou_buffer;
    }
}

#[no_mangle]
pub unsafe extern "C" fn nl_unique_count(ptr: *const NlHandle) -> i32 {
    ptr.as_ref().map_or(0, |h| h.core.unique_count() as i32)
}

#[no_mangle]
pub unsafe extern "C" fn nl_update(
    ptr: *mut NlHandle,
    dets_ptr: *const f64,
    n_dets: usize,
) -> usize {
    let Some(h) = ptr.as_mut() else {
        return 0;
    };
    let dets = unpack_dets(dets_ptr, n_dets);
    let (tracks, _) = h.core.update(&dets, None, None);
    pack_tracks(&tracks, &mut h.out_buf)
}

#[no_mangle]
pub unsafe extern "C" fn nl_coasting(ptr: *mut NlHandle, max_frames: i32) -> usize {
    let Some(h) = ptr.as_mut() else {
        return 0;
    };
    let tracks = h.core.coasting_tracks(max_frames as i64);
    pack_tracks(&tracks, &mut h.out_buf)
}

#[no_mangle]
pub unsafe extern "C" fn nl_out_ptr(ptr: *const NlHandle) -> *const f64 {
    ptr.as_ref()
        .map_or(std::ptr::null(), |h| h.out_buf.as_ptr())
}

// ============================================================================
// Offline Post-Processing WASM handle
// ============================================================================

pub struct PostprocHandle {
    /// `[out_len, unique_before, unique_after, interpolated_rows, merges, splits]`
    stats: [i32; 6],
    /// Flat `[frame_idx, track_id, x1, y1, x2, y2, conf, source_row_idx]` per output row
    rows_buf: Vec<f64>,
}

#[no_mangle]
pub unsafe extern "C" fn postprocess_run(
    rows_ptr: *const f64,
    class_ids_ptr: *const i32,
    n_rows: usize,
    fps: f64,
    frame_width: i32,
    frame_height: i32,
    frame_stride: i32,
) -> *mut PostprocHandle {
    let mut rows: Vec<[f64; 7]> = Vec::with_capacity(n_rows);
    if !rows_ptr.is_null() && n_rows > 0 {
        let slice = std::slice::from_raw_parts(rows_ptr, n_rows * 7);
        for i in 0..n_rows {
            let b = i * 7;
            rows.push([
                slice[b],
                slice[b + 1],
                slice[b + 2],
                slice[b + 3],
                slice[b + 4],
                slice[b + 5],
                slice[b + 6],
            ]);
        }
    }
    let class_ids: Option<Vec<i64>> = if !class_ids_ptr.is_null() && n_rows > 0 {
        let cs = std::slice::from_raw_parts(class_ids_ptr, n_rows);
        Some(cs.iter().map(|&c| c as i64).collect())
    } else {
        None
    };

    let fw = if frame_width > 0 { Some(frame_width) } else { None };
    let fh = if frame_height > 0 { Some(frame_height) } else { None };

    let res = postprocess_tracks_core(&rows, class_ids.as_deref(), fps, fw, fh, frame_stride);
    let out_len = res.rows.len();
    let mut rows_buf = Vec::with_capacity(out_len * 8);
    for (r, &si) in res.rows.iter().zip(res.source_row_indices.iter()) {
        rows_buf.extend_from_slice(r);
        rows_buf.push(si as f64);
    }

    let handle = PostprocHandle {
        stats: [
            out_len as i32,
            res.unique_tracks_before as i32,
            res.unique_tracks_after as i32,
            res.interpolated_rows as i32,
            res.merges as i32,
            res.splits as i32,
        ],
        rows_buf,
    };
    Box::into_raw(Box::new(handle))
}

#[no_mangle]
pub unsafe extern "C" fn postprocess_stats_ptr(ptr: *const PostprocHandle) -> *const i32 {
    ptr.as_ref().map_or(std::ptr::null(), |h| h.stats.as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn postprocess_rows_ptr(ptr: *const PostprocHandle) -> *const f64 {
    ptr.as_ref()
        .map_or(std::ptr::null(), |h| h.rows_buf.as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn postprocess_free(ptr: *mut PostprocHandle) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}
