/**
 * Trackflow Rust-WASM tracker & offline post-processing bridge.
 *
 * Loads `trackflow_core.wasm` — compiled directly from `rust/src/{byte_core,nl_core,postproc_core}.rs`,
 * the exact same Rust core that backs `trackflow._native` in Python. Works in both browsers
 * (`fetch` / `WebAssembly.instantiateStreaming`) and Node.js (`fs.readFileSync`) with zero bundler.
 *
 * Detections: { box: { xmin, ymin, xmax, ymax }, score, label, classId }
 */

let wasmPromise = null;
let wasmExports = null;

/**
 * Load and instantiate `trackflow_core.wasm` once (browser or Node.js).
 * @param {string|URL|BufferSource} [source]
 */
export async function initWasmCore(source) {
  if (wasmExports) return wasmExports;
  if (!wasmPromise) {
    wasmPromise = (async () => {
      const wasmUrl = source ?? new URL('./trackflow_core.wasm', import.meta.url);
      let instance;
      if (wasmUrl instanceof ArrayBuffer || ArrayBuffer.isView(wasmUrl)) {
        ({ instance } = await WebAssembly.instantiate(wasmUrl, {}));
      } else if (typeof process !== 'undefined' && process.versions?.node && (wasmUrl instanceof URL ? wasmUrl.protocol === 'file:' : !String(wasmUrl).startsWith('http'))) {
        const fs = await import('node:fs');
        const bytes = fs.readFileSync(wasmUrl);
        ({ instance } = await WebAssembly.instantiate(bytes, {}));
      } else {
        const resp = await fetch(wasmUrl);
        if (!resp.ok) throw new Error(`Failed to load trackflow_core.wasm: HTTP ${resp.status}`);
        if (typeof WebAssembly.instantiateStreaming === 'function') {
          try {
            ({ instance } = await WebAssembly.instantiateStreaming(resp.clone(), {}));
          } catch {
            const bytes = await resp.arrayBuffer();
            ({ instance } = await WebAssembly.instantiate(bytes, {}));
          }
        } else {
          const bytes = await resp.arrayBuffer();
          ({ instance } = await WebAssembly.instantiate(bytes, {}));
        }
      }
      wasmExports = instance.exports;
      return wasmExports;
    })();
  }
  return wasmPromise;
}

function requireWasm() {
  if (!wasmExports) {
    throw new Error('Trackflow WASM core is not initialized. Call `await initWasmCore()` first.');
  }
  return wasmExports;
}

/**
 * Buffered-IoU scale for the time between processed frames (same rule as
 * `iou_buffer_for_interval` in tracker.py): 0 up to 0.1 s, 0.3 at 0.3 s, capped at 0.5.
 */
export function iouBufferForInterval(dtSec) {
  return Math.min(0.5, Math.max(0, 1.5 * (dtSec - 0.1)));
}

function packDetectionsIntoWasm(wasm, dets, classLabels) {
  const n = dets.length;
  if (n === 0) return { ptr: 0, len: 0 };
  const len = n * 6;
  const ptr = wasm.wasm_alloc_f64(len);
  const view = new Float64Array(wasm.memory.buffer, ptr, len);
  for (let i = 0; i < n; i++) {
    const d = dets[i];
    const cid = Number.isFinite(d.classId) ? d.classId : 0;
    if (d.label != null) classLabels.set(cid, String(d.label));
    const b = i * 6;
    view[b] = d.box.xmin;
    view[b + 1] = d.box.ymin;
    view[b + 2] = d.box.xmax;
    view[b + 3] = d.box.ymax;
    view[b + 4] = d.score;
    view[b + 5] = cid;
  }
  return { ptr, len };
}

function unpackTracksFromWasm(wasm, outPtr, count, classLabels) {
  if (!count || !outPtr) return [];
  const view = new Float64Array(wasm.memory.buffer, outPtr, count * 10);
  const tracks = new Array(count);
  for (let i = 0; i < count; i++) {
    const b = i * 10;
    const classId = Math.round(view[b + 6]);
    const flags = Math.round(view[b + 9]);
    tracks[i] = {
      id: Math.round(view[b]),
      box: {
        xmin: view[b + 1],
        ymin: view[b + 2],
        xmax: view[b + 3],
        ymax: view[b + 4],
      },
      score: view[b + 5],
      classId,
      label: classLabels.get(classId) ?? (classId === 0 ? 'person' : String(classId)),
      age: Math.round(view[b + 7]),
      hits: Math.round(view[b + 8]),
      recovered: Boolean(flags & 1),
      coasting: Boolean(flags & 2),
    };
  }
  return tracks;
}

/** Rust-WASM ByteTracker (identical math & IDs to Python `trackflow.ByteTracker`). */
export class ByteTracker {
  constructor({
    highThresh = 0.5,
    lowThresh = 0.15,
    newTrackThresh = 0.55,
    matchThresh = 0.8,
    secondMatchThresh = 0.5,
    unconfirmedMatchThresh = 0.7,
    trackBuffer = 30,
    spawnOverlapThresh = 0.8,
    duplicateIou = 0.85,
    iouBuffer = 0,
  } = {}) {
    const wasm = requireWasm();
    this._wasm = wasm;
    this._highThresh = highThresh;
    this._lowThresh = lowThresh;
    this._newTrackThresh = newTrackThresh;
    this._iouBuffer = iouBuffer;
    this._classLabels = new Map([[0, 'person']]);
    this._ptr = wasm.byte_new(
      highThresh,
      lowThresh,
      newTrackThresh,
      matchThresh,
      secondMatchThresh,
      unconfirmedMatchThresh,
      trackBuffer,
      spawnOverlapThresh,
      duplicateIou,
      iouBuffer,
    );
  }

  get highThresh() { return this._highThresh; }
  set highThresh(v) { this._highThresh = v; this._syncThresholds(); }
  get lowThresh() { return this._lowThresh; }
  set lowThresh(v) { this._lowThresh = v; this._syncThresholds(); }
  get newTrackThresh() { return this._newTrackThresh; }
  set newTrackThresh(v) { this._newTrackThresh = v; this._syncThresholds(); }
  get iouBuffer() { return this._iouBuffer; }
  set iouBuffer(v) {
    this._iouBuffer = v;
    if (this._ptr) this._wasm.byte_set_iou_buffer(this._ptr, v);
  }

  _syncThresholds() {
    if (this._ptr) {
      this._wasm.byte_set_thresholds(this._ptr, this._highThresh, this._lowThresh, this._newTrackThresh);
    }
  }

  reset() {
    if (this._ptr) this._wasm.byte_reset(this._ptr);
  }

  dispose() {
    if (this._ptr) {
      this._wasm.byte_free(this._ptr);
      this._ptr = 0;
    }
  }

  get uniqueCount() {
    return this._ptr ? this._wasm.byte_unique_count(this._ptr) : 0;
  }

  update(detections) {
    const { ptr, len } = packDetectionsIntoWasm(this._wasm, detections, this._classLabels);
    try {
      const n = this._wasm.byte_update(this._ptr, ptr, detections.length);
      const outPtr = this._wasm.byte_out_ptr(this._ptr);
      return unpackTracksFromWasm(this._wasm, outPtr, n, this._classLabels);
    } finally {
      if (ptr) this._wasm.wasm_free_f64(ptr, len);
    }
  }

  coastingTracks(maxFrames = 3) {
    const n = this._wasm.byte_coasting(this._ptr, maxFrames);
    const outPtr = this._wasm.byte_out_ptr(this._ptr);
    return unpackTracksFromWasm(this._wasm, outPtr, n, this._classLabels);
  }
}

/** Rust-WASM NonLinearTracker (`nltrack`, identical math & IDs to Python `trackflow.NonLinearTracker`). */
export class NonLinearTracker {
  constructor({
    highThresh = 0.5,
    lowThresh = 0.15,
    newTrackThresh = 0.55,
    trackBuffer = 60,
    iouBuffer = 0,
  } = {}) {
    const wasm = requireWasm();
    this._wasm = wasm;
    this._highThresh = highThresh;
    this._lowThresh = lowThresh;
    this._newTrackThresh = newTrackThresh;
    this._iouBuffer = iouBuffer;
    this._classLabels = new Map([[0, 'person']]);
    this._ptr = wasm.nl_new(highThresh, lowThresh, newTrackThresh, trackBuffer, iouBuffer);
  }

  get highThresh() { return this._highThresh; }
  set highThresh(v) { this._highThresh = v; this._syncThresholds(); }
  get lowThresh() { return this._lowThresh; }
  set lowThresh(v) { this._lowThresh = v; this._syncThresholds(); }
  get newTrackThresh() { return this._newTrackThresh; }
  set newTrackThresh(v) { this._newTrackThresh = v; this._syncThresholds(); }
  get iouBuffer() { return this._iouBuffer; }
  set iouBuffer(v) {
    this._iouBuffer = v;
    if (this._ptr) this._wasm.nl_set_iou_buffer(this._ptr, v);
  }

  _syncThresholds() {
    if (this._ptr) {
      this._wasm.nl_set_thresholds(this._ptr, this._highThresh, this._lowThresh, this._newTrackThresh);
    }
  }

  reset() {
    if (this._ptr) this._wasm.nl_reset(this._ptr);
  }

  dispose() {
    if (this._ptr) {
      this._wasm.nl_free(this._ptr);
      this._ptr = 0;
    }
  }

  get uniqueCount() {
    return this._ptr ? this._wasm.nl_unique_count(this._ptr) : 0;
  }

  update(detections) {
    const { ptr, len } = packDetectionsIntoWasm(this._wasm, detections, this._classLabels);
    try {
      const n = this._wasm.nl_update(this._ptr, ptr, detections.length);
      const outPtr = this._wasm.nl_out_ptr(this._ptr);
      return unpackTracksFromWasm(this._wasm, outPtr, n, this._classLabels);
    } finally {
      if (ptr) this._wasm.wasm_free_f64(ptr, len);
    }
  }

  coastingTracks(maxFrames = 3) {
    const n = this._wasm.nl_coasting(this._ptr, maxFrames);
    const outPtr = this._wasm.nl_out_ptr(this._ptr);
    return unpackTracksFromWasm(this._wasm, outPtr, n, this._classLabels);
  }
}

/**
 * Run Trackflow's Rust-WASM offline post-processing pass (suspect-transition splitting,
 * global tracklet stitching, gated short-gap interpolation, and adaptive Gaussian smoothing).
 *
 * Mirrors `trackflow.postprocess.postprocess_tracks_array` / `postprocess_records` (kinematic mode).
 */
export function postprocessTracksArray(
  rows,
  {
    classIds = null,
    fps = 30.0,
    frameWidth = 0,
    frameHeight = 0,
    frameStride = 1,
  } = {},
) {
  const wasm = requireWasm();
  const n = rows.length;
  if (n === 0) {
    return {
      rows: [],
      sourceRowIndices: [],
      uniqueTracksBefore: 0,
      uniqueTracksAfter: 0,
      interpolatedRows: 0,
      merges: 0,
      splits: 0,
    };
  }
  const rowsLen = n * 7;
  const rowsPtr = wasm.wasm_alloc_f64(rowsLen);
  const cidPtr = classIds ? wasm.wasm_alloc_i32(n) : 0;
  let handle = 0;
  try {
    const rView = new Float64Array(wasm.memory.buffer, rowsPtr, rowsLen);
    for (let i = 0; i < n; i++) {
      const r = rows[i];
      const b = i * 7;
      rView[b] = r[0];
      rView[b + 1] = r[1];
      rView[b + 2] = r[2];
      rView[b + 3] = r[3];
      rView[b + 4] = r[4];
      rView[b + 5] = r[5];
      rView[b + 6] = r[6];
    }
    if (classIds && cidPtr) {
      const cView = new Int32Array(wasm.memory.buffer, cidPtr, n);
      for (let i = 0; i < n; i++) cView[i] = classIds[i];
    }

    handle = wasm.postprocess_run(
      rowsPtr,
      cidPtr,
      n,
      fps,
      frameWidth || 0,
      frameHeight || 0,
      frameStride || 1,
    );
    const statsPtr = wasm.postprocess_stats_ptr(handle);
    const stats = new Int32Array(wasm.memory.buffer, statsPtr, 6);
    const outLen = stats[0];
    const uniqueTracksBefore = stats[1];
    const uniqueTracksAfter = stats[2];
    const interpolatedRows = stats[3];
    const merges = stats[4];
    const splits = stats[5];

    const outRows = new Array(outLen);
    const sourceRowIndices = new Array(outLen);
    if (outLen > 0) {
      const outPtr = wasm.postprocess_rows_ptr(handle);
      const oView = new Float64Array(wasm.memory.buffer, outPtr, outLen * 8);
      for (let i = 0; i < outLen; i++) {
        const b = i * 8;
        outRows[i] = [
          oView[b],
          oView[b + 1],
          oView[b + 2],
          oView[b + 3],
          oView[b + 4],
          oView[b + 5],
          oView[b + 6],
        ];
        sourceRowIndices[i] = Math.round(oView[b + 7]);
      }
    }
    return {
      rows: outRows,
      sourceRowIndices,
      uniqueTracksBefore,
      uniqueTracksAfter,
      interpolatedRows,
      merges,
      splits,
    };
  } finally {
    if (handle) wasm.postprocess_free(handle);
    if (rowsPtr) wasm.wasm_free_f64(rowsPtr, rowsLen);
    if (cidPtr) wasm.wasm_free_i32(cidPtr, n);
  }
}

/**
 * Post-process a list of studio track observation records (matching Trackflow's schema).
 */
export function postprocessRecords(
  records,
  { fps = 30.0, frameWidth = 0, frameHeight = 0, frameStride = 1 } = {},
) {
  const t0 = performance.now();
  if (!records || records.length === 0) {
    return {
      records: [],
      uniqueTracksBefore: 0,
      uniqueTracksAfter: 0,
      interpolatedRows: 0,
      merges: 0,
      splits: 0,
      elapsedMs: 0,
    };
  }

  const rows = records.map(r => [r.frame_idx, r.track_id, r.x1, r.y1, r.x2, r.y2, r.confidence]);
  const classIds = records.map(r => r.class_id ?? 0);
  const classNameById = new Map();
  for (const r of records) {
    const cid = r.class_id ?? 0;
    if (!classNameById.has(cid)) classNameById.set(cid, String(r.class_name ?? 'object'));
  }

  const core = postprocessTracksArray(rows, { classIds, fps, frameWidth, frameHeight, frameStride });

  const tidClass = new Map();
  for (let i = 0; i < core.rows.length; i++) {
    const tid = Math.round(core.rows[i][1]);
    const si = core.sourceRowIndices[i];
    if (si >= 0 && !tidClass.has(tid)) {
      const orig = records[si];
      tidClass.set(tid, [orig.class_id ?? 0, String(orig.class_name ?? 'object')]);
    }
  }

  const fpsSafe = Math.max(Number(fps) || 30.0, 1e-6);
  const stride = Math.max(1, Math.round(frameStride));
  const firstFrameByTid = new Map();
  const hitsByTid = new Map();
  const defaultCls = [0, classNameById.get(0) ?? 'object'];
  const outRecords = new Array(core.rows.length);

  for (let i = 0; i < core.rows.length; i++) {
    const [fRaw, tidRaw, x1, y1, x2, y2, conf] = core.rows[i];
    const fIdx = Math.round(fRaw);
    const tid = Math.round(tidRaw);
    const si = core.sourceRowIndices[i];

    let firstF = firstFrameByTid.get(tid);
    if (firstF === undefined) {
      firstF = fIdx;
      firstFrameByTid.set(tid, firstF);
    }
    const age = Math.max(1, Math.floor((fIdx - firstF) / stride) + 1);

    let cid, cname, ts, recovered, hits;
    if (si >= 0) {
      hits = (hitsByTid.get(tid) ?? 0) + 1;
      hitsByTid.set(tid, hits);
      const orig = records[si];
      cid = orig.class_id ?? 0;
      cname = String(orig.class_name ?? 'object');
      ts = Number(Number(orig.timestamp_s).toFixed(4));
      recovered = Boolean(orig.recovered);
    } else {
      hits = hitsByTid.get(tid) ?? 1;
      hitsByTid.set(tid, hits);
      [cid, cname] = tidClass.get(tid) ?? defaultCls;
      ts = Number((fIdx / fpsSafe).toFixed(4));
      recovered = false;
    }

    const w = Math.max(0, x2 - x1);
    const h = Math.max(0, y2 - y1);
    outRecords[i] = {
      frame_idx: fIdx,
      timestamp_s: ts,
      track_id: tid,
      class_id: cid,
      class_name: cname,
      confidence: Number(conf.toFixed(4)),
      x1: Number(x1.toFixed(2)),
      y1: Number(y1.toFixed(2)),
      x2: Number(x2.toFixed(2)),
      y2: Number(y2.toFixed(2)),
      width: Number(w.toFixed(2)),
      height: Number(h.toFixed(2)),
      age,
      hits,
      recovered,
      interpolated: si < 0,
    };
  }

  return {
    records: outRecords,
    uniqueTracksBefore: core.uniqueTracksBefore,
    uniqueTracksAfter: core.uniqueTracksAfter,
    interpolatedRows: core.interpolatedRows,
    merges: core.merges,
    splits: core.splits,
    elapsedMs: performance.now() - t0,
  };
}
