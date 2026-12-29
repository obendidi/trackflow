import { AutoModelForObjectDetection, Tensor, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
import { inputSizeFor, letterboxPlacement, postprocessDetr, preprocessRGBA, scoringModeFor, unletterbox } from './detector.js';
import { CanvasVideoRecorder, downloadBlob, downloadText, formatCsv, formatJsonl, formatMot } from './export.js';
import { CountingLine, LineCounter } from './lines.js';
import { drawPrivacyBackdrop, drawStickFigure } from './privacy.js';
import { ByteTracker, NonLinearTracker, initWasmCore, iouBufferForInterval, postprocessRecords } from './tracker.js';

env.allowLocalModels = false;

const PALETTE = ['#34d399', '#38bdf8', '#a78bfa', '#fbbf24', '#f472b6', '#60a5fa', '#4ade80', '#fb7185'];
const DETECT_THRESHOLD = 0.15;
const COAST_FRAMES = 3;

const MODEL_CONFIG = {
  'onnx-community/rfdetr_nano-ONNX': {
    revision: 'eae21cee0687a91bcf9fa071605c48d7705d2d91',
    webgpuDtype: 'fp32',
    wasmDtype: 'q8',
    normalize: true,
    meta: '384×384 · Apache-2.0 · Fast on WebGPU.',
  },
  'obendidi/dfine-s-person-ONNX': {
    revision: '38fcc5826b3dc72e713dc8b0c1645b18589989ee',
    webgpuDtype: 'fp32',
    wasmDtype: 'int8',
    personOnly: true,
    meta: '960×640 · Apache-2.0 · Person-only crowd detector.',
  },
  'obendidi/dfine-s-crowd-ONNX': {
    revision: '985ea6c2c3aa403232e847c949d2e9992b6ee6ba',
    webgpuDtype: 'fp32',
    wasmDtype: 'int8',
    personOnly: true,
    meta: '960×640 · Apache-2.0 · Dense crowds & spectators.',
  },
  'onnx-community/dfine_n_coco-ONNX': {
    revision: '380d2839c327efaf65dd0fe0c2c10ab7fadd5473',
    webgpuDtype: 'fp32',
    wasmDtype: 'q8',
    meta: '640×640 · Apache-2.0 · Compact 15 MB COCO detector.',
  },
  'onnx-community/rfdetr_base-ONNX': {
    revision: '7b18fa82ba7b1d6bc9446518cf2cc1d991097a3f',
    webgpuDtype: 'fp32',
    wasmDtype: 'q8',
    normalize: true,
    meta: '560×560 · Apache-2.0 · Higher accuracy COCO.',
  },
  'onnx-community/rtdetr_v2_r18vd-ONNX': {
    revision: '936f90b6a476c6da4dfe053fc521af55285976ba',
    webgpuDtype: 'fp32',
    wasmDtype: 'q8',
    forceWasm: true,
    meta: '640×640 · Apache-2.0 · Balanced ResNet-18 (WASM).',
  },
  'onnx-community/yolo26n-ONNX': {
    revision: 'a8dc7e14743e1cea8ccd493bd99b4c2827de1acf',
    mode: 'sigmoid',
    letterbox: true,
    webgpuDtype: 'fp32',
    wasmDtype: 'q8',
    meta: '640×640 · AGPL-3.0 / Ultralytics · 9.9 MB.',
  },
};

const runtimeForceWasm = new Set(
  Object.entries(MODEL_CONFIG).filter(([, c]) => c.forceWasm).map(([id]) => id),
);

// DOM elements
const stageFrame = document.getElementById('stageFrame');
const dropOverlay = document.getElementById('dropOverlay');
const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const offscreen = document.createElement('canvas');
const offCtx = offscreen.getContext('2d', { willReadFrequently: true });

const runtimePill = document.getElementById('runtimePill');
const themeToggle = document.getElementById('themeToggle');
const statusEl = document.getElementById('status');
const postprocPill = document.getElementById('postprocPill');

const playPauseBtn = document.getElementById('playPauseBtn');
const stopBtn = document.getElementById('stopBtn');
const recordBtn = document.getElementById('recordBtn');
const scrubber = document.getElementById('scrubber');
const timeVal = document.getElementById('timeVal');
const fpsEl = document.getElementById('fpsVal');
const activeEl = document.getElementById('activeVal');
const uniqueEl = document.getElementById('uniqueVal');
const frameEl = document.getElementById('frameVal');

const modelSelect = document.getElementById('modelSelect');
const modelMeta = document.getElementById('modelMeta');
const threshSlider = document.getElementById('threshSlider');
const threshVal = document.getElementById('threshVal');
const peopleOnlyChk = document.getElementById('peopleOnly');
const showTrailsChk = document.getElementById('showTrails');
const autoPostprocChk = document.getElementById('autoPostproc');
const runPostprocBtn = document.getElementById('runPostprocBtn');
const ppBadge = document.getElementById('ppBadge');
const ppSummary = document.getElementById('ppSummary');
const ppTracks = document.getElementById('ppTracks');
const ppMerges = document.getElementById('ppMerges');
const ppInterp = document.getElementById('ppInterp');
const ppMs = document.getElementById('ppMs');

const privacySelect = document.getElementById('privacySelect');
const drawLineBtn = document.getElementById('drawLineBtn');
const clearLinesBtn = document.getElementById('clearLinesBtn');
const lineList = document.getElementById('lineList');
const lineEmpty = document.getElementById('lineEmpty');

const expRows = document.getElementById('expRows');
const expTracks = document.getElementById('expTracks');
const expCrossings = document.getElementById('expCrossings');
const expState = document.getElementById('expState');
const exportJsonlBtn = document.getElementById('exportJsonlBtn');
const exportCsvBtn = document.getElementById('exportCsvBtn');
const exportMotBtn = document.getElementById('exportMotBtn');
const exportVideoBtn = document.getElementById('exportVideoBtn');
const videoExportDesc = document.getElementById('videoExportDesc');

// State
let wasmReady = false;
let trackerKind = 'nltrack';
let tracker = null;
let detector = null;
let worker = Promise.resolve();
let renderRequest = 0;
let fileUrl = null;
let sourceKind = 'none'; // 'none' | 'file' | 'webcam'
let sessionToken = 0;
let running = false;
let scrubbing = false;
let latestFrame = null;
let latestTracks = [];
let latestCoasting = [];
let latestDets = [];
let trails = new Map();
let frameIdx = 0;
let rawRecords = [];
let activeRecords = [];
let postprocessed = false;
let postprocByFrame = null; // Map<frameIdx, record[]> for scrubbed playback after post-process
let frameTimestamps = []; // observed timestamp_s for each frameIdx
let emaInferFps = 0;
let estimatedFps = 25.0;

const lineCounter = new LineCounter([], 0.3);
let nextLineNum = 1;
let drawingLine = false;
let dragStart = null;
let dragCurrent = null;

const videoRecorder = new CanvasVideoRecorder(canvas, 30);

// ---------------------------------------------------------------------------
// Theme & Tabs
// ---------------------------------------------------------------------------

function isDarkTheme() {
  return document.documentElement.classList.contains('dark');
}

function updateThemeButton() {
  themeToggle.textContent = isDarkTheme() ? 'Light' : 'Dark';
}
updateThemeButton();

themeToggle.addEventListener('click', () => {
  const dark = document.documentElement.classList.toggle('dark');
  try { localStorage.setItem('trackflow-theme', dark ? 'dark' : 'light'); } catch {}
  updateThemeButton();
});

document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const target = btn.dataset.tab;
    document.querySelectorAll('.tab-btn').forEach(b => {
      const active = b === btn;
      b.classList.toggle('active', active);
      b.setAttribute('aria-selected', String(active));
    });
    document.querySelectorAll('.tab-panel').forEach(p => {
      p.classList.toggle('active', p.id === `panel-${target}`);
    });
  });
});

// ---------------------------------------------------------------------------
// Rust-WASM Core Init & Tracker Factory
// ---------------------------------------------------------------------------

function thresholdsFor(val) {
  return {
    highThresh: val,
    lowThresh: Math.max(0.10, val * 0.35),
    newTrackThresh: Math.min(0.95, val + 0.05),
  };
}

function createTracker(kind) {
  if (tracker) tracker.dispose();
  const th = thresholdsFor(Number(threshSlider.value));
  tracker = kind === 'bytetrack' ? new ByteTracker(th) : new NonLinearTracker(th);
  return tracker;
}

async function ensureWasmReady() {
  if (wasmReady) return;
  await initWasmCore();
  wasmReady = true;
  if (!tracker) createTracker(trackerKind);
}

ensureWasmReady()
  .then(() => {
    runtimePill.textContent = 'Rust-WASM · Ready';
    runtimePill.className = 'pill success';
  })
  .catch(err => {
    runtimePill.textContent = 'WASM Error';
    runtimePill.className = 'pill danger';
    statusEl.textContent = `Could not load Rust-WASM core: ${err?.message || err}`;
  });

// ---------------------------------------------------------------------------
// Controls Wiring
// ---------------------------------------------------------------------------

function updateModelUi() {
  const cfg = MODEL_CONFIG[modelSelect.value] || {};
  modelMeta.textContent = cfg.meta || '';
  if (cfg.personOnly) {
    peopleOnlyChk.checked = true;
    peopleOnlyChk.disabled = true;
  } else {
    peopleOnlyChk.disabled = false;
  }
}
updateModelUi();

modelSelect.addEventListener('change', () => {
  updateModelUi();
  if (!running) return;
  sessionToken++;
  resetRecording();
  scheduleWorker(sessionToken);
});

document.querySelectorAll('[data-tracker]').forEach(btn => {
  btn.addEventListener('click', async () => {
    const kind = btn.dataset.tracker;
    if (kind === trackerKind) return;
    trackerKind = kind;
    document.querySelectorAll('[data-tracker]').forEach(b => {
      b.classList.toggle('active', b.dataset.tracker === kind);
    });
    if (wasmReady) createTracker(kind);
    if (running) {
      sessionToken++;
      resetRecording();
      scheduleWorker(sessionToken);
    }
  });
});

threshSlider.addEventListener('input', () => {
  const val = Number(threshSlider.value);
  threshVal.textContent = val.toFixed(2);
  if (tracker) {
    const th = thresholdsFor(val);
    tracker.highThresh = th.highThresh;
    tracker.lowThresh = th.lowThresh;
    tracker.newTrackThresh = th.newTrackThresh;
  }
});

// ---------------------------------------------------------------------------
// Detector Loading & Frame Inference
// ---------------------------------------------------------------------------

async function hasRealWebGPU() {
  if (typeof navigator === 'undefined' || !navigator.gpu) return false;
  try {
    const adapter = await navigator.gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

async function loadDetector(modelId, forceWasm = false) {
  const cfg = MODEL_CONFIG[modelId] || { webgpuDtype: 'fp32', wasmDtype: 'q8' };
  const hasWebGPU = !forceWasm && !runtimeForceWasm.has(modelId) && (await hasRealWebGPU());
  const device = hasWebGPU ? 'webgpu' : 'wasm';
  const dtype = device === 'webgpu' ? cfg.webgpuDtype : cfg.wasmDtype;

  runtimePill.textContent = `Loading ${device.toUpperCase()}…`;
  runtimePill.className = 'pill info';
  statusEl.textContent = `Loading ${modelId} (${dtype}) on ${device.toUpperCase()} — cached locally after first download…`;

  try {
    const [model, prepRaw] = await Promise.all([
      AutoModelForObjectDetection.from_pretrained(modelId, { device, dtype, revision: cfg.revision }),
      fetch(`https://huggingface.co/${modelId}/resolve/${cfg.revision}/preprocessor_config.json`).then(r => {
        if (!r.ok) throw new Error(`preprocessor_config.json: HTTP ${r.status}`);
        return r.json();
      }),
    ]);
    const prep = cfg.normalize ? { ...prepRaw, do_normalize: true } : prepRaw;
    const loaded = {
      model,
      prep,
      input: inputSizeFor(prep),
      mode: cfg.mode || scoringModeFor(model.config.model_type),
      letterbox: Boolean(cfg.letterbox),
      id2label: model.config.id2label,
      modelId,
      device,
    };
    runtimePill.textContent = `Rust-WASM · ${device.toUpperCase()}`;
    runtimePill.className = 'pill success';
    statusEl.textContent = `Tracking locally with ${trackerKind === 'nltrack' ? 'NLTrack' : 'ByteTrack'} (Rust-WASM) + ${modelId} (${device.toUpperCase()}).`;
    return loaded;
  } catch (err) {
    if (device === 'webgpu') {
      runtimeForceWasm.add(modelId);
      statusEl.textContent = `WebGPU init failed (${err?.message || err}); falling back to WASM…`;
      return loadDetector(modelId, true);
    }
    throw err;
  }
}

async function ensureDetector() {
  const modelId = modelSelect.value;
  if (detector && detector.modelId === modelId) return detector;
  if (detector) await detector.model.dispose();
  detector = null;
  detector = await loadDetector(modelId);
  return detector;
}

async function detectFrame(det, captured) {
  const { width, height } = det.input;
  if (offscreen.width !== width || offscreen.height !== height) {
    offscreen.width = width;
    offscreen.height = height;
  }
  let placement = null;
  if (det.letterbox) {
    placement = letterboxPlacement(captured.width, captured.height, width, height);
    offCtx.fillStyle = 'rgb(114, 114, 114)';
    offCtx.fillRect(0, 0, width, height);
    offCtx.drawImage(captured, placement.left, placement.top, placement.rw, placement.rh);
  } else {
    offCtx.drawImage(captured, 0, 0, width, height);
  }
  const { data } = offCtx.getImageData(0, 0, width, height);
  const pixels = preprocessRGBA(data, width, height, det.prep);
  const out = await det.model({ pixel_values: new Tensor('float32', pixels, [1, 3, height, width]) });
  const dets = postprocessDetr({
    logits: out.logits.data,
    logitsDims: out.logits.dims,
    boxes: out.pred_boxes.data,
    id2label: det.id2label,
    width: placement ? width : canvas.width,
    height: placement ? height : canvas.height,
    mode: det.mode,
    threshold: Math.min(DETECT_THRESHOLD, tracker ? tracker.lowThresh : 0.15),
    allowedLabels: peopleOnlyChk.checked ? new Set(['person']) : null,
    minBoxSize: placement ? Math.min(2 * placement.sx, 2 * placement.sy) : 2,
  });
  return placement ? unletterbox(dets, placement, canvas.width, canvas.height) : dets;
}

// ---------------------------------------------------------------------------
// Canvas Rendering: Privacy, Tracks, Trails, Counting Lines
// ---------------------------------------------------------------------------

function drawCountingLines() {
  const counts = lineCounter.getCountsObject();
  for (const line of lineCounter.lines) {
    drawOneLine(line.start, line.end, line.name, counts[line.name], false);
  }
  if (drawingLine && dragStart && dragCurrent) {
    drawOneLine(dragStart, dragCurrent, `Line ${nextLineNum}`, null, true);
  }
}

function drawOneLine(start, end, name, countObj, isPreview) {
  const [x1, y1] = start;
  const [x2, y2] = end;
  ctx.save();
  ctx.strokeStyle = isPreview ? '#38bdf8' : '#f59e0b';
  ctx.lineWidth = 2.5;
  if (isPreview) ctx.setLineDash([6, 4]);
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
  ctx.setLineDash([]);

  // Endpoints
  ctx.fillStyle = isPreview ? '#38bdf8' : '#f59e0b';
  for (const [px, py] of [start, end]) {
    ctx.beginPath();
    ctx.arc(px, py, 4, 0, Math.PI * 2);
    ctx.fill();
  }

  // Perpendicular arrow showing the `in` side
  const dx = x2 - x1;
  const dy = y2 - y1;
  const norm = Math.hypot(dx, dy);
  if (norm > 12) {
    const mx = (x1 + x2) * 0.5;
    const my = (y1 + y2) * 0.5;
    const nx = -dy / norm;
    const ny = dx / norm;
    const tx = mx + nx * 18;
    const ty = my + ny * 18;
    ctx.beginPath();
    ctx.moveTo(mx, my);
    ctx.lineTo(tx, ty);
    ctx.stroke();

    const angle = Math.atan2(ny, nx);
    ctx.beginPath();
    ctx.moveTo(tx, ty);
    ctx.lineTo(tx - 7 * Math.cos(angle - 0.5), ty - 7 * Math.sin(angle - 0.5));
    ctx.lineTo(tx - 7 * Math.cos(angle + 0.5), ty - 7 * Math.sin(angle + 0.5));
    ctx.closePath();
    ctx.fill();
  }

  const label = countObj ? `${name}  in ${countObj.in}  out ${countObj.out}` : name;
  ctx.font = '600 12px ui-sans-serif, system-ui, sans-serif';
  const tw = ctx.measureText(label).width + 12;
  const lx = Math.max(6, Math.min(canvas.width - tw - 6, x1 + 6));
  const ly = Math.max(24, y1 - 8);
  ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
  ctx.fillRect(lx, ly - 18, tw, 22);
  ctx.fillStyle = isPreview ? '#7dd3fc' : '#fcd34d';
  ctx.fillText(label, lx + 6, ly - 3);
  ctx.restore();
}

function drawTrack(tr, mode) {
  const col = PALETTE[tr.id % PALETTE.length];
  ctx.save();
  ctx.globalAlpha = tr.coasting ? 0.5 : 1.0;
  if (mode === 'skeleton') drawStickFigure(ctx, tr, col);

  if (showTrailsChk.checked) {
    const trail = trails.get(tr.id);
    if (trail && trail.length >= 2) {
      ctx.strokeStyle = col;
      ctx.lineWidth = 2;
      ctx.beginPath();
      trail.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.stroke();
    }
  }

  const { xmin, ymin, xmax, ymax } = tr.box;
  ctx.strokeStyle = col;
  ctx.lineWidth = 2.2;
  if (tr.coasting || tr.interpolated) ctx.setLineDash([6, 4]);
  ctx.strokeRect(xmin, ymin, xmax - xmin, ymax - ymin);
  ctx.setLineDash([]);

  const lbl = `#${tr.id} ${tr.label} ${tr.score.toFixed(2)}`;
  ctx.font = '600 12px ui-monospace, SFMono-Regular, monospace';
  const tw = ctx.measureText(lbl).width + 10;
  ctx.fillStyle = col;
  ctx.fillRect(xmin, Math.max(0, ymin - 19), tw, 19);
  ctx.fillStyle = '#090d1a';
  ctx.fillText(lbl, xmin + 5, Math.max(13, ymin - 5));
  ctx.restore();
}

function renderOnce() {
  if (sourceKind === 'none') return;
  const mode = privacySelect.value;
  drawPrivacyBackdrop(ctx, {
    mode,
    video,
    latestFrame,
    width: canvas.width,
    height: canvas.height,
    rawDets: latestDets,
    tracks: latestTracks,
    coasting: latestCoasting,
    isDark: isDarkTheme(),
  });
  for (const tr of latestCoasting) drawTrack(tr, mode);
  for (const tr of latestTracks) drawTrack(tr, mode);
  drawCountingLines();
}

function formatTime(sec) {
  if (!Number.isFinite(sec) || sec < 0) return '0:00';
  const total = Math.floor(sec);
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${String(s).padStart(2, '0')}`;
}

function syncScrubberUi() {
  if (sourceKind !== 'file' || !Number.isFinite(video.duration) || video.duration <= 0) {
    timeVal.textContent = sourceKind === 'webcam' ? 'Live' : '0:00 / 0:00';
    return;
  }
  if (!scrubbing) {
    scrubber.value = String(Math.round((video.currentTime / video.duration) * 1000));
  }
  timeVal.textContent = `${formatTime(video.currentTime)} / ${formatTime(video.duration)}`;
}

function renderFrame() {
  if (!running) return;
  if (video.readyState >= 2) {
    if (postprocessed && postprocByFrame && !video.paused) {
      overlayPostprocessedAtTime(video.currentTime);
    }
    renderOnce();
    syncScrubberUi();
  }
  renderRequest = requestAnimationFrame(renderFrame);
}

function overlayPostprocessedAtTime(t) {
  if (!postprocByFrame || !frameTimestamps.length) return;
  // Find nearest recorded frame index for current video time
  let bestF = 0;
  let bestDiff = Infinity;
  for (let i = 0; i < frameTimestamps.length; i++) {
    const d = Math.abs(frameTimestamps[i] - t);
    if (d < bestDiff) {
      bestDiff = d;
      bestF = i;
    }
  }
  const recs = postprocByFrame.get(bestF) || [];
  latestTracks = recs.map(r => ({
    id: r.track_id,
    box: { xmin: r.x1, ymin: r.y1, xmax: r.x2, ymax: r.y2 },
    score: r.confidence,
    label: r.class_name,
    classId: r.class_id,
    coasting: false,
    interpolated: Boolean(r.interpolated),
  }));
  latestCoasting = [];
  latestDets = latestTracks;
  activeEl.textContent = String(latestTracks.length);
  frameEl.textContent = String(bestF);
}

function updateTrails(tracks, coasting) {
  for (const tr of tracks) {
    const trail = trails.get(tr.id) || [];
    trail.push([(tr.box.xmin + tr.box.xmax) * 0.5, tr.box.ymax]);
    if (trail.length > 36) trail.shift();
    trails.set(tr.id, trail);
  }
  const alive = new Set([...tracks, ...coasting].map(t => t.id));
  for (const id of trails.keys()) if (!alive.has(id)) trails.delete(id);
}

// ---------------------------------------------------------------------------
// Counting Line Drawing & Sidebar List
// ---------------------------------------------------------------------------

function canvasPointFromEvent(ev) {
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return [0, 0];
  const x = Math.max(0, Math.min(canvas.width, ((ev.clientX - rect.left) / rect.width) * canvas.width));
  const y = Math.max(0, Math.min(canvas.height, ((ev.clientY - rect.top) / rect.height) * canvas.height));
  return [x, y];
}

function setDrawMode(enabled) {
  drawingLine = enabled;
  dragStart = null;
  dragCurrent = null;
  stageFrame.classList.toggle('drawing', enabled);
  drawLineBtn.classList.toggle('primary', enabled);
  drawLineBtn.textContent = enabled ? 'Cancel draw' : 'Draw line';
}

drawLineBtn.addEventListener('click', () => setDrawMode(!drawingLine));

clearLinesBtn.addEventListener('click', () => {
  lineCounter.clearAll();
  nextLineNum = 1;
  renderLineList();
  updateExportSummary();
  renderOnce();
});

canvas.addEventListener('pointerdown', ev => {
  if (!drawingLine) return;
  ev.preventDefault();
  canvas.setPointerCapture(ev.pointerId);
  dragStart = canvasPointFromEvent(ev);
  dragCurrent = dragStart;
  renderOnce();
});

canvas.addEventListener('pointermove', ev => {
  if (!drawingLine || !dragStart) return;
  dragCurrent = canvasPointFromEvent(ev);
  renderOnce();
});

canvas.addEventListener('pointerup', ev => {
  if (!drawingLine || !dragStart) return;
  const end = canvasPointFromEvent(ev);
  if (Math.hypot(end[0] - dragStart[0], end[1] - dragStart[1]) >= 16) {
    const line = new CountingLine(`Line ${nextLineNum++}`, dragStart, end);
    lineCounter.addLine(line);
    if (activeRecords.length > 0) lineCounter.recomputeFromRecords(activeRecords);
    renderLineList();
    updateExportSummary();
  }
  setDrawMode(false);
  renderOnce();
});

window.addEventListener('keydown', ev => {
  if (ev.key === 'Escape' && drawingLine) {
    setDrawMode(false);
    renderOnce();
  }
});

function renderLineList() {
  const counts = lineCounter.getCountsObject();
  clearLinesBtn.disabled = lineCounter.lines.length === 0;
  lineList.innerHTML = '';
  if (lineCounter.lines.length === 0) {
    lineList.appendChild(lineEmpty);
    return;
  }
  for (const line of lineCounter.lines) {
    const c = counts[line.name] || { in: 0, out: 0 };
    const row = document.createElement('div');
    row.className = 'line-row';
    row.innerHTML = `
      <div class="line-info">
        <span class="line-name">${line.name}</span>
        <span class="line-counts tnum">In <strong>${c.in}</strong> · Out <strong>${c.out}</strong></span>
      </div>
      <div class="line-actions">
        <button class="btn sm" type="button" data-flip="${line.name}" title="Flip in/out direction">Flip</button>
        <button class="btn sm" type="button" data-del="${line.name}" title="Remove line">×</button>
      </div>
    `;
    row.querySelector('[data-flip]').addEventListener('click', () => {
      lineCounter.flipLine(line.name);
      renderLineList();
      updateExportSummary();
      renderOnce();
    });
    row.querySelector('[data-del]').addEventListener('click', () => {
      lineCounter.removeLine(line.name);
      renderLineList();
      updateExportSummary();
      renderOnce();
    });
    lineList.appendChild(row);
  }
}

// ---------------------------------------------------------------------------
// Offline Post-Processing (Rust-WASM)
// ---------------------------------------------------------------------------

function runOfflinePostprocess() {
  if (!wasmReady || rawRecords.length === 0) return null;
  const res = postprocessRecords(rawRecords, {
    fps: estimatedFps,
    frameWidth: canvas.width,
    frameHeight: canvas.height,
    frameStride: 1,
  });
  activeRecords = res.records;
  postprocessed = true;
  postprocByFrame = new Map();
  for (const r of activeRecords) {
    let arr = postprocByFrame.get(r.frame_idx);
    if (!arr) {
      arr = [];
      postprocByFrame.set(r.frame_idx, arr);
    }
    arr.push(r);
  }
  if (lineCounter.lines.length > 0) {
    lineCounter.recomputeFromRecords(activeRecords);
    renderLineList();
  }

  ppBadge.textContent = 'Applied';
  ppBadge.className = 'pill success';
  ppSummary.style.display = 'flex';
  ppTracks.textContent = `${res.uniqueTracksBefore} → ${res.uniqueTracksAfter}`;
  ppMerges.textContent = String(res.merges);
  ppInterp.textContent = String(res.interpolatedRows);
  ppMs.textContent = `${res.elapsedMs.toFixed(1)} ms`;
  postprocPill.style.display = 'inline-flex';
  postprocPill.className = 'pill success';
  postprocPill.textContent = `Post-processed: ${res.uniqueTracksBefore} → ${res.uniqueTracksAfter} tracks`;
  uniqueEl.textContent = String(res.uniqueTracksAfter);
  statusEl.textContent = `Post-processed ${rawRecords.length} obs in ${res.elapsedMs.toFixed(1)} ms: ${res.uniqueTracksBefore} → ${res.uniqueTracksAfter} tracks, ${res.merges} merges, ${res.interpolatedRows} interpolated.`;
  updateExportSummary();
  return res;
}

runPostprocBtn.addEventListener('click', () => runOfflinePostprocess());

// ---------------------------------------------------------------------------
// Inference Worker Loop
// ---------------------------------------------------------------------------

async function startInferenceWorker(myToken) {
  await ensureWasmReady();
  let lastVideoTime = -1;
  let lastFrameTs = null;
  let emaInterval = null;
  let captured = document.createElement('canvas');

  while (running && myToken === sessionToken) {
    if (video.readyState < 2 || postprocessed) {
      await new Promise(r => setTimeout(r, 40));
      continue;
    }
    if (video.paused || video.ended) {
      if (!detector || detector.modelId !== modelSelect.value) {
        // Pre-warm detector even while paused so playback starts immediately.
        try { await ensureDetector(); } catch {}
      }
      await new Promise(r => setTimeout(r, 40));
      continue;
    }

    try {
      const needLoad = !detector || detector.modelId !== modelSelect.value;
      const shouldResumeAfterLoad = needLoad && sourceKind === 'file' && !video.paused;
      if (shouldResumeAfterLoad) {
        video.pause();
        video.currentTime = 0;
      }
      let det = await ensureDetector();
      if (!running || myToken !== sessionToken) break;
      if (shouldResumeAfterLoad && sourceKind === 'file') {
        await video.play();
      }
      const frameTs = video.currentTime;
      if (frameTs === lastVideoTime) {
        await new Promise(r => setTimeout(r, 8));
        continue;
      }
      if (lastVideoTime > frameTs) {
        resetRecording();
        lastFrameTs = null;
        emaInterval = null;
      }
      lastVideoTime = frameTs;
      if (captured.width !== canvas.width) captured.width = canvas.width;
      if (captured.height !== canvas.height) captured.height = canvas.height;
      captured.getContext('2d').drawImage(video, 0, 0, captured.width, captured.height);

      const t0 = performance.now();
      let dets;
      try {
        dets = await detectFrame(det, captured);
      } catch (inferErr) {
        if (det.device !== 'webgpu') throw inferErr;
        runtimeForceWasm.add(det.modelId);
        await det.model.dispose();
        detector = null;
        statusEl.textContent = `WebGPU op unsupported for ${det.modelId}; switching to WASM…`;
        detector = await loadDetector(det.modelId, true);
        det = detector;
        if (!running || myToken !== sessionToken) break;
        dets = await detectFrame(det, captured);
      }
      if (!running || myToken !== sessionToken) break;

      if (lastFrameTs !== null && frameTs > lastFrameTs) {
        const dt = frameTs - lastFrameTs;
        emaInterval = emaInterval === null ? dt : 0.8 * emaInterval + 0.2 * dt;
        tracker.iouBuffer = iouBufferForInterval(emaInterval);
        if (emaInterval > 1e-3) estimatedFps = Math.max(6, Math.min(60, 1 / emaInterval));
      }
      lastFrameTs = frameTs;

      const tracks = tracker.update(dets);
      const coasting = tracker.coastingTracks(COAST_FRAMES);
      const lineEvents = lineCounter.update(tracks, frameTs);
      if (lineEvents.length) renderLineList();

      updateTrails(tracks, coasting);
      const previous = latestFrame;
      latestFrame = captured;
      captured = previous || document.createElement('canvas');
      latestDets = dets;
      latestTracks = tracks;
      latestCoasting = coasting;

      const instFps = 1000 / Math.max(1, performance.now() - t0);
      emaInferFps = emaInferFps === 0 ? instFps : 0.75 * emaInferFps + 0.25 * instFps;
      fpsEl.textContent = emaInferFps.toFixed(1);
      activeEl.textContent = String(tracks.length);
      uniqueEl.textContent = String(tracker.uniqueCount);
      frameEl.textContent = String(frameIdx + 1);

      frameTimestamps.push(frameTs);
      for (const tr of tracks) {
        const w = Math.max(0, tr.box.xmax - tr.box.xmin);
        const h = Math.max(0, tr.box.ymax - tr.box.ymin);
        rawRecords.push({
          frame_idx: frameIdx,
          timestamp_s: Number(frameTs.toFixed(4)),
          track_id: tr.id,
          class_id: tr.classId,
          class_name: tr.label,
          confidence: Number(tr.score.toFixed(4)),
          x1: Number(tr.box.xmin.toFixed(2)),
          y1: Number(tr.box.ymin.toFixed(2)),
          x2: Number(tr.box.xmax.toFixed(2)),
          y2: Number(tr.box.ymax.toFixed(2)),
          width: Number(w.toFixed(2)),
          height: Number(h.toFixed(2)),
          age: tr.age,
          hits: tr.hits,
          recovered: Boolean(tr.recovered),
        });
      }
      activeRecords = rawRecords;
      frameIdx++;
      updateExportSummary();
    } catch (err) {
      if (myToken !== sessionToken) break;
      stopSource();
      statusEl.textContent = `Error: ${err?.message || err}`;
      console.error('Trackflow studio error:', err);
      break;
    }

    await new Promise(r => setTimeout(r, 0));
  }
}

// ---------------------------------------------------------------------------
// Session Lifecycle & Recording
// ---------------------------------------------------------------------------

function updateExportSummary() {
  const n = activeRecords.length;
  const uniqueIds = new Set(activeRecords.map(r => r.track_id)).size;
  expRows.textContent = String(n);
  expTracks.textContent = String(uniqueIds);
  expCrossings.textContent = String(lineCounter.totalCrossings());
  expState.textContent = postprocessed ? 'Post-processed' : 'Raw';
  const hasData = n > 0;
  exportJsonlBtn.disabled = !hasData;
  exportCsvBtn.disabled = !hasData;
  exportMotBtn.disabled = !hasData;
  runPostprocBtn.disabled = rawRecords.length === 0;
}

function resetTracking() {
  if (tracker) {
    tracker.reset();
    tracker.iouBuffer = 0;
  }
  lineCounter.resetCounts();
  renderLineList();
  trails = new Map();
  latestTracks = [];
  latestCoasting = [];
  latestDets = [];
  latestFrame = null;
}

function resetRecording() {
  resetTracking();
  rawRecords = [];
  activeRecords = [];
  frameTimestamps = [];
  postprocessed = false;
  postprocByFrame = null;
  frameIdx = 0;
  emaInferFps = 0;
  fpsEl.textContent = '—';
  activeEl.textContent = '0';
  uniqueEl.textContent = '0';
  frameEl.textContent = '0';
  ppBadge.textContent = 'Idle';
  ppBadge.className = 'pill';
  ppSummary.style.display = 'none';
  postprocPill.style.display = 'none';
  updateExportSummary();
}

function scheduleWorker(token) {
  worker = worker.then(() => startInferenceWorker(token));
}

async function stopVideoRecording(downloadAfter = false) {
  if (!videoRecorder.recording) return;
  const blob = await videoRecorder.stop();
  recordBtn.classList.remove('recording');
  recordBtn.textContent = 'Record';
  if (blob) {
    exportVideoBtn.disabled = false;
    const mb = (blob.size / (1024 * 1024)).toFixed(2);
    videoExportDesc.textContent = `Ready · ${mb} MB (.${videoRecorder.lastExt})`;
    if (downloadAfter) {
      downloadBlob(blob, `trackflow_annotated.${videoRecorder.lastExt}`);
    }
  }
}

function stopSource() {
  sessionToken++;
  running = false;
  cancelAnimationFrame(renderRequest);
  stopVideoRecording(false);
  video.pause();
  if (video.srcObject) {
    video.srcObject.getTracks().forEach(track => track.stop());
    video.srcObject = null;
  }
  if (fileUrl) {
    video.removeAttribute('src');
    video.load();
    URL.revokeObjectURL(fileUrl);
    fileUrl = null;
  }
  sourceKind = 'none';
  dropOverlay.classList.remove('hidden');
  playPauseBtn.disabled = true;
  playPauseBtn.textContent = 'Play';
  stopBtn.disabled = true;
  recordBtn.disabled = true;
  scrubber.disabled = true;
  scrubber.value = '0';
  timeVal.textContent = '0:00 / 0:00';
  resetTracking();
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

function beginSession(kind) {
  sourceKind = kind;
  dropOverlay.classList.add('hidden');
  playPauseBtn.disabled = false;
  playPauseBtn.textContent = 'Pause';
  stopBtn.disabled = false;
  recordBtn.disabled = !CanvasVideoRecorder.isSupported();
  scrubber.disabled = kind !== 'file';
  resetRecording();
  running = true;
  renderRequest = requestAnimationFrame(renderFrame);
  scheduleWorker(sessionToken);
}

async function loadVideoFile(file) {
  if (!file) return;
  await ensureWasmReady();
  stopSource();
  const token = sessionToken;
  try {
    fileUrl = URL.createObjectURL(file);
    video.src = fileUrl;
    await new Promise((resolve, reject) => {
      const onLoaded = () => { cleanup(); resolve(); };
      const onErr = () => { cleanup(); reject(new Error('Could not decode video file.')); };
      const cleanup = () => {
        video.removeEventListener('loadeddata', onLoaded);
        video.removeEventListener('error', onErr);
      };
      video.addEventListener('loadeddata', onLoaded, { once: true });
      video.addEventListener('error', onErr, { once: true });
      video.load();
    });
    if (token !== sessionToken) return;
    canvas.width = Math.min(960, video.videoWidth || 640);
    canvas.height = Math.round(canvas.width * ((video.videoHeight || 360) / (video.videoWidth || 640)));
    // Render frame 0 immediately while the detector initializes so the user sees their video right away.
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    dropOverlay.classList.add('hidden');
    if (!detector || detector.modelId !== modelSelect.value) {
      await ensureDetector();
      if (token !== sessionToken) return;
    }
    video.currentTime = 0;
    await video.play();
    if (token !== sessionToken) return;
    beginSession('file');
  } catch (err) {
    if (token === sessionToken) {
      stopSource();
      statusEl.textContent = `Video error: ${err?.message || err}`;
    }
  }
}

video.addEventListener('ended', async () => {
  if (sourceKind !== 'file') return;
  playPauseBtn.textContent = 'Replay';
  if (videoRecorder.recording) await stopVideoRecording(false);
  if (autoPostprocChk.checked && !postprocessed && rawRecords.length > 0) {
    runOfflinePostprocess();
    if (latestFrame) renderOnce();
  }
});

playPauseBtn.addEventListener('click', async () => {
  if (sourceKind === 'none') return;
  if (video.ended) {
    video.currentTime = 0;
    await video.play();
    playPauseBtn.textContent = 'Pause';
    return;
  }
  if (video.paused) {
    await video.play();
    playPauseBtn.textContent = 'Pause';
  } else {
    video.pause();
    playPauseBtn.textContent = 'Play';
  }
});

stopBtn.addEventListener('click', () => {
  stopSource();
  statusEl.textContent = 'Stopped. Recorded tracks remain available in Export.';
});

recordBtn.addEventListener('click', async () => {
  if (videoRecorder.recording) {
    await stopVideoRecording(false);
    statusEl.textContent = 'Video recording ready to download in Export.';
  } else {
    if (videoRecorder.start()) {
      recordBtn.classList.add('recording');
      recordBtn.textContent = 'Stop rec';
      videoExportDesc.textContent = 'Recording annotated canvas…';
      statusEl.textContent = 'Recording annotated canvas locally…';
    } else {
      statusEl.textContent = 'Video recording is not supported in this browser.';
    }
  }
});

scrubber.addEventListener('input', () => {
  if (sourceKind !== 'file' || !Number.isFinite(video.duration)) return;
  scrubbing = true;
  const targetTime = (Number(scrubber.value) / 1000) * video.duration;
  video.currentTime = targetTime;
  if (postprocessed) {
    overlayPostprocessedAtTime(targetTime);
    renderOnce();
  }
  timeVal.textContent = `${formatTime(targetTime)} / ${formatTime(video.duration)}`;
});

scrubber.addEventListener('change', () => { scrubbing = false; });

document.getElementById('webcamBtn').addEventListener('click', async () => {
  await ensureWasmReady();
  stopSource();
  const token = sessionToken;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 360 } });
    if (token !== sessionToken) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    video.srcObject = stream;
    await video.play();
    if (token !== sessionToken) return;
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 360;
    beginSession('webcam');
  } catch (err) {
    if (token === sessionToken) {
      stopSource();
      statusEl.textContent = `Webcam error: ${err?.message || err}`;
    }
  }
});

document.getElementById('videoFile').addEventListener('change', e => {
  const file = e.target.files?.[0];
  e.target.value = '';
  if (file) loadVideoFile(file);
});

// Drag & drop directly onto stage
for (const evName of ['dragenter', 'dragover']) {
  stageFrame.addEventListener(evName, ev => {
    ev.preventDefault();
    stageFrame.classList.add('drag-over');
  });
}
for (const evName of ['dragleave', 'drop']) {
  stageFrame.addEventListener(evName, ev => {
    ev.preventDefault();
    stageFrame.classList.remove('drag-over');
  });
}
stageFrame.addEventListener('drop', ev => {
  const file = ev.dataTransfer?.files?.[0];
  if (file) loadVideoFile(file);
});

// Export buttons
exportJsonlBtn.addEventListener('click', () => {
  downloadText(formatJsonl(activeRecords), 'tracks.jsonl', 'application/x-ndjson');
});
exportCsvBtn.addEventListener('click', () => {
  downloadText(formatCsv(activeRecords), 'tracks.csv', 'text/csv;charset=utf-8');
});
exportMotBtn.addEventListener('click', () => {
  downloadText(formatMot(activeRecords), 'tracks.txt', 'text/plain;charset=utf-8');
});
exportVideoBtn.addEventListener('click', () => {
  if (videoRecorder.lastBlob) {
    downloadBlob(videoRecorder.lastBlob, `trackflow_annotated.${videoRecorder.lastExt}`);
  }
});

// Read-only diagnostics snapshot for automated tests / verification
window.__trackflowStudio = {
  getState: () => ({
    wasmReady,
    trackerKind,
    sourceKind,
    running,
    frameIdx,
    rawCount: rawRecords.length,
    activeCount: activeRecords.length,
    postprocessed,
    fps: emaInferFps,
    uniqueTracks: tracker ? tracker.uniqueCount : 0,
    lineCounts: lineCounter.getCountsObject(),
    hasVideoBlob: Boolean(videoRecorder.lastBlob),
    privacyMode: privacySelect.value,
    modelId: modelSelect.value,
  }),
  getExports: () => ({
    jsonl: formatJsonl(activeRecords),
    csv: formatCsv(activeRecords),
    mot: formatMot(activeRecords),
  }),
};
