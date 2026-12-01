/**
 * Zero-upload client-side exports for Trackflow Browser Studio:
 * JSONL, CSV (matching PARQUET_SCHEMA columns), MOTChallenge `tracks.txt`,
 * and annotated video recording via MediaRecorder (`canvas.captureStream`).
 */

export const CSV_COLUMNS = [
  'frame_idx',
  'timestamp_s',
  'track_id',
  'class_id',
  'class_name',
  'confidence',
  'x1',
  'y1',
  'x2',
  'y2',
  'width',
  'height',
  'age',
  'hits',
  'recovered',
];

function escapeCsvCell(val) {
  if (val === null || val === undefined) return '';
  const s = String(val);
  if (s.includes(',') || s.includes('"') || s.includes('\n')) {
    return `"${s.replaceAll('"', '""')}"`;
  }
  return s;
}

export function formatJsonl(records) {
  if (!records.length) return '';
  return records.map(r => JSON.stringify(r)).join('\n') + '\n';
}

export function formatCsv(records) {
  const header = CSV_COLUMNS.join(',');
  if (!records.length) return `${header}\n`;
  const lines = [header];
  for (const r of records) {
    lines.push(CSV_COLUMNS.map(col => escapeCsvCell(r[col])).join(','));
  }
  return lines.join('\n') + '\n';
}

/**
 * MOTChallenge 2D format (matches `src/trackflow/sinks.py:ObservationWriter`):
 * 1-based frame, track_id, left+1, top+1, width, height, conf, -1, -1, -1.
 */
export function formatMot(records) {
  if (!records.length) return '';
  const lines = [];
  for (const r of records) {
    const w = r.width ?? Math.max(0, r.x2 - r.x1);
    const h = r.height ?? Math.max(0, r.y2 - r.y1);
    lines.push([
      r.frame_idx + 1,
      r.track_id,
      Number((r.x1 + 1).toFixed(2)),
      Number((r.y1 + 1).toFixed(2)),
      Number(w.toFixed(2)),
      Number(h.toFixed(2)),
      Number(r.confidence.toFixed(4)),
      -1,
      -1,
      -1,
    ].join(','));
  }
  return lines.join('\n') + '\n';
}

export function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

export function downloadText(content, filename, mimeType = 'text/plain;charset=utf-8') {
  downloadBlob(new Blob([content], { type: mimeType }), filename);
}

const PREFERRED_VIDEO_MIMES = [
  { mime: 'video/mp4;codecs=avc1.42E01E', ext: 'mp4' },
  { mime: 'video/mp4', ext: 'mp4' },
  { mime: 'video/webm;codecs=vp9', ext: 'webm' },
  { mime: 'video/webm;codecs=vp8', ext: 'webm' },
  { mime: 'video/webm', ext: 'webm' },
];

export function bestVideoMime() {
  if (typeof MediaRecorder === 'undefined' || typeof MediaRecorder.isTypeSupported !== 'function') {
    return null;
  }
  for (const entry of PREFERRED_VIDEO_MIMES) {
    if (MediaRecorder.isTypeSupported(entry.mime)) return entry;
  }
  return { mime: '', ext: 'webm' };
}

export class CanvasVideoRecorder {
  constructor(canvas, fps = 30) {
    this.canvas = canvas;
    this.fps = fps;
    this.recorder = null;
    this.chunks = [];
    this.lastBlob = null;
    this.lastExt = 'webm';
    this.recording = false;
  }

  static isSupported() {
    return typeof MediaRecorder !== 'undefined' && typeof HTMLCanvasElement !== 'undefined' &&
      typeof HTMLCanvasElement.prototype.captureStream === 'function';
  }

  start() {
    if (this.recording) return true;
    const picked = bestVideoMime();
    if (!picked || typeof this.canvas.captureStream !== 'function') return false;
    const stream = this.canvas.captureStream(this.fps);
    const options = picked.mime ? { mimeType: picked.mime, videoBitsPerSecond: 4_500_000 } : {};
    this.chunks = [];
    this.lastExt = picked.ext;
    this.recorder = new MediaRecorder(stream, options);
    this.recorder.ondataavailable = ev => {
      if (ev.data && ev.data.size > 0) this.chunks.push(ev.data);
    };
    this.recorder.start(250);
    this.recording = true;
    return true;
  }

  stop() {
    if (!this.recording || !this.recorder) return Promise.resolve(this.lastBlob);
    const rec = this.recorder;
    this.recording = false;
    return new Promise(resolve => {
      rec.onstop = () => {
        const type = rec.mimeType || (this.lastExt === 'mp4' ? 'video/mp4' : 'video/webm');
        this.lastBlob = this.chunks.length ? new Blob(this.chunks, { type }) : null;
        this.recorder = null;
        resolve(this.lastBlob);
      };
      try {
        rec.stop();
      } catch {
        this.recorder = null;
        resolve(null);
      }
    });
  }
}
