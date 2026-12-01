// Replays inputs through the browser studio's Rust-WASM & JS modules and prints JSON results.
// Used by tests/test_web_parity.py to prove exact parity with the Python/Rust native package.
//
//   node tests/js/replay.mjs tracker <fixture.json> <highThresh> [iouBuffer] [stride] [kind]
//   node tests/js/replay.mjs postprocess <case.json>
//   node tests/js/replay.mjs letterbox <case.json>
//   node tests/js/replay.mjs postproc_tracks <case.json>
import fs from 'node:fs';
import { letterboxPlacement, postprocessDetr, unletterbox } from '../../web/detector.js';
import { formatCsv, formatMot } from '../../web/export.js';
import { CountingLine, LineCounter } from '../../web/lines.js';
import { ByteTracker, NonLinearTracker, initWasmCore, postprocessTracksArray } from '../../web/tracker.js';

const [mode, path, arg, arg2, arg3, arg4] = process.argv.slice(2);
const input = JSON.parse(fs.readFileSync(path, 'utf8'));

if (mode === 'tracker') {
  await initWasmCore();
  const thr = Number(arg);
  const iouBuffer = Number(arg2 ?? 0);
  const stride = Number(arg3 ?? 1);
  const kind = arg4 ?? 'bytetrack';
  const out = {};
  for (const [name, frames] of Object.entries(input.sequences)) {
    const opts = {
      highThresh: thr,
      lowThresh: Math.max(0.1, thr * 0.35),
      newTrackThresh: Math.min(0.95, thr + 0.05),
      iouBuffer,
    };
    const tracker = kind === 'nltrack' ? new NonLinearTracker(opts) : new ByteTracker(opts);
    try {
      out[name] = frames.filter((_, i) => i % stride === 0).map(dets => {
        const tracks = tracker.update(dets.map(([xmin, ymin, xmax, ymax, score, classId = 0]) => ({
          box: { xmin, ymin, xmax, ymax }, score, label: classId === 0 ? 'person' : String(classId), classId,
        })));
        const fmt = t => [t.id, t.box.xmin, t.box.ymin, t.box.xmax, t.box.ymax];
        return { tracks: tracks.map(fmt), coasting: tracker.coastingTracks(3).map(fmt) };
      });
    } finally {
      tracker.dispose();
    }
  }
  process.stdout.write(JSON.stringify(out));
} else if (mode === 'postproc_tracks') {
  await initWasmCore();
  const res = postprocessTracksArray(input.rows, {
    classIds: input.class_ids ?? null,
    fps: input.fps ?? 30.0,
    frameWidth: input.frame_width ?? 0,
    frameHeight: input.frame_height ?? 0,
    frameStride: input.frame_stride ?? 1,
  });
  process.stdout.write(JSON.stringify(res));
} else if (mode === 'postprocess') {
  const dets = postprocessDetr({
    logits: Float32Array.from(input.logits),
    logitsDims: input.dims,
    boxes: Float32Array.from(input.boxes),
    id2label: input.id2label,
    width: input.width,
    height: input.height,
    threshold: input.threshold,
    allowedLabels: input.allowed ? new Set(input.allowed) : null,
  });
  process.stdout.write(JSON.stringify(dets.map(d => [d.classId, d.score, d.box.xmin, d.box.ymin, d.box.xmax, d.box.ymax])));
} else if (mode === 'letterbox') {
  const out = input.cases.map(({ src, dst, boxes }) => {
    const p = letterboxPlacement(src[0], src[1], dst[0], dst[1]);
    const dets = boxes.map(([xmin, ymin, xmax, ymax]) => ({ box: { xmin, ymin, xmax, ymax } }));
    const mapped = unletterbox(dets, p, src[0], src[1]).map(d => [d.box.xmin, d.box.ymin, d.box.xmax, d.box.ymax]);
    return { placement: [p.left, p.top, p.sx, p.sy], boxes: mapped };
  });
  process.stdout.write(JSON.stringify(out));
} else if (mode === 'lines') {
  const lines = input.lines.map(l => new CountingLine(l.name, l.start, l.end));
  const counter = new LineCounter(lines, input.hold_s ?? 0.3);
  const events = [];
  for (const step of input.steps) {
    const tracks = step.tracks.map(([id, xmin, ymin, xmax, ymax]) => ({
      id, label: 'person', box: { xmin, ymin, xmax, ymax },
    }));
    events.push(counter.update(tracks, step.ts));
  }
  process.stdout.write(JSON.stringify({ counts: counter.getCountsObject(), events }));
} else if (mode === 'exports') {
  process.stdout.write(JSON.stringify({
    csv: formatCsv(input.records),
    mot: formatMot(input.records),
  }));
} else {
  throw new Error(`unknown mode ${mode}`);
}
