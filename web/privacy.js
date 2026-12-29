/**
 * Client-side privacy anonymization mirroring `src/trackflow/privacy.py`.
 *
 * Masks every raw detection (including low-score detections), active track, and coasting track
 * with an 8% safety margin so no partially confirmed person flashes unmasked.
 * Modes: `none`, `face-blur`, `blur`, `pixelate`, `skeleton`.
 */

const BLUR_MARGIN = 0.08;
// Same values as `src/trackflow/privacy.py`: masking grows with the person box.
const BLUR_PER_SCALE = 0.06;
const BLOCK_PER_SCALE = 0.12;
const MIN_BLUR_PX = 16;
const MIN_BLOCK_PX = 10;
const HEAD_HEIGHT = 0.30;
const HEAD_PER_WIDTH = 0.90;

const personScale = (w, h) => Math.max(w, 0.4 * h);

/** Blur radius (canvas px, the Gaussian sigma) for a person box. */
export function blurRadius(w, h) {
  return Math.max(MIN_BLUR_PX, Math.round(BLUR_PER_SCALE * personScale(w, h)));
}

/** Mosaic columns and rows for a person box. */
export function mosaicGrid(w, h) {
  const block = Math.max(MIN_BLOCK_PX, BLOCK_PER_SCALE * personScale(w, h));
  return { cols: Math.max(1, Math.round(w / block)), rows: Math.max(1, Math.round(h / block)) };
}

/** Head region height: top 30%, or more when the bottom of the frame cuts the person off. */
export function headHeight(w, h, cutOff) {
  return Math.min(h, Math.max(8, h * HEAD_HEIGHT, cutOff ? w * HEAD_PER_WIDTH : 0));
}

let pixCanvas = null;
let pixCtx = null;

function ensurePixScratch(w, h) {
  if (!pixCanvas) {
    pixCanvas = document.createElement('canvas');
    pixCtx = pixCanvas.getContext('2d');
  }
  if (pixCanvas.width !== w) pixCanvas.width = w;
  if (pixCanvas.height !== h) pixCanvas.height = h;
  return { pixCanvas, pixCtx };
}

function expandBox(box, width, height, margin = BLUR_MARGIN) {
  const w = box.xmax - box.xmin;
  const h = box.ymax - box.ymin;
  return {
    xmin: Math.max(0, box.xmin - w * margin),
    ymin: Math.max(0, box.ymin - h * margin),
    xmax: Math.min(width, box.xmax + w * margin),
    ymax: Math.min(height, box.ymax + h * margin),
  };
}

/**
 * Draw the video (or anonymized backdrop) onto `ctx`.
 * When `mode !== 'none'`, draws from `latestFrame` (the exact pixels that produced the boxes)
 * so detections and masks never slip out of sync.
 */
export function drawPrivacyBackdrop(ctx, { mode, video, latestFrame, width, height, rawDets, tracks, coasting, isDark }) {
  if (mode === 'skeleton') {
    ctx.fillStyle = isDark ? '#12151c' : '#f1f5f9';
    ctx.fillRect(0, 0, width, height);
    ctx.strokeStyle = isDark ? '#1f2533' : '#dce3ee';
    ctx.lineWidth = 1;
    const step = Math.max(32, Math.floor(Math.min(width, height) / 12));
    for (let x = 0; x < width; x += step) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, height); ctx.stroke();
    }
    for (let y = 0; y < height; y += step) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(width, y); ctx.stroke();
    }
    return;
  }

  if (mode === 'none') {
    const src = latestFrame || video;
    if (src) ctx.drawImage(src, 0, 0, width, height);
    return;
  }

  if (!latestFrame) {
    ctx.clearRect(0, 0, width, height);
    return;
  }
  ctx.drawImage(latestFrame, 0, 0, width, height);

  const boxes = [...rawDets, ...tracks, ...coasting]
    .filter(o => o && o.box && (!o.label || String(o.label).trim().toLowerCase() === 'person'))
    .map(o => expandBox(o.box, width, height))
    // Each box repaints from the original frame, so the strongest mask has to come last.
    .sort((a, b) => personScale(a.xmax - a.xmin, a.ymax - a.ymin) - personScale(b.xmax - b.xmin, b.ymax - b.ymin));

  if (mode === 'pixelate') {
    for (const { xmin, ymin, xmax, ymax } of boxes) {
      const rw = Math.max(4, Math.round(xmax - xmin));
      const rh = Math.max(4, Math.round(ymax - ymin));
      const x = Math.max(0, Math.floor(xmin));
      const y = Math.max(0, Math.floor(ymin));
      const { cols: bw, rows: bh } = mosaicGrid(rw, rh);
      const { pixCanvas: sc, pixCtx: sctx } = ensurePixScratch(bw, bh);
      sctx.imageSmoothingEnabled = true;
      sctx.clearRect(0, 0, bw, bh);
      sctx.drawImage(latestFrame, x, y, rw, rh, 0, 0, bw, bh);
      ctx.save();
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(sc, 0, 0, bw, bh, x, y, rw, rh);
      ctx.restore();
    }
    return;
  }

  // `blur` or `face-blur`
  for (const { xmin, ymin, xmax, ymax } of boxes) {
    const w = Math.max(4, xmax - xmin);
    const h = Math.max(4, ymax - ymin);
    const filter = `blur(${blurRadius(w, h)}px)`;
    ctx.save();
    ctx.filter = filter;
    ctx.beginPath();
    if (mode === 'face-blur') {
      const fh = headHeight(w, h, ymax >= height);
      ctx.ellipse(xmin + w * 0.5, ymin + fh * 0.5, w * 0.42, fh * 0.5, 0, 0, Math.PI * 2);
    } else {
      ctx.rect(xmin, ymin, w, h);
    }
    ctx.clip();
    if (ctx.filter === filter && 'filter' in CanvasRenderingContext2D.prototype) {
      ctx.drawImage(latestFrame, 0, 0, width, height);
    } else {
      ctx.fillStyle = '#14171f';
      ctx.fillRect(0, 0, width, height);
    }
    ctx.restore();
  }
}

export function drawStickFigure(ctx, tr, color) {
  const { xmin, ymin, xmax, ymax } = tr.box;
  const bw = xmax - xmin;
  const bh = ymax - ymin;
  const cx = xmin + bw * 0.5;
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.arc(cx, ymin + bh * 0.12, Math.max(4, Math.min(bw * 0.18, bh * 0.08)), 0, Math.PI * 2);
  ctx.stroke();

  const seg = (x1, y1, x2, y2) => {
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  };
  seg(cx, ymin + bh * 0.22, cx, ymin + bh * 0.56);
  seg(cx - bw * 0.24, ymin + bh * 0.26, cx + bw * 0.24, ymin + bh * 0.26);
  seg(cx - bw * 0.24, ymin + bh * 0.26, cx - bw * 0.34, ymin + bh * 0.52);
  seg(cx + bw * 0.24, ymin + bh * 0.26, cx + bw * 0.34, ymin + bh * 0.52);
  seg(cx, ymin + bh * 0.56, cx - bw * 0.16, ymax - 2);
  seg(cx, ymin + bh * 0.56, cx + bw * 0.16, ymax - 2);
}
