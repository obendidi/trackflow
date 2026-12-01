/**
 * Directional line counting for Trackflow Browser Studio.
 *
 * Mirrors `CountingLine` and `LineCounter` in `src/trackflow/lines.py`:
 * a crossing to the right of `start -> end` counts as `in`, the other way as `out`.
 * Requires a track's foot point to stay on the new side for `holdS` seconds to avoid
 * double-counting box jitter during overlaps.
 */

export class CountingLine {
  constructor(name, start, end) {
    this.name = String(name || 'line').trim() || 'line';
    this.start = [Number(start[0]), Number(start[1])];
    this.end = [Number(end[0]), Number(end[1])];
  }

  /** Positive on the `in` side, negative on the `out` side, zero on the line. */
  side(point) {
    const [x1, y1] = this.start;
    const [x2, y2] = this.end;
    return (x2 - x1) * (point[1] - y1) - (y2 - y1) * (point[0] - x1);
  }

  /** Whether the infinite line through `p` and `q` meets this segment. */
  spans(p, q) {
    const dx = q[0] - p[0];
    const dy = q[1] - p[1];
    const a = dx * (this.start[1] - p[1]) - dy * (this.start[0] - p[0]);
    const b = dx * (this.end[1] - p[1]) - dy * (this.end[0] - p[0]);
    return a * b <= 0;
  }

  /** Swap start and end to flip `in` and `out` directions. */
  flip() {
    const tmp = this.start;
    this.start = this.end;
    this.end = tmp;
  }
}

export class LineCounter {
  constructor(lines = [], holdS = 0.3) {
    this.holdS = holdS;
    this.lines = [];
    this.counts = new Map();
    this._sides = new Map();
    for (const line of lines) this.addLine(line);
  }

  addLine(line) {
    this.lines.push(line);
    this.counts.set(line.name, { in: 0, out: 0 });
  }

  removeLine(name) {
    this.lines = this.lines.filter(l => l.name !== name);
    this.counts.delete(name);
    for (const key of this._sides.keys()) {
      if (key.startsWith(`${name}\0`)) this._sides.delete(key);
    }
  }

  flipLine(name) {
    const line = this.lines.find(l => l.name === name);
    if (!line) return;
    line.flip();
    const cur = this.counts.get(name);
    if (cur) this.counts.set(name, { in: cur.out, out: cur.in });
    for (const [key, state] of this._sides.entries()) {
      if (key.startsWith(`${name}\0`)) {
        state.side = -state.side;
        state.pendingSinceS = null;
      }
    }
  }

  resetCounts() {
    this._sides.clear();
    for (const line of this.lines) {
      this.counts.set(line.name, { in: 0, out: 0 });
    }
  }

  clearAll() {
    this.lines = [];
    this.counts.clear();
    this._sides.clear();
  }

  getCountsObject() {
    const out = {};
    for (const [name, c] of this.counts.entries()) {
      out[name] = { in: c.in, out: c.out };
    }
    return out;
  }

  totalCrossings() {
    let total = 0;
    for (const c of this.counts.values()) total += c.in + c.out;
    return total;
  }

  /**
   * Update line state with this frame's tracks.
   * Each track has `{ id, box: { xmin, ymin, xmax, ymax }, label }`.
   */
  update(tracks, timestampS) {
    const events = [];
    if (!this.lines.length) return events;
    for (const tr of tracks) {
      const point = [(tr.box.xmin + tr.box.xmax) * 0.5, tr.box.ymax];
      for (const line of this.lines) {
        const side = line.side(point);
        if (side === 0) continue;
        const key = `${line.name}\0${tr.id}`;
        const state = this._sides.get(key);
        if (!state) {
          this._sides.set(key, { side, point, pendingSinceS: null, pendingSpans: false });
          continue;
        }
        if ((state.side > 0) === (side > 0)) {
          state.point = point;
          state.pendingSinceS = null;
          continue;
        }
        if (state.pendingSinceS === null) {
          state.pendingSinceS = timestampS;
          state.pendingSpans = line.spans(state.point, point);
        }
        if (timestampS - state.pendingSinceS < this.holdS) continue;
        if (state.pendingSpans) {
          const direction = side > 0 ? 'in' : 'out';
          const c = this.counts.get(line.name);
          if (c) c[direction] += 1;
          events.push({
            type: 'line_crossed',
            line: line.name,
            direction,
            track_id: tr.id,
            class_name: tr.label ?? 'person',
          });
        }
        state.side = side;
        state.point = point;
        state.pendingSinceS = null;
      }
    }
    return events;
  }

  /** Recompute counts deterministically over a sequence of post-processed records. */
  recomputeFromRecords(records) {
    this.resetCounts();
    if (!this.lines.length || !records.length) return [];
    const byFrame = new Map();
    for (const r of records) {
      let arr = byFrame.get(r.frame_idx);
      if (!arr) {
        arr = [];
        byFrame.set(r.frame_idx, arr);
      }
      arr.push(r);
    }
    const frames = Array.from(byFrame.keys()).sort((a, b) => a - b);
    const allEvents = [];
    for (const f of frames) {
      const recs = byFrame.get(f);
      const ts = recs[0]?.timestamp_s ?? 0;
      const tracks = recs.map(r => ({
        id: r.track_id,
        label: r.class_name,
        box: { xmin: r.x1, ymin: r.y1, xmax: r.x2, ymax: r.y2 },
      }));
      const evs = this.update(tracks, ts);
      for (const ev of evs) allEvents.push({ frame_idx: f, timestamp_s: ts, ...ev });
    }
    return allEvents;
  }
}
