// Shared timeline: every lane draws into the same [t0, t1] view, shows the same playhead and loop,
// and accepts the same gestures:
//   click            seek            shift+drag   select loop (snapped to bars)
//   ctrl/⌘+wheel     zoom at cursor  wheel+shift / horizontal wheel  pan
//   drag on the overview strip moves the view.
import { h, clamp } from './util.js';

export class Timeline {
  constructor(container, player) {
    this.el = container;
    this.player = player;
    this.lanes = [];
    this.duration = 1;
    this.t0 = 0; this.t1 = 1;
    this.bars = [];     // downbeat times, for snapping and bar display
    this.beats = [];
    this.follow = true;
    this.hoverT = null;
    this.dirty = true;
    this.listeners = new Set();
    this._loop = this._loop.bind(this);
    requestAnimationFrame(this._loop);
    new ResizeObserver(() => { for (const l of this.lanes) l.resize(); this.dirty = true; }).observe(container);
  }
  setDuration(d) { this.duration = d; if (this.t1 <= this.t0 || this.t1 > d || this.t1 === 1) { this.t0 = 0; this.t1 = d; } this.dirty = true; }
  setGrid(beats, downbeats) { this.beats = beats || []; this.bars = downbeats || []; this.dirty = true; }
  setView(t0, t1) {
    const span = clamp(t1 - t0, 0.5, this.duration);
    t0 = clamp(t0, 0, Math.max(0, this.duration - span));
    this.t0 = t0; this.t1 = t0 + span; this.dirty = true;
    this.listeners.forEach((f) => f('view'));
  }
  zoom(f, at = null) {
    at = at ?? (this.t0 + this.t1) / 2;
    const span = (this.t1 - this.t0) * f;
    const r = (at - this.t0) / (this.t1 - this.t0);
    this.setView(at - r * span, at - r * span + span);
  }
  fit() { this.setView(0, this.duration); }
  xToT(x, w) { return this.t0 + (x / w) * (this.t1 - this.t0); }
  tToX(t, w) { return ((t - this.t0) / (this.t1 - this.t0)) * w; }
  barAt(t) {
    const b = this.bars; if (!b.length) return null;
    let lo = 0, hi = b.length - 1;
    if (t < b[0]) return { bar: 0, frac: 0 };
    while (lo < hi) { const m = (lo + hi + 1) >> 1; if (b[m] <= t) lo = m; else hi = m - 1; }
    const next = b[lo + 1] ?? b[lo] + (b[lo] - (b[lo - 1] ?? b[lo] - 2));
    return { bar: lo + 1, frac: (t - b[lo]) / (next - b[lo]) };
  }
  snapBar(t) {
    if (!this.bars.length) return t;
    let best = this.bars[0];
    for (const b of this.bars) if (Math.abs(b - t) < Math.abs(best - t)) best = b;
    return best;
  }
  addLane(lane) { lane.tl = this; this.lanes.push(lane); this.el.append(lane.el); lane.resize(); this._wire(lane); this.dirty = true; return lane; }
  clearLanes() { for (const l of this.lanes) l.el.remove(); this.lanes = []; }
  redraw() { this.dirty = true; }

  _wire(lane) {
    const cv = lane.over;
    let drag = null;
    cv.addEventListener('mousedown', (e) => {
      const r = cv.getBoundingClientRect();
      const t = this.xToT(e.clientX - r.left, r.width);
      drag = { x0: e.clientX, t0: t, shift: e.shiftKey, moved: false, view: [this.t0, this.t1], w: r.width };
      e.preventDefault();
    });
    window.addEventListener('mousemove', (e) => {
      const r = cv.getBoundingClientRect();
      if (e.target === cv) { this.hoverT = this.xToT(e.clientX - r.left, r.width); this.hoverLane = lane; }
      if (!drag) return;
      if (Math.abs(e.clientX - drag.x0) > 3) drag.moved = true;
      if (drag.shift) {
        const t = this.xToT(e.clientX - r.left, r.width);
        const a = this.snapBar(Math.min(drag.t0, t)), b = this.snapBar(Math.max(drag.t0, t));
        this.selection = b > a ? [a, b] : null;
      } else if (drag.moved) {
        const dt = ((e.clientX - drag.x0) / drag.w) * (drag.view[1] - drag.view[0]);
        this.follow = false;
        this.setView(drag.view[0] - dt, drag.view[1] - dt);
      }
    });
    window.addEventListener('mouseup', () => {
      if (!drag) return;
      if (drag.shift && this.selection) { this.player.setLoop(...this.selection); this.listeners.forEach((f) => f('loop')); }
      else if (!drag.moved) this.player.seek(drag.t0);
      drag = null;
    });
    cv.addEventListener('mouseleave', () => { this.hoverT = null; });
    cv.addEventListener('wheel', (e) => {
      const r = cv.getBoundingClientRect();
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault(); this.follow = false;
        this.zoom(Math.exp(e.deltaY * 0.0025), this.xToT(e.clientX - r.left, r.width));
      } else if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
        e.preventDefault(); this.follow = false;
        const d = (e.shiftKey ? e.deltaY : e.deltaX) / r.width * (this.t1 - this.t0);
        this.setView(this.t0 + d, this.t1 + d);
      }
    }, { passive: false });
  }

  _loop() {
    const t = this.player.time;
    if (this.follow && this.player.playing) {
      const span = this.t1 - this.t0;
      if (t > this.t1 - span * 0.1 || t < this.t0) this.setView(t - span * 0.1, t - span * 0.1 + span);
    }
    if (this.dirty) { for (const l of this.lanes) l.drawBase(); this.dirty = false; }
    for (const l of this.lanes) l.drawOverlay(t);
    if (this.player.playing || this._lastT !== t) this.listeners.forEach((f) => f('time', t));
    this._lastT = t;
    requestAnimationFrame(this._loop);
  }
}

// A lane: label column + two stacked canvases (static base, dynamic overlay).
export class Lane {
  constructor(id, title, height, drawFn, opts = {}) {
    this.id = id; this.title = title; this.height = height; this.drawFn = drawFn; this.opts = opts;
    this.label = h('div', { class: 'label' }, h('div', { class: 't' }, title), opts.legend || '', opts.extra || '');
    this.base = h('canvas'); this.over = h('canvas');
    this.cv = h('div', { class: 'cv' }, this.base, this.over);
    this.el = h('div', { class: 'lane', style: { height: `${height}px` } }, this.label, this.cv);
    this.label.addEventListener('dblclick', () => { this.el.classList.toggle('collapsed'); });
    this.label.title = 'double-click to collapse';
  }
  resize() {
    const dpr = window.devicePixelRatio || 1;
    const w = this.cv.clientWidth || 600, hgt = this.height;
    for (const c of [this.base, this.over]) { c.width = w * dpr; c.height = hgt * dpr; c.style.width = `${w}px`; c.style.height = `${hgt}px`; }
    this.W = w; this.H = hgt; this.dpr = dpr;
  }
  drawBase() {
    if (this.el.classList.contains('collapsed')) return;
    const g = this.base.getContext('2d');
    g.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    g.clearRect(0, 0, this.W, this.H);
    // bar lines behind everything
    const tl = this.tl;
    if (!this.opts.noGrid && tl.bars.length) {
      const span = tl.t1 - tl.t0, pxPerBar = this.W / (span / ((tl.bars[1] - tl.bars[0]) || 2));
      const every = pxPerBar < 6 ? 16 : pxPerBar < 14 ? 4 : 1;
      g.lineWidth = 1;
      tl.bars.forEach((b, i) => {
        if (b < tl.t0 || b > tl.t1 || i % every) return;
        const x = Math.round(tl.tToX(b, this.W)) + 0.5;
        g.strokeStyle = i % (every * 4) === 0 ? 'rgba(255,255,255,0.10)' : 'rgba(255,255,255,0.045)';
        g.beginPath(); g.moveTo(x, 0); g.lineTo(x, this.H); g.stroke();
      });
    }
    try { this.drawFn(g, this.W, this.H, tl, this); } catch (e) { console.error(this.id, e); }
  }
  drawOverlay(t) {
    if (this.el.classList.contains('collapsed')) return;
    const g = this.over.getContext('2d');
    const tl = this.tl;
    g.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    g.clearRect(0, 0, this.W, this.H);
    const loop = tl.player.loop || tl.selection;
    if (loop) {
      const a = tl.tToX(loop[0], this.W), b = tl.tToX(loop[1], this.W);
      g.fillStyle = tl.player.loop ? 'rgba(72,176,255,0.10)' : 'rgba(255,255,255,0.06)';
      g.fillRect(a, 0, b - a, this.H);
      g.fillStyle = 'rgba(72,176,255,0.7)'; g.fillRect(a, 0, 1, this.H); g.fillRect(b - 1, 0, 1, this.H);
    }
    if (tl.hoverT != null) {
      const x = tl.tToX(tl.hoverT, this.W);
      g.fillStyle = 'rgba(255,255,255,0.18)'; g.fillRect(x, 0, 1, this.H);
      if (tl.hoverLane === this && this.opts.hover) {
        const txt = this.opts.hover(tl.hoverT);
        if (txt) { g.font = '11px system-ui'; const w = g.measureText(txt).width + 8; const xx = Math.min(x + 6, this.W - w);
          g.fillStyle = 'rgba(0,0,0,0.75)'; g.fillRect(xx, 2, w, 16); g.fillStyle = '#fff'; g.fillText(txt, xx + 4, 14); }
      }
    }
    for (const hl of tl.highlights || []) {
      const a = tl.tToX(hl[0], this.W), b = tl.tToX(hl[1], this.W);
      g.fillStyle = 'rgba(255,122,61,0.18)'; g.fillRect(a, 0, Math.max(2, b - a), this.H);
    }
    const x = tl.tToX(t, this.W);
    g.fillStyle = '#ff7a3d'; g.fillRect(Math.round(x), 0, 1.5, this.H);
  }
}
