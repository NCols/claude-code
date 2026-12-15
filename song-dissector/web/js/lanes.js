// Lane factories: each turns a module result into a Lane drawn on the shared timeline.
import { Lane } from './timeline.js';
import { h, LUT, CLASS_COLORS, SECTION_COLORS, PALETTE, midiName, fmt } from './util.js';

const visible = (tl, s, e) => e >= tl.t0 && s <= tl.t1;
const legend = (items) => h('div', { class: 'legend' }, items.map(([n, c]) => h('span', {}, h('b', { style: { color: c } }, '■'), ' ', n)));

// ------------------------------------------------------------------ ruler (bars + sections)
export function rulerLane(R) {
  const secs = R.structure?.sections || [];
  return new Lane('ruler', 'Bars', 30, (g, W, H, tl) => {
    g.font = '10px system-ui'; g.fillStyle = '#8590a2';
    const bars = tl.bars; const span = tl.t1 - tl.t0;
    const pxBar = bars.length > 1 ? W / (span / (bars[1] - bars[0])) : 50;
    const every = pxBar < 12 ? 16 : pxBar < 30 ? 4 : 1;
    bars.forEach((b, i) => { if (i % every === 0 && b >= tl.t0 && b <= tl.t1) g.fillText(String(i + 1), tl.tToX(b, W) + 2, 10); });
    for (const s of secs) {
      if (!visible(tl, s.s, s.e)) continue;
      const a = tl.tToX(s.s, W), b = tl.tToX(s.e, W);
      g.fillStyle = SECTION_COLORS[s.func] || PALETTE[(s.label || 'A').charCodeAt(0) % PALETTE.length];
      g.fillRect(a, 14, b - a - 1, 15);
      g.fillStyle = '#fff'; g.font = '10px system-ui';
      g.save(); g.beginPath(); g.rect(a, 14, b - a - 2, 15); g.clip();
      g.fillText(`${s.func || ''} ${s.label || ''}`.trim(), a + 3, 25); g.restore();
    }
  }, { noGrid: true, hover: (t) => { const s = secs.find((x) => t >= x.s && t < x.e); return s ? `${s.func} (${s.label}) · bars ${s.bars?.[0]}–${s.bars?.[1]}` : ''; } });
}

// ------------------------------------------------------------------ waveform with section colours
export function waveLane(R, peaks) {
  const secs = R.structure?.sections || [];
  const trans = R.structure?.transitions || [];
  return new Lane('wave', 'Waveform', 70, (g, W, H, tl) => {
    for (const s of secs) {
      if (!visible(tl, s.s, s.e)) continue;
      g.fillStyle = (SECTION_COLORS[s.func] || '#555') + '33';
      const a = tl.tToX(s.s, W); g.fillRect(a, 0, tl.tToX(s.e, W) - a, H);
    }
    if (!peaks) return;
    const rate = peaks.rate, mid = H / 2;
    g.fillStyle = '#9fb3c8';
    for (let x = 0; x < W; x++) {
      const a = Math.floor(tl.xToT(x, W) * rate), b = Math.max(a + 1, Math.floor(tl.xToT(x + 1, W) * rate));
      let lo = 0, hi = 0;
      for (let i = a; i < b && i < peaks.min.length; i++) { if (peaks.min[i] < lo) lo = peaks.min[i]; if (peaks.max[i] > hi) hi = peaks.max[i]; }
      g.fillRect(x, mid - hi * mid * 0.95, 1, Math.max(1, (hi - lo) * mid * 0.95));
    }
    g.fillStyle = '#7d8ba0';
    for (let x = 0; x < W; x++) {
      const i = Math.floor(tl.xToT(x, W) * rate); const r = peaks.rms[i] || 0;
      g.fillRect(x, mid - r * mid * 0.95, 1, 2 * r * mid * 0.95);
    }
    for (const tr of trans) {
      if (tr.t < tl.t0 || tr.t > tl.t1) continue;
      const x = tl.tToX(tr.t, W);
      g.fillStyle = '#ffd84d'; g.beginPath(); g.moveTo(x, 0); g.lineTo(x + 5, 7); g.lineTo(x - 5, 7); g.fill();
    }
  }, { hover: (t) => { const tr = trans.find((x) => Math.abs(x.t - t) < 0.5); const s = secs.find((x) => t >= x.s && t < x.e); return tr ? `${tr.type} (${Math.round(tr.conf * 100)}%)` : s ? `${s.func} ${s.label}` : ''; } });
}

// ------------------------------------------------------------------ spectrogram (tiled offscreen canvases)
export function specLane(R, specBytes, overlays = []) {
  const sp = R.preprocess?.spectrogram;
  let tiles = [];
  if (sp && specBytes) {
    const bins = sp.bins, frames = sp.frames, TW = 4096;
    for (let f0 = 0; f0 < frames; f0 += TW) {
      const w = Math.min(TW, frames - f0);
      const c = document.createElement('canvas'); c.width = w; c.height = bins;
      const img = c.getContext('2d').createImageData(w, bins);
      for (let y = 0; y < bins; y++) for (let x = 0; x < w; x++) {
        const v = specBytes[y * frames + f0 + x], o = (y * w + x) * 4;
        img.data[o] = LUT[v * 3]; img.data[o + 1] = LUT[v * 3 + 1]; img.data[o + 2] = LUT[v * 3 + 2]; img.data[o + 3] = 255;
      }
      c.getContext('2d').putImageData(img, 0, 0);
      tiles.push({ f0, w, c });
    }
  }
  const fToY = (f, H) => H * (1 - Math.log(f / sp.fmin) / Math.log(sp.fmax / sp.fmin));
  const lane = new Lane('spec', 'Spectrogram', 150, (g, W, H, tl) => {
    if (!sp) return;
    g.imageSmoothingEnabled = true;
    for (const tile of tiles) {
      const ta = tile.f0 / sp.fps, tb = (tile.f0 + tile.w) / sp.fps;
      if (!visible(tl, ta, tb)) continue;
      const a = Math.max(ta, tl.t0), b = Math.min(tb, tl.t1);
      const sx = (a - ta) * sp.fps, sw = (b - a) * sp.fps;
      g.drawImage(tile.c, sx, 0, Math.max(1, sw), sp.bins, tl.tToX(a, W), 0, tl.tToX(b, W) - tl.tToX(a, W), H);
    }
    // codec lowpass line
    const lp = R.preprocess?.lowpass;
    if (lp?.is_brickwall) { const y = fToY(lp.cutoff_hz, H); g.strokeStyle = 'rgba(255,255,255,0.35)'; g.setLineDash([4, 4]); g.beginPath(); g.moveTo(0, y); g.lineTo(W, y); g.stroke(); g.setLineDash([]); }
    g.font = '9px system-ui'; g.fillStyle = 'rgba(255,255,255,0.6)';
    for (const f of [50, 100, 200, 500, 1000, 2000, 5000, 10000]) { if (f > sp.fmin && f < sp.fmax) g.fillText(f >= 1000 ? `${f / 1000}k` : f, 2, fToY(f, H) - 1); }
    for (const ov of overlays) {
      g.strokeStyle = ov.color; g.lineWidth = 1.5; g.beginPath(); let pen = false;
      for (let i = 0; i < ov.values.length; i++) {
        const t = ov.t0 + i / ov.fps; if (t < tl.t0 || t > tl.t1) { pen = false; continue; }
        const v = ov.values[i]; if (!v || v <= 0) { pen = false; continue; }
        const x = tl.tToX(t, W), y = fToY(v, H);
        if (pen) g.lineTo(x, y); else { g.moveTo(x, y); pen = true; }
      }
      g.stroke(); g.lineWidth = 1;
    }
  }, {
    hover: (t) => '',
    legend: overlays.length ? legend(overlays.map((o) => [o.name, o.color])) : (R.preprocess?.lowpass?.is_brickwall ? h('div', { class: 'muted small' }, `dashed: codec cut ${fmt(R.preprocess.lowpass.cutoff_hz / 1000, 1)} kHz`) : ''),
  });
  return lane;
}

// ------------------------------------------------------------------ key + chords
export function chordLane(R) {
  const H = R.harmony;
  const chords = H?.chords || [];
  const keys = H?.key_segments || [];
  return new Lane('chords', 'Key & chords', 46, (g, W, Hh, tl) => {
    g.font = '10px system-ui';
    for (const k of keys) {
      if (!visible(tl, k.s, k.e)) continue;
      const a = tl.tToX(k.s, W), b = tl.tToX(k.e, W);
      g.fillStyle = 'rgba(72,176,255,' + (0.15 + 0.35 * (k.conf ?? 1)) + ')'; g.fillRect(a, 0, b - a - 1, 14);
      g.fillStyle = '#fff'; g.save(); g.beginPath(); g.rect(a, 0, b - a - 2, 14); g.clip(); g.fillText(k.label, a + 3, 11); g.restore();
    }
    for (const c of chords) {
      if (!visible(tl, c.s, c.e)) continue;
      const a = tl.tToX(c.s, W), b = tl.tToX(c.e, W);
      const low = (c.conf ?? 1) < 0.4;
      g.fillStyle = c.label === 'N' ? '#2a303b' : `rgba(255,122,61,${0.25 + 0.55 * (c.conf ?? 1)})`;
      g.fillRect(a, 16, b - a - 1, 28);
      if (low) { g.strokeStyle = '#f5b041'; g.setLineDash([3, 3]); g.strokeRect(a + 0.5, 16.5, b - a - 2, 27); g.setLineDash([]); }
      g.save(); g.beginPath(); g.rect(a, 16, b - a - 2, 28); g.clip();
      g.fillStyle = '#fff'; g.font = '11px system-ui'; g.fillText(c.label, a + 3, 28);
      g.fillStyle = '#ffd9c6'; g.font = '10px system-ui'; g.fillText(c.roman || '', a + 3, 40); g.restore();
    }
  }, { hover: (t) => { const c = chords.find((x) => t >= x.s && t < x.e); return c ? `${c.label} ${c.roman || ''} · ${Math.round((c.conf ?? 0) * 100)}%` : ''; } });
}

// ------------------------------------------------------------------ drum grid
export function drumLane(R) {
  const D = R.drums;
  const rows = D?.rows || [];   // [{key, cls, variant, label}]
  const hits = D?.hits || [];
  const rowH = 13;
  const idx = Object.fromEntries(rows.map((r, i) => [r.key, i]));
  const lane = new Lane('drums', 'Drums', Math.max(40, rows.length * rowH + 4), (g, W, H, tl) => {
    rows.forEach((r, i) => { g.fillStyle = i % 2 ? 'rgba(255,255,255,0.02)' : 'rgba(255,255,255,0.04)'; g.fillRect(0, 2 + i * rowH, W, rowH); });
    const span = tl.t1 - tl.t0, wHit = Math.max(2, Math.min(8, W / span * 0.04));
    for (const x of hits) {
      if (x.t < tl.t0 - 0.1 || x.t > tl.t1) continue;
      const i = idx[x.key]; if (i == null) continue;
      g.globalAlpha = 0.25 + 0.75 * (x.vel ?? 1);
      g.fillStyle = CLASS_COLORS[x.cls] || '#aaa';
      g.fillRect(tl.tToX(x.t, W), 3 + i * rowH, wHit, rowH - 2);
    }
    g.globalAlpha = 1;
  }, {
    legend: h('div', { class: 'small' }, rows.map((r) => h('div', { style: { height: `${rowH}px`, lineHeight: `${rowH}px`, color: CLASS_COLORS[r.cls] || '#aaa', whiteSpace: 'nowrap' } }, r.label))),
    hover: (t) => { const x = hits.reduce((b, y) => (Math.abs(y.t - t) < Math.abs((b?.t ?? 1e9) - t) ? y : b), null); return x && Math.abs(x.t - t) < 0.05 ? `${x.label || x.cls} · vel ${fmt(x.vel, 2)} · ${x.off >= 0 ? '+' : ''}${fmt(x.off, 1)} ms` : ''; },
  });
  lane.label.querySelector('.t').style.marginBottom = '2px';
  return lane;
}

// ------------------------------------------------------------------ piano roll (notes + optional f0 overlay)
export function pianoLane(id, title, notes, { f0 = null, color = '#3ecf8e', ghost = null, height = 120, conf = null } = {}) {
  const all = [...(notes || []), ...(ghost || [])];
  let lo = Math.min(...all.map((n) => n.m), 127), hi = Math.max(...all.map((n) => n.m), 0);
  if (!all.length) { lo = 36; hi = 60; }
  lo = Math.floor(lo) - 2; hi = Math.ceil(hi) + 2;
  const yOf = (m, H) => H - ((m - lo + 0.5) / (hi - lo + 1)) * H;
  return new Lane(id, title, height, (g, W, H, tl) => {
    const rh = H / (hi - lo + 1);
    for (let m = lo; m <= hi; m++) {
      if ([1, 3, 6, 8, 10].includes(((m % 12) + 12) % 12)) { g.fillStyle = 'rgba(255,255,255,0.03)'; g.fillRect(0, yOf(m, H) - rh / 2, W, rh); }
      if (m % 12 === 0 && rh > 3) { g.fillStyle = '#5b6576'; g.font = '9px system-ui'; g.fillText(midiName(m), 2, yOf(m, H) + 3); }
    }
    // low-confidence regions
    for (const r of conf || []) {
      if (!visible(tl, r.s, r.e)) continue;
      const a = tl.tToX(r.s, W);
      g.fillStyle = 'rgba(245,176,65,0.10)'; g.fillRect(a, 0, tl.tToX(r.e, W) - a, H);
    }
    for (const n of ghost || []) {
      if (!visible(tl, n.s, n.e)) continue;
      g.fillStyle = 'rgba(180,180,200,0.25)';
      g.fillRect(tl.tToX(n.s, W), yOf(n.m, H) - rh / 2, Math.max(1, tl.tToX(n.e, W) - tl.tToX(n.s, W)), Math.max(1, rh - 1));
    }
    for (const n of notes || []) {
      if (!visible(tl, n.s, n.e)) continue;
      const lowc = (n.c ?? 1) < 0.5;
      g.fillStyle = lowc ? 'rgba(245,176,65,0.55)' : color;
      g.globalAlpha = 0.45 + 0.55 * (n.v ?? 1);
      const x = tl.tToX(n.s, W), w = Math.max(1.5, tl.tToX(n.e, W) - x);
      g.fillRect(x, yOf(n.m, H) - rh / 2, w, Math.max(2, rh - 1));
      g.globalAlpha = 1;
      if (n.slide) { g.strokeStyle = '#fff'; g.beginPath(); g.moveTo(x, yOf(n.m, H)); g.lineTo(x - 6, yOf(n.slide_from ?? n.m, H)); g.stroke(); }
    }
    if (f0) {
      g.strokeStyle = 'rgba(255,255,255,0.55)'; g.lineWidth = 1; g.beginPath(); let pen = false;
      const a = Math.max(0, Math.floor((tl.t0 - f0.t0) * f0.fps)), b = Math.min(f0.midi.length, Math.ceil((tl.t1 - f0.t0) * f0.fps));
      for (let i = a; i < b; i++) {
        const m = f0.midi[i];
        if (m == null || (f0.conf && f0.conf[i] < 0.3)) { pen = false; continue; }
        const x = tl.tToX(f0.t0 + i / f0.fps, W), y = yOf(m, H);
        if (pen) g.lineTo(x, y); else { g.moveTo(x, y); pen = true; }
      }
      g.stroke();
    }
  }, {
    legend: h('div', { class: 'muted small' }, `${(notes || []).length} notes`, f0 ? h('div', {}, 'line: pitch track') : '', conf?.length ? h('div', { style: { color: '#f5b041' } }, 'amber: low confidence') : ''),
    hover: (t) => { const n = (notes || []).find((x) => t >= x.s && t < x.e); return n ? `${midiName(n.m)} · conf ${fmt(n.c ?? 1, 2)}` : ''; },
  });
}

// ------------------------------------------------------------------ generic curves
export function curveLane(id, title, series, { height = 80, unit = '' } = {}) {
  // series: [{name, color, t0, fps, values, min?, max?, fill?}]
  return new Lane(id, title, height, (g, W, H, tl) => {
    for (const s of series) {
      const v = s.values || [];
      if (!v.length) continue;
      let mn = s.min, mx = s.max;
      if (mn == null || mx == null) { const f = v.filter((x) => x != null && isFinite(x)); mn = mn ?? Math.min(...f); mx = mx ?? Math.max(...f); }
      const yOf = (x) => H - 2 - ((x - mn) / ((mx - mn) || 1)) * (H - 4);
      const a = Math.max(0, Math.floor((tl.t0 - s.t0) * s.fps) - 1), b = Math.min(v.length, Math.ceil((tl.t1 - s.t0) * s.fps) + 1);
      const step = Math.max(1, Math.floor((b - a) / (W * 2)));
      g.strokeStyle = s.color; g.lineWidth = 1.3; g.beginPath(); let pen = false;
      for (let i = a; i < b; i += step) {
        const x = v[i]; if (x == null || !isFinite(x)) { pen = false; continue; }
        const px = tl.tToX(s.t0 + i / s.fps, W), py = yOf(x);
        if (pen) g.lineTo(px, py); else { g.moveTo(px, py); pen = true; }
      }
      g.stroke();
      if (s.fill) { g.lineTo(tl.tToX(s.t0 + (b - 1) / s.fps, W), H); g.lineTo(tl.tToX(s.t0 + a / s.fps, W), H); g.fillStyle = s.color + '22'; g.fill(); }
    }
  }, {
    legend: legend(series.map((s) => [s.name, s.color])),
    hover: (t) => series.map((s) => { const i = Math.round((t - s.t0) * s.fps); const v = s.values?.[i]; return v == null ? null : `${s.name} ${fmt(v, Math.abs(v) < 10 ? 2 : 0)}${s.unit || unit}`; }).filter(Boolean).join(' · '),
  });
}

// ------------------------------------------------------------------ microtiming scatter
export function microLane(R) {
  const hits = (R.drums?.hits || []).filter((x) => x.off != null);
  const lim = 40;
  return new Lane('micro', 'Microtiming (ms)', 90, (g, W, H, tl) => {
    const y = (ms) => H / 2 - (ms / lim) * (H / 2 - 4);
    g.strokeStyle = 'rgba(255,255,255,0.25)'; g.beginPath(); g.moveTo(0, y(0)); g.lineTo(W, y(0)); g.stroke();
    g.fillStyle = '#5b6576'; g.font = '9px system-ui'; g.fillText(`+${lim} late`, 2, 9); g.fillText(`-${lim} early`, 2, H - 2);
    for (const x of hits) {
      if (x.t < tl.t0 || x.t > tl.t1) continue;
      g.fillStyle = CLASS_COLORS[x.cls] || '#aaa';
      g.fillRect(tl.tToX(x.t, W) - 1.5, y(Math.max(-lim, Math.min(lim, x.off))) - 1.5, 3, 3);
    }
  }, { legend: h('div', { class: 'muted small' }, 'hit time − 16th grid'), hover: (t) => '' });
}
