// Small shared helpers.
export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

export function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === 'class') el.className = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else if (v === true) el.setAttribute(k, '');
    else if (v !== false && v != null) el.setAttribute(k, v);
  }
  for (const kid of kids.flat()) {
    if (kid == null || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

export async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  const ct = r.headers.get('content-type') || '';
  return ct.includes('json') ? r.json() : r;
}
export const post = (path, body) => api(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });

export function toast(msg, ms = 2500) {
  const t = $('#toast'); t.textContent = msg; t.style.display = 'block';
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.style.display = 'none'), ms);
}

export const fmtTime = (s) => {
  if (s == null || !isFinite(s)) return '–';
  const m = Math.floor(s / 60), r = s - m * 60;
  return `${m}:${r.toFixed(2).padStart(5, '0')}`;
};
export const fmt = (v, d = 1) => (v == null || !isFinite(v) ? '–' : Number(v).toFixed(d));
export const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

export const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
export const midiName = (m) => `${NOTE_NAMES[Math.round(m) % 12]}${Math.floor(Math.round(m) / 12) - 1}`;

export const CLASS_COLORS = {
  kick: '#ff5d5d', snare: '#ffb84d', clap: '#ffe14d', hat_closed: '#5dd3ff', hat_open: '#4d7dff',
  cymbal: '#b483ff', tom: '#ff8c5d', perc: '#5dff9b', rim: '#c6ff5d',
};
export const SECTION_COLORS = {
  intro: '#4a5568', build: '#c08a1e', drop: '#d64545', breakdown: '#2f78c4', outro: '#55607a',
  verse: '#3c8d6e', bridge: '#7a5ac8', main: '#b3543a',
};
export const PALETTE = ['#ff7a3d', '#48b0ff', '#3ecf8e', '#f5b041', '#c77dff', '#ff5d8f', '#5ee0d0', '#d0e05e', '#9aa4b8'];

// Confidence widget: a small bar coloured red→amber→green.
export function confBar(c, title = '') {
  const v = c == null ? 0 : clamp(c, 0, 1);
  const col = v < 0.4 ? 'var(--bad)' : v < 0.7 ? 'var(--warn)' : 'var(--good)';
  return h('span', { class: 'conf', title: `${title} confidence ${(v * 100).toFixed(0)}%` }, h('i', { style: { width: `${v * 100}%`, background: col } }));
}
export function confBadge(c) {
  if (c == null) return h('span', { class: 'badge' }, 'n/a');
  const cls = c < 0.4 ? 'low' : c >= 0.7 ? 'high' : '';
  return h('span', { class: `badge ${cls}`, title: 'confidence' }, `${Math.round(c * 100)}%`);
}

// magma-like colour map LUT for spectrogram
export const LUT = (() => {
  const stops = [[0, 0, 0, 4], [0.25, 59, 15, 112], [0.5, 140, 41, 129], [0.7, 222, 73, 104], [0.85, 254, 159, 109], [1, 252, 253, 191]];
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const x = i / 255; let k = 0;
    while (k < stops.length - 2 && x > stops[k + 1][0]) k++;
    const [x0, r0, g0, b0] = stops[k], [x1, r1, g1, b1] = stops[k + 1];
    const f = (x - x0) / (x1 - x0);
    lut[i * 3] = r0 + f * (r1 - r0); lut[i * 3 + 1] = g0 + f * (g1 - g0); lut[i * 3 + 2] = b0 + f * (b1 - b0);
  }
  return lut;
})();
