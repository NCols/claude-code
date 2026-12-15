// App shell: hash router (#/library, #/track/<id>, #/compare), drag & drop, track view wiring.
import { $, $$, h, api, post, toast, fmt, fmtTime, confBar, PALETTE, CLASS_COLORS } from './util.js';
import { Player } from './player.js';
import { Timeline, Lane } from './timeline.js';
import * as L from './lanes.js';
import { PANELS } from './panels.js';
import { compareView } from './compare.js';

const view = $('#view');
let INFO = null;
let current = null; // active track view controller (for cleanup)

async function init() {
  INFO = await api('/api/info');
  const ml = INFO.ml;
  $('#ml-status').textContent = `device: ${ml.device} · ` + ['demucs', 'beat_this', 'larsnet', 'torchcrepe', 'basic_pitch'].map((k) => `${k} ${ml[k] ? '✓' : '✗'}`).join(' ');
  $('#file-input').addEventListener('change', (e) => e.target.files[0] && upload(e.target.files[0]));
  let dragDepth = 0;
  window.addEventListener('dragenter', (e) => { e.preventDefault(); dragDepth++; $('#drop-overlay').classList.add('show'); });
  window.addEventListener('dragleave', () => { if (--dragDepth <= 0) $('#drop-overlay').classList.remove('show'); });
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', (e) => { e.preventDefault(); dragDepth = 0; $('#drop-overlay').classList.remove('show'); const f = e.dataTransfer.files[0]; if (f) upload(f); });
  window.addEventListener('hashchange', route);
  route();
}

async function upload(file) {
  toast(`Uploading ${file.name}…`, 60000);
  const fd = new FormData(); fd.append('file', file);
  const r = await api('/api/tracks', { method: 'POST', body: fd });
  toast('Analysis started');
  location.hash = `#/track/${r.id}`;
}

function route() {
  if (current?.destroy) current.destroy();
  current = null;
  const [, page, arg] = location.hash.split('/');
  $$('#topbar nav a').forEach((a) => a.classList.toggle('active', a.dataset.nav === (page || 'library')));
  if (page === 'track' && arg) current = trackView(arg);
  else if (page === 'compare') current = compareView(view, INFO, location.hash);
  else libraryView();
}

// ------------------------------------------------------------------------------- library
async function libraryView() {
  const folder = h('input', { type: 'text', placeholder: 'C:\\Music\\to-analyze', style: { width: '360px' } });
  const tbody = h('tbody');
  view.replaceChildren(h('div', { class: 'page' },
    h('h2', {}, 'Library'),
    h('div', { class: 'dropzone' }, 'Drop an audio file anywhere, or use “Open audio…”. Everything stays on this computer.'),
    h('div', {}, h('b', {}, 'Batch analyze a folder: '), folder, ' ',
      h('button', { onclick: async () => { try { const r = await post('/api/batch', { folder: folder.value }); toast(`${r.queued.length} files queued`); load(); } catch (e) { toast(e.message); } } }, 'Queue folder'),
      h('div', { class: 'muted small' }, 'Files are analysed one after another in the background (originals are referenced, not copied).')),
    h('h3', {}, 'Analysed tracks'),
    h('table', { class: 'lib' }, h('thead', {}, h('tr', {}, ['Title', 'BPM', 'Key', 'Genre', 'Length', 'LUFS', 'Modules', 'Status', ''].map((t) => h('th', {}, t)))), tbody)));
  async function load() {
    const rows = await api('/api/tracks');
    tbody.replaceChildren(...rows.map((r) => h('tr', {},
      h('td', {}, h('a', { href: `#/track/${r.id}` }, r.filename || r.id)),
      h('td', {}, fmt(r['tempo.bpm'], 1)), h('td', {}, r['harmony.key']?.label || ''), h('td', {}, r['genre.preset'] || ''),
      h('td', {}, fmtTime(r['preprocess.duration'])), h('td', {}, fmt(r['preprocess.lufs_integrated'], 1)),
      h('td', {}, `${r.modules_done}/${r.modules_total}`), h('td', {}, r.job || ''),
      h('td', {}, h('a', { href: `#/compare/${r.id}` }, 'compare'), ' · ', h('a', { href: '#', onclick: async (e) => { e.preventDefault(); if (confirm('Delete this analysis?')) { await fetch(`/api/tracks/${r.id}`, { method: 'DELETE' }); load(); } } }, 'delete')))));
  }
  load();
  const iv = setInterval(load, 4000);
  current = { destroy: () => clearInterval(iv) };
}

// ------------------------------------------------------------------------------- track view
function trackView(id) {
  const player = new Player();
  const ctl = { destroy: () => { player.clear(); clearInterval(ctl.poll); window.removeEventListener('keydown', onKey); } };
  let T = null, R = {}, tl = null, tab = 'overview', stems = [], lastStateSig = '';
  const head = h('div', { class: 'track-head' });
  const progress = h('div', { class: 'progress' });
  const timeEl = h('span', { class: 'time' }, '0:00.00');
  const loopA = h('input', { type: 'number', min: 1, value: 1, title: 'loop start bar' });
  const loopB = h('input', { type: 'number', min: 2, value: 5, title: 'loop end bar (exclusive)' });
  const playBtn = h('button', { class: 'primary', onclick: () => player.toggle() }, '▶ Play');
  const loopBtn = h('button', { onclick: () => toggleLoop() }, 'Loop bars');
  const followBtn = h('button', { class: 'on', onclick: () => { tl.follow = !tl.follow; followBtn.classList.toggle('on', tl.follow); } }, 'Follow');
  const transport = h('div', { class: 'transport' }, playBtn, h('button', { onclick: () => player.stop() }, '■'), timeEl,
    loopBtn, loopA, '–', loopB,
    h('span', { class: 'muted small' }, 'shift+drag on any lane = loop · ctrl+wheel = zoom · drag = pan'),
    h('span', { style: { marginLeft: 'auto' } }, h('button', { onclick: () => tl.zoom(0.5, player.time) }, '+'), ' ', h('button', { onclick: () => tl.zoom(2, player.time) }, '−'), ' ', h('button', { onclick: () => tl.fit() }, 'Fit'), ' ', followBtn));
  const lanesEl = h('div', { class: 'lanes' });
  const tabsEl = h('div', { class: 'tabs' });
  const panelEl = h('div', { class: 'panel' });
  const mixerEl = h('div', { class: 'panel mixer', style: { flex: 'none', maxHeight: '34%', borderTop: '1px solid var(--line)' } });
  view.replaceChildren(h('div', { class: 'track' }, head, progress, transport, lanesEl, h('div', { class: 'side' }, tabsEl, panelEl, mixerEl)));
  tl = new Timeline(lanesEl, player);
  player.onchange = () => { playBtn.textContent = player.playing ? '❚❚ Pause' : '▶ Play'; loopBtn.classList.toggle('on', !!player.loop); renderMixer(); tl.redraw(); };

  function toggleLoop() {
    if (player.loop) { player.setLoop(null); tl.selection = null; return; }
    const bars = tl.bars; const a = bars[(+loopA.value || 1) - 1], b = bars[(+loopB.value || 2) - 1] ?? player.duration;
    if (a != null && b > a) player.setLoop(a, b);
  }
  tl.listeners.add((what, t) => {
    if (what === 'time') {
      const b = tl.barAt(t);
      const beat = b && T?.results?.tempo ? Math.floor(b.frac * (R.tempo?.meter || 4)) + 1 : null;
      timeEl.textContent = `${fmtTime(t)}  ${b ? `bar ${b.bar}.${beat}` : ''}`;
      if (tab === 'drums' && b && b.bar !== ctl._lastBar) { ctl._lastBar = b.bar; renderPanel(); }
    }
    if (what === 'loop' && player.loop) { const a = tl.barAt(player.loop[0] + 1e-3), b = tl.barAt(player.loop[1] + 1e-3); if (a) loopA.value = a.bar; if (b) loopB.value = b.bar; }
  });
  function onKey(e) {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
    if (e.code === 'Space') { e.preventDefault(); player.toggle(); }
    if (e.key === 'l') toggleLoop();
    if (e.key === 'f') tl.fit();
  }
  window.addEventListener('keydown', onKey);

  const pctx = {
    get R() { return R; }, get state() { return T?.state; }, get corrections() { return T?.corrections; }, get settings() { return T?.settings || {}; },
    track: id, player, info: INFO, get stems() { return stems; }, get allModules() { return INFO.modules.map((m) => m.name); },
    currentBar: () => tl.barAt(player.time)?.bar ?? 1,
    jump: (t, tEnd, lane) => { player.seek(t); const span = tl.t1 - tl.t0; if (t < tl.t0 || t > tl.t1) tl.setView(t - span * 0.2, t - span * 0.2 + span);
      tl.highlights = tEnd ? [[t, tEnd]] : [[t, t + 0.05]]; setTimeout(() => { tl.highlights = []; }, 2500);
      const ln = tl.lanes.find((x) => x.id === lane); if (ln) ln.el.scrollIntoView({ block: 'nearest', behavior: 'smooth' }); },
    jumpBar: (bar) => { const t = tl.bars[bar - 1]; if (t != null) pctx.jump(t, tl.bars[bar] ?? t + 2); },
    startPolling: () => startPolling(),
  };

  const TABS = [['overview', 'Overview'], ['report', 'Why it works'], ['drums', 'Drums'], ['groove', 'Groove'], ['harmony', 'Harmony'], ['bass', 'Bass/Lead'], ['mix', 'Sound & mix'], ['fix', 'Corrections'], ['export', 'Export']];
  function renderTabs() { tabsEl.replaceChildren(...TABS.map(([k, n]) => h('button', { class: tab === k ? 'on' : '', onclick: () => { tab = k; renderTabs(); renderPanel(); } }, n))); }
  function renderPanel() { try { panelEl.replaceChildren(...PANELS[tab](pctx).filter((x) => x != null && x !== false)); } catch (e) { console.error(e); panelEl.replaceChildren(h('div', { class: 'note' }, String(e))); } }

  function renderHead() {
    const P = R.preprocess, Tm = R.tempo, K = R.harmony?.key, G = R.genre;
    const presetSel = h('select', { title: 'genre preset (auto-detected; override here)', onchange: async (e) => { await post(`/api/tracks/${id}/analyze`, { preset: e.target.value }); toast('Preset applied'); startPolling(); } },
      h('option', { value: 'auto' }, `auto: ${G?.label || '…'}`), Object.entries(INFO.presets).map(([k, v]) => h('option', { value: k, selected: T.settings?.preset === k }, v)));
    head.replaceChildren(...[
      h('h2', { title: T.meta.filename }, T.meta.filename || id),
      Tm && h('span', { class: 'chip' }, h('b', {}, `${fmt(Tm.bpm, 2)} BPM`), confBar(Tm.confidence?.beats, 'beat')),
      Tm && h('span', { class: 'chip' }, Tm.time_signature),
      K && h('span', { class: `chip ${K.confidence < 0.4 ? 'lowconf' : ''}` }, h('b', {}, K.label), K.camelot || '', confBar(K.confidence, 'key')),
      G && h('span', { class: 'chip' }, 'genre', presetSel, confBar(G.confidence, 'genre')),
      P && h('span', { class: 'chip' }, `${fmt(P.lufs_integrated, 1)} LUFS`),
      h('span', { style: { marginLeft: 'auto' } }),
      h('button', { onclick: async () => { await post(`/api/tracks/${id}/analyze`, {}); startPolling(); } }, 'Analyze / update'),
      h('a', { class: 'btn', href: `/api/tracks/${id}/download/all` }, 'Download all'),
    ].filter(Boolean));
  }

  function renderProgress(job, state) {
    const mods = INFO.modules.map((m) => m.name);
    const running = job && (job.state === 'running' || job.state === 'queued');
    progress.classList.toggle('show', !!running || Object.values(state || {}).some((s) => s.status === 'error'));
    progress.replaceChildren(h('b', { class: 'small', style: { marginRight: '6px' } }, running ? (job.state === 'queued' ? 'Queued' : 'Analyzing') : 'Modules'),
      ...mods.map((m) => {
        const js = job?.modules?.[m]; const st = state?.[m] || {};
        const status = js?.status || st.status || 'pending'; const p = js?.progress ?? st.progress ?? 0;
        return h('span', { class: `mod ${status}`, title: (js?.message || st.message || st.error || '') },
          h('i', { class: 'bar', style: { width: `${status === 'running' ? p * 100 : 0}%` } }), h('span', {}, `${m}${status === 'running' ? ` ${Math.round(p * 100)}%` : status === 'error' ? ' ✗' : status === 'done' || status === 'cached' ? ' ✓' : ''}`));
      }));
  }

  async function loadAll() {
    T = await api(`/api/tracks/${id}`);
    R = T.results;
    const peaks = R.preprocess ? await api(`/api/tracks/${id}/files/preprocess/peaks.json`).catch(() => null) : null;
    let spec = null;
    if (R.preprocess?.spectrogram) { const r = await fetch(`/api/tracks/${id}/files/preprocess/spec.bin`); if (r.ok) spec = new Uint8Array(await r.arrayBuffer()); }
    stems = await api(`/api/tracks/${id}/stems`).catch(() => []);
    // audio: original + stems
    if (!player.tracks.has('mix')) player.add('mix', 'Original mix', `/api/tracks/${id}/source`, { audible: true, color: '#d8dee9' });
    stems.forEach((s, i) => player.add(`stem:${s.module}:${s.name}`, s.name, s.url, { color: s.color || PALETTE[i % PALETTE.length] }));
    player.load('mix').catch((e) => toast(`audio decode failed: ${e.message}`));
    const dur = R.preprocess?.duration || player.duration || 60;
    tl.setDuration(dur);
    tl.setGrid(R.tempo?.beats, R.tempo?.downbeats);
    buildLanes(peaks, spec);
    renderHead(); renderTabs(); renderPanel(); renderMixer();
  }

  function buildLanes(peaks, spec) {
    tl.clearLanes();
    tl.addLane(L.rulerLane(R));
    tl.addLane(L.waveLane(R, peaks));
    const ov = [];
    if (R.bass?.f0) ov.push({ name: 'bass f0', color: '#3ecf8e', t0: R.bass.f0.t0, fps: R.bass.f0.fps, values: R.bass.f0.hz });
    if (R.lead?.f0) ov.push({ name: 'lead f0', color: '#48b0ff', t0: R.lead.f0.t0, fps: R.lead.f0.fps, values: R.lead.f0.hz });
    if (R.acid?.curves?.cutoff_hz) ov.push({ name: 'filter cutoff', color: '#ffe14d', t0: R.acid.curves.t0 || 0, fps: R.acid.curves.fps, values: R.acid.curves.cutoff_hz });
    tl.addLane(L.specLane(R, spec, ov));
    if (R.harmony) tl.addLane(L.chordLane(R));
    if (R.drums) { tl.addLane(L.drumLane(R)); tl.addLane(L.microLane(R)); }
    if (R.bass) tl.addLane(L.pianoLane('bass', 'Bass', R.bass.notes, { f0: R.bass.f0, color: '#3ecf8e', conf: R.bass.low_conf_regions, height: 110 }));
    if (R.lead) tl.addLane(L.pianoLane('lead', 'Lead', R.lead.notes, { f0: R.lead.f0, color: '#48b0ff', ghost: R.lead.poly_notes, conf: R.lead.low_conf_regions, height: 130 }));
    if (R.harmony?.chord_notes) tl.addLane(L.pianoLane('chordroll', 'Chord voicings', R.harmony.chord_notes, { color: '#ff7a3d', height: 80 }));
    const S = R.structure?.curves;
    if (S) tl.addLane(L.curveLane('energy', 'Energy & density', [
      { name: 'loudness', color: '#ff7a3d', t0: S.t0 || 0, fps: S.fps, values: S.loudness_db, unit: ' dB', fill: true },
      { name: 'onset density', color: '#48b0ff', t0: S.t0 || 0, fps: S.fps, values: S.onset_density, unit: '/s' },
      { name: 'brightness', color: '#ffe14d', t0: S.t0 || 0, fps: S.fps, values: S.centroid_hz, unit: ' Hz' },
    ]));
    const A = R.acid?.curves;
    if (A) tl.addLane(L.curveLane('filter', 'Filter (acid)', [
      { name: 'cutoff', color: '#ffe14d', t0: A.t0 || 0, fps: A.fps, values: A.cutoff_hz, unit: ' Hz' },
      { name: 'resonance', color: '#c77dff', t0: A.t0 || 0, fps: A.fps, values: A.resonance_db, unit: ' dB' },
    ]));
    const M = R.mix?.sidechain?.timeline;
    if (M) tl.addLane(L.curveLane('sidechain', 'Sidechain pump', [{ name: 'duck depth', color: '#48b0ff', t0: M.t0 || 0, fps: M.fps, values: M.depth_db, unit: ' dB', fill: true }]));
    if (R.tempo?.bpm_curve?.length > 2) {
      const c = R.tempo.bpm_curve; const fps = 1 / ((c[1][0] - c[0][0]) || 1);
      tl.addLane(L.curveLane('tempo', 'Tempo', [{ name: 'BPM', color: '#9aa4b8', t0: c[0][0], fps, values: c.map((x) => x[1]), min: R.tempo.bpm - 2, max: R.tempo.bpm + 2 }], { height: 40 }));
    }
  }

  function renderMixer() {
    const rows = [...player.tracks.values()];
    mixerEl.replaceChildren(h('div', { class: 'small', style: { marginBottom: '4px' } }, h('b', {}, 'Stem mixer'), h('span', { class: 'muted' }, ' — M mute · S solo (sample-synced)')),
      ...rows.map((t) => h('div', { class: 'row' },
        h('div', { class: 'nm', title: t.name }, h('i', { style: { background: t.color } }), t.name, t.loading && !t.buffer ? h('span', { class: 'muted' }, ' …') : ''),
        h('button', { class: t.mute ? 'on' : '', onclick: () => player.setMute(t.id, !t.mute) }, 'M'),
        h('button', { class: t.solo ? 'on' : '', onclick: () => player.setSolo(t.id, !t.solo) }, 'S'),
        h('input', { type: 'range', min: 0, max: 1.5, step: 0.01, value: t.vol, oninput: (e) => player.setVol(t.id, +e.target.value) }))),
      rows.length <= 1 ? h('div', { class: 'muted small' }, 'Stems appear here once separation has run.') : '');
  }

  function startPolling() {
    clearInterval(ctl.poll);
    ctl.poll = setInterval(async () => {
      let st;
      try { st = await api(`/api/tracks/${id}/status`); } catch (e) { return; }
      renderProgress(st.job, st.state);
      const sig = JSON.stringify(Object.entries(st.state).map(([k, v]) => [k, v.status, v.key]));
      if (sig !== lastStateSig) { lastStateSig = sig; await loadAll(); }
      if (!st.job || st.job.state === 'done' || st.job.state === 'error') { clearInterval(ctl.poll); renderProgress(st.job, st.state); }
    }, 1000);
  }

  view.querySelector('.track').style.display = 'grid';
  loadAll().then(() => startPolling()).catch((e) => toast(String(e)));
  return ctl;
}

init();
