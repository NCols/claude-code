// Side panels for the track view. Each panel renders from the merged module results `R` and
// degrades gracefully when a module has not run (or failed).
import { h, fmt, fmtTime, confBar, confBadge, CLASS_COLORS, PALETTE, SECTION_COLORS, post, toast, midiName } from './util.js';

const kv = (rows) => h('div', { class: 'kv' }, rows.filter(Boolean).flatMap(([k, v]) => [h('div', { class: 'k muted' }, k), h('div', { class: 'v' }, v)]));
const missing = (R, m, state) => {
  const st = state?.[m];
  if (st?.status === 'error') return h('div', { class: 'note' }, `${m} failed: ${st.error}`);
  if (st?.status === 'skipped') return h('div', { class: 'note info' }, `${m} skipped: ${st.error}`);
  return h('div', { class: 'muted' }, `${m}: not analysed yet`);
};

// ---------------------------------------------------------------- tiny canvas charts
export function barChart(values, { labels = [], colors = null, height = 90, min = null, max = null, unit = '', zero = true, onclick = null } = {}) {
  const c = h('canvas', { class: 'chart', height: height * 2 });
  c.style.height = `${height}px`;
  requestAnimationFrame(() => {
    const W = c.clientWidth || 340; c.width = W * 2; const g = c.getContext('2d'); g.scale(2, 2);
    const vals = values.map((v) => (v == null || !isFinite(v) ? 0 : v));
    const mn = min ?? Math.min(0, ...vals), mx = max ?? Math.max(...vals, 1e-9);
    const n = vals.length, bw = (W - 4) / n, y = (v) => height - 14 - ((v - mn) / ((mx - mn) || 1)) * (height - 22);
    if (zero && mn < 0) { g.strokeStyle = '#444'; g.beginPath(); g.moveTo(0, y(0)); g.lineTo(W, y(0)); g.stroke(); }
    vals.forEach((v, i) => {
      g.fillStyle = colors ? (Array.isArray(colors) ? colors[i % colors.length] : colors) : '#48b0ff';
      const y0 = y(Math.max(mn, 0) * (mn < 0 ? 0 : 1)), y1 = y(v);
      g.fillRect(2 + i * bw + 1, Math.min(y0, y1), Math.max(1, bw - 2), Math.abs(y1 - y0) || 1);
      if (labels[i] != null && (n <= 16 || i % Math.ceil(n / 16) === 0)) { g.fillStyle = '#8590a2'; g.font = '9px system-ui'; g.fillText(labels[i], 2 + i * bw + 1, height - 3); }
    });
    g.fillStyle = '#8590a2'; g.font = '9px system-ui'; g.fillText(`${fmt(mx, Math.abs(mx) < 10 ? 2 : 0)}${unit}`, W - 40, 9);
  });
  if (onclick) c.addEventListener('click', (e) => { const r = c.getBoundingClientRect(); onclick(Math.floor((e.clientX - r.left) / (r.width / values.length))); });
  return c;
}

export function lineChart(series, { height = 100, xlabels = null } = {}) {
  const c = h('canvas', { class: 'chart', height: height * 2 }); c.style.height = `${height}px`;
  requestAnimationFrame(() => {
    const W = c.clientWidth || 340; c.width = W * 2; const g = c.getContext('2d'); g.scale(2, 2);
    const all = series.flatMap((s) => s.values).filter((v) => v != null && isFinite(v));
    const mn = Math.min(...all), mx = Math.max(...all);
    for (const s of series) {
      g.strokeStyle = s.color; g.lineWidth = 1.5; g.beginPath();
      s.values.forEach((v, i) => { const x = 4 + (i / Math.max(1, s.values.length - 1)) * (W - 8), y = height - 6 - ((v - mn) / ((mx - mn) || 1)) * (height - 12); i ? g.lineTo(x, y) : g.moveTo(x, y); });
      g.stroke();
    }
    g.fillStyle = '#8590a2'; g.font = '9px system-ui'; g.fillText(fmt(mx, 2), 2, 9); g.fillText(fmt(mn, 2), 2, height - 2);
  });
  return c;
}

// ---------------------------------------------------------------- panels
export const PANELS = {
  overview(ctx) {
    const { R, state } = ctx; const T = R.tempo, P = R.preprocess, K = R.harmony?.key, G = R.genre;
    const out = [h('h3', {}, 'Track')];
    out.push(kv([
      ['Duration', fmtTime(P?.duration)],
      T && ['Tempo', h('span', {}, `${fmt(T.bpm, 2)} BPM `, confBar(T.confidence?.beats, 'beat'))],
      T && ['Drift', `${fmt(T.drift_bpm, 2)} BPM ${T.is_constant ? '(constant)' : ''}`],
      T && ['Time signature', h('span', {}, `${T.time_signature} `, confBar(T.confidence?.downbeats, 'downbeat'))],
      K && ['Key', h('span', {}, `${K.label} · ${K.camelot || ''} `, confBar(K.confidence, 'key'))],
      G && ['Genre preset', h('span', {}, `${G.label} `, confBar(G.confidence, 'genre'))],
      P && ['Loudness', `${fmt(P.lufs_integrated, 1)} LUFS · peak ${fmt(P.peak_dbfs, 1)} dBFS`],
      P && ['Source', `${P.source?.codec || '?'} ${P.source?.bit_rate ? Math.round(P.source.bit_rate / 1000) + ' kbps' : ''} ${P.source?.sample_rate || ''} Hz`],
    ]));
    if (T?.readings) {
      out.push(h('h3', {}, 'Tempo readings (half / double-time)'));
      out.push(kv(T.readings.map((r) => [r.label === 'tracked' ? 'as tracked' : `${r.label}-time`, h('span', {}, `${fmt(r.bpm, 2)} BPM `, confBadge(r.confidence))])));
      if (T.backbeat) out.push(h('div', { class: 'muted small' }, `Backbeat: ${T.backbeat}`));
      if (G?.feel) out.push(h('div', { class: 'muted small' }, `Felt tempo: ${G.feel}`));
    }
    for (const n of P?.notes || []) out.push(h('div', { class: 'note info' }, n));
    out.push(h('h3', {}, 'Modules'));
    out.push(kv(Object.entries(state || {}).map(([m, s]) => [m, h('span', { class: s.status === 'error' ? 'bad' : '', title: s.error || '' },
      `${s.status}${s.elapsed ? ` · ${fmt(s.elapsed, 1)}s` : ''}`)])));
    const errs = Object.entries(state || {}).filter(([, s]) => s.status === 'error');
    for (const [m, s] of errs) out.push(h('div', { class: 'note' }, `${m}: ${s.error}`));
    return out;
  },

  report(ctx) {
    const items = ctx.R.report?.items;
    if (!items) return [missing(ctx.R, 'report', ctx.state)];
    const out = [];
    if (ctx.R.report.summary) out.push(h('p', {}, ctx.R.report.summary));
    let section = null;
    for (const it of items) {
      if (it.section && it.section !== section) { section = it.section; out.push(h('h3', {}, section)); }
      out.push(h('div', { class: 'report-item' },
        h('h4', {}, it.title, ' ', it.confidence != null ? confBadge(it.confidence) : ''),
        h('p', {}, it.text),
        h('div', { class: 'evid' }, (it.evidence || []).map((e) => e.t != null
          ? h('a', { href: '#', onclick: (ev) => { ev.preventDefault(); ctx.jump(e.t, e.t_end, e.lane); } }, `▶ ${e.label}${e.value != null ? ` = ${e.value}` : ''}`)
          : h('span', { style: { marginRight: '8px' } }, `${e.label}${e.value != null ? ` = ${e.value}` : ''}`)))));
    }
    for (const c of ctx.R.report.caveats || []) out.push(h('div', { class: 'note' }, `⚠ ${c}`));
    out.push(h('div', { class: 'small' }, h('a', { href: `/api/tracks/${ctx.track}/report.html`, target: '_blank' }, 'Open the self-contained HTML report ↗')));
    return out;
  },

  drums(ctx) {
    const D = ctx.R.drums; if (!D) return [missing(ctx.R, 'drums', ctx.state)];
    const out = [h('h3', {}, 'Kit')];
    out.push(kv((D.rows || []).map((r) => [h('span', { style: { color: CLASS_COLORS[r.cls] } }, r.label), `${r.count} hits${r.desc ? ` · ${r.desc}` : ''}`])));
    if (D.method) out.push(h('div', { class: 'muted small' }, `method: ${D.method}`));
    const bar = ctx.currentBar();
    const pat = (D.patterns || []).find((p) => p.bar === bar) || null;
    out.push(h('h3', {}, `Pattern · bar ${bar ?? '–'}`, pat?.family != null ? ` · family ${pat.family}` : ''));
    out.push(patternGrid(D.rows, pat?.cells));
    if (D.main_patterns?.length) {
      out.push(h('h3', {}, 'Main patterns (pattern families)'));
      for (const f of D.main_patterns.slice(0, 4)) {
        out.push(h('div', { class: 'muted small' }, `Family ${f.family}: ${f.bars.length} bars (e.g. bar ${f.bars.slice(0, 6).join(', ')}${f.bars.length > 6 ? '…' : ''})`));
        out.push(patternGrid(D.rows, f.cells));
      }
    }
    const K = ctx.R.kick;
    if (K) {
      out.push(h('h3', {}, 'Kick'));
      out.push(kv([
        ['Fundamental', h('span', {}, `${fmt(K.fundamental_hz, 1)} Hz (${K.note || '–'}) `, confBar(K.confidence, 'kick pitch'))],
        ['Pitch sweep', `${fmt(K.sweep_start_hz, 0)} → ${fmt(K.fundamental_hz, 0)} Hz in ${fmt(K.sweep_ms, 0)} ms`],
        ['Decay (−20 / −40 dB)', `${fmt(K.decay_20db_ms, 0)} / ${fmt(K.decay_40db_ms, 0)} ms`],
        ['Click / body ratio', `${fmt(K.click_db, 1)} dB`],
        K.key_relation && ['vs key', K.key_relation],
        K.bass_clash && ['Kick/bass overlap', h('span', { style: { color: K.bass_clash.clash ? 'var(--warn)' : 'var(--good)' } }, K.bass_clash.summary)],
      ]));
      if (K.envelope_db) { out.push(h('div', { class: 'muted small' }, 'Average kick envelope (dB, first 500 ms)')); out.push(lineChart([{ values: K.envelope_db, color: CLASS_COLORS.kick }], { height: 70 })); }
    }
    return out;
  },

  groove(ctx) {
    const G = ctx.R.groove; if (!G) return [missing(ctx.R, 'groove', ctx.state)];
    const out = [h('h3', {}, 'Feel')];
    out.push(kv([
      ['Swing (16ths)', h('span', {}, `${fmt(G.swing?.ratio16 * 100, 1)}% `, h('span', { class: 'muted' }, G.swing?.desc || ''))],
      ['Swing (8ths)', `${fmt(G.swing?.ratio8 * 100, 1)}%`],
      ['Syncopation index', `${fmt(G.syncopation?.mean, 2)} (${G.syncopation?.desc || ''})`],
      ['Bar repetition', `${fmt(G.repetition?.mean_similarity * 100, 0)}% similar to its pattern family`],
      ['Distinct patterns', G.repetition?.n_families],
    ]));
    if (G.per_class) {
      out.push(h('h3', {}, 'Timing per instrument (median offset, ms)'));
      out.push(kv(Object.entries(G.per_class).map(([c, v]) => [h('span', { style: { color: CLASS_COLORS[c] } }, c),
        `${v.median_ms >= 0 ? '+' : ''}${fmt(v.median_ms, 1)} ± ${fmt(v.spread_ms, 1)} ms · ${v.n} hits`])));
    }
    if (G.step_offsets) {
      for (const [c, arr] of Object.entries(G.step_offsets)) {
        out.push(h('div', { class: 'muted small' }, `${c}: mean offset per 16th step (ms)`));
        out.push(barChart(arr.map((v) => v ?? 0), { labels: arr.map((_, i) => (i % 4 === 0 ? String(i / 4 + 1) : '')), colors: CLASS_COLORS[c], height: 60, unit: 'ms' }));
      }
    }
    if (G.accents) {
      for (const [c, arr] of Object.entries(G.accents)) {
        out.push(h('div', { class: 'muted small' }, `${c}: accent (mean velocity) per step`));
        out.push(barChart(arr, { labels: arr.map((_, i) => (i % 4 === 0 ? String(i / 4 + 1) : '')), colors: CLASS_COLORS[c], height: 50, min: 0, max: 1 }));
      }
    }
    if (G.repetition?.per_bar) {
      out.push(h('div', { class: 'muted small' }, 'Per-bar similarity to its family (click to jump)'));
      out.push(barChart(G.repetition.per_bar.map((b) => b.similarity), { height: 50, min: 0, max: 1,
        colors: G.repetition.per_bar.map((b) => PALETTE[b.family % PALETTE.length]), onclick: (i) => ctx.jumpBar(G.repetition.per_bar[i].bar) }));
      const vars = G.repetition.variations || [];
      if (vars.length) out.push(h('div', { class: 'small' }, 'Variations / fills: ', vars.slice(0, 20).map((v) => h('a', { href: '#', onclick: (e) => { e.preventDefault(); ctx.jumpBar(v.bar); } }, `bar ${v.bar} `))));
    }
    return out;
  },

  harmony(ctx) {
    const H = ctx.R.harmony; if (!H) return [missing(ctx.R, 'harmony', ctx.state)];
    const k = H.key || {};
    const out = [h('h3', {}, 'Key')];
    out.push(kv([
      ['Key', h('span', {}, `${k.label} `, confBar(k.confidence, 'key'))],
      ['Mode', `${k.mode_label || k.mode} ${k.mode_confidence != null ? `(${Math.round(k.mode_confidence * 100)}%)` : ''}`],
      ['Camelot / Open Key', `${k.camelot || '–'} / ${k.open_key || '–'}`],
      ['Tuning', `${fmt(H.tuning_cents, 1)} cents from A440`],
      ['Runner-up', (H.key_candidates || []).slice(1, 3).map((c) => `${c.label} (${fmt(c.score, 2)})`).join(', ')],
    ]));
    if (H.loop) { out.push(h('h3', {}, 'Progression loop')); out.push(h('div', {}, h('b', {}, H.loop.chords.join(' → ')), h('div', { class: 'muted small' }, `${H.loop.roman.join(' → ')} · ${H.loop.bars} bars, ${H.loop.repeats}× repeated`))); }
    out.push(h('h3', {}, 'Chords'));
    out.push(h('div', {}, (H.chords || []).filter((c) => c.label !== 'N').slice(0, 300).map((c) => h('a', { href: '#', style: { display: 'inline-block', margin: '2px 6px 2px 0', opacity: 0.4 + 0.6 * (c.conf ?? 1) }, onclick: (e) => { e.preventDefault(); ctx.jump(c.s, c.e, 'chords'); } }, `${c.label}`, h('sub', {}, c.roman || '')))));
    if (H.pitch_class_profile) {
      out.push(h('h3', {}, 'Pitch-class profile'));
      out.push(barChart(H.pitch_class_profile, { labels: ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'], height: 70, min: 0 }));
    }
    for (const n of H.notes || []) out.push(h('div', { class: 'note info' }, n));
    return out;
  },

  bass(ctx) {
    const B = ctx.R.bass, L = ctx.R.lead, A = ctx.R.acid;
    const out = [];
    out.push(h('h3', {}, 'Bass'));
    if (!B) out.push(missing(ctx.R, 'bass', ctx.state));
    else {
      out.push(kv([
        ['Range', `${B.range ? `${midiName(B.range[0])} – ${midiName(B.range[1])}` : '–'}`],
        ['Notes', `${B.notes?.length || 0} (${fmt(B.notes_per_bar, 1)} / bar)`],
        ['Pitch confidence', h('span', {}, `${fmt(B.confidence * 100, 0)}% `, confBar(B.confidence))],
        ['Sub (<60 Hz) share', `${fmt(B.sub_share * 100, 0)}% of bass energy`],
        ['Rhythm', B.rhythm_desc],
        ['Distortion', B.distortion_desc],
      ]));
      for (const w of B.lfo_segments || []) out.push(h('div', { class: 'note info' }, h('a', { href: '#', onclick: (e) => { e.preventDefault(); ctx.jump(w.s, w.e, 'bass'); } }, `${fmtTime(w.s)}–${fmtTime(w.e)}`), ` LFO/wobble ${fmt(w.rate_hz, 2)} Hz = ${w.division} (${w.sync_error_pct >= 0 ? '+' : ''}${fmt(w.sync_error_pct, 1)}%), depth ${fmt(w.depth_db, 1)} dB on ${w.target}`));
      if (B.low_conf_regions?.length) out.push(h('div', { class: 'note' }, `${B.low_conf_regions.length} low-confidence pitch regions (heavy distortion / noise) — shaded amber in the roll.`));
    }
    out.push(h('h3', {}, 'Lead & sequences'));
    if (!L) out.push(missing(ctx.R, 'lead', ctx.state));
    else {
      out.push(kv([
        ['Range', L.range ? `${midiName(L.range[0])} – ${midiName(L.range[1])}` : '–'],
        ['Notes', `${L.notes?.length || 0}`],
        ['Pitch confidence', h('span', {}, `${fmt(L.confidence * 100, 0)}% `, confBar(L.confidence))],
        ['Polyphonic notes (Basic Pitch)', `${L.poly_notes?.length ?? '–'}`],
      ]));
      for (const a of L.arps || []) out.push(h('div', { class: 'note info' }, h('a', { href: '#', onclick: (e) => { e.preventDefault(); ctx.jump(a.s, a.e, 'lead'); } }, `${fmtTime(a.s)}–${fmtTime(a.e)}`), ` ${a.desc}`));
    }
    if (A) {
      out.push(h('h3', {}, 'Acid / filter'));
      out.push(kv([
        ['Acid score', h('span', {}, `${fmt(A.acid_score * 100, 0)}% `, confBar(A.acid_score))],
        ['Source', A.source],
        ['Cutoff range', `${fmt(A.cutoff_range_hz?.[0], 0)} – ${fmt(A.cutoff_range_hz?.[1], 0)} Hz`],
        ['Resonance (median)', `${fmt(A.resonance_db_median, 1)} dB peak`],
        ['Slides', `${A.slides?.length || 0}`], ['Accents', `${A.accents?.length || 0}`],
      ]));
      if (A.desc) out.push(h('div', { class: 'muted small' }, A.desc));
    }
    return out;
  },

  mix(ctx) {
    const M = ctx.R.mix, S = ctx.R.sounddesign; const out = [];
    out.push(h('h3', {}, 'Loudness & dynamics'));
    if (!M) out.push(missing(ctx.R, 'mix', ctx.state));
    else {
      out.push(kv([
        ['Integrated', `${fmt(M.lufs_integrated, 1)} LUFS`], ['Loudness range (LRA)', `${fmt(M.lra, 1)} LU`],
        ['True peak', `${fmt(M.true_peak_dbtp, 1)} dBTP`], ['Crest factor', `${fmt(M.crest_db, 1)} dB`],
        ['PLR', `${fmt(M.plr_db, 1)} dB`], ['Stereo width (side/mid)', `${fmt(M.width?.overall, 2)}`],
      ]));
      if (M.sidechain) {
        const sc = M.sidechain;
        out.push(h('h3', {}, 'Sidechain pumping'));
        out.push(kv([['Depth', h('span', {}, `${fmt(sc.depth_db, 1)} dB `, confBar(sc.confidence, 'sidechain'))], ['Attack (to max duck)', `${fmt(sc.attack_ms, 0)} ms`],
          ['Release (90% recovery)', `${fmt(sc.release_ms, 0)} ms (${sc.release_division || ''})`], ['Shape', sc.shape], ['Measured on', sc.source]]));
        if (sc.curve_db) out.push(lineChart([{ values: sc.curve_db, color: '#48b0ff' }], { height: 70 }));
      }
      if (M.spectral_balance) {
        out.push(h('h3', {}, 'Spectral balance per section (dB)'));
        const bands = M.spectral_balance.bands;
        for (const s of M.spectral_balance.sections) {
          out.push(h('div', { class: 'small' }, h('span', { style: { color: SECTION_COLORS[s.func] || '#aaa' } }, `${s.func} ${s.label}`), h('span', { class: 'muted' }, ` bars ${s.bars?.join('–') || ''}`)));
          out.push(barChart(s.db, { labels: bands.map((b) => b.name), height: 52, colors: PALETTE }));
        }
      }
      if (M.width?.per_element) {
        out.push(h('h3', {}, 'Stereo width per element'));
        out.push(kv(Object.entries(M.width.per_element).map(([k, v]) => [k, `${fmt(v.side_mid, 2)} side/mid · corr ${fmt(v.correlation, 2)}`])));
      }
    }
    out.push(h('h3', {}, 'Sound design'));
    if (!S) out.push(missing(ctx.R, 'sounddesign', ctx.state));
    else {
      for (const [el, d] of Object.entries(S.elements || {})) {
        out.push(h('div', { class: 'report-item' }, h('h4', {}, el), kv(Object.entries(d.metrics || {}).map(([k, v]) => [k, typeof v === 'number' ? fmt(v, 2) : String(v)])),
          d.desc ? h('p', { class: 'small' }, d.desc) : ''));
      }
    }
    return out;
  },

  fix(ctx) {
    const { R, track } = ctx; const T = R.tempo || {};
    const send = async (body, msg) => { await post(`/api/tracks/${track}/corrections`, body); toast(msg); ctx.startPolling(); };
    const corr = ctx.corrections || {};
    const keys = [];
    for (const n of ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']) for (const m of ['major', 'minor', 'dorian', 'phrygian', 'mixolydian']) keys.push(`${n} ${m}`);
    const bpmIn = h('input', { type: 'number', step: '0.01', value: fmt(T.bpm, 2) });
    const keySel = h('select', {}, h('option', { value: '' }, '(auto)'), keys.map((k) => h('option', { value: k, selected: corr.key === k }, k)));
    const presetSel = h('select', {}, h('option', { value: 'auto' }, 'auto-detect'), Object.entries(ctx.info.presets).map(([k, v]) => h('option', { value: k, selected: ctx.settings.preset === k }, v)));
    const methodSel = h('select', {}, ['auto', 'demucs', 'dsp'].map((m) => h('option', { value: m, selected: (ctx.settings.params?.separation?.method || 'auto') === m }, m)));
    return [
      h('h3', {}, 'Beat grid'),
      h('div', {}, 'Downbeat: ', h('button', { onclick: () => send({ grid: { downbeat_shift: (corr.grid?.downbeat_shift || 0) - 1 } }, 'Downbeat moved one beat earlier') }, '◀ 1 beat'), ' ',
        h('button', { onclick: () => send({ grid: { downbeat_shift: (corr.grid?.downbeat_shift || 0) + 1 } }, 'Downbeat moved one beat later') }, '1 beat ▶')),
      h('div', { style: { marginTop: '6px' } }, h('button', { onclick: () => send({ grid: { first_beat: ctx.player.time } }, 'Grid re-anchored at playhead') }, 'A beat is at the playhead')),
      h('div', { style: { marginTop: '6px' } }, 'Force BPM ', bpmIn, ' ', h('button', { onclick: () => send({ grid: { bpm: parseFloat(bpmIn.value) } }, 'BPM set') }, 'Set'), ' ',
        h('button', { onclick: () => send({ grid: null }, 'Grid corrections cleared') }, 'Reset grid')),
      h('div', { class: 'muted small' }, 'Corrections re-run only the modules that depend on the grid.'),
      h('h3', {}, 'Key'),
      h('div', {}, keySel, ' ', h('button', { onclick: () => send({ key: keySel.value || null }, 'Key override saved') }, 'Apply')),
      h('h3', {}, 'Genre preset'),
      h('div', {}, presetSel, ' ', h('button', { onclick: async () => { await post(`/api/tracks/${track}/analyze`, { preset: presetSel.value }); toast('Preset applied'); ctx.startPolling(); } }, 'Apply')),
      h('div', { class: 'muted small' }, 'Presets change frequency bands, tempo priors and thresholds.'),
      h('h3', {}, 'Separation method'),
      h('div', {}, methodSel, ' ', h('button', { onclick: async () => { await post(`/api/tracks/${track}/analyze`, { params: { separation: { method: methodSel.value } } }); toast('Re-running separation and dependants'); ctx.startPolling(); } }, 'Apply')),
      h('div', { class: 'muted small' }, 'demucs = ML stems (default); dsp = classical HPSS/filters (no ML).'),
      h('h3', {}, 'Re-run'),
      h('button', { onclick: async () => { await post(`/api/tracks/${track}/analyze`, { force: ctx.allModules }); ctx.startPolling(); } }, 'Force full re-analysis'),
    ];
  },

  export(ctx) {
    const t = ctx.track; const R = ctx.R;
    const midi = Object.entries(R).flatMap(([m, r]) => (r?.midi || []).map((f) => ({ ...f, module: m })));
    return [
      h('h3', {}, 'Bundles'),
      h('div', {}, ['stems', 'midi', 'json', 'report', 'all'].map((k) => h('a', { class: 'btn', style: { marginRight: '6px', display: 'inline-block', marginBottom: '6px' }, href: `/api/tracks/${t}/download/${k}` }, `${k}.zip`))),
      h('div', {}, h('a', { href: `/api/tracks/${t}/report.html`, target: '_blank' }, 'Open HTML report'), ' · ', h('a', { href: `/api/tracks/${t}/report.html?download=true` }, 'download')),
      h('h3', {}, 'MIDI files'),
      midi.length ? h('div', {}, midi.map((f) => h('div', {}, h('a', { href: `/api/tracks/${t}/files/${f.module}/${f.file}` }, f.file), h('span', { class: 'muted small' }, ` ${f.label || ''}`)))) : h('div', { class: 'muted' }, 'none yet'),
      h('h3', {}, 'Stems (WAV)'),
      h('div', {}, (ctx.stems || []).map((s) => h('div', {}, h('a', { href: s.url, download: `${s.name}.wav` }, s.name), h('span', { class: 'muted small' }, ` ${s.desc || ''}`)))),
      h('h3', {}, 'Disk'),
      h('button', { onclick: async () => { await fetch(`/api/tracks/${t}/stems`, { method: 'DELETE' }); toast('Stems deleted (analysis kept)'); } }, 'Delete stems for this track'),
    ];
  },
};

function patternGrid(rows, cells) {
  rows = rows || [];
  const g = h('div', { class: 'patgrid', style: { gridTemplateColumns: `90px repeat(16, 1fr)` } });
  for (const r of rows) {
    g.append(h('div', { class: 'rl', style: { color: CLASS_COLORS[r.cls] } }, r.label));
    const v = cells?.[r.key] || [];
    for (let i = 0; i < 16; i++) {
      const x = v[i] || 0;
      g.append(h('div', { class: 'cell', title: `step ${i + 1}: ${fmt(x, 2)}`, style: { background: x > 0 ? CLASS_COLORS[r.cls] : (i % 4 === 0 ? '#262c36' : '#1d222b'), opacity: x > 0 ? 0.3 + 0.7 * x : 1 } }));
    }
  }
  return g;
}
