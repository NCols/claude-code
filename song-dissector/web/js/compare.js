// Compare mode: two analysed tracks side by side (tempo, groove, structure, spectral balance).
import { h, api, fmt, fmtTime, SECTION_COLORS, CLASS_COLORS, PALETTE } from './util.js';
import { barChart } from './panels.js';

export function compareView(root, INFO, hash) {
  const parts = hash.split('/');
  let a = parts[2] || '', b = parts[3] || '';
  const body = h('div');
  const selA = h('select'), selB = h('select');
  root.replaceChildren(h('div', { class: 'page' }, h('h2', {}, 'Compare'), h('div', {}, 'Track A ', selA, '  Track B ', selB, ' ',
    h('button', { onclick: () => { location.hash = `#/compare/${selA.value}/${selB.value}`; } }, 'Compare')), body));
  api('/api/tracks').then((rows) => {
    for (const [sel, v] of [[selA, a], [selB, b]]) sel.replaceChildren(h('option', { value: '' }, '—'), ...rows.map((r) => h('option', { value: r.id, selected: r.id === v }, r.filename || r.id)));
  });
  if (a && b) render();
  async function render() {
    const [A, B] = await Promise.all([api(`/api/tracks/${a}`), api(`/api/tracks/${b}`)]);
    const RA = A.results, RB = B.results;
    const row = (label, f) => h('tr', {}, h('th', {}, label), h('td', {}, f(RA) ?? '–'), h('td', {}, f(RB) ?? '–'));
    const table = h('table', { class: 'compare-table' },
      h('tr', {}, h('th', {}, ''), h('th', {}, A.meta.filename), h('th', {}, B.meta.filename)),
      row('Tempo', (R) => R.tempo && `${fmt(R.tempo.bpm, 2)} BPM ${R.tempo.time_signature}`),
      row('Tempo drift', (R) => R.tempo && `${fmt(R.tempo.drift_bpm, 2)} BPM`),
      row('Half/double readings', (R) => R.tempo?.readings?.map((r) => `${fmt(r.bpm, 1)} (${Math.round(r.confidence * 100)}%)`).join(' · ')),
      row('Genre preset', (R) => R.genre?.label),
      row('Key', (R) => R.harmony?.key?.label),
      row('Swing (16th)', (R) => R.groove && `${fmt(R.groove.swing?.ratio16 * 100, 1)}%`),
      row('Syncopation', (R) => R.groove && fmt(R.groove.syncopation?.mean, 2)),
      row('Pattern families', (R) => R.groove?.repetition?.n_families),
      row('Hat timing', (R) => R.groove?.per_class?.hat_closed && `${fmt(R.groove.per_class.hat_closed.median_ms, 1)} ms`),
      row('Clap/snare timing', (R) => { const c = R.groove?.per_class?.clap || R.groove?.per_class?.snare; return c && `${fmt(c.median_ms, 1)} ms`; }),
      row('Kick', (R) => R.kick && `${fmt(R.kick.fundamental_hz, 1)} Hz ${R.kick.note || ''}, ${fmt(R.kick.decay_20db_ms, 0)} ms`),
      row('Loudness', (R) => R.mix && `${fmt(R.mix.lufs_integrated, 1)} LUFS, crest ${fmt(R.mix.crest_db, 1)} dB`),
      row('Sidechain', (R) => R.mix?.sidechain && `${fmt(R.mix.sidechain.depth_db, 1)} dB / ${fmt(R.mix.sidechain.release_ms, 0)} ms`),
      row('Sections', (R) => R.structure?.sections?.length),
    );
    const structure = (R, dur) => {
      const wrap = h('div', { style: { display: 'flex', height: '26px', borderRadius: '4px', overflow: 'hidden', margin: '4px 0 10px' } });
      for (const s of R.structure?.sections || []) wrap.append(h('div', { title: `${s.func} ${s.label} ${fmtTime(s.s)}`, style: { flex: `${(s.e - s.s) / dur}`, background: SECTION_COLORS[s.func] || '#555', borderRight: '1px solid #111', fontSize: '10px', padding: '6px 3px', overflow: 'hidden', whiteSpace: 'nowrap' } }, s.func));
      return wrap;
    };
    const durA = RA.preprocess?.duration || 1, durB = RB.preprocess?.duration || 1;
    const barsA = RA.tempo?.bars?.length || 1, barsB = RB.tempo?.bars?.length || 1;
    const balance = (R) => {
      const sb = R.mix?.spectral_balance; if (!sb) return h('div', { class: 'muted' }, 'n/a');
      const avg = sb.bands.map((_, i) => sb.sections.reduce((s, x) => s + x.db[i] * (x.e - x.s), 0) / sb.sections.reduce((s, x) => s + (x.e - x.s), 0));
      return barChart(avg, { labels: sb.bands.map((b) => b.name), colors: PALETTE, height: 90, unit: ' dB' });
    };
    const steps = (R, c) => R.groove?.step_offsets?.[c] ? barChart(R.groove.step_offsets[c].map((v) => v ?? 0), { colors: CLASS_COLORS[c], height: 60, unit: 'ms' }) : h('div', { class: 'muted' }, 'n/a');
    body.replaceChildren(table,
      h('h3', {}, 'Structure (aligned by bars)'),
      h('div', { class: 'muted small' }, `A: ${barsA} bars · B: ${barsB} bars`),
      h('div', { style: { width: `${Math.min(100, (barsA / Math.max(barsA, barsB)) * 100)}%` } }, structure(RA, durA)),
      h('div', { style: { width: `${Math.min(100, (barsB / Math.max(barsA, barsB)) * 100)}%` } }, structure(RB, durB)),
      h('div', { class: 'compare' },
        h('div', {}, h('h3', {}, 'Spectral balance A'), balance(RA), h('h3', {}, 'Hat microtiming per step A'), steps(RA, 'hat_closed')),
        h('div', {}, h('h3', {}, 'Spectral balance B'), balance(RB), h('h3', {}, 'Hat microtiming per step B'), steps(RB, 'hat_closed'))));
  }
  return { destroy() {} };
}
