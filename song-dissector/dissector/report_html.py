"""Self-contained HTML report: one file, no external assets (inline CSS + SVG), works offline and can be
mailed / archived. Built from the cached module results of a track."""
from __future__ import annotations

import html
import json

import numpy as np

SECTION_COLORS = {"intro": "#4a5568", "build": "#c08a1e", "drop": "#d64545", "breakdown": "#2f78c4", "outro": "#55607a",
                  "verse": "#3c8d6e", "bridge": "#7a5ac8", "main": "#b3543a"}
CLASS_COLORS = {"kick": "#ff5d5d", "snare": "#ffb347", "clap": "#ffd84d", "hat_closed": "#5ee0d0", "hat_open": "#48b0ff",
                "cymbal": "#a98bff", "tom": "#ff8fb1", "perc": "#9be15d", "rim": "#e0a35e", "ride": "#7d9bff"}
E = html.escape


def t_fmt(t):
    if t is None:
        return ""
    m, s = divmod(float(t), 60)
    return f"{int(m)}:{s:04.1f}"


def num(x, n=1, unit=""):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:.{n}f}{unit}"


def svg_energy(R, dur, W=900, H=120):
    S = R.get("structure")
    if not S:
        return ""
    c = S["curves"]
    vals = np.array([v if v is not None else -80 for v in c["loudness_db"]], float)
    fps = c["fps"]
    top = np.percentile(vals, 99)
    v = np.clip((vals - (top - 40)) / 40, 0, 1)
    xs = np.arange(len(v)) / fps / dur * W
    pts = " ".join(f"{x:.1f},{H - 18 - y * (H - 30):.1f}" for x, y in zip(xs[::2], v[::2]))
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart">']
    for s in S["sections"]:
        x0, x1 = s["s"] / dur * W, s["e"] / dur * W
        col = SECTION_COLORS.get(s["func"], "#555")
        out.append(f'<rect x="{x0:.1f}" y="0" width="{max(x1 - x0 - 1, 1):.1f}" height="{H - 16}" fill="{col}" opacity="0.28"/>')
        out.append(f'<rect x="{x0:.1f}" y="{H - 14}" width="{max(x1 - x0 - 1, 1):.1f}" height="14" fill="{col}"/>')
        out.append(f'<text x="{x0 + 3:.1f}" y="{H - 3}" class="lbl">{E(s["func"])} {E(s["label"])} · {s["n_bars"]}b</text>')
    out.append(f'<polyline points="{pts}" fill="none" stroke="#ffb27a" stroke-width="1.4"/>')
    for t in S.get("transitions", []):
        x = t["t"] / dur * W
        out.append(f'<path d="M{x - 4:.1f},0 L{x + 4:.1f},0 L{x:.1f},7 z" fill="#ffd84d"><title>{E(t["type"])} @ {t_fmt(t["t"])}</title></path>')
    out.append("</svg>")
    return "".join(out)


def svg_drum_grid(D, W=900):
    if not D or not D.get("main_patterns"):
        return ""
    mp = D["main_patterns"][0]
    cells = mp["cells"]
    rows = [r for r in D["rows"] if r["key"] in cells and max(cells[r["key"]]) > 0.05]
    n = len(next(iter(cells.values())))
    rh, lw = 18, 110
    cw = (W - lw) / n
    H = rh * len(rows) + 16
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart">']
    for s in range(n):
        out.append(f'<text x="{lw + s * cw + cw / 2:.1f}" y="10" class="lbl" text-anchor="middle">{s + 1 if s % 4 == 0 else "·"}</text>')
    for i, r in enumerate(rows):
        y = 14 + i * rh
        out.append(f'<text x="2" y="{y + 13}" class="lbl">{E(r["label"])}</text>')
        col = CLASS_COLORS.get(r["cls"], "#aaa")
        for s, v in enumerate(cells[r["key"]]):
            x = lw + s * cw
            bg = "#2a3140" if s % 4 else "#323b4d"
            out.append(f'<rect x="{x + 1:.1f}" y="{y + 1}" width="{cw - 2:.1f}" height="{rh - 2}" fill="{bg}"/>')
            if v > 0.05:
                out.append(f'<rect x="{x + 1:.1f}" y="{y + 1}" width="{cw - 2:.1f}" height="{rh - 2}" fill="{col}" opacity="{min(1, 0.25 + v):.2f}"/>')
    out.append("</svg>")
    return "".join(out)


def svg_line(values, W=420, H=90, color="#48b0ff", zero=True):
    v = np.array([x if x is not None else np.nan for x in values], float)
    if not np.isfinite(v).any():
        return ""
    lo, hi = np.nanmin(v), np.nanmax(v)
    if hi - lo < 1e-6:
        hi = lo + 1
    xs = np.linspace(0, W, len(v))
    ys = H - 6 - (v - lo) / (hi - lo) * (H - 12)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys) if np.isfinite(y))
    z = ""
    if zero and lo < 0 < hi:
        zy = H - 6 - (0 - lo) / (hi - lo) * (H - 12)
        z = f'<line x1="0" x2="{W}" y1="{zy:.1f}" y2="{zy:.1f}" stroke="#555" stroke-dasharray="3 3"/>'
    return f'<svg viewBox="0 0 {W} {H}" class="chart small">{z}<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.5"/>' \
           f'<text x="2" y="10" class="lbl">{hi:.1f}</text><text x="2" y="{H - 2}" class="lbl">{lo:.1f}</text></svg>'


def svg_balance(M, W=900):
    if not M or not M.get("spectral_balance"):
        return ""
    sb = M["spectral_balance"]
    bands = [b["name"] for b in sb["bands"]]
    secs = sb["sections"][:10]
    rh = 22
    H = rh * len(secs) + 18
    lw = 130
    bw = (W - lw) / len(bands)
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart">']
    for j, b in enumerate(bands):
        out.append(f'<text x="{lw + j * bw + bw / 2:.1f}" y="11" class="lbl" text-anchor="middle">{E(b)}</text>')
    allv = np.array([s["db"] for s in secs])
    lo, hi = allv.min(), allv.max()
    for i, s in enumerate(secs):
        y = 16 + i * rh
        out.append(f'<text x="2" y="{y + 14}" class="lbl" fill="{SECTION_COLORS.get(s["func"], "#ccc")}">{E(s["func"])} {E(s["label"])} {t_fmt(s["s"])}</text>')
        for j, v in enumerate(s["db"]):
            a = (v - lo) / max(hi - lo, 1e-6)
            out.append(f'<rect x="{lw + j * bw + 1:.1f}" y="{y}" width="{bw - 2:.1f}" height="{rh - 3}" fill="#ff7a3d" opacity="{0.1 + 0.9 * a:.2f}">'
                       f'<title>{v:.1f} dB</title></rect><text x="{lw + j * bw + bw / 2:.1f}" y="{y + 14}" class="lbl" text-anchor="middle">{v:.0f}</text>')
    out.append("</svg>")
    return "".join(out)


def kv(rows):
    return "<table class=kv>" + "".join(f"<tr><th>{E(str(k))}</th><td>{v}</td></tr>" for k, v in rows) + "</table>"


def conf_bar(c):
    c = float(np.clip(c or 0, 0, 1))
    col = "#3ecf8e" if c > 0.7 else "#f5b041" if c > 0.4 else "#ff5d5d"
    return f'<span class="conf" title="confidence {c * 100:.0f}%"><i style="width:{c * 100:.0f}%;background:{col}"></i></span>'


CSS = """
body{background:#11151c;color:#d8dee9;font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;margin:0;padding:24px;max-width:960px;margin:auto}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 8px;border-bottom:1px solid #2a3140;padding-bottom:4px}
h3{font-size:14px;margin:14px 0 4px;color:#9fb3c8}.muted{color:#8590a2}.chips span{display:inline-block;background:#1e2530;border-radius:12px;padding:2px 10px;margin:2px 4px 2px 0}
.chart{width:100%;height:auto;background:#161b24;border-radius:6px;margin:4px 0}.chart.small{max-width:420px}
.lbl{font-size:10px;fill:#c8d0dc}table.kv{border-collapse:collapse;margin:4px 0}table.kv th{text-align:left;font-weight:500;color:#8590a2;padding:2px 14px 2px 0;vertical-align:top}
.item{background:#161b24;border-radius:8px;padding:10px 14px;margin:8px 0}.item h4{margin:0 0 4px;font-size:14px}
.ev{font-size:12px;color:#9fb3c8}.ev b{color:#d8dee9;font-weight:500}.conf{display:inline-block;width:60px;height:6px;background:#2a3140;border-radius:3px;vertical-align:middle;margin-left:6px}
.conf i{display:block;height:100%;border-radius:3px}.note{font-size:12px;color:#f5b041}.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
footer{margin-top:40px;font-size:11px;color:#667}
"""


def build_report(track) -> str:
    R = track.all_results()
    meta = track.meta
    P = R.get("preprocess", {})
    T = R.get("tempo", {})
    dur = float(P.get("duration") or (T["bars"][-1]["end"] if T.get("bars") else 1.0))
    title = meta.get("filename") or meta.get("name") or track.id
    H_ = R.get("harmony")
    G = R.get("genre")
    M = R.get("mix")
    out = [f"<!DOCTYPE html><html><head><meta charset=utf-8><meta name=viewport content='width=device-width'>"
           f"<title>{E(title)} – Song Dissector report</title><style>{CSS}</style></head><body>"]
    out.append(f"<h1>{E(title)}</h1><div class=muted>Song Dissector report · {t_fmt(dur)} · analysed locally</div>")
    chips = []
    if T:
        chips.append(f"{T['bpm']:.2f} BPM")
        chips.append(T.get("time_signature", ""))
    if H_:
        chips.append(f"{H_['key']['label']} ({H_['key']['camelot']})")
    if G:
        chips.append(G["label"])
    if M:
        chips.append(f"{M['lufs_integrated']:.1f} LUFS")
    out.append("<div class=chips>" + "".join(f"<span>{E(c)}</span>" for c in chips if c) + "</div>")
    Rep = R.get("report")
    if Rep:
        out.append(f"<h2>Summary</h2><p>{E(Rep['summary'])}</p>")
    out.append("<h2>Arrangement & energy</h2>" + svg_energy(R, dur))
    # ---------------------------------------------------------------- why it works
    if Rep:
        out.append("<h2>Why it works</h2>")
        cur = None
        for it in Rep["items"]:
            if it["section"] != cur:
                cur = it["section"]
                out.append(f"<h3>{E(cur)}</h3>")
            evs = []
            for e in it.get("evidence", []):
                span = f" @ {t_fmt(e['t'])}" + (f"–{t_fmt(e['t_end'])}" if e.get("t_end") else "") if e.get("t") is not None else ""
                evs.append(f"<b>{E(str(e['label']))}</b>: {E(str(e['value']))}{span}")
            out.append(f"<div class=item><h4>{E(it['title'])} {conf_bar(it['confidence'])}</h4><div>{E(it['text'])}</div>"
                       f"<div class=ev>{' · '.join(evs)}</div></div>")
        for c in Rep.get("caveats", []):
            out.append(f"<div class=note>⚠ {E(c)}</div>")
    # ---------------------------------------------------------------- drums & groove
    D = R.get("drums")
    if D:
        out.append("<h2>Drums</h2><div class=muted>Main one-bar pattern (16ths; brightness = average velocity)</div>")
        out.append(svg_drum_grid(D))
        out.append(kv([(r["label"], f"{r['count']} hits · {E(r.get('desc', ''))}") for r in D["rows"]]))
    Gr = R.get("groove")
    if Gr:
        rows = [("Swing (16ths)", f"{(Gr['swing'].get('ratio16') or 0.5) * 100:.1f}% – {E(Gr['swing']['desc'])}"),
                ("Syncopation", f"{Gr['syncopation']['mean']:.2f} – {E(Gr['syncopation'].get('desc', ''))}"),
                ("Timing spread", f"{Gr['timing_spread_ms']:.1f} ms")]
        for cls, v in Gr["per_class"].items():
            rows.append((f"{cls} offset", f"{v['median_ms']:+.1f} ms median (± {v['spread_ms']:.1f} ms, n={v['n']})"))
        out.append("<h3>Groove</h3>" + kv(rows))
    # ---------------------------------------------------------------- low end
    K, B = R.get("kick"), R.get("bass")
    if K or B:
        out.append("<h2>Kick & bass</h2><div class=grid2>")
        if K:
            out.append("<div>" + kv([("Kick pitch", f"{E(K['note'])} ({K['fundamental_hz']:.1f} Hz) {conf_bar(K.get('confidence'))}"),
                                     ("Sweep", f"{num(K.get('sweep_start_hz'), 0)} Hz → over {num(K.get('sweep_ms'), 0)} ms"),
                                     ("Decay −20 / −40 dB", f"{num(K.get('decay_20db_ms'), 0)} / {num(K.get('decay_40db_ms'), 0)} ms"),
                                     ("Key relation", E(K.get("key_relation", "–"))),
                                     ("Kick vs bass", E((K.get("bass_clash") or {}).get("summary", "–")))])
                       + svg_line(K.get("envelope_db", []), color="#ff5d5d") + "</div>")
        if B:
            out.append("<div>" + kv([("Range", f"{B['range'][0]}–{B['range'][1]} (MIDI)" if B.get("range") else "–"),
                                     ("Notes / bar", num(B.get("notes_per_bar"))), ("Rhythm", E(B.get("rhythm_desc", ""))),
                                     ("Character", E(B.get("distortion_desc", ""))),
                                     ("Sub share", num((B.get("sub_share") or 0) * 100, 0, " %")),
                                     ("Pitch confidence", conf_bar(B.get("confidence")))])
                       + "".join(f"<div class=ev>Wobble {t_fmt(w['s'])}–{t_fmt(w['e'])}: {w['rate_hz']:.2f} Hz = {E(w['division'])}</div>"
                                 for w in B.get("lfo_segments", [])[:5]) + "</div>")
        out.append("</div>")
    # ---------------------------------------------------------------- harmony
    if H_:
        k = H_["key"]
        out.append("<h2>Key & harmony</h2>" + kv([
            ("Key", f"{E(k['label'])} · Camelot {k['camelot']} · Open Key {k['open_key']} {conf_bar(k['confidence'])}"),
            ("Mode", f"{E(k['mode'])} {conf_bar(k.get('mode_confidence'))}"), ("Tuning", f"{H_['tuning_cents']:+.0f} cents"),
            ("Loop", E(" – ".join(H_["loop"]["chords"]) + "  (" + " – ".join(H_["loop"]["roman"]) + f")  × {H_['loop']['repeats']}") if H_.get("loop") else "–"),
            ("Other candidates", E(", ".join(c["label"] for c in H_["key_candidates"][1:4])))]))
        bars = H_.get("bar_chords", [])
        if bars:
            out.append("<div class=ev>Chord per bar: " + " ".join(f"<b>{E(c)}</b>" if c != "N" else "·" for c in bars) + "</div>")
    L, A = R.get("lead"), R.get("acid")
    if L or A:
        out.append("<h2>Lead, arps & acid</h2>")
        if L:
            out.append(kv([("Notes", str(len(L.get("notes", [])))), ("Rate", f"{num(L.get('note_rate_per_beat'))} notes / beat"),
                           ("Gate", num((L.get("gate") or 0) * 100, 0, " %")), ("In key", num((L.get("in_key_fraction") or 0) * 100, 0, " %"))]))
            for a in L.get("arps", [])[:6]:
                out.append(f"<div class=ev>{t_fmt(a['s'])}–{t_fmt(a['e'])}: {E(a['desc'])}</div>")
        if A:
            out.append(f"<h3>Acid score {A['acid_score'] * 100:.0f}% {conf_bar(A['acid_score'])}</h3><p>{E(A['desc'])}</p>")
    # ---------------------------------------------------------------- mix
    if M:
        w = M["width"]
        out.append("<h2>Mix</h2>" + kv([
            ("Integrated / LRA", f"{M['lufs_integrated']:.1f} LUFS / {M['lra']:.1f} LU"),
            ("True peak / crest / PLR", f"{M['true_peak_dbtp']:.1f} dBTP / {M['crest_db']:.1f} dB / {M['plr_db']:.1f} dB"),
            ("Stereo (side/mid)", f"{w['overall']:.2f} · {E(w['desc'])}"),
            ("Per element", " · ".join(f"{E(k)} {v['side_mid']:.2f}" for k, v in w.get("per_element", {}).items()) or "–")]))
        sc = M.get("sidechain")
        if sc:
            out.append("<h3>Sidechain</h3>" + kv([("Depth", f"{sc['depth_db']:.1f} dB {conf_bar(sc['confidence'])}"),
                                                  ("Attack / release", f"{sc['attack_ms']:.0f} ms / {sc['release_ms']:.0f} ms ({E(sc['release_division'])})"),
                                                  ("Shape", E(sc["shape"])), ("Measured on", E(sc["source"]))])
                       + svg_line(sc.get("curve_db", []), color="#48b0ff"))
        out.append("<h3>Spectral balance per section (dB of total)</h3>" + svg_balance(M))
    SD = R.get("sounddesign")
    if SD:
        out.append("<h2>Sound design</h2>")
        for name, d in SD["elements"].items():
            out.append(f"<div class=item><h4>{E(name)}</h4><div>{E(d.get('desc', ''))}</div></div>")
    # ---------------------------------------------------------------- appendix: raw numbers
    small = {m: {k: v for k, v in r.items() if isinstance(v, (int, float, str, bool)) and k != "_meta"} for m, r in R.items()}
    out.append("<h2>All scalar results</h2><details><summary class=muted>show</summary><pre style='font-size:11px'>"
               + E(json.dumps(small, indent=1)) + "</pre></details>")
    out.append("<footer>Generated by Song Dissector (local, open-source). Numbers come from DSP/ML measurements on separated stems; "
               "confidence bars show how much to trust each one.</footer></body></html>")
    return "".join(out)
