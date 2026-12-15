"""'Why it works': rule-based producer report. Every claim carries the numbers it rests on (evidence
items with an optional time span + timeline lane, rendered as jump links) and a confidence taken from
the modules it uses. Nothing here is free text from a model: each rule reads module results only.
"""
from __future__ import annotations

import numpy as np

from ..core import Module, register
from ..dsp import midi_name


def ev(label, value, t=None, t_end=None, lane=None):
    d = {"label": label, "value": value}
    if t is not None:
        d["t"] = float(t)
    if t_end is not None:
        d["t_end"] = float(t_end)
    if lane:
        d["lane"] = lane
    return d


def wobble_time(B):
    return float(sum(x["e"] - x["s"] for x in B.get("lfo_segments") or []))


def fmt(x, n=1):
    return "–" if x is None else f"{x:.{n}f}"


@register
class Report(Module):
    name = "report"
    title = "Why it works"
    deps = ("tempo",)
    optional_deps = ("preprocess", "genre", "drums", "groove", "kick", "harmony", "bass", "lead", "acid", "structure",
                     "mix", "sounddesign", "separation")
    version = "4"

    def default_params(self, preset):
        return {}

    def run(self, ctx):
        R = ctx.dep_results
        T = R["tempo"]
        items = []

        def add(section, title, text, conf, evidence):
            items.append({"section": section, "title": title, "text": text, "confidence": float(np.clip(conf, 0, 1)),
                          "evidence": evidence})

        G = R.get("genre")
        bpm = T["bpm"]
        P_dur = float((R.get("preprocess") or {}).get("duration") or (T["beats"][-1] if T.get("beats") else 0.0))
        SDel = (R.get("sounddesign") or {}).get("elements", {})
        bass_dist = (R.get("bass") or {}).get("distortion_desc", "")
        if SDel.get("bass", {}).get("desc"):
            # sound design measures harmonics relative to each note's pitch (more reliable than the band ratio)
            bass_dist = SDel["bass"]["desc"].split(": ", 1)[1].split(" (upper")[0]
        # ------------------------------------------------------------------ tempo & feel
        txt = f"{bpm:.1f} BPM in {T['time_signature']}"
        if G:
            txt += f", which is squarely in {G['label']} territory"
        if T.get("is_constant"):
            txt += "; the tempo is machine-locked (no drift), so everything is built on a fixed grid."
        else:
            txt += f"; tempo drifts by {T['drift_bpm']:.1f} BPM (live / un-gridded elements or tempo automation)."
        alt = [r for r in T.get("readings", []) if r["label"] != "tracked" and r["confidence"] > 0.2]
        if alt:
            txt += f" A {alt[0]['label']}-time reading ({alt[0]['bpm']:.0f} BPM) is also plausible ({alt[0]['confidence'] * 100:.0f}%)."
        add("Tempo & feel", "Tempo and grid", txt, T["confidence"]["beats"],
            [ev("BPM", f"{bpm:.2f}"), ev("drift", f"{T['drift_bpm']:.2f} BPM"), ev("backbeat", T.get("backbeat"))]
            + ([ev("genre preset", f"{G['label']} ({G['confidence'] * 100:.0f}%)")] if G else []))
        # ------------------------------------------------------------------ groove
        Gr = R.get("groove")
        if Gr:
            sw = Gr["swing"]
            pc = Gr["per_class"]
            parts = []
            if sw.get("ratio16"):
                parts.append(f"16th swing {sw['ratio16'] * 100:.0f}% ({sw['desc']})")
            for cls, nm in (("hat_closed", "closed hats"), ("clap", "claps"), ("snare", "snares"), ("hat_open", "open hats")):
                if cls in pc and pc[cls]["n"] >= 8 and abs(pc[cls]["median_ms"]) >= 3:
                    m = pc[cls]["median_ms"]
                    parts.append(f"{nm} sit {abs(m):.0f} ms {'behind' if m > 0 else 'ahead of'} the kick grid "
                                 f"({'laid-back' if m > 0 else 'pushing'})")
            sy = Gr["syncopation"]["mean"]
            rep = Gr["repetition"]
            variations = [b for b in rep.get("per_bar", []) if b.get("similarity", 1) < 0.85]
            text = ("; ".join(parts) + ". " if parts else "The drums are quantised tight to the grid. ") + \
                   f"Syncopation {sy:.2f} ({Gr['syncopation'].get('desc', '')}); {rep['n_families']} distinct drum-bar patterns, " \
                   f"{len(variations)} bars deviate from their family (fills / phrase-end changes)."
            why = (" Small, consistent offsets like these are what make a programmed groove feel 'human' without sounding sloppy."
                   if any("behind" in p or "ahead" in p for p in parts) else
                   " The repetition is the hypnotic engine; variation comes from arrangement, not from the beat itself."
                   if rep["n_families"] <= 3 else "")
            evid = [ev("swing 16th", f"{(sw.get('ratio16') or 0.5) * 100:.1f}%"), ev("timing spread", f"{Gr['timing_spread_ms']:.1f} ms")]
            for v in variations[:3]:
                if v["bar"] - 1 < len(T["bars"]):
                    b = T["bars"][v["bar"] - 1]
                    evid.append(ev(f"variation bar {v['bar']}", f"{v.get('similarity', 0) * 100:.0f}% similar", b["start"], b["end"], "drums"))
            add("Groove", "Microtiming & repetition", text + why, 0.8, evid)
        # ------------------------------------------------------------------ drums
        D = R.get("drums")
        if D and D.get("main_patterns"):
            mp = D["main_patterns"][0]
            rows = {r["key"]: r for r in D["rows"]}
            kick_steps = [i for i, c in enumerate(mp.get("cells", {}).get("kick", [])) if c > 0.15] if isinstance(mp.get("cells"), dict) else []
            fotf = len(kick_steps) and all(s % 4 == 0 for s in kick_steps) and len(kick_steps) >= 4
            nbars = len(mp["bars"]) if isinstance(mp.get("bars"), list) else mp.get("bars", "?")
            text = (f"The main bar pattern covers {nbars} bars. "
                    + ("Four-on-the-floor kick: the pulse never stops, so the energy is carried by everything around it. " if fotf else
                       f"Kick on steps {', '.join(str(s + 1) for s in kick_steps)}: a broken pattern. " if kick_steps else "")
                    + f"Kit: {', '.join(r['label'] for r in D['rows'])}.")
            add("Drums", "Drum pattern", text, 0.75, [ev(r["label"], f"{r['count']} hits · {r.get('desc', '')}") for r in list(rows.values())[:6]])
        K = R.get("kick")
        if K:
            bc = K.get("bass_clash") or {}
            text = (f"The kick is tuned to {K['note']} ({K['fundamental_hz']:.1f} Hz)" + (f", the {K['key_relation']}" if K.get("key_relation") else "")
                    + f"; its pitch falls from {K['sweep_start_hz']:.0f} Hz over {K['sweep_ms']:.0f} ms and the body decays 20 dB in "
                    f"{K['decay_20db_ms']:.0f} ms. " + (bc.get("summary", "").rstrip(".") + "." if bc.get("summary") else ""))
            if K.get("key_interval") in (0, 7):
                why = " A kick on the root or fifth reinforces the harmony's foundation instead of fighting the bass."
            elif K.get("in_key"):
                why = " The kick sits on a scale note, so it blends with the harmony rather than clashing."
            elif K.get("key_relation"):
                why = " The kick is not on a scale note: it reads as a separate, percussive pitch (fine if it is short)."
            else:
                why = ""
            add("Low end", "Kick tuning & kick/bass relationship", text + why, K.get("confidence", 0.5),
                [ev("fundamental", f"{K['fundamental_hz']:.1f} Hz"), ev("decay -20 dB", f"{K['decay_20db_ms']:.0f} ms"),
                 ev("bass under kick", f"{fmt(bc.get('bass_vs_kick_db'))} dB")])
        # ------------------------------------------------------------------ sidechain / mix
        M = R.get("mix")
        if M and M.get("sidechain") and 3 <= M["sidechain"]["depth_db"] <= 20 and M["sidechain"]["confidence"] >= 0.4:
            sc = M["sidechain"]
            text = (f"Non-drum material ducks {sc['depth_db']:.1f} dB on every kick and recovers in {sc['release_ms']:.0f} ms "
                    f"(~{sc['release_division']}), {sc['shape']}. This carves room for the kick and turns the pads/bass into a pumping, "
                    "breathing rhythm of their own.")
            add("Mix", "Sidechain pump", text, sc["confidence"],
                [ev("depth", f"{sc['depth_db']:.1f} dB", lane="sidechain"), ev("release", f"{sc['release_ms']:.0f} ms"),
                 ev("measured on", sc["source"])])
        if M:
            w = M["width"]
            text = (f"Integrated loudness {M['lufs_integrated']:.1f} LUFS, crest {M['crest_db']:.1f} dB, PLR {M['plr_db']:.1f} dB "
                    f"({'heavily limited, club-loud' if M['plr_db'] < 9 else 'dynamic' if M['plr_db'] > 13 else 'moderately compressed'}). "
                    f"Stereo: side/mid {w['overall']:.2f}; {w['desc']}.")
            secs = M["spectral_balance"]["sections"]
            drops = [s for s in secs if s["func"] == "drop"]
            quiet = [s for s in secs if s["func"] in ("breakdown", "intro", "build")]
            evid = [ev("LUFS", f"{M['lufs_integrated']:.1f}"), ev("true peak", f"{M['true_peak_dbtp']:.1f} dBTP"),
                    ev("LRA", f"{M['lra']:.1f} LU")]
            if drops and quiet:
                bands = [b["name"] for b in M["spectral_balance"]["bands"]]
                dd = np.mean([d["db"] for d in drops], axis=0) - np.mean([q["db"] for q in quiet], axis=0)
                k = int(np.argmax(dd))
                text += (f" The drops carry relatively {dd[k]:+.1f} dB more {bands[k]} than the quieter sections: that band is the "
                         "'payoff' the arrangement withholds and releases.")
                evid.append(ev(f"drop vs break, {bands[k]}", f"{dd[k]:+.1f} dB", drops[0]["s"], drops[0]["e"], "wave"))
            add("Mix", "Loudness, width & balance", text, 0.85, evid)
        # ------------------------------------------------------------------ harmony
        H = R.get("harmony")
        if H:
            k = H["key"]
            loop = H.get("loop")
            text = f"Key {k['label']} (Camelot {k['camelot']})"
            if k["mode"] not in ("aeolian", "ionian"):
                text += f": the {k['mode']} mode colours it ({'bright raised 6th' if k['mode'] == 'dorian' else 'dark flat 2nd' if k['mode'] == 'phrygian' else 'modal'})"
            if loop:
                text += f". The harmony is a {loop['bars']}-bar loop {' – '.join(loop['chords'])} ({' – '.join(loop['roman'])}) repeated {loop['repeats']}x"
                if len(set(loop["chords"])) <= 2:
                    text += " – minimal harmony keeps the focus on sound and groove"
            text += "."
            evid = [ev("key confidence", f"{k['confidence'] * 100:.0f}%"), ev("tuning", f"{H['tuning_cents']:+.0f} cents")]
            if H.get("chords"):
                c0 = next((c for c in H["chords"] if "root" in c), None)
                if c0:
                    evid.append(ev("first chord", c0["label"], c0["s"], c0["e"], "chords"))
            add("Harmony", "Key & progression", text, k["confidence"], evid)
        # ------------------------------------------------------------------ bass / lead / acid
        B = R.get("bass")
        if B and B.get("notes"):
            text = (f"Bass range {midi_name(B['range'][0])}–{midi_name(B['range'][1])}, {B['notes_per_bar']:.1f} notes per bar, "
                    f"{B['rhythm_desc']}; {bass_dist}.")
            if B.get("sub_share") is not None:
                text += f" {B['sub_share'] * 100:.0f}% of its energy is pure sub (< 60 Hz)."
            if B.get("lfo_segments"):
                w = max(B["lfo_segments"], key=lambda x: x["e"] - x["s"])
                wt = wobble_time(B)
                kind = ("tempo-synced wobble" if wt >= max(8.0, 0.05 * P_dur)
                        else f"only brief wobble moments ({wt:.1f} s in total), not a wobble bass")
                text += f" Wobble: {w['rate_hz']:.2f} Hz = {w['division']} ({w['sync_error_pct']:+.1f}% off the grid) – {kind}."
            if "off the beat" in B["rhythm_desc"] and int(B["rhythm_desc"].split("%")[0].split()[-1]) > 60:
                text += " An off-beat bass answers the on-beat kick, so the two never collide and the low end alternates kick-bass-kick-bass."
            n0 = B["notes"][0]
            add("Bass & lead", "Bass line", text, B["confidence"],
                [ev("notes", str(len(B["notes"]))), ev("first note", midi_name(n0.get("pitch", round(n0["m"]))), n0["s"], n0["e"], "bass"),
                 ev("low-confidence regions", str(len(B.get("low_conf_regions", []))))])
        L = R.get("lead")
        if L and L.get("notes"):
            text = f"Lead/top line spans {midi_name(L['range'][0])}–{midi_name(L['range'][1])}"
            if L.get("note_rate_per_beat"):
                text += f", {L['note_rate_per_beat']:.1f} notes per beat"
            if L.get("gate"):
                text += f", gate ~{L['gate'] * 100:.0f}%"
            if L.get("in_key_fraction") is not None:
                text += f"; {L['in_key_fraction'] * 100:.0f}% of its notes are in key"
            text += "."
            evid = []
            for a in L.get("arps", [])[:3]:
                evid.append(ev("arp", a["desc"], a["s"], a["e"], "lead"))
            if L.get("arps"):
                text += " Arpeggiated sequences turn static chords into constant 16th-note motion – movement without new harmony."
            add("Bass & lead", "Lead & sequences", text, L["confidence"], evid or [ev("notes", str(len(L["notes"])))])
        A = R.get("acid")
        if A and A["acid_score"] > 0.5:
            add("Sound design", "Acid line", f"{A['desc']} The resonant filter sweeping on every note is the 303 signature: "
                "pitch stays simple, the timbre does the talking.", A["acid_score"],
                [ev("acid score", f"{A['acid_score'] * 100:.0f}%"), ev("resonance", f"{A['resonance_db_median']:.1f} dB", lane="filter"),
                 ev("cutoff range", f"{A['cutoff_range_hz'][0]:.0f}–{A['cutoff_range_hz'][1]:.0f} Hz")])
        # ------------------------------------------------------------------ structure
        S = R.get("structure")
        if S:
            secs = S["sections"]
            text = "Arrangement: " + " → ".join(f"{s['func']} ({s['n_bars']})" for s in secs) + ". " + S["phrasing"]["desc"] + "."
            evid = [ev(f"{s['func']} {s['label']}", f"bars {s['bars'][0]}–{s['bars'][1]}", s["s"], s["e"], "wave") for s in secs[:8]]
            drops = [s for s in secs if s["func"] == "drop"]
            lows = [s for s in secs if s["func"] in ("breakdown", "build", "intro")]
            if drops and lows:
                contrast = np.mean([d["loudness_db"] for d in drops]) - np.mean([q["loudness_db"] for q in lows])
                text += f" Drops are {contrast:.1f} dB louder than the breakdowns/builds: contrast, not absolute loudness, makes them hit."
            add("Structure", "Sections & phrasing", text, 0.75, evid)
            tr = S.get("transitions", [])
            if tr:
                kinds = {}
                for t in tr:
                    kinds.setdefault(t["type"], []).append(t)
                text = "Transitions: " + "; ".join(f"{len(v)} × {k}" for k, v in kinds.items()) + "."
                if "riser" in kinds or "snare roll" in kinds:
                    text += " Tension is built with rising noise / accelerating rolls and released on the downbeat of the next phrase."
                if "pre-drop gap" in kinds:
                    text += " A moment of near-silence right before the drop makes the drop feel bigger."
                add("Structure", "Builds & transitions", text, float(np.mean([t["conf"] for t in tr])),
                    [ev(t["type"], t.get("desc", ""), t.get("s", t["t"] - 2), t["t"] + 0.5, "wave") for t in tr[:8]])
        # ------------------------------------------------------------------ sound design
        SD = R.get("sounddesign")
        if SD:
            for name, d in SD["elements"].items():
                if not d.get("desc"):
                    continue
                if name in ("kick",):
                    continue
                m = d.get("metrics", {})
                extra = ""
                if m.get("gated_reverb"):
                    extra = " Gated reverb: big, then abruptly cut – size without wash."
                add("Sound design", name, d["desc"] + "." + extra, 0.6,
                    [ev(k, (f"{v:.2f}" if isinstance(v, float) else str(v))) for k, v in list(m.items())[:5] if v is not None])
        # ------------------------------------------------------------------ source caveats
        P = R.get("preprocess")
        caveats = []
        if P:
            caveats += P.get("notes", [])
        sep = R.get("separation")
        if sep:
            caveats += sep.get("notes", [])
        summary = self.summary(R, items, P_dur)
        return {"summary": summary, "items": items, "caveats": caveats}

    def summary(self, R, items, P_dur):
        T = R["tempo"]
        parts = [f"{T['bpm']:.0f} BPM"]
        if R.get("harmony"):
            parts.append(R["harmony"]["key"]["label"])
        if R.get("genre"):
            parts.append(R["genre"]["label"])
        s = ", ".join(parts) + "."
        hooks = []
        M = R.get("mix")
        if M and M.get("sidechain") and 3 <= M["sidechain"]["depth_db"] <= 20 and M["sidechain"]["confidence"] >= 0.4:
            hooks.append(("a deep" if M["sidechain"]["depth_db"] >= 6 else "a gentle") + " sidechain pump")
        A = R.get("acid")
        if A and A["acid_score"] > 0.5:
            hooks.append("an acid line")
        L = R.get("lead")
        if L and L.get("arps"):
            hooks.append("16th-note arpeggios")
        B = R.get("bass")
        if B and B.get("lfo_segments") and wobble_time(B) >= max(8.0, 0.05 * P_dur):
            hooks.append("a tempo-synced wobble bass")
        S = R.get("structure")
        if S:
            n_drop = sum(1 for s in S["sections"] if s["func"] == "drop")
            if n_drop:
                hooks.append(f"{n_drop} drop(s) set up by {'risers/rolls' if any(t['type'] in ('riser', 'snare roll') for t in S.get('transitions', [])) else 'energy contrast'}")
        if hooks:
            s += " Main ingredients: " + ", ".join(hooks) + "."
        return s
