"""Harmony: tuning, key + mode (with confidence), chord progression (template matching + HMM/Viterbi
with downbeat-aware transitions), Roman numerals, progression loop, Camelot/Open Key, chord MIDI.

Chroma is computed on the separated *harmonic* stems only (bass + other [+ vocals]): drums
never pollute it. Bass chroma (C1-C3, bass stem) and treble chroma (C3-C7, other stems) are kept
separate so chord roots/inversions can use the bass.
"""
from __future__ import annotations

import numpy as np

from ..core import Module, register
from ..dsp import EPS, NOTE_NAMES, beat_sync
from ..midi import write_midi

KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
TEMP_MAJOR = np.array([5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0])
TEMP_MINOR = np.array([5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0])

MODES = {  # semitone sets relative to the tonic
    "ionian": [0, 2, 4, 5, 7, 9, 11], "dorian": [0, 2, 3, 5, 7, 9, 10], "phrygian": [0, 1, 3, 5, 7, 8, 10],
    "lydian": [0, 2, 4, 6, 7, 9, 11], "mixolydian": [0, 2, 4, 5, 7, 9, 10], "aeolian": [0, 2, 3, 5, 7, 8, 10],
    "locrian": [0, 1, 3, 5, 6, 8, 10], "harmonic minor": [0, 2, 3, 5, 7, 8, 11],
}
MODE_LABEL = {"ionian": "major", "aeolian": "minor"}
MINORISH = {"aeolian", "dorian", "phrygian", "locrian", "harmonic minor"}

QUALITIES = {  # intervals, weights
    "maj": ([0, 4, 7], [1, 0.9, 0.9]), "min": ([0, 3, 7], [1, 0.9, 0.9]), "5": ([0, 7], [1, 0.95]),
    "sus2": ([0, 2, 7], [1, 0.8, 0.9]), "sus4": ([0, 5, 7], [1, 0.8, 0.9]), "7": ([0, 4, 7, 10], [1, 0.8, 0.8, 0.7]),
    "maj7": ([0, 4, 7, 11], [1, 0.8, 0.8, 0.7]), "min7": ([0, 3, 7, 10], [1, 0.8, 0.8, 0.7]), "dim": ([0, 3, 6], [1, 0.9, 0.9]),
}
QUAL_PENALTY = {"maj": 0, "min": 0, "5": 0.01, "sus2": 0.04, "sus4": 0.04, "7": 0.05, "maj7": 0.05, "min7": 0.04, "dim": 0.06}
QUAL_SUFFIX = {"maj": "", "min": "m", "5": "5", "sus2": "sus2", "sus4": "sus4", "7": "7", "maj7": "maj7", "min7": "m7", "dim": "dim"}

CAMELOT_MIN = {"G#": "1A", "D#": "2A", "A#": "3A", "F": "4A", "C": "5A", "G": "6A", "D": "7A", "A": "8A", "E": "9A", "B": "10A",
               "F#": "11A", "C#": "12A"}
CAMELOT_MAJ = {"B": "1B", "F#": "2B", "C#": "3B", "G#": "4B", "D#": "5B", "A#": "6B", "F": "7B", "C": "8B", "G": "9B", "D": "10B",
               "A": "11B", "E": "12B"}
FLAT = {"C#": "Db", "D#": "Eb", "F#": "F#", "G#": "Ab", "A#": "Bb"}


def nice(pc_name: str, minor: bool) -> str:
    # prefer flats for most keys (Eb, Bb, Ab ...), keep F# / C#m conventions
    if pc_name in ("C#",) and minor:
        return "C#"
    return FLAT.get(pc_name, pc_name)


def camelot(tonic: str, minor: bool):
    c = (CAMELOT_MIN if minor else CAMELOT_MAJ)[tonic]
    n = int(c[:-1])
    ok = ((n - 8) % 12 + 1)  # Open Key: 1d = C / 1m = Am  (Camelot 8B / 8A)
    return c, f"{ok}{'m' if minor else 'd'}"


def chord_templates():
    labels, T, roots, quals = [], [], [], []
    for r in range(12):
        for q, (iv, w) in QUALITIES.items():
            v = np.zeros(12)
            for i, wt in zip(iv, w):
                v[(r + i) % 12] = wt
            T.append(v / np.linalg.norm(v))
            labels.append(f"{nice(NOTE_NAMES[r], q in ('min', 'min7', 'dim'))}{QUAL_SUFFIX[q]}")
            roots.append(r)
            quals.append(q)
    return labels, np.array(T), np.array(roots), quals


def roman(root: int, qual: str, tonic: int, mode: str) -> str:
    iv = (root - tonic) % 12
    scale = MODES[mode]
    names = ["I", "II", "III", "IV", "V", "VI", "VII"]
    if iv in scale:
        num, acc = names[scale.index(iv)], ""
    else:
        # nearest scale degree with accidental
        lower = max([d for d in scale if d < iv], default=0)
        num, acc = names[scale.index(lower)], "#"
        upper = [d for d in scale if d > iv]
        if upper and upper[0] - iv == 1:
            num, acc = names[scale.index(upper[0])], "b"
    if qual in ("min", "min7", "dim"):
        num = num.lower()
    suf = {"dim": "°", "7": "7", "maj7": "maj7", "min7": "7", "sus2": "sus2", "sus4": "sus4", "5": "5"}.get(qual, "")
    return f"{acc}{num}{suf}"


def viterbi(logE: np.ndarray, stay: np.ndarray) -> np.ndarray:
    """logE: (states, T) log emissions; stay: (T,) self-transition probability per step."""
    S, T = logE.shape
    dp = logE[:, 0].copy()
    bp = np.zeros((S, T), dtype=np.int32)
    for t in range(1, T):
        ls, lc = np.log(stay[t]), np.log((1 - stay[t]) / (S - 1))
        best_other = np.argmax(dp)
        cand_stay = dp + ls
        cand_switch = dp[best_other] + lc
        choose_stay = cand_stay >= cand_switch
        bp[:, t] = np.where(choose_stay, np.arange(S), best_other)
        dp = np.where(choose_stay, cand_stay, cand_switch) + logE[:, t]
    path = np.zeros(T, dtype=np.int32)
    path[-1] = int(np.argmax(dp))
    for t in range(T - 1, 0, -1):
        path[t - 1] = bp[path[t], t]
    return path


def key_scores(pcp: np.ndarray):
    out = []
    for t in range(12):
        for minor, profs in ((False, (KK_MAJOR, TEMP_MAJOR)), (True, (KK_MINOR, TEMP_MINOR))):
            s = np.mean([np.corrcoef(pcp, np.roll(pr, t))[0, 1] for pr in profs])
            out.append((s, t, minor))
    out.sort(key=lambda x: -x[0])
    return out


def refine_mode(pcp, tonic, minor):
    mode_scores = {}
    for m, sc in MODES.items():
        tmpl = np.full(12, -0.3)
        for d in sc:
            tmpl[(tonic + d) % 12] = 1.0
        tmpl[tonic] = 2.0
        tmpl[(tonic + 7) % 12] = 1.4
        mode_scores[m] = float(np.corrcoef(pcp, tmpl)[0, 1])
    fam = MINORISH if minor else {"ionian", "lydian", "mixolydian"}
    mode = max(fam, key=lambda m: mode_scores[m])
    default = "aeolian" if minor else "ionian"
    if mode_scores[mode] - mode_scores[default] < 0.02:
        mode = default
    ranked = sorted(((mode_scores[m], m) for m in fam), reverse=True)
    mode_conf = float(np.clip((ranked[0][0] - ranked[1][0]) * 10, 0, 1)) if len(ranked) > 1 else 1.0
    return mode, mode_scores, mode_conf


def tonic_evidence(chords, bar_chords_full, tonic, minor, bass_pc, phrase=4):
    """How much the music itself treats `tonic` as home: time on the tonic chord, tonic chord at the start
    of 4-bar phrases (EDM loops almost always start on i/I) and bass weight on the tonic note."""
    def is_tonic(c):
        if not isinstance(c, dict) or "root" not in c or c["root"] != tonic:
            return False
        q = c["quality"]
        return q == "5" or (q in ("min", "min7", "dim")) == minor
    tot = sum(c["e"] - c["s"] for c in chords if "root" in c) or 1.0
    dur = sum(c["e"] - c["s"] for c in chords if is_tonic(c)) / tot
    starts = [c for i, c in enumerate(bar_chords_full) if i % phrase == 0 and isinstance(c, dict) and "root" in c]
    ph = sum(is_tonic(c) for c in starts) / max(len(starts), 1)
    return 0.4 * dur + 0.4 * ph + 0.4 * float(bass_pc[tonic]), {"tonic_chord_share": dur, "phrase_start_share": ph,
                                                                  "bass_share": float(bass_pc[tonic])}


@register
class Harmony(Module):
    name = "harmony"
    title = "Key & harmony"
    deps = ("separation", "tempo")
    corrections = ("key",)
    version = "7"

    def default_params(self, preset):
        return {"hop": 2048, "stay_beat": 0.97, "stay_downbeat": 0.7, "bass_weight": 0.6, "softmax_temp": 0.06,
                "n_threshold": 0.12}

    def run(self, ctx):
        import librosa

        p = ctx.params
        T = ctx.dep("tempo")
        bass, sr = ctx.load_audio("separation", "bass.wav", mono=True)
        other, _ = ctx.load_audio("separation", "other.wav", mono=True)
        try:
            voc, _ = ctx.load_audio("separation", "vocals.wav", mono=True)
            other = other + voc
        except Exception:
            pass
        ctx.progress(0.1, "tuning")
        harm = bass + other
        tuning = float(librosa.estimate_tuning(y=harm[: sr * 120], sr=sr, bins_per_octave=36))
        ctx.progress(0.2, "chroma")
        hop = p["hop"]
        ct = librosa.feature.chroma_cqt(y=other, sr=sr, hop_length=hop, tuning=tuning, fmin=librosa.note_to_hz("C3"),
                                        n_octaves=5, bins_per_octave=36, norm=None)
        cb = librosa.feature.chroma_cqt(y=bass, sr=sr, hop_length=hop, tuning=tuning, fmin=librosa.note_to_hz("C1"),
                                        n_octaves=3, bins_per_octave=36, norm=None)
        n = min(ct.shape[1], cb.shape[1])
        ct, cb = ct[:, :n], cb[:, :n]
        fr = sr / hop
        # log compression ~ HPCP-style salience
        # (normalise globally first: unnormalised CQT chroma is large, and log1p of it is almost flat)
        ct = np.log1p(10 * ct / (np.percentile(ct.max(0), 95) + EPS))
        cb = np.log1p(10 * cb / (np.percentile(cb.max(0), 95) + EPS))
        # ------------------------------------------------------------ key
        energy = ct.sum(0) + p["bass_weight"] * cb.sum(0)
        w = energy / (energy.max() + EPS)
        pcp = (ct * w).sum(1) + p["bass_weight"] * (cb * w).sum(1)
        pcp = pcp / (pcp.sum() + EPS)
        ks = key_scores(pcp)
        bass_pc = (cb * w).sum(1)
        bass_pc = bass_pc / (bass_pc.sum() + EPS)
        # relative major/minor share pitch sets: let the bass decide the tonic between the two
        best = ks[0]
        rel = [k for k in ks[:6] if k[1] == ((best[1] + (9 if not best[2] else 3)) % 12) and k[2] != best[2]]
        if rel and bass_pc[rel[0][1]] > bass_pc[best[1]] * 1.25 and rel[0][0] > best[0] - 0.08:
            best = rel[0]
        score, tonic, minor = best
        second = next(k for k in ks if (k[1], k[2]) != (tonic, minor))
        conf = float(np.clip((score - second[0]) * 4 + (score - 0.5), 0, 1))
        mode, mode_scores, mode_conf = refine_mode(pcp, tonic, minor)
        corr = ctx.corrections.get("key") if ctx.corrections else None
        overridden = False
        if corr:
            name, mname = corr.split(" ", 1)
            tonic = NOTE_NAMES.index({"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}.get(name, name))
            mode = {"major": "ionian", "minor": "aeolian"}.get(mname, mname)
            minor = mode in MINORISH
            conf, mode_conf, overridden = 1.0, 1.0, True
        tname = NOTE_NAMES[tonic]
        label = f"{nice(tname, minor)} {MODE_LABEL.get(mode, mode)}"
        cam, ok = camelot(tname, minor)
        key = {"tonic": tname, "tonic_pc": tonic, "mode": mode, "mode_label": MODE_LABEL.get(mode, mode), "minor": minor,
               "label": label, "camelot": cam, "open_key": ok, "confidence": conf, "mode_confidence": mode_conf,
               "overridden": overridden}
        # ------------------------------------------------------------ chords (beat-synchronous HMM)
        ctx.progress(0.5, "chords")
        beats = np.array(T["beats"])
        dur = len(bass) / sr
        bounds = np.concatenate([beats, [dur]]) if beats[-1] < dur else beats
        CT = beat_sync(ct, fr, bounds)
        CB = beat_sync(cb, fr, bounds)
        labels, TM, roots, quals = chord_templates()
        tn = CT / (np.linalg.norm(CT, axis=0, keepdims=True) + EPS)
        bn = CB / (CB.sum(0, keepdims=True) + EPS)
        sim = TM @ tn  # (n_chords, n_beats)
        sim -= np.array([QUAL_PENALTY[q] for q in quals])[:, None]
        sim += 0.25 * bn[roots]                        # bass on the root
        scale = MODES[mode]
        diat = np.array([((r - tonic) % 12) in scale for r in roots])
        sim += 0.03 * diat[:, None]                    # gentle key prior
        e = CT.sum(0) + CB.sum(0)
        rel_e = e / (np.percentile(e, 95) + EPS)
        peaky = tn.max(0) - tn.mean(0)
        n_score = np.where((rel_e < p["n_threshold"]) | (peaky < 0.15), 1.0, 0.0)  # silence / no pitch content
        allsim = np.vstack([sim, n_score[None]])
        labels_all = labels + ["N"]
        logE = (allsim - allsim.max(0, keepdims=True)) / p["softmax_temp"]
        logE -= np.log(np.exp(logE).sum(0, keepdims=True))
        meter = T["meter"]
        bi = np.arange(len(bounds) - 1)
        is_down = ((bi - T["first_downbeat_index"]) % meter) == 0
        stay = np.where(is_down, p["stay_downbeat"], p["stay_beat"])
        path = viterbi(logE, stay)
        post = np.exp(logE)
        chords = []
        i = 0
        while i < len(path):
            j = i
            while j + 1 < len(path) and path[j + 1] == path[i]:
                j += 1
            k = int(path[i])
            c = {"s": float(bounds[i]), "e": float(bounds[j + 1]), "label": labels_all[k],
                 "conf": float(np.mean(post[k, i:j + 1])), "beats": int(j - i + 1)}
            if k < len(labels):
                c["root"] = int(roots[k])
                c["quality"] = quals[k]
            chords.append(c)
            i = j + 1
        # ------------------------------------------------------------ bar-level progression & loop
        bars = T["bars"]
        bar_chords = []
        for b in bars:
            best_c, best_d = "N", 0.0
            for c in chords:
                d = min(c["e"], b["end"]) - max(c["s"], b["start"])
                if d > best_d:
                    best_c, best_d = c, d
            bar_chords.append(best_c if isinstance(best_c, dict) else {"label": "N"})
        # final key choice: the profile alone confuses relative keys (same pitch set) and is pulled around by
        # leakage (a tuned kick, noisy stems). Re-rank the top profile candidates and their relatives by
        # profile score + how the chords behave: time on the tonic chord, tonic at phrase starts, bass on the
        # tonic and how much of the chord time is diatonic to the key.
        key_evidence = None
        if not overridden:
            prof = {(t_, m_): sc_ for sc_, t_, m_ in ks}
            cands = []
            for sc_, t_, m_ in ks[:3]:
                for c_ in ((t_, m_), ((t_ + (3 if m_ else 9)) % 12, not m_)):
                    if c_ not in cands:
                        cands.append(c_)
            if (tonic, minor) not in cands:
                cands.append((tonic, minor))
            rows = []
            tot_t = sum(c["e"] - c["s"] for c in chords if "root" in c) or 1.0
            for t_, m_ in cands:
                ev_, d_ = tonic_evidence(chords, bar_chords, t_, m_, bass_pc)
                sc_set = MODES["aeolian" if m_ else "ionian"]
                dia = sum(c["e"] - c["s"] for c in chords if "root" in c and all(((c["root"] + i - t_) % 12) in sc_set
                                                                                for i in QUALITIES[c["quality"]][0])) / tot_t
                total = prof[(t_, m_)] + ev_ + 0.5 * dia
                rows.append({"key": f"{nice(NOTE_NAMES[t_], m_)} {'minor' if m_ else 'major'}", "profile": prof[(t_, m_)],
                             **d_, "diatonic_share": dia, "total": total, "_k": (t_, m_)})
            rows.sort(key=lambda r: -r["total"])
            best_r = rows[0]
            if best_r["_k"] != (tonic, minor):
                tonic, minor = best_r["_k"]
                score = prof[(tonic, minor)]
                mode, mode_scores, mode_conf = refine_mode(pcp, tonic, minor)
            margin = rows[0]["total"] - rows[1]["total"] if len(rows) > 1 else 1.0
            conf = float(np.clip(margin * 2.5 + 0.2, 0, 1))
            tname = NOTE_NAMES[tonic]
            label = f"{nice(tname, minor)} {MODE_LABEL.get(mode, mode)}"
            cam, ok = camelot(tname, minor)
            key = {"tonic": tname, "tonic_pc": tonic, "mode": mode, "mode_label": MODE_LABEL.get(mode, mode), "minor": minor,
                   "label": label, "camelot": cam, "open_key": ok, "confidence": conf, "mode_confidence": mode_conf,
                   "overridden": overridden}
            key_evidence = [{k: v for k, v in r.items() if k != "_k"} for r in rows[:4]]
        for c in chords:
            if "root" in c:
                c["roman"] = roman(c["root"], c["quality"], tonic, mode)
        seq = [c["label"] for c in bar_chords]
        loop = None
        for period in (1, 2, 4, 8):
            if len(seq) < period * 2:
                break
            pats = {}
            for s0 in range(0, len(seq) - period + 1, period):
                pat = tuple(seq[s0:s0 + period])
                if "N" in pat:
                    continue
                pats[pat] = pats.get(pat, 0) + 1
            if pats:
                pat, cnt = max(pats.items(), key=lambda kv: kv[1])
                sub_rep = any(pat == pat[:d] * (period // d) for d in range(1, period) if period % d == 0)
                if cnt >= 2 and not sub_rep and (loop is None or cnt * period >= loop["repeats"] * loop["bars"] * 0.6):
                    rn = [next((c.get("roman", "") for c in bar_chords if c["label"] == lab), "") for lab in pat]
                    loop = {"chords": list(pat), "roman": rn, "bars": period, "repeats": cnt}
        # ------------------------------------------------------------ key segments (sliding window)
        key_segments = [{"s": 0.0, "e": dur, "label": label, "conf": conf}]
        if len(bars) >= 32 and not overridden:
            segs = []
            for a in range(0, len(bars) - 15, 8):
                s0, e0 = bars[a]["start"], bars[min(a + 15, len(bars) - 1)]["end"]
                fa, fb = int(s0 * fr), int(e0 * fr)
                pc = (ct[:, fa:fb] * w[fa:fb]).sum(1) + p["bass_weight"] * (cb[:, fa:fb] * w[fa:fb]).sum(1)
                if pc.sum() < EPS:
                    continue
                k0 = key_scores(pc / pc.sum())[0]
                segs.append((s0, e0, f"{nice(NOTE_NAMES[k0[1]], k0[2])} {'minor' if k0[2] else 'major'}", k0[0]))
            # report only if a different key holds for a sustained span
            labs = [s[2] for s in segs]
            if segs and len(set(labs)) > 1:
                merged = []
                for s in segs:
                    if merged and merged[-1]["label"] == s[2]:
                        merged[-1]["e"] = s[1]
                    else:
                        merged.append({"s": s[0], "e": s[1], "label": s[2], "conf": float(np.clip(s[3], 0, 1))})
                if len(merged) > 1:
                    key_segments = merged
        # ------------------------------------------------------------ chord MIDI + voicings
        notes, chord_notes = [], []
        for c in chords:
            if "root" not in c:
                continue
            iv = QUALITIES[c["quality"]][0]
            base = 48 + c["root"]  # C3..B3
            pitches = [36 + c["root"]] + [base + i for i in iv]
            for m in pitches:
                notes.append((c["s"], c["e"], m, 80))
                chord_notes.append({"s": c["s"], "e": c["e"], "m": m, "v": 0.8, "c": c["conf"]})
        write_midi(ctx.out_dir / "chords.mid", T["beats"], [{"name": "Chords", "channel": 0, "program": 89, "notes": notes}],
                   meter=meter)
        notes_txt = []
        if conf < 0.4:
            notes_txt.append("Low key confidence: the track may be modal/atonal, or heavy distortion smears the chroma.")
        if np.mean([c["label"] == "5" or c["label"].endswith("5") for c in chords]) > 0.3:
            notes_txt.append("Many power chords / open fifths: major vs minor quality is ambiguous there.")
        return {"key": key, "key_candidates": [{"label": f"{nice(NOTE_NAMES[k[1]], k[2])} {'minor' if k[2] else 'major'}", "score": k[0]}
                                               for k in ks[:5]],
                "mode_scores": mode_scores, "tuning_cents": tuning * 100, "pitch_class_profile": pcp,
                "bass_pitch_class_profile": bass_pc, "relative_key_evidence": key_evidence, "chords": chords, "bar_chords": seq, "loop": loop,
                "key_segments": key_segments, "chord_notes": chord_notes,
                "midi": [{"file": "chords.mid", "label": "chord progression (root in bass + triad/7th voicing)"}],
                "notes": notes_txt}
