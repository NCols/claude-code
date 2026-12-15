"""Sound design per element: distortion, detune / unison, filter, amplitude envelope, reverb tail and
gated reverb. Each element gets a few numbers + a one-line producer description.

Measurements (all on the separated stems, onset-aligned medians so single notes don't dominate):
  envelope   attack = 10->90 % rise time, decay = time to -20 dB after the peak, sustain = level at 50 % of
             the note relative to the peak
  distortion harmonic density (energy 5..20x f0 vs 1..4x f0), spectral flatness, crest factor
  filter     -12 dB brightness knee of the average spectrum, centroid range over the track (filter movement)
  detune     width of harmonic peaks in long windows on sustained notes vs the window's own main lobe
             (unison / supersaw spread, in cents), and stereo decorrelation (chorus / unison spread)
  reverb     decay slope of the music stem in gaps after notes stop -> RT60; tail level 100 ms after offsets
  gated rev. snare/clap envelope that holds a plateau then collapses (> 20 dB within 40 ms)
"""
from __future__ import annotations

import numpy as np

from ..core import Module, ModuleSkipped, register
from ..dsp import EPS, bandpass, midi_to_hz


def onset_envelope(y, sr, onsets, dur_s=0.5, hop_ms=1.0, win_ms=5.0):
    hop = max(1, int(sr * hop_ms / 1000))
    w = int(sr * win_ms / 1000)
    e = np.sqrt(np.convolve(y ** 2, np.ones(w) / w, mode="same")[::hop] + EPS)
    n = int(dur_s * sr / hop)
    rows = []
    for t in onsets:
        i = int(round((t - 0.005) * sr / hop))
        if i < 0 or i + n >= len(e):
            continue
        r = e[i:i + n]
        if r.max() > EPS * 100:
            rows.append(r / r.max())
    if len(rows) < 3:
        return None, hop * 1000 / sr
    return np.median(np.array(rows), axis=0), hop * 1000 / sr


def env_metrics(env, hop_ms, note_len_s=None):
    pk = int(np.argmax(env[: max(2, int(60 / hop_ms))]))  # the attack peak is within 60 ms of the onset
    rise = np.where(env[: pk + 1] >= 0.1 * env[pk])[0]
    attack = (pk - rise[0]) * hop_ms * 0.8 if len(rise) else 0.0
    edb = 20 * np.log10(env[pk:] / env[pk] + EPS)
    d20 = np.where(edb < -20)[0]
    decay = float(d20[0] * hop_ms) if len(d20) else float(len(edb) * hop_ms)
    sus = None
    if note_len_s:
        k = pk + int(note_len_s * 500 / hop_ms)
        if k < len(env):
            sus = float(20 * np.log10(env[k] / env[pk] + EPS))
    return {"attack_ms": float(attack), "decay_20db_ms": decay, "sustain_db": sus}


def harmonic_density(y, sr, f0s):
    """Energy at harmonics 5..20 vs 1..4 of the notes' f0 (dB): saturation / distortion indicator."""
    import librosa

    S = np.abs(librosa.stft(y, n_fft=4096, hop_length=2048)) ** 2
    fr = sr / 2048
    bin_hz = sr / 4096
    lo_e, hi_e = 0.0, 0.0
    for s, e, f0 in f0s:
        a, b = int(s * fr), int(e * fr)
        if b <= a:
            continue
        col = S[:, a:b].mean(1)
        for k in range(1, 21):
            fk = k * f0
            if fk > sr / 2 - 500:
                break
            kb = int(round(fk / bin_hz))
            v = col[max(0, kb - 1):kb + 2].sum()
            if k <= 4:
                lo_e += v
            else:
                hi_e += v
    return float(10 * np.log10((hi_e + EPS) / (lo_e + EPS)))


def peak_width_cents(y, sr, notes, max_notes=40):
    """Excess width of harmonic peaks (unison / detune) on long notes, in cents (0 = single oscillator)."""
    n_fft = 16384
    win = np.hanning(n_fft)
    main_lobe = 2 * sr / n_fft  # -6 dB width of a Hann main lobe ~ 2 bins
    widths = []
    for nt in sorted(notes, key=lambda n: -(n["e"] - n["s"]))[:max_notes]:
        if nt["e"] - nt["s"] < n_fft / sr * 1.1:
            continue
        c = int(((nt["s"] + nt["e"]) / 2) * sr)
        seg = y[c - n_fft // 2: c + n_fft // 2]
        if len(seg) < n_fft:
            continue
        X = np.abs(np.fft.rfft(seg * win))
        f0 = float(midi_to_hz(nt["m"]))
        for k in range(2, 9):
            fk = k * f0
            kb = int(round(fk * n_fft / sr))
            if kb + 12 >= len(X):
                break
            region = X[kb - 12:kb + 13]
            pk = region.max()
            if pk <= EPS:
                continue
            above = np.where(region >= pk * 0.5)[0]
            wbin = (above[-1] - above[0] + 1)
            w_hz = wbin * sr / n_fft
            extra = max(w_hz - main_lobe, 0.0)
            widths.append(1200 * np.log2((fk + extra / 2) / max(fk - extra / 2, 1e-3)))
    return (float(np.median(widths)), len(widths)) if widths else (None, 0)


def reverb_tail(y, sr, offsets, next_onsets, hop_ms=5.0):
    """RT60 from the decay slope after note offsets where the next onset is >= 250 ms away."""
    hop = int(sr * hop_ms / 1000)
    e = 20 * np.log10(np.sqrt(np.convolve(y ** 2, np.ones(hop * 2) / (hop * 2), mode="same")[::hop] + EPS) + EPS)
    ref = np.percentile(e, 95)
    slopes, tails = [], []
    for off, nxt in zip(offsets, next_onsets):
        if nxt - off < 0.25:
            continue
        a = int((off + 0.01) * 1000 / hop_ms)
        b = int(min(nxt - 0.01, off + 1.5) * 1000 / hop_ms)
        if b - a < 10 or a <= 0:
            continue
        seg = e[a:b]
        if seg[0] < ref - 40:
            continue
        if seg.min() > seg[0] - 20:
            continue  # something keeps sounding (pads, next phrase): not a free decay
        lim = np.where(seg < seg[0] - 30)[0]
        seg = seg[: lim[0]] if len(lim) and lim[0] > 6 else seg
        x = np.arange(len(seg)) * hop_ms / 1000
        sl = np.polyfit(x, seg, 1)[0]
        if sl < -1:
            slopes.append(sl)
            k100 = int(100 / hop_ms)
            if k100 < len(seg):
                tails.append(seg[k100] - e[a - 2])
    if len(slopes) < 3:
        return None, None, 0
    rt60 = float(-60 / np.median(slopes))
    return rt60, (float(np.median(tails)) if tails else None), len(slopes)


@register
class SoundDesign(Module):
    name = "sounddesign"
    title = "Sound design"
    deps = ("separation", "tempo")
    optional_deps = ("drums", "kick", "bass", "lead", "acid", "mix")
    version = "3"

    def default_params(self, preset):
        return {}

    def run(self, ctx):
        R = ctx.dep_results
        T = ctx.dep("tempo")
        beat_s = 60.0 / T["bpm"]
        el = {}
        # ---------------------------------------------------------------- kick
        K = R.get("kick")
        if K:
            el["kick"] = {"metrics": {"fundamental_hz": K.get("fundamental_hz"), "note": K.get("note"),
                                      "pitch_sweep_from_hz": K.get("sweep_start_hz"), "sweep_ms": K.get("sweep_ms"),
                                      "decay_20db_ms": K.get("decay_20db_ms"), "click_vs_body_db": K.get("click_db")},
                          "desc": K.get("desc") or (f"{K.get('note')} kick ({K.get('fundamental_hz', 0):.0f} Hz), pitch drops from "
                                                    f"{K.get('sweep_start_hz', 0):.0f} Hz over {K.get('sweep_ms', 0):.0f} ms, "
                                                    f"body decays 20 dB in {K.get('decay_20db_ms', 0):.0f} ms")}
        # ---------------------------------------------------------------- snare / clap / hats (gated reverb)
        D = R.get("drums")
        if D:
            dr, sr = ctx.load_audio("separation", "drums.wav", mono=True)
            mid = bandpass(dr, 250, 5000, sr)
            for cls in ("clap", "snare"):
                on = [h["t"] for h in D["hits"] if h["cls"] == cls]
                if len(on) < 4:
                    continue
                ioi = float(np.median(np.diff(sorted(on)))) if len(on) > 1 else beat_s
                env, hop_ms = onset_envelope(mid, sr, on, dur_s=float(np.clip(ioi * 0.9, 0.15, 0.6)))
                if env is None:
                    continue
                m = env_metrics(env, hop_ms)
                pk = int(np.argmax(env[: int(60 / hop_ms)]))
                edb = 20 * np.log10(env / env[pk] + EPS)
                # gated reverb: plateau within 10 dB of the peak for >= 60 ms, then a > 20 dB fall within 40 ms
                gated, plateau_ms = False, 0.0
                above = np.where(edb[pk:] > -10)[0]
                if len(above):
                    end = pk + above[-1]
                    plateau_ms = (end - pk) * hop_ms
                    k40 = end + int(40 / hop_ms)
                    if plateau_ms >= 60 and k40 < len(edb) and edb[k40] < edb[end] - 20:
                        gated = True
                tail_db = float(edb[min(len(edb) - 1, pk + int(150 / hop_ms))])
                desc = (f"{cls}: attack {m['attack_ms']:.0f} ms, decays 20 dB in {m['decay_20db_ms']:.0f} ms"
                        + (f"; GATED reverb: holds {plateau_ms:.0f} ms then is cut" if gated else
                           f"; tail at 150 ms is {tail_db:.0f} dB" + (" (roomy / reverberant)" if tail_db > -25 else " (dry, tight)")))
                el[cls] = {"metrics": {**m, "gated_reverb": gated, "plateau_ms": plateau_ms, "tail_150ms_db": tail_db,
                                       "n_hits": len(on)}, "desc": desc}
            for cls in ("hat_closed", "hat_open"):
                hs = [h for h in D["hits"] if h["cls"] == cls]
                if len(hs) < 4:
                    continue
                t20 = float(np.median([h.get("t20_ms", 0) for h in hs]))
                el[cls] = {"metrics": {"decay_20db_ms": t20, "n_hits": len(hs)},
                           "desc": f"{cls.replace('_', ' ')}: {t20:.0f} ms to -20 dB "
                                   f"({'tight / closed' if t20 < 60 else 'medium' if t20 < 150 else 'long, washy'})"}
        # ---------------------------------------------------------------- bass
        B = R.get("bass")
        if B and B.get("notes"):
            y, sr = ctx.load_audio("separation", "bass.wav", mono=True)
            notes = B["notes"]
            hd = harmonic_density(y, sr, [(n["s"], n["e"], float(midi_to_hz(n.get("pitch", n["m"])))) for n in notes[:200]])
            env, hop_ms = onset_envelope(y, sr, [n["s"] for n in notes], dur_s=min(0.5, beat_s))
            med_len = float(np.median([n["e"] - n["s"] for n in notes]))
            m = env_metrics(env, hop_ms, med_len) if env is not None else {}
            flat = None
            A = R.get("acid")
            dist = ("clean / sine-like" if hd < -25 else "warm (light saturation)" if hd < -12 else
                    "driven (clear distortion)" if hd < -4 else "heavily distorted / bit-crushed")
            desc = (f"bass: {dist} (upper harmonics {hd:+.0f} dB vs the first four), attack {m.get('attack_ms', 0):.0f} ms, "
                    f"notes {'plucky' if (m.get('sustain_db') or 0) < -9 else 'sustained'}")
            if A and A.get("source") == "bass stem" and A.get("acid_score", 0) > 0.5:
                desc += f"; resonant filter (~{A['resonance_db_median']:.0f} dB peak) with per-note envelope = acid"
            if B.get("lfo_segments"):
                w = B["lfo_segments"][0]
                desc += f"; wobble LFO at {w['division']} on {w['target']}"
            el["bass"] = {"metrics": {"harmonic_density_db": hd, **m, "sub_share": B.get("sub_share"), "flatness": flat},
                          "desc": desc}
        # ---------------------------------------------------------------- lead / pads / music stem
        L = R.get("lead")
        y, sr = ctx.load_audio("separation", "other.wav", mono=True)
        ys, _ = ctx.load_audio("separation", "other.wav", mono=False)
        if np.sqrt(np.mean(y ** 2)) < 1e-4:
            if not el:
                raise ModuleSkipped("nothing to analyse")
        else:
            import librosa

            S = np.abs(librosa.stft(y, n_fft=4096, hop_length=2048))
            cen = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
            act = S.sum(0) > np.percentile(S.sum(0), 30)
            roll = librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.95)[0]
            knee = float(np.median(roll[act])) if act.any() else None
            cen_rng = (float(np.percentile(cen[act], 10)), float(np.percentile(cen[act], 90))) if act.any() else (0.0, 0.0)
            mv = float(np.log2(max(cen_rng[1], 1) / max(cen_rng[0], 1)))
            sm = None
            if ys.ndim == 2 and ys.shape[0] == 2:
                m_, s_ = (ys[0] + ys[1]) / 2, (ys[0] - ys[1]) / 2
                sm = float(np.sqrt(np.mean(s_ ** 2)) / (np.sqrt(np.mean(m_ ** 2)) + EPS))
            metrics = {"rolloff95_hz": knee, "centroid_range_hz": list(cen_rng), "filter_movement_oct": mv,
                       "stereo_side_mid": sm}
            desc_parts = []
            if L and L.get("notes"):
                ln = L["notes"]
                env, hop_ms = onset_envelope(y, sr, [n["s"] for n in ln], dur_s=min(0.5, beat_s * 2))
                if env is not None:
                    med_len = float(np.median([n["e"] - n["s"] for n in ln]))
                    em = env_metrics(env, hop_ms, med_len)
                    metrics.update({f"lead_{k}": v for k, v in em.items()})
                    desc_parts.append(f"lead attack {em['attack_ms']:.0f} ms, decays 20 dB in {em['decay_20db_ms']:.0f} ms "
                                      f"({'pluck' if em['decay_20db_ms'] < 250 else 'sustained'})")
                pads = [n for n in L.get("poly_notes", []) if n["e"] - n["s"] > 1.0]
                wc, nw = peak_width_cents(y, sr, pads or ln)
                if wc is not None:
                    metrics["detune_spread_cents"] = wc
                    desc_parts.append(f"{'unison / detuned (~' + format(wc, '.0f') + ' cents spread)' if wc > 8 else 'single-oscillator / no obvious detune'}")
                offs = sorted(n["e"] for n in ln + pads)
                ons = sorted(n["s"] for n in ln + pads)
                nxt = [next((o for o in ons if o > e + 0.01), e + 10) for e in offs]
                rt, tail, nrt = reverb_tail(y, sr, offs, nxt)
                if rt is not None:
                    metrics.update({"rt60_s": rt, "tail_100ms_db": tail, "reverb_measurements": nrt})
                    desc_parts.append(f"reverb tail RT60 ~{rt:.1f} s ({'long hall' if rt > 2 else 'medium room/plate' if rt > 0.8 else 'short/dry'})")
            if sm is not None:
                desc_parts.append(f"stereo spread side/mid {sm:.2f} ({'wide (chorus / unison / stereo FX)' if sm > 0.5 else 'moderate' if sm > 0.2 else 'narrow'})")
            if knee:
                desc_parts.append(f"95 % of the energy below ~{knee / 1000:.1f} kHz, centroid moves {mv:.1f} oct over the track"
                                  + (" (filter automation)" if mv > 1 else ""))
            el["music (lead / pads)"] = {"metrics": metrics, "desc": "; ".join(desc_parts)}
        return {"elements": el}
