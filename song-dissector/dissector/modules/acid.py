"""Acid / resonant-filter analysis (303-style lines).

For the transcribed notes of a source (bass stem by default, the 'other' stem when that is more
acid-like), every frame's harmonic amplitudes are read at k*f0. Multiplying by k flattens a sawtooth's
natural 1/k roll-off, so what is left is the filter response sampled at the harmonics:
  - resonance = height of the highest peak over the harmonics just below it (dB)
  - cutoff    = frequency of that peak when resonant, otherwise the -12 dB knee
Per note we also measure the filter-envelope sweep (cutoff at the attack vs at the end), accents
(louder *and* brighter notes) and slides (legato pitch changes / glides from the pitch tracker).
"""
from __future__ import annotations

import numpy as np

from ..core import Module, ModuleSkipped, register
from ..dsp import EPS, midi_to_hz


def harmonic_filter_track(y, sr, notes, hop, n_fft=2048, fmax=8000.0):
    import librosa

    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop, center=True))
    bin_hz = sr / n_fft
    nfr = S.shape[1]
    cutoff = np.full(nfr, np.nan)
    reso = np.full(nfr, np.nan)
    level = np.full(nfr, np.nan)
    nharm = np.full(nfr, np.nan)
    for n in notes:
        f0 = float(midi_to_hz(n.get("pitch", round(n["m"]))))
        a, b = int(n["s"] * sr / hop) + 1, int(n["e"] * sr / hop)
        K = int(min(fmax, sr / 2 - 200) / f0)
        if K < 4:
            continue
        ks = np.arange(1, K + 1)
        bins = np.round(ks * f0 / bin_hz).astype(int)
        for fi in range(max(a, 0), min(b, nfr)):
            col = S[:, fi]
            A = np.array([col[max(0, k - 1):k + 2].max() for k in bins]) + EPS
            c = 20 * np.log10(A * ks)
            ref = np.median(c[:3])
            kp = int(np.argmax(c[1:])) + 1
            # passband = harmonics well below the peak (a resonant low-pass is flat there after the 1/k
            # compensation); the slope up to the peak is not part of the baseline
            # (the fundamental is skipped: saturation and sub layering make it unrepresentative)
            base = np.median(c[1: max(2, kp // 2 + 1)])
            r = float(c[kp] - base)
            if r > 3 and c[kp] > ref - 6:
                cut = ks[kp] * f0
            else:
                above = np.where(c > ref - 12)[0]
                cut = ks[above[-1]] * f0 if len(above) else f0
                r = max(r, 0.0)
            cutoff[fi], reso[fi] = cut, r
            level[fi] = 20 * np.log10(A.sum())
            nharm[fi] = float(np.sum(c > c.max() - 20))
    return cutoff, reso, level, nharm


def sig(x):
    return float(1 / (1 + np.exp(-x)))


@register
class Acid(Module):
    name = "acid"
    title = "Acid / filter"
    deps = ("separation", "tempo")
    optional_deps = ("bass", "lead")
    version = "5"

    def default_params(self, preset):
        return {"fps": 50.0, "fmax": 8000.0}

    def analyse(self, y, sr, notes, bpm, fps, fmax):
        hop = int(sr / fps)
        cutoff, reso, level, nharm = harmonic_filter_track(y, sr, notes, hop, fmax=fmax)
        v = np.isfinite(cutoff)
        if v.sum() < 20:
            return None
        res_med = float(np.median(reso[v]))
        lc = np.log2(cutoff[v])
        rng = (float(2 ** np.percentile(lc, 10)), float(2 ** np.percentile(lc, 90)))
        range_oct = float(np.percentile(lc, 90) - np.percentile(lc, 10))
        # per-note filter envelope + accents
        per = []
        for n in notes:
            a, b = int(n["s"] * fps) + 1, int(n["e"] * fps)
            seg = cutoff[a:b]
            seg = seg[np.isfinite(seg)]
            if len(seg) < 3:
                continue
            lv = level[a:b]
            per.append({"s": n["s"], "m": n.get("pitch", n["m"]), "peak": float(np.max(seg[:3])), "end": float(seg[-1]),
                        "lv": float(np.nanmax(lv)) if np.isfinite(lv).any() else -120.0})
        env_oct = float(np.median([np.log2(p["peak"] / p["end"]) for p in per])) if per else 0.0
        accents = []
        if len(per) >= 8:
            lv = np.array([p["lv"] for p in per])
            pk = np.log2([p["peak"] for p in per])
            for p, l0, k0 in zip(per, lv, pk):
                if l0 > np.median(lv) + 2.5 and k0 > np.median(pk) + 0.3:
                    accents.append({"t": p["s"], "m": p["m"]})
        # slides: glides flagged by the pitch tracker, or legato pitch changes (no gap, overlapping)
        slides = []
        for i, n in enumerate(notes):
            if n.get("slide"):
                slides.append({"t": n["s"], "from": n.get("slide_from"), "to": n["m"]})
            elif i and notes[i - 1]["e"] >= n["s"] - 0.012 and abs(notes[i - 1]["m"] - n["m"]) >= 1:
                slides.append({"t": n["s"], "from": notes[i - 1]["m"], "to": n["m"], "legato": True})
        beat_s = 60.0 / bpm
        dur = (notes[-1]["e"] - notes[0]["s"]) if notes else 1.0
        density = len(notes) / max(dur / beat_s, 1)
        rich = float(np.nanmedian(nharm[v]))
        # resonance AND a per-note filter envelope are both required (geometric mean); range of cutoff
        # movement, a busy note sequence and a harmonically rich (saw/square) source only modulate it
        core = np.sqrt(sig((res_med - 5) / 1.5) * sig((env_oct - 0.35) / 0.15))
        extra = np.mean([sig((range_oct - 1.0) / 0.4), min(density / 2.0, 1.0), sig((rich - 6) / 2)])
        score = float(core * (0.75 + 0.25 * extra))
        return {"score": float(score), "resonance_db_median": res_med, "cutoff_range_hz": rng, "cutoff_range_oct": range_oct,
                "env_sweep_oct": env_oct, "accents": accents, "slides": slides, "notes_per_beat": density,
                "harmonics_within_20db": rich, "cutoff": cutoff, "reso": reso}

    def run(self, ctx):
        p = ctx.params
        T = ctx.dep("tempo")
        bpm = T["bpm"]
        cands = []
        B = ctx.dep_results.get("bass")
        if B and B.get("notes"):
            y, sr = ctx.load_audio("separation", "bass.wav", mono=True)
            r = self.analyse(y, sr, B["notes"], bpm, p["fps"], p["fmax"])
            if r:
                cands.append(("bass stem", r))
        L = ctx.dep_results.get("lead")
        if L and L.get("notes"):
            y, sr = ctx.load_audio("separation", "other.wav", mono=True)
            notes = [{**n, "pitch": int(round(n["m"]))} for n in L["notes"]]
            r = self.analyse(y, sr, notes, bpm, p["fps"], p["fmax"])
            if r:
                cands.append(("music stem (lead line)", r))
        if not cands:
            raise ModuleSkipped("no transcribed bass or lead notes to analyse")
        src, r = max(cands, key=lambda c: c[1]["score"])
        sc = r["score"]
        verdict = ("a classic acid line" if sc > 0.7 else "acid-flavoured (resonant, enveloped filter)" if sc > 0.5
                   else "filtered, but not acid-style" if sc > 0.3 else "no acid character")
        desc = (f"{verdict}: resonance peak ~{r['resonance_db_median']:.1f} dB, cutoff moves between "
                f"{r['cutoff_range_hz'][0]:.0f} and {r['cutoff_range_hz'][1]:.0f} Hz ({r['cutoff_range_oct']:.1f} oct), "
                f"each note's filter envelope sweeps down ~{r['env_sweep_oct']:.1f} oct; "
                f"{len(r['accents'])} accented and {len(r['slides'])} slid notes.")
        cut = r.pop("cutoff")
        res = r.pop("reso")
        return {"acid_score": sc, "source": src, "desc": desc,
                "candidates": [{"source": s, "score": c["score"]} for s, c in cands],
                **{k: v for k, v in r.items() if k != "score"},
                "curves": {"t0": 0.0, "fps": p["fps"],
                           "cutoff_hz": [None if not np.isfinite(x) else round(float(x)) for x in cut],
                           "resonance_db": [None if not np.isfinite(x) else round(float(x), 1) for x in res]}}
