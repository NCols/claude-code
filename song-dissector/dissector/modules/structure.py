"""Structure: sections, functional labels, phrasing, energy/density curves and transitions.

Everything is bar-synchronous (bars from the tempo module):
  features per bar = MFCC + chroma of the mix, stem levels (drums / bass / other), drum counts
  novelty          = checkerboard kernel on the bar self-similarity matrix  +  element changes
                     (kick / bass in or out, loudness jumps), with a soft prior for 4/8-bar phrase starts
  labels           = agglomerative clustering of section means -> A, B, C ...
  functions        = rules on elements and energy: intro / build / drop / breakdown / verse / outro
  transitions      = risers (rising HF noise), filter sweeps, snare rolls, impacts, pre-drop gaps
"""
from __future__ import annotations

import numpy as np

from ..core import Module, register
from ..dsp import EPS, rms_frames


def bar_index(times, bars_start):
    return np.clip(np.searchsorted(bars_start, times, side="right") - 1, 0, len(bars_start) - 1)


def checkerboard(n):
    h = n // 2
    g = np.exp(-0.5 * (np.linspace(-1, 1, n) / 0.5) ** 2)
    k = np.outer(g, g)
    s = np.ones((n, n))
    s[:h, h:] = s[h:, :h] = -1
    return k * s


def zs(x):
    return (x - x.mean(0)) / (x.std(0) + EPS)


@register
class Structure(Module):
    name = "structure"
    title = "Structure"
    deps = ("preprocess", "tempo")
    optional_deps = ("separation", "drums")
    uses_preset = True
    version = "2"

    def default_params(self, preset):
        return {"phrase_bars": int(preset.get("phrase_bars", 8)), "kernel_bars": 8, "min_section_bars": 4,
                "novelty_threshold": 0.35, "label_threshold": 0.45, "curve_fps": 10.0}

    def run(self, ctx):
        import librosa

        p = ctx.params
        T = ctx.dep("tempo")
        mix, sr = ctx.load_audio("preprocess", "mix.wav", mono=True)
        dur = len(mix) / sr
        bars = T["bars"]
        if len(bars) < 8:
            return {"sections": [{"s": 0.0, "e": dur, "label": "A", "func": "main", "bars": [1, len(bars)]}],
                    "transitions": [], "notes": ["Too short for structure analysis."]}
        bs = np.array([b["start"] for b in bars])
        be = np.array([b["end"] for b in bars])
        nb = len(bars)
        ctx.progress(0.05, "bar features")
        hop = 1024
        fr = sr / hop
        S = np.abs(librosa.stft(mix, n_fft=2048, hop_length=hop))
        mel = librosa.feature.melspectrogram(S=S ** 2, sr=sr, n_mels=64)
        mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=13)
        chroma = librosa.feature.chroma_stft(S=S, sr=sr)
        cen = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
        f = np.fft.rfftfreq(2048, 1 / sr)
        low = S[(f >= 30) & (f < 120)].sum(0)
        hi = S[(f >= 4000) & (f < 14000)].sum(0)
        rms = rms_frames(mix, 2048, hop)
        n = min(S.shape[1], len(rms))
        fb = bar_index(np.arange(n) / fr, bs)

        def per_bar(v, fn=np.mean):
            return np.array([fn(v[..., fb == i], axis=-1) if np.any(fb == i) else np.zeros(v.shape[:-1]) for i in range(nb)])

        F_mfcc = per_bar(mfcc[:, :n])
        F_chroma = per_bar(chroma[:, :n])
        loud = 20 * np.log10(per_bar(rms[:n]) + EPS)
        lowdb = 20 * np.log10(per_bar(low[:n]) + EPS)
        hidb = 20 * np.log10(per_bar(hi[:n]) + EPS)
        # stems
        stem_db = {}
        if ctx.has("separation"):
            for st in ("drums", "bass", "other"):
                try:
                    y, _ = ctx.load_audio("separation", f"{st}.wav", mono=True)
                    r = rms_frames(y, 2048, hop)[:n]
                    stem_db[st] = 20 * np.log10(per_bar(r) + EPS)
                except Exception:
                    pass
        # drums
        counts = {c: np.zeros(nb) for c in ("kick", "snare", "clap", "hat", "cymbal")}
        density = np.zeros(nb)
        D = ctx.dep_results.get("drums")
        hits = D["hits"] if D else []
        for hh in hits:
            i = int(bar_index(np.array([hh["t"]]), bs)[0])
            c = hh["cls"]
            key = "hat" if c.startswith("hat") else c
            if key in counts:
                counts[key][i] += 1
            density[i] += 1
        density /= np.maximum(be - bs, EPS)
        if not hits:  # fall back to spectral-flux onsets for density
            on = librosa.onset.onset_detect(y=mix, sr=sr, units="time")
            for t in on:
                density[int(bar_index(np.array([t]), bs)[0])] += 1
            density /= np.maximum(be - bs, EPS)
        ref = np.percentile(loud, 95)
        kick_on = counts["kick"] >= 2 if hits else (lowdb > np.percentile(lowdb, 90) - 10)
        bass_on = (stem_db["bass"] > np.percentile(stem_db["bass"], 95) - 15) if "bass" in stem_db else (lowdb > np.percentile(lowdb, 90) - 8)
        silent = loud < ref - 40
        # ------------------------------------------------------------ SSM + novelty
        ctx.progress(0.35, "self-similarity")
        feats = [zs(F_mfcc), 0.7 * zs(F_chroma), 1.5 * zs(np.c_[loud, lowdb, hidb])]
        for st in stem_db.values():
            feats.append(zs(st[:, None]) * 1.2)
        feats.append(np.c_[kick_on, bass_on].astype(float) * 2.0)
        X = np.hstack(feats)
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + EPS)
        ssm = Xn @ Xn.T
        K = checkerboard(p["kernel_bars"])
        h = p["kernel_bars"] // 2
        pad = np.pad(ssm, h, mode="edge")
        nov = np.array([np.sum(pad[i:i + 2 * h, i:i + 2 * h] * K) for i in range(nb)])
        nov = np.maximum(nov, 0)
        nov /= nov.max() + EPS
        elem = np.zeros(nb)
        for i in range(1, nb):
            elem[i] = (abs(int(kick_on[i]) - int(kick_on[i - 1])) + abs(int(bass_on[i]) - int(bass_on[i - 1]))
                       + min(abs(loud[i] - loud[i - 1]) / 6.0, 1.0))
        elem /= elem.max() + EPS
        score = 0.6 * nov + 0.4 * elem
        idx = np.arange(nb)
        prior = np.where(idx % p["phrase_bars"] == 0, 1.25, np.where(idx % 4 == 0, 1.0, 0.55))
        score = score * prior
        # greedy peak picking with minimum section length
        cand = [i for i in range(1, nb) if score[i] >= p["novelty_threshold"] and score[i] >= score[max(0, i - 1)]
                and score[i] >= score[min(nb - 1, i + 1)]]
        cand.sort(key=lambda i: -score[i])
        chosen = []
        for i in cand:
            if all(abs(i - j) >= p["min_section_bars"] for j in chosen) and i >= 2 and nb - i >= 2:
                chosen.append(i)
        bounds = [0] + sorted(chosen) + [nb]
        # ------------------------------------------------------------ labels (clustering of section means)
        segs = [(a, b) for a, b in zip(bounds[:-1], bounds[1:])]
        M = np.array([X[a:b].mean(0) for a, b in segs])
        Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + EPS)
        labels = [-1] * len(segs)
        cents = []
        for i in range(len(segs)):
            best, bd = -1, 1e9
            for k, c in enumerate(cents):
                d = 1 - float(Mn[i] @ c)
                if d < bd:
                    best, bd = k, d
            if best >= 0 and bd < p["label_threshold"]:
                labels[i] = best
            else:
                cents.append(Mn[i])
                labels[i] = len(cents) - 1
        letters = [chr(65 + l) if l < 26 else f"S{l}" for l in labels]
        # ------------------------------------------------------------ functions
        ctx.progress(0.6, "section functions")
        info = []
        for (a, b) in segs:
            sl = slice(a, b)
            x = np.arange(b - a)
            slope_d = float(np.polyfit(x, density[sl], 1)[0]) if b - a > 2 else 0.0
            slope_h = float(np.polyfit(x, hidb[sl], 1)[0]) if b - a > 2 else 0.0
            info.append({"loud": float(np.mean(loud[sl])), "kick": float(np.mean(kick_on[sl])), "bass": float(np.mean(bass_on[sl])),
                         "density": float(np.mean(density[sl])), "slope_density": slope_d, "slope_hf_db": slope_h,
                         "elements": [k for k, v in (("kick", np.mean(kick_on[sl]) > 0.5), ("bass", np.mean(bass_on[sl]) > 0.5),
                                                    ("snare/clap", np.mean(counts["snare"][sl] + counts["clap"][sl]) >= 1),
                                                    ("hats", np.mean(counts["hat"][sl]) >= 2),
                                                    ("music", ("other" in stem_db and np.mean(stem_db["other"][sl]) > np.percentile(stem_db["other"], 95) - 20)))
                                      if v]})
        maxl = max(i["loud"] for i in info)
        funcs = []
        for k, it in enumerate(info):
            full = it["kick"] > 0.5 and it["bass"] > 0.5
            if full and it["loud"] > maxl - 3.5:
                fn = "drop"
            elif k == 0:
                fn = "intro"
            elif k == len(info) - 1 and it["loud"] < maxl - 2:
                fn = "outro"
            elif it["kick"] <= 0.5:
                fn = "breakdown"
            else:
                fn = "verse"
            funcs.append(fn)
        # builds: a non-drop section right before a drop with rising density / HF energy (risers, rolls)
        for k in range(len(info) - 1):
            if funcs[k + 1] == "drop" and funcs[k] in ("breakdown", "verse", "intro"):
                it = info[k]
                a, b = segs[k]
                tail = slice(max(a, b - 2), b)
                rising = it["slope_density"] > 0.05 or it["slope_hf_db"] > 0.4 or \
                    (np.mean(counts["snare"][tail] + counts["clap"][tail]) > np.mean(counts["snare"][a:b] + counts["clap"][a:b]) + 1)
                if rising and not (k == 0 and segs[k][1] - segs[k][0] > 16):
                    funcs[k] = "build"
        sections = []
        for (a, b), lab, fn, it in zip(segs, letters, funcs, info):
            sections.append({"s": float(bs[a]), "e": float(be[b - 1]) if b - 1 < nb else dur, "label": lab, "func": fn,
                             "bars": [a + 1, b], "n_bars": b - a, "loudness_db": it["loud"] - ref, "density": it["density"],
                             "elements": it["elements"]})
        # ------------------------------------------------------------ transitions
        ctx.progress(0.75, "transitions")
        trans = []
        beats = np.array(T["beats"])
        oth_hf = None
        if ctx.has("separation"):
            try:
                yo, _ = ctx.load_audio("separation", "other.wav", mono=True)
                So = np.abs(librosa.stft(yo, n_fft=2048, hop_length=hop))
                oth_hf = 20 * np.log10(So[(f >= 2000) & (f < 12000)].sum(0) + EPS)
                oth_cen = librosa.feature.spectral_centroid(S=So, sr=sr)[0]
                oth_flat = librosa.feature.spectral_flatness(S=So)[0]
            except Exception:
                oth_hf = None
        for k in range(1, len(segs)):
            bi = segs[k][0]
            t = float(bs[bi])
            prev_a = segs[k - 1][0]
            # riser / sweep: HF energy (other stem) rising over the last 2..8 bars before the boundary
            src = (oth_hf, oth_cen, oth_flat) if oth_hf is not None else (20 * np.log10(hi + EPS), cen, None)
            for nbk in (8, 4, 2):
                a = max(prev_a, bi - nbk)
                if bi - a < 2:
                    continue
                fa, fb_ = int(bs[a] * fr), int(t * fr)
                seg = src[0][fa:fb_]
                if len(seg) < 10:
                    continue
                q = len(seg) // 4
                rise = float(np.median(seg[-q:]) - np.median(seg[:q]))
                cen_rise = float(np.log2(np.median(src[1][fb_ - q:fb_]) / (np.median(src[1][fa:fa + q]) + EPS) + EPS))
                if rise > 6 or cen_rise > 0.6:
                    noisy = src[2] is not None and float(np.median(src[2][fa:fb_])) > 0.05
                    typ = "riser" if noisy or rise > 6 else "filter sweep (up)"
                    trans.append({"t": t, "s": float(bs[a]), "type": typ, "conf": float(np.clip(max(rise / 12, cen_rise), 0, 1)),
                                  "desc": f"{typ} over {bi - a} bars: +{rise:.0f} dB high-frequency energy, centroid +{cen_rise:.1f} oct"})
                    break
            # snare roll: snare/clap hits accelerating in the 2 bars before
            a2 = max(prev_a, bi - 2)
            sn = [hh["t"] for hh in hits if hh["cls"] in ("snare", "clap") and bs[a2] <= hh["t"] < t]
            if len(sn) >= 6:
                half = (bs[a2] + t) / 2
                n1, n2 = sum(1 for x in sn if x < half), sum(1 for x in sn if x >= half)
                if n2 > n1:
                    trans.append({"t": t, "s": float(bs[a2]), "type": "snare roll", "conf": float(np.clip(n2 / max(n1, 1) / 2, 0, 1)),
                                  "desc": f"snare/clap roll accelerating ({n1} -> {n2} hits per bar) into the boundary"})
            # pre-drop gap: a near-silent last beat before a drop
            if funcs[k] == "drop":
                lb = beats[(beats < t) & (beats >= t - 60 / T["bpm"] * 1.01)]
                if len(lb):
                    a_, b_ = int(lb[0] * fr), int(t * fr)
                    gap = 20 * np.log10(np.mean(rms[a_:b_]) + EPS) - loud[max(0, bi - 1)]
                    if gap < -10:
                        trans.append({"t": t, "s": float(lb[0]), "type": "pre-drop gap", "conf": float(np.clip(-gap / 20, 0, 1)),
                                      "desc": f"the last beat before the drop drops {-gap:.0f} dB (silence / filter-out) for maximum contrast"})
            # impact / energy jump at the boundary
            jump = loud[bi] - loud[bi - 1]
            lowjump = lowdb[bi] - lowdb[bi - 1]
            cym = any(hh["cls"] == "cymbal" and abs(hh["t"] - t) < 0.05 for hh in hits)
            if jump > 4 or lowjump > 8 or cym:
                typ = "drop impact" if funcs[k] == "drop" else "impact"
                trans.append({"t": t, "type": typ, "conf": float(np.clip(max(jump / 10, lowjump / 16, 0.6 if cym else 0), 0, 1)),
                              "desc": f"{typ}: +{jump:.1f} dB loudness, +{lowjump:.1f} dB below 120 Hz" + (", crash cymbal" if cym else "")})
            elif jump < -6:
                trans.append({"t": t, "type": "energy drop", "conf": float(np.clip(-jump / 12, 0, 1)),
                              "desc": f"energy falls {-jump:.1f} dB ({'kick out' if kick_on[bi - 1] and not kick_on[bi] else 'thinned out'})"})
        # ------------------------------------------------------------ phrasing
        lens = [b - a for a, b in segs]
        phr = {L: float(np.mean([x % L == 0 for x in lens])) for L in (4, 8, 16, 32)}
        dom = max((8, 16, 4), key=lambda L: (phr[L] >= 0.75, L if phr[L] >= 0.75 else -L))
        ac = np.correlate(nov - nov.mean(), nov - nov.mean(), "full")[nb - 1:]
        hyper = {L: float(ac[L] / (ac[0] + EPS)) for L in (4, 8, 16, 32) if L < nb}
        offgrid = [s["bars"][0] for s in sections[1:] if (s["bars"][0] - 1) % 4 != 0]
        phrase_desc = (f"{phr[8] * 100:.0f}% of sections are multiples of 8 bars, {phr[16] * 100:.0f}% of 16"
                       + (f"; off-grid starts at bars {offgrid}" if offgrid else "; every section starts on a 4-bar boundary"))
        # ------------------------------------------------------------ curves
        cf = p["curve_fps"]
        w = int(sr / cf)
        r2 = rms_frames(mix, w * 4, w)
        loud_c = 20 * np.log10(r2 + EPS)
        tt = np.arange(len(loud_c)) / cf
        cen_c = np.interp(tt, np.arange(len(cen)) / fr, cen)
        if hits:
            ht = np.array([hh["t"] for hh in hits])
            dens_c = np.array([np.sum(np.abs(ht - x) < 0.5) for x in tt], float)
        else:
            dens_c = np.interp(tt, (bs + be) / 2, density)
        return {
            "sections": sections, "transitions": sorted(trans, key=lambda x: x["t"]),
            "phrasing": {"section_lengths": lens, "fraction_multiple": phr, "dominant_phrase_bars": dom,
                         "novelty_autocorr": hyper, "desc": phrase_desc},
            "novelty": np.round(score, 3).tolist(), "ssm": np.round(ssm, 2).tolist(),
            "bar_features": {"loudness_db": np.round(loud - ref, 1).tolist(), "kick": kick_on.astype(int).tolist(),
                             "bass": bass_on.astype(int).tolist(), "density": np.round(density, 2).tolist(),
                             "silent": silent.astype(int).tolist()},
            "curves": {"t0": 0.0, "fps": cf, "loudness_db": np.round(loud_c, 1).tolist(),
                       "onset_density": np.round(dens_c, 1).tolist(), "centroid_hz": np.round(cen_c).tolist()},
        }
