"""Mix: loudness (integrated LUFS, LRA, true peak, crest, PLR), stereo width overall / per band /
per element, spectral balance per section, and sidechain pumping (depth, attack, release, shape)."""
from __future__ import annotations

import numpy as np

from ..core import Module, register
from ..dsp import EPS, bandpass, note_div_name, resample

BANDS = [("sub", 20, 60), ("bass", 60, 250), ("low-mid", 250, 500), ("mid", 500, 2000), ("high-mid", 2000, 6000),
         ("presence", 6000, 10000), ("air", 10000, 20000)]


def side_mid(x):
    if x.ndim == 1 or x.shape[0] < 2:
        return 0.0, 1.0
    m, s = (x[0] + x[1]) / 2, (x[0] - x[1]) / 2
    sm = float(np.sqrt(np.mean(s ** 2)) / (np.sqrt(np.mean(m ** 2)) + EPS))
    corr = float(np.corrcoef(x[0], x[1])[0, 1]) if np.std(x[0]) > 0 and np.std(x[1]) > 0 else 1.0
    return sm, corr


def lufs_stats(x, sr):
    import pyloudnorm as pyln

    meter = pyln.Meter(sr)
    data = x.T if x.ndim == 2 else x
    integ = float(meter.integrated_loudness(data))
    # short-term loudness (3 s windows, 1 s hop) -> EBU R128 loudness range (10th..95th pct, gated)
    st = []
    w, hp = 3 * sr, sr
    for a in range(0, max(1, len(data) - w), hp):
        seg = data[a:a + w]
        try:
            v = meter.integrated_loudness(seg)
        except Exception:
            continue
        if np.isfinite(v) and v > -70:
            st.append(v)
    st = np.array(st)
    if len(st):
        st = st[st > integ - 20]
    lra = float(np.percentile(st, 95) - np.percentile(st, 10)) if len(st) > 2 else 0.0
    return integ, lra, st


OCT_BANDS = [(100, 200), (200, 400), (400, 800), (800, 1600), (1600, 3200), (3200, 6400)]


def band_duck(y, sr, kicks, beat_s, pre_ms=30.0, hop_ms=1.0, win_ms=8.0):
    """Kick-aligned level change per octave band (median over kicks, relative to the 30 ms before each kick).

    Sidechain ducking applies one gain to everything, but material that attacks *on* the kick (plucks,
    arps, stabs) fills the dip in some bands; the band with the deepest, most consistent early dip shows
    the real gain curve. Kicks with no material underneath (intros, breaks) are skipped.
    """
    hop = max(1, int(round(sr * hop_ms / 1000)))
    hop_ms = hop * 1000 / sr
    w = int(sr * win_ms / 1000)
    n_pre = int(pre_ms / hop_ms)
    n_post = int(min(beat_s, 0.6) * 1000 / hop_ms)
    out = []
    for lo, hi in OCT_BANDS:
        if hi > sr / 2 - 500:
            continue
        yb = bandpass(y, lo, hi, sr)
        e = np.sqrt(np.convolve(yb ** 2, np.ones(w) / w, mode="same")[::hop] + EPS)
        floor = np.percentile(e, 95) * 10 ** (-30 / 20)
        rows, kt = [], []
        for k in kicks:
            i = int(round(k * sr / hop))
            if i - n_pre < 0 or i + n_post >= len(e):
                continue
            ref = np.median(e[i - n_pre:i - 3])
            if ref < floor:
                continue
            rows.append(20 * np.log10(e[i - n_pre:i + n_post] / ref + EPS))
            kt.append(k)
        if len(rows) < 8:
            continue
        R = np.array(rows)
        med = np.median(R, axis=0)
        post = med[n_pre:]
        imin = int(np.argmin(post[: int(120 / hop_ms)]))
        per_kick = -R[:, n_pre + imin]
        out.append({"band": (lo, hi), "depth": float(-post[imin]), "imin": imin, "consistency": float(np.mean(per_kick > 2)),
                    "curve": med, "per_kick": per_kick, "kick_times": kt})
    return out, n_pre, hop_ms


@register
class Mix(Module):
    name = "mix"
    title = "Mix & loudness"
    deps = ("preprocess", "tempo")
    optional_deps = ("separation", "drums", "structure")
    version = "7"

    def default_params(self, preset):
        return {}

    def run(self, ctx):
        T = ctx.dep("tempo")
        x, sr = ctx.load_audio("preprocess", "mix.wav", mono=False)
        if x.ndim == 1:
            x = x[None]
        mono = x.mean(0)
        dur = len(mono) / sr
        ctx.progress(0.05, "loudness")
        integ, lra, st = lufs_stats(x, sr)
        up = resample(x, sr, sr * 4)
        tp = float(20 * np.log10(np.abs(up).max() + EPS))
        sp = float(20 * np.log10(np.abs(x).max() + EPS))
        rms_db = float(20 * np.log10(np.sqrt(np.mean(mono ** 2)) + EPS))
        # crest on 'active' audio: RMS over the louder half of 400 ms blocks (ignores intros / silence)
        blk = int(0.4 * sr)
        br = np.array([np.sqrt(np.mean(mono[a:a + blk] ** 2)) for a in range(0, len(mono) - blk, blk)])
        act_rms = float(20 * np.log10(np.sqrt(np.mean(br[br >= np.median(br)] ** 2)) + EPS)) if len(br) else rms_db
        crest = sp - act_rms
        # ---------------------------------------------------------------- width
        ctx.progress(0.25, "stereo")
        sm, corr = side_mid(x)
        per_band = {}
        for name, lo, hi in BANDS:
            if hi > sr / 2 - 500:
                hi = sr / 2 - 500
            if lo >= hi:
                continue
            per_band[name] = side_mid(bandpass(x, lo, hi, sr))[0]
        per_el = {}
        if ctx.has("separation"):
            for st_name in ("drums", "bass", "sub", "other", "vocals"):
                try:
                    y, _ = ctx.load_audio("separation", f"{st_name}.wav", mono=False)
                except Exception:
                    continue
                if y.ndim == 2 and np.sqrt(np.mean(y ** 2)) > 1e-4:
                    a, c = side_mid(y)
                    per_el[st_name] = {"side_mid": a, "correlation": c}
        width_desc = ("mono-compatible low end" if per_band.get("sub", 0) < 0.1 and per_band.get("bass", 0) < 0.2
                      else "WIDE low end (side energy below 250 Hz: check mono compatibility)")
        # ---------------------------------------------------------------- spectral balance per section
        ctx.progress(0.4, "spectral balance")
        import librosa

        S = np.abs(librosa.stft(mono, n_fft=4096, hop_length=2048)) ** 2
        f = np.fft.rfftfreq(4096, 1 / sr)
        bandE = np.array([S[(f >= lo) & (f < hi)].sum(0) for _, lo, hi in BANDS])
        fr = sr / 2048
        St = ctx.dep_results.get("structure")
        secs = St["sections"] if St else [{"s": 0.0, "e": dur, "func": "track", "label": "", "bars": [1, len(T["bars"])]}]
        sb = []
        for s in secs:
            a, b = int(s["s"] * fr), max(int(s["e"] * fr), int(s["s"] * fr) + 1)
            e = bandE[:, a:b].sum(1)
            tot = e.sum() + EPS
            sb.append({"func": s["func"], "label": s["label"], "bars": s.get("bars"), "s": s["s"], "e": s["e"],
                       "db": [float(10 * np.log10(v / tot + 1e-9)) for v in e]})
        # ---------------------------------------------------------------- sidechain
        ctx.progress(0.6, "sidechain")
        D = ctx.dep_results.get("drums")
        kicks = [h["t"] for h in D["hits"] if h["cls"] == "kick"] if D else []
        if len(kicks) < 16:
            kicks = list(T["beats"])
        beat_s = 60.0 / T["bpm"]
        sc = None
        cands = []
        srcs = []
        if ctx.has("separation"):
            for st_name, prio in (("other", 1.0), ("vocals", 0.9), ("bass", 0.7)):
                try:
                    y, _ = ctx.load_audio("separation", f"{st_name}.wav", mono=True)
                except Exception:
                    continue
                if np.sqrt(np.mean(y ** 2)) > 1e-4:
                    srcs.append((f"{st_name} stem", prio, y))
        if not srcs:
            from ..dsp import highpass

            srcs.append(("mix above 300 Hz", 0.5, highpass(mono, 300, sr)))
        n_pre, hop_ms = 0, 1.0
        for name, prio, y in srcs:
            res, n_pre, hop_ms = band_duck(y, sr, kicks, beat_s)
            for r in res:
                # a real duck bottoms out right after the kick; > 20 dB means the part simply rests on the kick
                # (e.g. an off-beat bass), which is arrangement, not sidechain compression
                if r["imin"] * hop_ms <= 50 and r["depth"] <= 20:
                    cands.append((name, prio, r))
        if cands:
            st_name, prio, best = max(cands, key=lambda c: c[2]["depth"] * c[2]["consistency"] * c[1])
            post = best["curve"][n_pre:]
            imin = best["imin"]
            lin = 10 ** (post / 20)
            r0 = lin[imin]
            depth = best["depth"]
            attack = imin * hop_ms
            # release: fit an exponential recovery (time constant tau on the linear gain gap) over the part
            # that recovers 10..80 %; report the 95 % time (3 tau). A threshold crossing is too noise-prone.
            gapn = (lin[imin:] - r0) / max(1 - r0, 1e-3)
            rec_s = np.convolve(gapn, np.ones(5) / 5, mode="same")
            idx = np.where((rec_s > 0.1) & (rec_s < 0.8))[0]
            end80 = np.where(rec_s >= 0.8)[0]
            if len(end80):
                idx = idx[idx < end80[0]]
            if len(idx) >= 4:
                tt_ = idx * hop_ms
                slope = np.polyfit(tt_, np.log(1 - rec_s[idx]), 1)[0]
                release = float(3 / max(-slope, 1e-4))
            else:
                rec = np.where(rec_s >= 0.95)[0]
                release = float(rec[0] * hop_ms) if len(rec) else float((len(post) - imin) * hop_ms)
            release = min(release, 2000.0)
            seg = lin[imin: imin + max(3, int(release / hop_ms))]
            tt = np.linspace(0, 1, len(seg))
            lin_r = r0 + (1 - r0) * tt
            tau = 1 / 3.0
            expo = r0 + (1 - r0) * (1 - np.exp(-tt / tau)) / (1 - np.exp(-1 / tau))
            e_lin, e_exp = np.mean((seg - lin_r) ** 2), np.mean((seg - expo) ** 2)
            shape = ("exponential (compressor-style)" if e_exp < e_lin * 0.7 else
                     "linear / ramp (volume-shaper style)" if e_lin < e_exp * 0.7 else "in between (curved LFO-tool style)")
            div, err = note_div_name(release / 1000 / beat_s)
            conf = float(np.clip(best["consistency"] * min(depth / 4, 1) * prio, 0, 1))
            kt, pk = np.array(best["kick_times"]), best["per_kick"]
            tl_t = np.arange(0, dur, 0.1)
            tl = np.interp(tl_t, kt, pk) if len(kt) > 1 else np.zeros_like(tl_t)
            gap = np.array([np.min(np.abs(kt - t)) for t in tl_t]) if len(kt) else np.full_like(tl_t, 99)
            tl[gap > 2 * beat_s] = 0
            step = max(1, int(round(4 / hop_ms)))
            sc = {"depth_db": depth, "attack_ms": attack, "release_ms": release, "release_division": f"{div} ({err * 100:+.0f}%)",
                  "shape": shape, "source": f"{st_name}, {best['band'][0]}-{best['band'][1]} Hz", "confidence": conf,
                  "consistency": best["consistency"],
                  "curve_db": np.round(best["curve"][::step], 2).tolist(), "curve_t0_ms": -n_pre * hop_ms, "curve_hop_ms": hop_ms * step,
                  "timeline": {"t0": 0.0, "fps": 10.0, "depth_db": np.round(np.clip(tl, 0, None), 1).tolist()},
                  "bands": [{"source": c[0], "band": list(c[2]["band"]), "depth_db": round(c[2]["depth"], 1),
                             "consistency": round(c[2]["consistency"], 2)} for c in cands],
                  "note": ("Depth is read with an 8 ms RMS window, so very fast ducks read ~1-2 dB shallower than the "
                           "gain-reduction meter would show.")}
        notes = []
        if tp > -0.1:
            notes.append(f"True peak {tp:+.1f} dBTP: inter-sample overs (lossy decoding or hard clipping); not necessarily in the master.")
        return {"lufs_integrated": integ, "lra": lra, "true_peak_dbtp": tp, "sample_peak_db": sp, "rms_db": rms_db,
                "crest_db": crest, "plr_db": tp - integ, "short_term_lufs": {"hop_s": 1.0, "values": np.round(st, 1).tolist()},
                "width": {"overall": sm, "correlation": corr, "per_band": per_band, "per_element": per_el, "desc": width_desc},
                "spectral_balance": {"bands": [{"name": n, "lo": lo, "hi": hi} for n, lo, hi in BANDS], "sections": sb},
                "sidechain": sc, "notes": notes}
