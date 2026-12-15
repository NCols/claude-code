"""Tempo & grid: beats, downbeats, meter, bar grid, 16th grid, BPM + drift, half/double readings.

Primary: Beat This! (CPJKU, 2024) beat/downbeat activations -> our own dynamic-programming tracker
(tight, for steady electronic tempi) -> local-linear beat smoothing -> high-resolution phase
refinement against low-band onsets.  Fallback: classical onset-strength + DP + bar-phase scoring.
User corrections ("grid": downbeat_shift / bpm / first_beat / meter) are applied at the end.
"""
from __future__ import annotations

import json

import numpy as np

from ..core import Module, register
from ..dsp import causal_lowpass, interp_grid, pick_peaks, refine_onset_times, spectral_flux, to_mono
from ..ml import MLUnavailable, beat_this_activations

FAKE_SR, FAKE_HOP = 22050, 441  # 50 fps for librosa's beat tracker


def _parabolic(act: np.ndarray, i: int) -> float:
    if 0 < i < len(act) - 1:
        a, b, c = act[i - 1], act[i], act[i + 1]
        den = a - 2 * b + c
        if den < 0:
            return i + 0.5 * (a - c) / den
    return float(i)


def _dp_beats(act: np.ndarray, fr: float, bpm: float, tightness: float) -> np.ndarray:
    import librosa

    sr = fr * FAKE_HOP
    _, b = librosa.beat.beat_track(onset_envelope=act, sr=sr, hop_length=FAKE_HOP, bpm=bpm,
                                   tightness=tightness, trim=False, units="frames")
    return np.asarray(b, dtype=int)


def _period_salience(env: np.ndarray, fr: float, bpms: np.ndarray) -> np.ndarray:
    e = env - env.mean()
    ac = np.correlate(e, e, mode="full")[len(e) - 1:]
    ac /= ac[0] + 1e-12
    out = []
    for b in bpms:
        lag = 60.0 / b * fr
        i = int(lag)
        if i + 1 >= len(ac):
            out.append(0.0)
            continue
        w = lag - i
        # max over a small neighbourhood to tolerate drift, at the lag and its 2nd multiple
        v1 = (1 - w) * ac[i] + w * ac[i + 1]
        j = int(2 * lag)
        v2 = ac[j] if j < len(ac) else 0
        out.append(max(0.0, 0.7 * v1 + 0.3 * v2))
    return np.asarray(out)


def estimate_bpm(env: np.ndarray, fr: float, center=120.0, width_oct=1.0) -> tuple[float, np.ndarray, np.ndarray]:
    bpms = np.arange(60.0, 200.0, 0.25)
    sal = _period_salience(env, fr, bpms)
    prior = np.exp(-0.5 * (np.log2(bpms / center) / width_oct) ** 2)
    score = sal * prior
    return float(bpms[np.argmax(score)]), bpms, sal


def smooth_beats(beats: np.ndarray, half: int = 8) -> np.ndarray:
    """Local linear regression of beat time vs beat index (removes tracker jitter, keeps drift)."""
    if half <= 0 or len(beats) < 5:
        return beats
    n = len(beats)
    idx = np.arange(n)
    out = np.empty(n)
    for i in range(n):
        a, b = max(0, i - half), min(n, i + half + 1)
        A = np.vstack([idx[a:b], np.ones(b - a)]).T
        coef, *_ = np.linalg.lstsq(A, beats[a:b], rcond=None)
        out[i] = coef[0] * i + coef[1]
    # don't let regression move a beat by more than 25 ms (protects real tempo changes)
    return np.where(np.abs(out - beats) < 0.025, out, beats)


def extend_beats(beats: np.ndarray, duration: float) -> tuple[np.ndarray, int, int]:
    """Extrapolate the beat grid to cover [0, duration]. Returns (beats, n_before, n_after)."""
    if len(beats) < 2:
        return beats, 0, 0
    p0 = np.median(np.diff(beats[:8]))
    p1 = np.median(np.diff(beats[-8:]))
    pre = []
    t = beats[0] - p0
    while t > -p0 * 0.5 and t >= -1e-9 - p0 * 0.5:
        if t < 0:
            break
        pre.insert(0, t)
        t -= p0
    post = []
    t = beats[-1] + p1
    while t < duration:
        post.append(t)
        t += p1
    return np.concatenate([pre, beats, post]), len(pre), len(post)


def window_bpms(beats: np.ndarray, win: int = 64) -> np.ndarray:
    """BPM of a straight-line fit over sliding windows of `win` beats (robust to beat jitter)."""
    out = []
    for a in range(0, max(1, len(beats) - win + 1), max(1, win // 2)):
        seg = beats[a:a + win]
        if len(seg) >= 8:
            out.append(60.0 / np.polyfit(np.arange(len(seg)), seg, 1)[0])
    return np.asarray(out)


def robust_line(beats: np.ndarray) -> tuple[np.ndarray, float]:
    k = np.arange(len(beats))
    keep = np.ones(len(beats), bool)
    for _ in range(4):
        a, b = np.polyfit(k[keep], beats[keep], 1)
        res = beats - (a * k + b)
        mad = np.median(np.abs(res[keep])) + 1e-4
        keep = np.abs(res) < 4 * mad
    return a * k + b, float(np.median(np.abs(res)))


def kick_attacks(mono: np.ndarray, sr: int, approx: np.ndarray, search_ms: float) -> tuple[np.ndarray, np.ndarray]:
    """For each approximate beat time, the precise first strong attack within ±search_ms and whether it
    is kick-like (low band jumps by > 6 dB across the attack)."""
    t = refine_onset_times(mono, sr, approx, search_ms=search_ms)
    w = int(0.03 * sr)

    def rise_db(sig):
        cs = np.concatenate([[0.0], np.cumsum(sig.astype(np.float64) ** 2)])
        i = np.clip((t * sr).astype(int), w, len(sig) - w - 1)
        after, before = (cs[i + w] - cs[i]) / w, (cs[i] - cs[i - w]) / w
        return 10 * np.log10((after + 1e-12) / (before + 1e-12)), after

    r_low, a_low = rise_db(causal_lowpass(mono, 150, sr, order=2))
    ok = (r_low > 6) & (a_low > np.percentile(a_low, 90) * 0.05)
    if ok.mean() < 0.1:
        # dense/limited masters: low band never drops between hits; accept clear broadband attacks
        r_all, a_all = rise_db(mono)
        ok = (r_all > 4) & (a_all > np.percentile(a_all, 90) * 0.05)
    return t, ok


def anchor_grid(mono: np.ndarray, sr: int, beats: np.ndarray, max_iter: int = 3):
    """Fit the beat grid to precise kick attacks near beats with a locally-weighted linear model
    (time = a*k + b over beat index k). Beats without a kick (breakdowns, builds) inherit the fitted
    line from neighbouring sections - right for DAW-made music with a steady tempo.
    Returns (beats, median correction ms, fraction of beats anchored)."""
    k = np.arange(len(beats))
    cur = beats.copy()
    search = 45.0
    frac = 0.0
    for _ in range(max_iter):
        cand, ok = kick_attacks(mono, sr, cur, search)
        frac = float(ok.mean())
        if ok.sum() < 8 or frac < 0.1:
            return beats, 0.0, frac
        kk, tt = k[ok], cand[ok]
        new = np.empty_like(cur)
        for i in range(len(cur)):
            for half in (32, 64, 128, 10 ** 6):
                sel = np.abs(kk - i) <= half
                if sel.sum() >= 8:
                    break
            wts = np.sqrt(np.exp(-0.5 * ((kk[sel] - i) / max(8.0, half / 2)) ** 2))
            A = np.vstack([kk[sel], np.ones(sel.sum())]).T * wts[:, None]
            coef, *_ = np.linalg.lstsq(A, tt[sel] * wts, rcond=None)
            new[i] = coef[0] * i + coef[1]
        cur = new
        search = 20.0
    return cur, float(np.median(cur - beats) * 1000), frac


@register
class Tempo(Module):
    name = "tempo"
    title = "Tempo & grid"
    deps = ("preprocess",)
    corrections = ("grid",)
    uses_preset = False
    version = "10"

    def default_params(self, preset):
        return {"method": "auto", "tightness": 400, "smooth_half_window": 8, "phase_refine": True,
                "prior_center": 120.0}

    def run(self, ctx):
        p = ctx.params
        x, sr = ctx.load_audio("preprocess", "mix.wav")
        mono = to_mono(x)
        dur = len(mono) / sr
        method = "classical"
        db_act = None
        if p["method"] in ("auto", "beat_this"):
            try:
                ctx.progress(0.05, "Beat This! activations")
                act, db_act, fr = beat_this_activations(x, sr)
                method = "beat_this"
            except MLUnavailable as e:
                if p["method"] == "beat_this":
                    raise
                ctx.progress(0.05, f"Beat This! unavailable ({e}); classical")
        if method == "classical":
            import librosa

            act = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=sr // 50, aggregate=np.median)
            act = act / (act.max() + 1e-9)
            fr = sr / (sr // 50)

        # onset-strength envelope for salience (method independent, 100 fps)
        flux, ffr = spectral_flux(mono, sr, hop=sr // 100, n_fft=2048)
        ctx.progress(0.3, "tempo estimate")
        bpm0, bpms, sal = estimate_bpm(act, fr, center=p["prior_center"])
        if method == "beat_this":
            # trust the network's metrical level: median IBI of its own confident beat peaks
            pk = pick_peaks(act, fr, delta=0.05, wait_s=0.15, abs_thresh=0.3)
            if len(pk) > 8:
                bpm0 = float(60.0 / np.median(np.diff(pk) / fr))
        bf = _dp_beats(act, fr, bpm0, p["tightness"])
        beats = np.array([_parabolic(act, i) for i in bf]) / fr
        beat_strength = act[np.clip(bf, 0, len(act) - 1)]
        # drop leading/trailing beats in silence
        keep = beat_strength > 0.05 * beat_strength.max() if method == "beat_this" else np.ones(len(bf), bool)
        if keep.sum() > 8:
            first, last = np.argmax(keep), len(keep) - np.argmax(keep[::-1])
            beats, beat_strength, bf = beats[first:last], beat_strength[first:last], bf[first:last]
        beats = smooth_beats(beats, p["smooth_half_window"])
        wb = window_bpms(beats)
        constant = len(wb) > 0 and (wb.max() - wb.min()) < 0.4
        if constant and len(beats) > 32:
            line, resid = robust_line(beats)
            if resid < 0.02:  # steady DAW tempo: a straight grid removes tracker jitter entirely
                beats = line

        # ---- high-resolution grid anchoring on low-band onsets (kicks)
        phase_ms = 0.0
        anchored = 0.0
        if p["phase_refine"] and len(beats) > 8:
            ext, n_pre0, _ = extend_beats(beats, dur)
            ext, phase_ms, anchored = anchor_grid(mono, sr, ext)
            beats = ext[n_pre0:n_pre0 + len(beats)]

        ctx.progress(0.55, "downbeats & meter")
        # ---- meter + downbeat phase
        bidx = np.clip(np.round(beats * fr).astype(int), 0, len(act) - 1)
        lowb, _ = spectral_flux(mono, sr, hop=sr // 100, n_fft=2048, fmin=30, fmax=150)
        if db_act is not None:
            dvals = db_act[bidx]
        else:
            import librosa

            chroma = librosa.feature.chroma_cqt(y=mono, sr=sr, hop_length=512)
            cfr = sr / 512
            cb = [chroma[:, int(a * cfr):max(int(b * cfr), int(a * cfr) + 1)].mean(1) for a, b in zip(beats[:-1], beats[1:])]
            cb = np.array(cb + [cb[-1]]).T
            nov = np.r_[0, np.linalg.norm(np.diff(cb, axis=1), axis=0)]
            lb = lowb[np.clip((beats * 100).astype(int), 0, len(lowb) - 1)]
            dvals = nov / (nov.max() + 1e-9) + 0.3 * lb / (lb.max() + 1e-9)
        scores = {}
        for m in (3, 4):
            for ph in range(m):
                on = dvals[ph::m]
                off = np.delete(dvals, np.arange(ph, len(dvals), m))
                scores[(m, ph)] = float(on.mean() - off.mean())
        (meter, phase), best = max(scores.items(), key=lambda kv: kv[1])
        # strong prior for 4/4 in electronic music: 3/4 must clearly win
        s4 = max(v for (m, _), v in scores.items() if m == 4)
        if meter == 3 and best < s4 * 1.3 + 0.02:
            meter = 4
            phase = max((k for k in scores if k[0] == 4), key=lambda k: scores[k])[1]
            best = s4
        alts = sorted([v for (m, ph), v in scores.items() if m == meter and ph != phase], reverse=True)
        db_conf = float(np.clip((best - (alts[0] if alts else 0)) / (abs(best) + 1e-6), 0, 1))

        # ---- user corrections
        corr = ctx.corrections.get("grid", {}) if ctx.corrections else {}
        if corr.get("meter"):
            meter = int(corr["meter"])
        if corr.get("bpm"):
            per = 60.0 / float(corr["bpm"])
            t0 = float(corr.get("first_beat", beats[0]))
            beats = t0 + per * np.arange(int((dur - t0) / per) + 1)
            beat_strength = np.ones(len(beats))
        elif corr.get("first_beat") is not None:
            beats = beats + (float(corr["first_beat"]) - beats[np.argmin(np.abs(beats - float(corr["first_beat"])))])
        phase = (phase + int(corr.get("downbeat_shift", 0))) % meter

        tracked_n = len(beats)
        beats_ext, n_pre, n_post = extend_beats(beats, dur)
        is_down = ((np.arange(len(beats_ext)) - n_pre - phase) % meter) == 0
        downbeats = beats_ext[is_down]
        first_db = int(np.argmax(is_down))

        # ---- tempo statistics (on tracked beats only)
        ibi = np.diff(beats)
        bpm_beat = 60.0 / ibi
        bpm = float(60.0 / np.median(ibi))
        wb = window_bpms(beats)
        drift = float(wb.max() - wb.min()) if len(wb) else 0.0
        nearest_int = round(bpm * 2) / 2
        bpm_curve = [[float(beats[i]), float(60.0 / np.polyfit(np.arange(len(beats[max(0, i - 16):i + 16])),
                                                                     beats[max(0, i - 16):i + 16], 1)[0])]
                     for i in range(0, len(beats) - 1, 4)]

        # ---- half / double readings with confidence
        cands = {"half": bpm / 2, "tracked": bpm, "double": bpm * 2}
        sal_c = _period_salience(flux, ffr, np.array(list(cands.values())))
        # backbeat evidence: mid-band (claps/snares) strength per beat position in the bar
        mid, _ = spectral_flux(mono, sr, hop=sr // 100, n_fft=2048, fmin=200, fmax=5000)
        bi100 = np.clip((beats_ext[n_pre:n_pre + tracked_n] * 100).astype(int), 0, len(mid) - 1)
        mid_b = np.array([mid[max(0, i - 2):i + 3].max() for i in bi100])
        bar_pos = (np.arange(tracked_n) - (first_db - n_pre)) % meter
        pos_strength = [float(mid_b[bar_pos == k].mean()) if (bar_pos == k).any() else 0 for k in range(meter)]
        backbeat = "unknown"
        hv = 1.0
        if meter == 4 and max(pos_strength) > 0:
            ps = np.array(pos_strength) / max(pos_strength)
            if ps[2] > 0.8 and ps[1] < 0.6 and ps[3] < 0.6:
                backbeat, hv = "beat 3 only (half-time feel)", 2.5
            elif ps[1] > 0.7 and ps[3] > 0.7 and ps[0] < 0.75 and ps[2] < 0.75:
                backbeat, hv = "beats 2 & 4", 0.6
            elif min(ps) > 0.7:
                backbeat = "every beat (four-to-the-floor or no clear backbeat)"
        prior = lambda b: np.exp(-0.5 * (np.log2(b / 120.0) / 0.6) ** 2)  # noqa: E731
        raw = {k: float(s * prior(v)) for (k, v), s in zip(cands.items(), sal_c)}
        raw["half"] *= hv
        if method == "beat_this":
            raw["tracked"] *= 1.5  # the network picks the metrical level it was trained to annotate
        tot = sum(raw.values()) + 1e-9
        readings = [{"label": k, "bpm": round(v, 2), "confidence": round(raw[k] / tot, 3)} for k, v in cands.items()]
        readings.sort(key=lambda r: -r["confidence"])

        # time signature / compound feel (triplet vs duple subdivision energy)
        g3, g2 = interp_grid(beats, 3), interp_grid(beats, 2)
        fx = lambda g: flux[np.clip((g * ffr).astype(int), 0, len(flux) - 1)]  # noqa: E731
        trip = fx(g3)[np.arange(len(g3)) % 3 != 0].mean()
        dup = fx(g2)[np.arange(len(g2)) % 2 == 1].mean()
        compound = bool(trip > 1.25 * dup)
        ts = f"{meter}/4" + (" (compound / triplet feel)" if compound else "")

        conf = float(np.clip(np.median(beat_strength) / (np.max(beat_strength) + 1e-9), 0, 1)) if method == "beat_this" else \
            float(np.clip(sal.max(), 0, 1))
        bars = [{"n": i + 1, "start": float(downbeats[i]),
                 "end": float(downbeats[i + 1]) if i + 1 < len(downbeats) else float(dur)} for i in range(len(downbeats))]
        np.save(ctx.out_dir / "beat_activation.npy", act.astype(np.float32))
        (ctx.out_dir / "activation.json").write_text(json.dumps({"fps": fr, "beat": np.round(act, 3).tolist(),
                                                                "downbeat": np.round(db_act, 3).tolist() if db_act is not None else None}))
        ctx.progress(1.0)
        return {
            "method": method, "bpm": bpm, "bpm_rounded": nearest_int,
            "bpm_is_integer_grid": bool(abs(bpm - nearest_int) < 0.05),
            "drift_bpm": drift, "is_constant": drift < 0.3, "bpm_curve": bpm_curve,
            "readings": readings, "backbeat": backbeat, "backbeat_position_strength": pos_strength,
            "meter": meter, "time_signature": ts, "compound_feel": compound,
            "beats": beats_ext, "tracked_beat_range": [n_pre, n_pre + tracked_n],
            "downbeats": downbeats, "first_downbeat_index": first_db, "bars": bars,
            "grid16": interp_grid(beats_ext, 4), "phase_refine_ms": phase_ms, "anchored_fraction": anchored,
            "confidence": {"beats": conf, "downbeats": db_conf},
            "corrections_applied": corr,
        }
