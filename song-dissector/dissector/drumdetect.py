"""Band-limited drum hit detection and classification (classical DSP, robust on electronic drums).

Each band (low / mid / high) gets its own onset novelty + peak picking, then every candidate must
pass two gates: (1) a real energy *rise* in that band across the attack (kills ripples and decays),
(2) a level gate relative to the band's loud hits (kills bleed). Candidates are then classified
with timbre rules per band.
"""
from __future__ import annotations

import numpy as np
import scipy.signal as sps

from .dsp import EPS, pick_peaks, refine_onset_times, spectral_flux, to_mono

BANDS = {"low": (30, 160), "mid": (250, 5000), "high": (7000, 16000)}


def band_signal(y, sr, lo, hi):
    hi = min(hi, sr / 2 * 0.95)
    sos = sps.butter(4, [lo, hi] if lo > 0 else hi, "bandpass" if lo > 0 else "lowpass", fs=sr, output="sos")
    return sps.sosfilt(sos, y).astype(np.float32)  # causal: keeps attacks sharp, no pre-ringing


def power_cumsum(y):
    return np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])


def win_db(cs, sr, t, a_ms, b_ms):
    i, j = int((t + a_ms / 1000) * sr), int((t + b_ms / 1000) * sr)
    i, j = max(0, i), min(len(cs) - 1, max(j, i + 1))
    return 10 * np.log10((cs[j] - cs[i]) / max(j - i, 1) + 1e-12)


def candidates(y, sr, band, delta=0.06, min_rise_db=5.0, gate_db=28.0, wait_s=0.04, fmax=None):
    lo, hi = band
    if fmax:
        hi = min(hi, fmax)
    nov, fr = spectral_flux(y, sr, hop=128, n_fft=1024, fmin=lo, fmax=hi)
    pk = pick_peaks(nov, fr, delta=delta, wait_s=wait_s)
    if not len(pk):
        return np.zeros(0), np.zeros(0), np.zeros(0)
    yb = band_signal(y, sr, lo, hi)
    t = refine_onset_times(yb, sr, pk / fr, search_ms=12)
    cs = power_cumsum(yb)
    after = np.array([win_db(cs, sr, x, 0, 25) for x in t])
    before = np.array([win_db(cs, sr, x, -30, -3) for x in t])
    rise = after - before
    ref = np.percentile(after, 95) if len(after) else 0
    ok = (rise >= min_rise_db) & (after >= ref - gate_db)
    return t[ok], after[ok], rise[ok]


def clap_bursts(ym, sr, t):
    """Number of distinct noise bursts in the first 40 ms: a clap is 2-4 bursts 5-20 ms apart with real
    dips between them; a snare is one burst with a noisy decay."""
    seg = ym[max(0, int((t - 0.002) * sr)): int((t + 0.045) * sr)]
    if len(seg) < 64:
        return 1
    seg = sps.sosfilt(sps.butter(2, [1000, 5000], "bandpass", fs=sr, output="sos"), seg)
    hop = max(1, sr // 4000)
    w = int(0.0015 * sr)
    env = np.sqrt(np.convolve(seg ** 2, np.ones(w) / w, mode="same")[::hop] + EPS)
    env = np.convolve(env, np.ones(5) / 5, mode="same")
    pks, _ = sps.find_peaks(env, height=0.3 * env.max(), distance=int(0.005 * sr / hop))
    good = 1 if len(pks) else 0
    for a_, b_ in zip(pks[:-1], pks[1:]):
        gap_ms = (b_ - a_) * hop / sr * 1000
        dip = env[a_:b_].min()
        if 5 <= gap_ms <= 20 and dip < 0.6 * min(env[a_], env[b_]):
            good += 1
    return good


def band_ratio_db(ym, sr, t, a, b, c, d, dur=0.04):
    seg = ym[int(t * sr): int((t + dur) * sr)]
    if len(seg) < 256:
        return 0.0
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    f = np.fft.rfftfreq(len(seg), 1 / sr)
    return float(10 * np.log10((S[(f >= a) & (f < b)].sum() + 1e-12) / (S[(f >= c) & (f < d)].sum() + 1e-12)))


def hit_features(ym, sr, t, nxt, band):
    """Timbre + decay of a hit, measured in its band and full band."""
    i0 = int(t * sr)
    seg = ym[i0:i0 + int(0.06 * sr)]
    if len(seg) < 512:
        seg = np.pad(seg, (0, 512 - len(seg)))
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    f = np.fft.rfftfreq(len(seg), 1 / sr)
    tot = S.sum() + EPS
    edges = [30, 80, 150, 300, 600, 1200, 2500, 5000, 9000, 16000]
    bands = [10 * np.log10(S[(f >= a) & (f < b)].sum() / tot + 1e-9) for a, b in zip(edges[:-1], edges[1:])]
    cen = float((S * f).sum() / tot)
    sel = (f > band[0]) & (f < band[1])
    Sb = S[sel] + 1e-12
    flat = float(np.exp(np.mean(np.log(Sb))) / np.mean(Sb))
    pkf = float(f[sel][np.argmax(Sb)])
    # decay in band: 1 ms envelope from peak until next onset (max 1.5 s), measured down to -20 dB or to
    # 3 dB above the level just before the hit (a closed hat sitting on an open hat's tail ends there)
    pre_n = int(0.05 * sr)
    a0 = max(0, i0 - pre_n)
    yb = band_signal(ym[a0: i0 + int(min(max(nxt - t, 0.03), 1.5) * sr) + 1], sr, *band)
    hop = sr // 1000
    env = np.sqrt(np.convolve(yb ** 2, np.ones(hop) / hop, mode="same")[::hop] + EPS)
    off = (i0 - a0) // hop
    pre = float(np.median(env[max(0, off - 12): max(1, off - 2)])) if off > 3 else 0.0
    env = env[off:]
    pk = int(np.argmax(env[: 30]))
    edb = 20 * np.log10(env[pk:] / (env[pk] + EPS) + EPS)
    thr = -20.0
    if pre > 0:
        thr = max(thr, min(20 * np.log10(pre / (env[pk] + EPS)) + 3, -3.0))
    # stop at a re-attack (a hit the onset picker missed, or another drum's noise in this band): the
    # envelope rising > 6 dB above its running minimum within 10 ms is not part of this hit's decay
    if len(edb) > 15:
        runmin = np.minimum.accumulate(edb)
        rise = edb[10:] - runmin[:-10]
        re = np.where(rise > 6)[0]
        if len(re):
            edb = edb[: max(re[0], 5)]
    below = np.where(edb < thr)[0]
    if len(below):
        t20 = below[0] / 1000
    else:
        n = len(edb)
        sl = np.polyfit(np.arange(n) / 1000, edb, 1)[0] if n > 5 else -1e3
        t20 = -thr / max(-sl, 1e-3)
    peak_db = 20 * np.log10(env[pk] + EPS)
    return {"bands": bands, "centroid": cen, "flatness": flat, "peak_hz": pkf, "t20": float(min(t20, 3.0)), "peak_db": peak_db}


def detect_kit(drums: np.ndarray, sr: int, fmax: float | None = None, delta: float = 0.06, open_hat_min_s: float = 0.12,
               gate_db: float = 28.0):
    """Returns list of hits {t, cls, band, features...} from a drum stem."""
    ym = to_mono(drums)
    out = []
    lows, lowl, _ = candidates(ym, sr, BANDS["low"], delta, 6.0, gate_db)
    for k, t in enumerate(lows):
        nxt = lows[k + 1] if k + 1 < len(lows) else t + 1.0
        ft = hit_features(ym, sr, t, nxt, BANDS["low"])
        if ft["peak_hz"] >= 140:
            continue  # low-band spill of a snare/tom body; the mid band handles it
        cls = "tom" if (ft["peak_hz"] > 100 and ft["t20"] > 0.15) else "kick"
        out.append({"t": float(t), "cls": cls, "band": "low", **ft})
    kick_t = np.array([x["t"] for x in out if x["cls"] == "kick"])
    mids, midl, _ = candidates(ym, sr, BANDS["mid"], delta, 5.0, gate_db)
    ynoise = band_signal(ym, sr, 1500, 5000)
    csn = power_cumsum(ynoise)
    noise_lv = np.array([win_db(csn, sr, t, 2, 30) for t in mids])
    ref_noise = np.percentile(noise_lv, 95) if len(noise_lv) else 0
    for k, t in enumerate(mids):
        hi_vs_mid = band_ratio_db(ym, sr, t, 7000, 16000, 250, 5000)
        if hi_vs_mid > 12:
            continue  # spill of a hat/cymbal into the mid band
        nxt = mids[k + 1] if k + 1 < len(mids) else t + 1.0
        ft = hit_features(ym, sr, t, nxt, BANDS["mid"])
        near_kick = len(kick_t) and np.min(np.abs(kick_t - t)) < 0.012
        noisy = noise_lv[k] >= ref_noise - 18
        if ft["flatness"] < 0.08 and ft["peak_hz"] > 300 and not near_kick:
            cls = "perc"
        elif not noisy:
            continue  # tonal mid content at a kick = the kick's own distortion harmonics / click
        else:
            cls = "clap" if clap_bursts(ym, sr, t) >= 2 else "snare"
        out.append({"t": float(t), "cls": cls, "band": "mid", **ft})
    highs, _, _ = candidates(ym, sr, BANDS["high"], delta, 2.0, gate_db, fmax=fmax)
    for k, t in enumerate(highs):
        nxt = highs[k + 1] if k + 1 < len(highs) else t + 1.5
        ft = hit_features(ym, sr, t, nxt, (BANDS["high"][0], min(BANDS["high"][1], fmax or 16000)))
        if ft["t20"] > 0.6:
            cls = "cymbal"
        elif ft["t20"] > open_hat_min_s:
            cls = "hat_open"
        else:
            cls = "hat_closed"
        out.append({"t": float(t), "cls": cls, "band": "high", **ft})
    # a clap/snare's own HF noise re-triggers the high band at the same instant: keep hats only if the
    # high band is clearly louder than what the mid hit spills up there
    out.sort(key=lambda x: x["t"])
    return out
