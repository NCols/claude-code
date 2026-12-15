"""Monophonic pitch tracking + note segmentation shared by bass / lead / acid.

f0: torchcrepe (full, Viterbi-decoded) when installed, else librosa pYIN. Then:
  - sub-octave check: distorted basses often have a weak fundamental and crepe/pYIN lock onto the
    2nd harmonic. If the stem has clearly more energy at f0/2 than in between, f0 is halved.
  - notes: voiced runs split at re-articulation onsets and at stable pitch changes; a continuous
    glide between two stable pitches without an onset is reported as a slide (303-style).
"""
from __future__ import annotations

import numpy as np

from .dsp import EPS, hz_to_midi, midi_to_hz, rms_frames, to_mono
from .ml import MLUnavailable, crepe_f0


def track_f0(y: np.ndarray, sr: int, fmin: float, fmax: float, hop_s: float = 0.01, method: str = "auto"):
    y = to_mono(y)
    used = "pyin"
    if method in ("auto", "crepe"):
        try:
            t, f0, conf = crepe_f0(y, sr, fmin=fmin, fmax=fmax, hop_s=hop_s)
            used = "crepe"
        except MLUnavailable:
            if method == "crepe":
                raise
    if used == "pyin":
        import librosa

        from .dsp import resample

        y22 = resample(y, sr, 22050)
        hop = int(hop_s * 22050)
        f0, vflag, vprob = librosa.pyin(y22, fmin=fmin, fmax=fmax, sr=22050, hop_length=hop, frame_length=2048)
        f0 = np.nan_to_num(f0)
        conf = np.nan_to_num(vprob)
        t = np.arange(len(f0)) * hop / 22050
    # frame energy aligned with the f0 frames
    hop = int(hop_s * sr)
    e = rms_frames(y, hop * 4, hop)
    e = np.pad(e, (2, max(0, len(t) - len(e) - 2)))[: len(t)]
    return t, np.asarray(f0, float), np.asarray(conf, float), e, used


def octave_fix(y: np.ndarray, sr: int, t: np.ndarray, f0: np.ndarray, fmin: float) -> tuple[np.ndarray, int]:
    """Halve f0 where the spectrum shows a real component at f0/2 (missed fundamental)."""
    y = to_mono(y)
    n_fft = 8192
    fixed = f0.copy()
    nfix = 0
    for i in range(0, len(t), 5):  # every 50 ms, apply to the 5 frames
        f = f0[i]
        if f <= 0 or f / 2 < fmin:
            continue
        c = int(t[i] * sr)
        seg = y[max(0, c - n_fft // 2): c + n_fft // 2]
        if len(seg) < n_fft:
            continue
        X = np.abs(np.fft.rfft(seg * np.hanning(n_fft)))
        k = lambda hz: int(round(hz * n_fft / sr))  # noqa: E731
        at = lambda hz: X[max(0, k(hz) - 2):k(hz) + 3].max()  # noqa: E731
        sub, fund, mid = at(f / 2), at(f), at(f * 0.75)
        if sub > 0.35 * fund and sub > 3 * mid:
            fixed[i:i + 5] = np.where(f0[i:i + 5] > 0, f0[i:i + 5] / 2, 0)
            nfix += 1
    return fixed, nfix


def segment_notes(t, f0, conf, energy, onsets=(), conf_thr=0.5, gate_db=-35.0, min_dur=0.045, split_cents=60.0,
                  slide_min_s=0.02):
    """Return notes [{s, e, m, v, c, slide, slide_from}] from a frame-wise f0 track."""
    hop = float(np.median(np.diff(t))) if len(t) > 1 else 0.01
    edb = 20 * np.log10(energy + EPS)
    ref = np.percentile(edb[edb > -100], 95) if np.any(edb > -100) else 0
    voiced = (f0 > 0) & (conf >= conf_thr) & (edb > ref + gate_db)
    midi = np.where(f0 > 0, hz_to_midi(np.maximum(f0, 1e-3)), np.nan)
    onset_idx = set(int(round(o / hop)) for o in onsets)
    notes = []
    i, n = 0, len(t)
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and voiced[j + 1]:
            j += 1
        # split the voiced run at onsets and at stable pitch changes
        cuts = [i]
        anchor = np.nanmedian(midi[i:min(i + 4, j + 1)])
        k = i + 1
        while k <= j:
            if k in onset_idx or (k - 1) in onset_idx:
                if k - cuts[-1] > 2:
                    cuts.append(k)
                    anchor = np.nanmedian(midi[k:min(k + 4, j + 1)])
            else:
                win = midi[k:min(k + 4, j + 1)]
                if len(win) >= 3 and np.all(np.abs(win - anchor) * 100 > split_cents) and np.ptp(win) * 100 < split_cents:
                    cuts.append(k)
                    anchor = np.nanmedian(win)
            k += 1
        cuts.append(j + 1)
        for a, b in zip(cuts[:-1], cuts[1:]):
            if (b - a) * hop < min_dur:
                continue
            seg = midi[a:b]
            # steady part (ignore glide at the start)
            core = seg[len(seg) // 3:] if len(seg) > 6 else seg
            m = float(np.nanmedian(core))
            notes.append({"s": float(t[a]), "e": float(t[b - 1] + hop), "m": round(m, 2),
                          "v": float(np.mean(energy[a:b])), "c": float(np.mean(conf[a:b])), "_a": a, "_b": b})
        i = j + 1
    # velocities 0..1 (dB-mapped), slides (no onset, continuous pitch from the previous note)
    if notes:
        vdb = 20 * np.log10(np.array([x["v"] for x in notes]) + EPS)
        lo, hi = np.percentile(vdb, 5), np.percentile(vdb, 98)
        for k, x in enumerate(notes):
            x["v"] = float(np.clip(0.3 + 0.7 * (vdb[k] - lo) / max(hi - lo, 3), 0.05, 1))
            if k > 0:
                prev = notes[k - 1]
                gap = x["_a"] - prev["_b"]
                no_onset = not any((x["_a"] + d) in onset_idx for d in (-1, 0, 1))
                if gap <= 1 and no_onset and abs(x["m"] - prev["m"]) >= 0.8:
                    glide = midi[x["_a"]:x["_a"] + max(2, int(slide_min_s / hop) + 2)]
                    if np.all(np.isfinite(glide)) and np.ptp(glide) > 0.3:
                        x["slide"] = True
                        x["slide_from"] = prev["m"]
        for x in notes:
            x.pop("_a")
            x.pop("_b")
    return notes


def low_conf_regions(t, f0, conf, energy, conf_thr=0.5, gate_db=-30.0, min_s=0.25):
    """Spans where the source is loud but the pitch is unreliable (distortion, noise, chords)."""
    edb = 20 * np.log10(energy + EPS)
    ref = np.percentile(edb, 95)
    bad = (edb > ref + gate_db) & (conf < conf_thr)
    out, i = [], 0
    hop = float(np.median(np.diff(t))) if len(t) > 1 else 0.01
    while i < len(bad):
        if bad[i]:
            j = i
            while j + 1 < len(bad) and bad[j + 1]:
                j += 1
            if (j - i + 1) * hop >= min_s:
                out.append({"s": float(t[i]), "e": float(t[j] + hop)})
            i = j + 1
        else:
            i += 1
    return out


def f0_for_ui(t, f0, conf, fps=50.0):
    if len(t) < 2:
        return None
    tt = np.arange(0, t[-1], 1 / fps)
    idx = np.clip(np.searchsorted(t, tt), 0, len(t) - 1)
    hz = f0[idx]
    c = conf[idx]
    m = np.where(hz > 0, hz_to_midi(np.maximum(hz, 1e-3)), np.nan)
    return {"t0": 0.0, "fps": fps, "hz": np.round(np.where(c > 0.3, hz, 0), 1).tolist(),
            "midi": [None if not np.isfinite(v) or ci < 0.3 else round(float(v), 2) for v, ci in zip(m, c)],
            "conf": np.round(c, 2).tolist()}


def quantize_notes_to_scale(notes, tonic_pc: int | None, scale: list[int] | None):
    """Return integer MIDI pitch per note (nearest semitone; ties broken toward the scale)."""
    out = []
    for x in notes:
        m = x["m"]
        r = int(round(m))
        if scale is not None and tonic_pc is not None and abs(m - r) > 0.35:
            cands = [int(np.floor(m)), int(np.ceil(m))]
            inscale = [c for c in cands if (c - tonic_pc) % 12 in scale]
            if len(inscale) == 1:
                r = inscale[0]
        out.append(r)
    return out


def midi_hz(m):
    return float(midi_to_hz(m))


def onset_diff_notes(y: np.ndarray, sr: int, fmin: float = 150.0, fmax: float = 2500.0, win: int = 2048, hop: int = 256,
                     delta: float = 0.1, wait_s: float = 0.04, max_h: int = 8, onsets=None, pad: int = 4):
    """Attack-driven monophonic notes over sustained material (arps / plucks / stabs over pads).

    At each onset the spectrum just before the attack is subtracted from the spectrum just after it, so
    pads and reverb tails that were already sounding cancel out; the pitch of what is *new* is then found
    with a weighted harmonic sum and an odd/even-harmonic octave check. The note ends at the next onset
    or when its harmonics fall 18 dB below their level at the attack.
    Returns [{s, e, m, v, c}].
    """
    import librosa

    from .dsp import pick_peaks, spectral_flux

    y = to_mono(y)
    if onsets is None:
        nov, fr = spectral_flux(y, sr, hop=hop, n_fft=1024, fmin=fmin, fmax=8000)
        on = pick_peaks(nov, fr, delta=delta, wait_s=wait_s) * hop / sr
    else:
        on = np.asarray(onsets, float)
    n_fft = win * pad  # zero-padded for finer bin interpolation
    S = np.abs(librosa.stft(y, n_fft=n_fft, win_length=win, hop_length=hop, center=True))
    nfr = S.shape[1]
    bin_hz = sr / n_fft
    half = win / 2 / sr  # a frame's window is centred: it covers [t - half, t + half]
    cand_m = np.arange(hz_to_midi(fmin), hz_to_midi(fmax), 1 / 3.0)
    cand_f = midi_to_hz(cand_m)
    wts = 0.85 ** np.arange(max_h)

    def mag_at(spec, f):
        k = int(round(f / bin_hz))
        r = max(1, pad // 2)
        return spec[max(0, k - r):k + r + 1].max() if k + r + 1 < len(spec) else 0.0

    notes = []
    for k, t in enumerate(on):
        nxt = on[k + 1] if k + 1 < len(on) else t + 1.0
        ia = int(np.ceil((t + half + 0.004) / (hop / sr)))   # window starts just after the attack
        ib = int(np.floor((t - half - 0.004) / (hop / sr)))  # window ends just before it
        if ia >= nfr or ib < 0:
            continue
        post, pre = S[:, ia], S[:, ib]
        # sustained material may itself get louder across the attack (sidechain recovery, swells): scale the
        # pre spectrum by the robust broadband gain change before subtracting it
        msk = pre > np.percentile(pre, 90)
        g = float(np.clip(np.median(post[msk] / (pre[msk] + EPS)), 0.5, 4.0)) if msk.any() else 1.0
        D = np.maximum(post - g * pre, 0)
        if D.sum() <= EPS:
            continue
        sal = np.array([sum(w * mag_at(D, f * (h + 1)) for h, w in enumerate(wts) if f * (h + 1) < sr / 2 - 100)
                        for f in cand_f])
        # sub-harmonic candidates collect the real note's harmonics too: only accept a pitch whose own
        # fundamental is clearly present in the new energy (true of virtually all leads / arps / plucks)
        fund = np.array([mag_at(D, f) for f in cand_f])
        dpk = D[int(fmin / bin_hz):int(min(fmax * 4, sr / 2 - 100) / bin_hz)].max() + EPS
        sal = np.where(fund >= 0.2 * dpk, sal, sal * 0.05)
        j = int(np.argmax(sal))
        # a sub-harmonic of the real note scores almost as well as the note itself (its even harmonics are
        # the note's harmonics); prefer the highest of f*2, f*3, f*4 that is nearly as salient
        for mult in (4, 3, 2):
            jj = int(np.argmin(np.abs(cand_m - (cand_m[j] + 12 * np.log2(mult)))))
            if abs(cand_m[jj] - cand_m[j] - 12 * np.log2(mult)) < 0.3 and sal[jj] >= 0.6 * sal[j]:
                j = jj
                break
        f = cand_f[j]
        m = float(hz_to_midi(f))
        # confidence: how dominant the best pitch is over the best non-octave rival
        rivals = [sal[i] for i in range(len(cand_m)) if abs(((cand_m[i] - cand_m[j]) + 6) % 12 - 6) > 0.7]
        c = float(np.clip(1 - (max(rivals) / (sal[j] + EPS) if rivals else 0), 0, 1))
        # end: harmonic energy of this note decays 18 dB, or the next onset
        hb = [int(round(f * h / bin_hz)) for h in range(1, 6) if f * h < sr / 2 - 100]
        e0 = S[hb, ia].sum() + EPS
        end = nxt
        for fi in range(ia + 1, min(nfr, int(nxt * sr / hop) + 1)):
            if S[hb, fi].sum() < e0 * 10 ** (-18 / 20):
                end = min(nxt, fi * hop / sr + half * 0.5)
                break
        notes.append({"s": float(t), "e": float(max(end, t + 0.03)), "m": round(m, 2), "v": float(e0), "c": c})
    if notes:
        vdb = 20 * np.log10(np.array([n["v"] for n in notes]))
        lo, hi = np.percentile(vdb, 5), np.percentile(vdb, 98)
        for n, v in zip(notes, vdb):
            n["v"] = float(np.clip(0.3 + 0.7 * (v - lo) / max(hi - lo, 3), 0.05, 1))
    return notes
