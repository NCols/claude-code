"""Synthetic test-track generator with exact ground truth.

Renders a small electronic track (kick, clap, closed/open hats, perc, sidechained distorted bass,
arp lead, detuned pad, riser + snare roll, optional acid line with slides) from a `SynthSpec`, and
returns the audio plus a ground-truth dict (beats, downbeats, every drum hit, every note, chords,
key, sections, swing, sidechain depth, microtiming offsets ...). Used by tests/ and eval/.

    python -m dissector.synth out.wav   # writes out.wav + out.truth.json
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field

import numpy as np
import scipy.signal as sps

SR = 44100

CHORD_TONES = {"maj": (0, 4, 7), "min": (0, 3, 7), "5": (0, 7), "sus2": (0, 2, 7), "sus4": (0, 5, 7),
               "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "min7": (0, 3, 7, 10)}
NOTE = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7,
        "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}


@dataclass
class SynthSpec:
    bpm: float = 128.0
    swing: float = 0.5               # fraction of an 8th note where the off-16th falls (0.5 = straight)
    key: str = "A minor"
    chords: list = field(default_factory=lambda: ["A:min", "F:maj", "C:maj", "G:maj"])  # one per bar, looped
    # (name, bars, elements)
    sections: list = field(default_factory=lambda: [
        ("intro", 8, ["kick", "hats"]),
        ("build", 8, ["hats", "pad", "arp", "riser", "roll"]),
        ("drop", 16, ["kick", "clap", "hats", "ohats", "perc", "bass", "arp", "pad"]),
        ("breakdown", 8, ["pad", "arp"]),
        ("drop", 8, ["kick", "clap", "hats", "ohats", "perc", "bass", "arp", "pad"]),
    ])
    sidechain_db: float = 9.0         # ducking depth applied to bass/pad/arp at each kick
    sidechain_release_ms: float = 180.0
    hat_offset_ms: float = 8.0        # hats played late by this much (microtiming)
    clap_offset_ms: float = -4.0
    kick_hz: float = 49.0             # ~G1
    bass_drive: float = 4.0           # tanh drive (distortion)
    arp_gate: float = 0.5
    pad_detune_cents: float = 18.0
    acid: bool = False                # replace bass with a 303-style resonant line with slides
    tempo_drift_bpm: float = 0.0      # linear drift over the track (live-played feel)
    seed: int = 1


def _tempo_beats(spec: SynthSpec, n_beats: int) -> np.ndarray:
    bpm = spec.bpm + spec.tempo_drift_bpm * np.linspace(0, 1, n_beats)
    t = np.concatenate([[0.0], np.cumsum(60.0 / bpm[:-1])])
    return t + 0.25  # small lead-in


def _env_exp(n, tau_s):
    return np.exp(-np.arange(n) / (tau_s * SR))


def _place(buf, start_s, sig, gain=1.0, pan=0.0):
    i = int(round(start_s * SR))
    if i >= buf.shape[1]:
        return
    j = min(buf.shape[1], i + len(sig))
    lg, rg = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
    buf[0, i:j] += gain * lg * np.sqrt(2) * sig[: j - i]
    buf[1, i:j] += gain * rg * np.sqrt(2) * sig[: j - i]


def _saw(f, n, phase=0.0):
    ph = (phase + np.cumsum(np.broadcast_to(f, (n,)) / SR)) % 1.0
    return 2 * ph - 1


def _onepole_lp_sweep(x, cut_hz, q=0.7):
    """Time-varying resonant lowpass (block-wise biquad)."""
    y = np.zeros_like(x)
    zi = np.zeros(2)
    blk = 64
    cut = np.broadcast_to(cut_hz, x.shape)
    for i in range(0, len(x), blk):
        c = float(np.clip(cut[i], 30, SR * 0.45))
        b, a = sps.iirfilter(2, c, btype="lowpass", ftype="butter", fs=SR) if q <= 0.71 else _rbj_lp(c, q)
        y[i:i + blk], zi = sps.lfilter(b, a, x[i:i + blk], zi=zi * 1.0)
    return y


def _rbj_lp(f, q):
    w = 2 * np.pi * f / SR
    al = np.sin(w) / (2 * q)
    cw = np.cos(w)
    b = np.array([(1 - cw) / 2, 1 - cw, (1 - cw) / 2])
    a = np.array([1 + al, -2 * cw, 1 - al])
    return b / a[0], a / a[0]


# ----------------------------------------------------------------------------- instruments

def kick(f_end=49.0, dur=0.45):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = f_end + (160 - f_end) * np.exp(-t / 0.035)
    ph = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(ph) * _env_exp(n, 0.16)
    click = np.random.default_rng(0).standard_normal(n) * _env_exp(n, 0.002) * 0.3
    return np.tanh(1.5 * (body + click)) * 0.9


def clap(rng):
    n = int(0.25 * SR)
    noise = rng.standard_normal(n)
    noise = sps.sosfilt(sps.butter(2, [900, 5000], "bandpass", fs=SR, output="sos"), noise)
    env = np.zeros(n)
    for k, off in enumerate([0, 0.009, 0.018]):
        i = int(off * SR)
        env[i:] += _env_exp(n - i, 0.004) * (0.8 + 0.1 * k)
    env += _env_exp(n, 0.07) * 0.35 * (np.arange(n) > 0.02 * SR)
    return noise * env * 0.6


def snare_hit(rng, dur=0.15):
    n = int(dur * SR)
    t = np.arange(n) / SR
    noise = sps.sosfilt(sps.butter(2, 1500, "highpass", fs=SR, output="sos"), rng.standard_normal(n))
    return (0.5 * np.sin(2 * np.pi * 190 * t) * _env_exp(n, 0.03) + 0.5 * noise * _env_exp(n, 0.05)) * 0.6


def hat(rng, open_=False):
    n = int((0.35 if open_ else 0.06) * SR)
    noise = sps.sosfilt(sps.butter(4, 7000, "highpass", fs=SR, output="sos"), rng.standard_normal(n))
    return noise * _env_exp(n, 0.12 if open_ else 0.012) * (0.35 if open_ else 0.3)


def perc(f=820.0):
    n = int(0.08 * SR)
    t = np.arange(n) / SR
    return np.sin(2 * np.pi * f * t) * _env_exp(n, 0.015) * 0.35


# ----------------------------------------------------------------------------- render

def parse_chord(c: str):
    root, q = c.split(":")
    return NOTE[root], q


def render(spec: SynthSpec) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(spec.seed)
    total_bars = sum(s[1] for s in spec.sections)
    n_beats = total_bars * 4 + 4
    beats = _tempo_beats(spec, n_beats + 1)
    dur = beats[-1] + 1.5
    N = int(dur * SR)
    drums = np.zeros((2, N))
    music = np.zeros((2, N))  # sidechained elements
    bassbuf = np.zeros((2, N))
    truth = {"spec": asdict(spec), "bpm": spec.bpm, "beats": [], "downbeats": [], "hits": [], "bass_notes": [],
             "lead_notes": [], "chords": [], "sections": [], "key": spec.key, "sr": SR}

    def step_time(beat_idx, step16):
        """Time of a 16th step (0..3) within beat, with swing on odd 16ths."""
        b0, b1 = beats[beat_idx], beats[beat_idx + 1]
        pos = [0.0, spec.swing * 0.5, 0.5, 0.5 + spec.swing * 0.5][step16]
        return b0 + (b1 - b0) * pos

    kick_times = []
    bar = 0
    kick_s = kick(spec.kick_hz)
    for sec_name, n_bars, els in spec.sections:
        truth["sections"].append({"name": sec_name, "start": float(beats[bar * 4]), "bar": bar, "bars": n_bars})
        for b in range(bar, bar + n_bars):
            truth["downbeats"].append(float(beats[b * 4]))
            chord = spec.chords[b % len(spec.chords)]
            truth["chords"].append({"start": float(beats[b * 4]), "end": float(beats[b * 4 + 4]), "chord": chord})
            root, q = parse_chord(chord)
            tones = CHORD_TONES[q]
            for bt in range(4):
                bi = b * 4 + bt
                truth["beats"].append(float(beats[bi]))
                spb = beats[bi + 1] - beats[bi]
                if "kick" in els:
                    t = beats[bi]
                    _place(drums, t, kick_s, 1.0)
                    kick_times.append(t)
                    truth["hits"].append({"t": float(t), "cls": "kick", "vel": 1.0})
                if "clap" in els and bt in (1, 3):
                    t = beats[bi] + spec.clap_offset_ms / 1000
                    _place(drums, t, clap(rng), 1.0, pan=0.05)
                    truth["hits"].append({"t": float(t), "cls": "clap", "vel": 1.0})
                if "hats" in els:
                    for s in range(4):
                        if "ohats" in els and s == 2:
                            continue
                        acc = 1.0 if s == 2 else (0.6 if s == 0 else 0.4)
                        t = step_time(bi, s) + spec.hat_offset_ms / 1000
                        _place(drums, t, hat(rng) * acc, 1.0, pan=0.25)
                        truth["hits"].append({"t": float(t), "cls": "hat_closed", "vel": acc, "step": s})
                if "ohats" in els:
                    t = step_time(bi, 2) + spec.hat_offset_ms / 1000
                    _place(drums, t, hat(rng, True), 1.0, pan=-0.2)
                    truth["hits"].append({"t": float(t), "cls": "hat_open", "vel": 1.0})
                if "perc" in els and (b % 2 == 1) and bt == 3:
                    t = step_time(bi, 3)
                    _place(drums, t, perc(), 1.0, pan=-0.4)
                    truth["hits"].append({"t": float(t), "cls": "perc", "vel": 1.0})
                if "roll" in els and b >= bar + n_bars - 2:
                    # snare roll accelerating: 8ths then 16ths
                    steps = (0, 2) if b == bar + n_bars - 2 else (0, 1, 2, 3)
                    for s in steps:
                        t = step_time(bi, s)
                        v = 0.4 + 0.6 * ((b - (bar + n_bars - 2)) * 4 + bt) / 8
                        _place(drums, t, snare_hit(rng) * v, 1.0)
                        truth["hits"].append({"t": float(t), "cls": "snare", "vel": float(v)})
                if "bass" in els:
                    # offbeat-8th bass + root on beat: classic pattern, root in octave 2 (MIDI 33..44)
                    for s, deg in [(0, 0), (2, 0)] if bt % 2 == 0 else [(2, 7 if q != "5" else 0)]:
                        if bt == 0 and s == 0:
                            continue  # leave room for kick on the downbeat
                        m = 33 + ((root - 9) % 12) + deg
                        t0 = step_time(bi, s)
                        ln = spb * 0.45
                        n = int(ln * SR)
                        f = 440 * 2 ** ((m - 69) / 12)
                        if spec.acid:
                            sig = _saw(f, n)
                            sig = _onepole_lp_sweep(sig, 300 + 2500 * _env_exp(n, 0.08), q=6.0)
                        else:
                            sig = 0.6 * _saw(f, n) + 0.6 * np.sin(2 * np.pi * f * np.arange(n) / SR)
                            sig = _onepole_lp_sweep(sig, 1800.0)
                        sig = np.tanh(spec.bass_drive * sig) / np.tanh(spec.bass_drive)
                        sig *= np.minimum(1, np.arange(n) / (0.003 * SR)) * np.minimum(1, (n - np.arange(n)) / (0.01 * SR))
                        _place(bassbuf, t0, sig * 0.45)
                        truth["bass_notes"].append({"start": float(t0), "end": float(t0 + ln), "midi": int(m)})
                if "arp" in els:
                    pat = [tones[i % len(tones)] + 12 * (i // len(tones)) for i in range(4)]
                    for s in range(4):
                        m = 69 + ((root - 9) % 12) + pat[(bt * 4 + s) % 4]
                        if m > 84:
                            m -= 12
                        t0 = step_time(bi, s)
                        ln = spb / 4 * spec.arp_gate
                        n = int(ln * SR)
                        f = 440 * 2 ** ((m - 69) / 12)
                        sig = np.sign(np.sin(2 * np.pi * f * np.arange(n) / SR)) * 0.5 + 0.5 * _saw(f, n)
                        sig = _onepole_lp_sweep(sig, 4000.0) * _env_exp(n, ln * 0.7)
                        sig *= np.minimum(1, np.arange(n) / (0.002 * SR)) * np.minimum(1, (n - np.arange(n)) / (0.004 * SR))
                        _place(music, t0, sig * 0.12, pan=0.1)
                        truth["lead_notes"].append({"start": float(t0), "end": float(t0 + ln), "midi": int(m)})
            if "pad" in els:
                t0, t1 = beats[b * 4], beats[b * 4 + 4]
                n = int((t1 - t0) * SR)
                pad = np.zeros((2, n))
                for tone in tones:
                    f = 440 * 2 ** ((57 + ((root - 9) % 12) + tone - 69) / 12)
                    for k, det in enumerate((-1, 0, 1)):
                        ff = f * 2 ** (det * spec.pad_detune_cents / 1200)
                        ph = rng.random()
                        sig = _saw(ff, n, ph)
                        pad[k % 2] += sig * (0.6 if det else 0.8)
                        pad[(k + 1) % 2] += sig * 0.4
                fade = np.minimum(1, np.arange(n) / (0.05 * SR)) * np.minimum(1, (n - np.arange(n)) / (0.05 * SR))
                pad = sps.sosfilt(sps.butter(2, 2500, "lowpass", fs=SR, output="sos"), pad, axis=1) * fade
                i = int(t0 * SR)
                music[:, i:i + n] += pad[:, : N - i] * 0.03
            if "riser" in els:
                t0 = beats[b * 4]
                n = int((beats[b * 4 + 4] - t0) * SR)
                frac0 = (b - bar) / n_bars
                noise = rng.standard_normal(n)
                cut = 400 * 2 ** ((frac0 + np.arange(n) / n / n_bars) * 5)
                sig = _onepole_lp_sweep(noise, cut) * (0.02 + 0.08 * (frac0 + np.arange(n) / n / n_bars))
                _place(music, t0, sig)
        bar += n_bars
    truth["beats"].append(float(beats[bar * 4]))

    # sidechain gain: -depth dB at kick, exponential recovery
    gain = np.ones(N)
    rel = spec.sidechain_release_ms / 1000
    for kt in kick_times:
        i = int(kt * SR)
        n = min(N - i, int(rel * 4 * SR))
        if n <= 0:
            continue
        duck = 1 - (1 - 10 ** (-spec.sidechain_db / 20)) * np.exp(-np.arange(n) / (rel / 3 * SR))
        att = np.minimum(1, np.arange(n) / (0.004 * SR))  # 4 ms attack into the duck
        duck = 1 - (1 - duck) * att
        gain[i:i + n] = np.minimum(gain[i:i + n], duck)
    truth["sidechain"] = {"depth_db": spec.sidechain_db, "release_ms": spec.sidechain_release_ms}
    mix = drums + (music + bassbuf) * gain
    peak = np.abs(mix).max()
    mix = mix / peak * 0.89
    truth["stems"] = {"drums": drums / peak * 0.89, "bass": bassbuf * gain / peak * 0.89,
                      "other": music * gain / peak * 0.89}
    truth["hits"].sort(key=lambda h: h["t"])
    truth["duration"] = N / SR
    return mix.astype(np.float32), truth


def save(path: str, spec: SynthSpec | None = None) -> dict:
    from .dsp import write_wav

    mix, truth = render(spec or SynthSpec())
    write_wav(path, mix, SR, subtype="PCM_24")
    stems = truth.pop("stems")
    with open(path.rsplit(".", 1)[0] + ".truth.json", "w") as f:
        json.dump(truth, f, indent=1)
    truth["stems"] = stems
    return truth


if __name__ == "__main__":
    save(sys.argv[1] if len(sys.argv) > 1 else "synthetic.wav")
