"""Shared DSP utilities (numpy/scipy/librosa only)."""
from __future__ import annotations

import subprocess

import numpy as np
import scipy.signal as sps

from .paths import ffmpeg_exe

EPS = 1e-10


# ----------------------------------------------------------------------------- I/O

def decode(path, sr: int = 44100, channels: int = 2) -> np.ndarray:
    """Decode any audio file with ffmpeg to float32 (channels, samples). No clipping: float output."""
    cmd = [ffmpeg_exe(), "-v", "error", "-nostdin", "-i", str(path), "-vn", "-ac", str(channels),
           "-ar", str(sr), "-f", "f32le", "-acodec", "pcm_f32le", "-"]
    out = subprocess.run(cmd, capture_output=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {out.stderr.decode(errors='replace')[:500]}")
    x = np.frombuffer(out.stdout, dtype=np.float32)
    return x.reshape(-1, channels).T.copy()


def write_wav(path, x: np.ndarray, sr: int, subtype: str = "PCM_24") -> None:
    import soundfile as sf

    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = x.T
    if subtype.startswith("PCM"):
        x = np.clip(x, -1.0, 1.0)
    sf.write(str(path), x, sr, subtype=subtype)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    import soxr

    if x.ndim == 1:
        return soxr.resample(x, sr_in, sr_out, quality="HQ").astype(np.float32)
    return soxr.resample(x.T, sr_in, sr_out, quality="HQ").T.astype(np.float32)


def to_mono(x: np.ndarray) -> np.ndarray:
    return x.mean(0) if x.ndim == 2 else x


def mid_side(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if x.ndim == 1 or x.shape[0] == 1:
        m = to_mono(x)
        return m, np.zeros_like(m)
    return 0.5 * (x[0] + x[1]), 0.5 * (x[0] - x[1])


# ----------------------------------------------------------------------------- filters

def butter_sos(kind: str, freq, sr: int, order: int = 4):
    return sps.butter(order, freq, btype=kind, fs=sr, output="sos")


def lowpass(x, f, sr, order=4):
    return sps.sosfiltfilt(butter_sos("lowpass", f, sr, order), x, axis=-1).astype(np.float32)


def highpass(x, f, sr, order=4):
    return sps.sosfiltfilt(butter_sos("highpass", f, sr, order), x, axis=-1).astype(np.float32)


def bandpass(x, lo, hi, sr, order=4):
    return sps.sosfiltfilt(butter_sos("bandpass", [lo, hi], sr, order), x, axis=-1).astype(np.float32)


def crossover(x, f, sr, order=4):
    """Zero-phase Linkwitz-Riley-ish split: (low, high) with low + high == x exactly."""
    lo = lowpass(x, f, sr, order)
    return lo, (x - lo).astype(np.float32)


# ----------------------------------------------------------------------------- envelopes & levels

def db(x, floor=-120.0):
    return np.maximum(20 * np.log10(np.abs(x) + EPS), floor)


def pow_db(p, floor=-120.0):
    return np.maximum(10 * np.log10(np.asarray(p) + EPS), floor)


def rms_frames(x: np.ndarray, frame: int, hop: int) -> np.ndarray:
    x = to_mono(x)
    if len(x) < frame:
        x = np.pad(x, (0, frame - len(x)))
    n = 1 + (len(x) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    return np.sqrt(np.mean(x[idx] ** 2, axis=1) + EPS)


def envelope(x: np.ndarray, sr: int, hop: int = 256, smooth_ms: float = 5.0) -> tuple[np.ndarray, float]:
    """RMS envelope at sr/hop frames per second. Returns (env, frame_rate)."""
    env = rms_frames(x, hop * 2, hop)
    fr = sr / hop
    k = max(1, int(round(smooth_ms / 1000 * fr)))
    if k > 1:
        env = np.convolve(env, np.ones(k) / k, mode="same")
    return env, fr


# ----------------------------------------------------------------------------- onsets

def spectral_flux(x: np.ndarray, sr: int, hop: int = 256, n_fft: int = 1024, fmin=0, fmax=None,
                  log_comp: float = 100.0) -> tuple[np.ndarray, float]:
    """Log-compressed, band-limited spectral flux novelty. Returns (novelty, frame_rate)."""
    import librosa

    S = np.abs(librosa.stft(to_mono(x), n_fft=n_fft, hop_length=hop, center=True))
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    band = (f >= fmin) & (f <= (fmax or sr / 2))
    S = np.log1p(log_comp * S[band])
    flux = np.maximum(0, np.diff(S, axis=1, prepend=S[:, :1])).sum(0)
    return flux.astype(np.float32), sr / hop


def pick_peaks(nov: np.ndarray, fr: float, delta: float = 0.07, wait_s: float = 0.03,
               avg_s: float = 0.1, max_s: float = 0.03, abs_thresh: float = 0.0) -> np.ndarray:
    """Adaptive-threshold peak picking (Böck-style). nov is normalised internally. Returns frame idx."""
    if nov.size == 0 or nov.max() <= 0:
        return np.zeros(0, dtype=int)
    n = nov / (np.percentile(nov, 99.5) + EPS)
    w_max = max(1, int(max_s * fr))
    w_avg = max(1, int(avg_s * fr))
    loc_max = sps.order_filter(np.pad(n, w_max), np.ones(2 * w_max + 1), 2 * w_max)[w_max:-w_max]
    mean = np.convolve(n, np.ones(2 * w_avg + 1) / (2 * w_avg + 1), mode="same")
    cand = np.where((n == loc_max) & (n >= mean + delta) & (n > abs_thresh))[0]
    wait = max(1, int(wait_s * fr))
    out, last = [], -10 ** 9
    for c in cand:
        if c - last >= wait:
            out.append(c)
            last = c
    return np.asarray(out, dtype=int)


def refine_onset_times(x: np.ndarray, sr: int, times: np.ndarray, search_ms: float = 20.0,
                       frac: float = 0.2) -> np.ndarray:
    """Snap coarse onset times to the attack: the last crossing of bg + frac*(peak-bg) before the
    local envelope peak (0.5 ms resolution). Use a *causal* or unfiltered signal - zero-phase
    filters smear energy before the attack."""
    x = to_mono(x)
    hop = max(1, sr // 2000)
    e2 = np.convolve(x ** 2, np.ones(hop) / hop, mode="full")[: len(x)]  # causal 0.5 ms power
    env = np.sqrt(e2[::hop] + EPS)
    fr = sr / hop
    w = int(search_ms / 1000 * fr)
    out = []
    for t in np.asarray(times, dtype=float):
        c = int(round(t * fr))
        a, b = max(0, c - w), min(len(env), c + w + 1)
        if b - a < 3:
            out.append(t)
            continue
        seg = env[a:b]
        # first sample reaching half the window maximum = first strong attack (not a later, louder event)
        pk = a + int(np.argmax(seg >= 0.5 * seg.max()))
        while pk + 1 < b and env[pk + 1] > env[pk]:
            pk += 1
        pre = env[max(0, pk - 2 * w):pk + 1]
        bg = float(pre.min())
        thr = bg + frac * (env[pk] - bg)
        i = pk
        while i > max(0, pk - 2 * w) and env[i] > thr:
            i -= 1
        # linear interpolation between i and i+1
        e0, e1 = env[i], env[min(i + 1, len(env) - 1)]
        sub = (thr - e0) / (e1 - e0) if e1 > e0 else 0.0
        out.append((i + float(np.clip(sub, 0, 1))) / fr - 0.5 * hop / sr)
    return np.asarray(out)


def causal_lowpass(x, f, sr, order=2):
    return sps.sosfilt(butter_sos("lowpass", f, sr, order), x, axis=-1).astype(np.float32)


# ----------------------------------------------------------------------------- grids / beats

def interp_grid(beats: np.ndarray, subdiv: int) -> np.ndarray:
    """Subdivide a beat sequence (seconds) linearly between beats; extrapolates the last beat."""
    beats = np.asarray(beats, dtype=float)
    if len(beats) < 2:
        return beats
    ext = np.append(beats, beats[-1] + (beats[-1] - beats[-2]))
    pts = [ext[i] + (ext[i + 1] - ext[i]) * k / subdiv for i in range(len(beats)) for k in range(subdiv)]
    return np.asarray(pts)


def nearest(grid: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Index of nearest grid point and signed offset (t - grid) in seconds."""
    idx = np.clip(np.searchsorted(grid, t), 1, len(grid) - 1)
    left, right = grid[idx - 1], grid[idx]
    idx = idx - ((t - left) < (right - t))
    return idx, t - grid[idx]


def beat_sync(feat: np.ndarray, fr: float, bounds: np.ndarray, agg=np.mean) -> np.ndarray:
    """Aggregate frame features (d, n) between successive boundary times."""
    fidx = np.clip((np.asarray(bounds) * fr).astype(int), 0, feat.shape[1])
    out = []
    for a, b in zip(fidx[:-1], fidx[1:]):
        out.append(agg(feat[:, a:max(b, a + 1)], axis=1) if b > a else feat[:, min(a, feat.shape[1] - 1)])
    return np.stack(out, axis=1) if out else np.zeros((feat.shape[0], 0))


# ----------------------------------------------------------------------------- music helpers

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]


def hz_to_midi(f):
    f = np.asarray(f, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 69 + 12 * np.log2(f / 440.0)


def midi_to_hz(m):
    return 440.0 * 2 ** ((np.asarray(m, dtype=float) - 69) / 12)


def midi_name(m: float) -> str:
    m = int(round(m))
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def smooth(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return x
    return np.convolve(x, np.ones(n) / n, mode="same")


def autocorr(x: np.ndarray) -> np.ndarray:
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(np.abs(f) ** 2)[:n]
    return ac / (ac[0] + EPS)


def note_div_name(beats_per_cycle: float) -> tuple[str, float]:
    """Map a period in beats to the nearest musical division name, with relative error."""
    divs = {
        "4 bars": 16, "2 bars": 8, "1 bar": 4, "1/2": 2, "1/2T": 4 / 3, "1/4": 1, "1/4D": 1.5,
        "1/4T": 2 / 3, "1/8": 0.5, "1/8D": 0.75, "1/8T": 1 / 3, "1/16": 0.25, "1/16T": 1 / 6, "1/32": 0.125,
    }
    best = min(divs.items(), key=lambda kv: abs(np.log(beats_per_cycle / kv[1])))
    return best[0], float(beats_per_cycle / best[1] - 1)
