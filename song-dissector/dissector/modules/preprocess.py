"""Preprocess: decode (ffmpeg, float - never clips), resample, mid/side, codec-artifact detection,
loudness-normalisation gain, waveform peaks and a log-frequency spectrogram for the UI."""
from __future__ import annotations

import json
import subprocess

import numpy as np

from ..core import Module, register
from ..dsp import EPS, decode, mid_side, write_wav
from ..paths import ffprobe_exe


def probe(path) -> dict:
    try:
        out = subprocess.run([ffprobe_exe(), "-v", "error", "-show_entries",
                              "format=bit_rate,format_name,duration:stream=codec_name,sample_rate,channels,bit_rate",
                              "-of", "json", str(path)], capture_output=True, check=True)
        d = json.loads(out.stdout)
        st = (d.get("streams") or [{}])[0]
        fm = d.get("format", {})
        return {"codec": st.get("codec_name"), "sample_rate": int(st.get("sample_rate", 0) or 0),
                "channels": int(st.get("channels", 0) or 0),
                "bit_rate": int(st.get("bit_rate") or fm.get("bit_rate") or 0), "format": fm.get("format_name")}
    except Exception as e:  # probing is informative only
        return {"error": str(e)}


LOSSY = {"mp3", "aac", "vorbis", "opus", "wmav2", "ac3", "mp2"}


def detect_lowpass(mono: np.ndarray, sr: int) -> dict:
    """Find the encoder's brick-wall lowpass: highest frequency where the long-term spectrum is still
    within 30 dB of the 2-8 kHz level, followed by a >25 dB cliff."""
    n = 8192
    m = mono[: len(mono) // n * n].reshape(-1, n)
    if len(m) == 0:
        return {"cutoff_hz": sr / 2, "is_brickwall": False}
    # use loudest frames only (avoid silence)
    e = (m ** 2).mean(1)
    m = m[e >= np.percentile(e, 50)]
    P = (np.abs(np.fft.rfft(m * np.hanning(n), axis=1)) ** 2).mean(0)
    f = np.fft.rfftfreq(n, 1 / sr)
    dbs = 10 * np.log10(P + EPS)
    dbs = np.convolve(dbs, np.ones(9) / 9, mode="same")
    ref = np.median(dbs[(f > 2000) & (f < 8000)])
    above = np.where((dbs > ref - 45) & (f > 5000))[0]
    cutoff = float(f[above.max()]) if len(above) else sr / 2
    i = np.searchsorted(f, cutoff)
    j = np.searchsorted(f, min(cutoff + 1000, sr / 2 - 1))
    cliff = float(dbs[max(0, i - 5)] - dbs[min(len(dbs) - 1, j)])
    return {"cutoff_hz": round(cutoff, -1), "cliff_db": round(cliff, 1), "is_brickwall": cliff > 25 and cutoff < sr / 2 * 0.95}


def log_spectrogram(mono: np.ndarray, sr: int, fps: float = 50.0, bins: int = 256, fmin=25.0, fmax=None):
    """Log-frequency magnitude spectrogram (dB, uint8-quantised) for display."""
    import librosa

    hop = int(round(sr / fps))
    n_fft = 4096
    S = np.abs(librosa.stft(mono, n_fft=n_fft, hop_length=hop, center=True)) ** 2
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    fmax = fmax or sr / 2
    edges = np.geomspace(fmin, fmax, bins + 1)
    # triangular-ish pooling: mean power of FFT bins in each log band (interpolate for low bands)
    out = np.zeros((bins, S.shape[1]), dtype=np.float32)
    for b in range(bins):
        lo, hi = np.searchsorted(f, edges[b]), np.searchsorted(f, edges[b + 1])
        if hi > lo:
            out[b] = S[lo:hi].mean(0)
        else:
            k = min(lo, len(f) - 1)
            out[b] = S[k]
    dbs = 10 * np.log10(out + 1e-12)
    top = np.percentile(dbs, 99.9)
    q = np.clip((dbs - (top - 80)) / 80 * 255, 0, 255).astype(np.uint8)
    return q, edges, sr / hop


@register
class Preprocess(Module):
    name = "preprocess"
    title = "Decode & preprocess"
    version = "3"
    uses_preset = False

    def default_params(self, preset):
        return {"sr": 44100, "target_lufs": -14.0}

    def run(self, ctx):
        p = ctx.params
        sr = p["sr"]
        src = ctx.track.source_path
        ctx.progress(0.05, "decoding")
        info = probe(src)
        x = decode(src, sr=sr, channels=2)
        if x.shape[1] < sr:
            raise RuntimeError("audio shorter than 1 second")
        write_wav(ctx.out_dir / "mix.wav", x, sr, subtype="FLOAT")
        ctx.progress(0.35, "levels")
        mid, side = mid_side(x)
        peak = float(np.abs(x).max())
        clipped = int((np.abs(x) >= 0.999).sum())
        over = int((np.abs(x) > 1.0).sum())
        rms = float(np.sqrt((mid ** 2).mean()))
        side_ratio = float(np.sqrt((side ** 2).mean() / ((mid ** 2).mean() + EPS)))
        corr = float(np.corrcoef(x[0], x[1])[0, 1]) if x[0].std() > 0 and x[1].std() > 0 else 1.0
        try:
            import pyloudnorm as pyln

            lufs = float(pyln.Meter(sr).integrated_loudness(x.T.astype(np.float64)))
        except Exception:
            lufs = float(20 * np.log10(rms + EPS) - 0.7)
        lp = detect_lowpass(mid, sr)
        lossy = (info.get("codec") or "") in LOSSY
        ctx.progress(0.55, "waveform peaks")
        # waveform peaks @ 100 px/s (min/max of mid) for the UI
        hop = sr // 100
        n = len(mid) // hop
        mm = mid[: n * hop].reshape(n, hop)
        peaks = np.stack([mm.min(1), mm.max(1)], 1)
        rms100 = np.sqrt((mm ** 2).mean(1))
        np.save(ctx.out_dir / "peaks.npy", peaks.astype(np.float32))
        (ctx.out_dir / "peaks.json").write_text(json.dumps({
            "rate": 100, "min": np.round(peaks[:, 0], 3).tolist(), "max": np.round(peaks[:, 1], 3).tolist(),
            "rms": np.round(rms100, 3).tolist()}))
        ctx.progress(0.7, "spectrogram")
        q, edges, fps = log_spectrogram(mid, sr, fmax=min(sr / 2, 20000))
        (ctx.out_dir / "spec.bin").write_bytes(np.ascontiguousarray(q[::-1]).tobytes())  # row 0 = top
        return {
            "sr": sr, "duration": x.shape[1] / sr, "channels_in": info.get("channels"), "source": info,
            "lossy": lossy, "lowpass": lp,
            "analysis_fmax": float(min(lp["cutoff_hz"] if lp["is_brickwall"] else sr / 2, sr / 2)),
            "peak": peak, "peak_dbfs": 20 * np.log10(peak + EPS), "samples_over_0dbfs": over,
            "samples_at_full_scale": clipped, "rms_dbfs": 20 * np.log10(rms + EPS), "lufs_integrated": lufs,
            "norm_gain_db": p["target_lufs"] - lufs if np.isfinite(lufs) else 0.0,
            "side_mid_ratio": side_ratio, "lr_correlation": corr,
            "spectrogram": {"file": "spec.bin", "bins": int(q.shape[0]), "frames": int(q.shape[1]), "fps": fps,
                            "fmin": float(edges[0]), "fmax": float(edges[-1]), "db_range": 80},
            "notes": [n for n in [
                f"Lossy source ({info.get('codec')}): content above {lp['cutoff_hz'] / 1000:.1f} kHz was removed by "
                "the encoder; high-band features are measured only below that line." if lossy and lp["is_brickwall"] else None,
                f"Decoded signal exceeds 0 dBFS ({20 * np.log10(peak + EPS):+.1f} dB peak): inter-sample overs from a "
                "hard-limited master. Decoded as float, so no extra clipping is introduced." if peak > 1.0 else None,
            ] if n],
        }
