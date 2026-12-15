"""Genre preset detection: transparent rules over tempo, kick pattern, backbeat, spectrum and
harmonic activity. Produces a preset name + confidence; the user can override it in the UI.
This is a heuristic, not a classifier: it only chooses analysis settings."""
from __future__ import annotations

import numpy as np

from ..core import Module, register
from ..dsp import spectral_flux, to_mono
from ..presets import PRESETS


def gauss(x, mu, sd):
    return float(np.exp(-0.5 * ((x - mu) / sd) ** 2))


@register
class Genre(Module):
    name = "genre"
    title = "Genre preset"
    deps = ("preprocess", "tempo")
    uses_preset = False
    version = "2"

    def run(self, ctx):
        import librosa

        T = ctx.dep("tempo")
        x, sr = ctx.load_audio("preprocess", "mix.wav")
        mono = to_mono(x)
        bpm = T["bpm"]
        beats = np.array(T["beats"])
        lo, hi = T["tracked_beat_range"]
        tb = beats[lo:hi]
        # four-on-the-floor: low-band onset strength on beats vs on off-beat 8ths
        lf, fr = spectral_flux(mono, sr, hop=sr // 200, n_fft=2048, fmin=30, fmax=130)
        at = lambda ts: np.array([lf[max(0, int(t * fr) - 2):int(t * fr) + 3].max() if int(t * fr) < len(lf) else 0 for t in ts])  # noqa: E731
        on = at(tb)
        off = at((tb[:-1] + tb[1:]) / 2)
        four = float(np.mean(on > 0.35 * np.percentile(on, 90)))  # fraction of beats with a kick-like onset
        offbeat_kick = float(np.median(off) / (np.median(on) + 1e-9))
        # spectrum / harmonic activity
        S = np.abs(librosa.stft(mono[:: 2], n_fft=2048, hop_length=1024)) ** 2
        f = np.fft.rfftfreq(2048, 2 / sr)
        tot = S.sum() + 1e-12
        sub = float(S[(f >= 20) & (f < 60)].sum() / tot)
        low = float(S[(f >= 60) & (f < 250)].sum() / tot)
        flat = float(np.median(librosa.feature.spectral_flatness(S=np.sqrt(S[(f > 500) & (f < 6000)]))))
        chroma = librosa.feature.chroma_stft(S=S, sr=sr // 2)
        chroma_var = float(np.mean(np.std(chroma, axis=1)))
        back = T.get("backbeat", "")
        half_feel = "half-time" in back
        b24 = "2 & 4" in back

        s = {}
        s["techno"] = gauss(bpm, 132, 6) * (0.4 + four) * (1.2 - min(chroma_var * 3, 0.6))
        s["house"] = gauss(bpm, 123, 4) * (0.4 + four) * (1.0 + 0.3 * b24)
        s["electro"] = gauss(bpm, 127, 7) * (0.5 + four) * (0.7 + 4 * flat)
        s["trance"] = gauss(bpm, 138, 4) * (0.4 + four) * (0.6 + chroma_var * 3)
        s["acid"] = 0.5 * gauss(bpm, 130, 8) * (0.4 + four)
        s["dubstep"] = (gauss(bpm, 140, 4) * (0.3 + 1.5 * half_feel) + gauss(bpm, 70, 3) * 0.8) * (0.5 + 8 * sub)
        s["dnb"] = max(gauss(bpm, 172, 6), gauss(bpm * 2, 172, 6) * 0.8) * (1.2 - four * 0.5)
        s["synthwave"] = gauss(bpm, 100, 12) * (0.5 + b24) * (0.6 + chroma_var * 3)
        s["breaks"] = gauss(bpm, 130, 8) * (1.3 - four) * (0.5 + offbeat_kick)
        s["generic"] = 0.15
        tot_s = sum(s.values())
        ranked = sorted(s.items(), key=lambda kv: -kv[1])
        best, bv = ranked[0]
        conf = bv / tot_s
        feel = None
        if best == "dubstep" and bpm > 120:
            feel = f"half-time: {bpm / 2:.1f} BPM felt over a {bpm:.1f} BPM grid"
        elif best == "dnb" and bpm < 100:
            feel = f"double-time: tracked {bpm:.1f}, genre convention {bpm * 2:.1f} BPM"
        return {"preset": best, "label": PRESETS[best]["label"], "confidence": conf,
                "scores": {k: v / tot_s for k, v in ranked}, "feel": feel,
                "features": {"bpm": bpm, "four_on_floor": four, "offbeat_kick_ratio": offbeat_kick, "sub_share": sub,
                             "low_share": low, "mid_flatness": flat, "chroma_variability": chroma_var, "backbeat": back},
                "note": "Rule-based preset choice (tempo, kick pattern, backbeat, spectrum). Override it if wrong."}
