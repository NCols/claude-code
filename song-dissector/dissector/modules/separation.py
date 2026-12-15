"""Source separation.

method "demucs" (default when installed): Demucs htdemucs_ft (drums / bass / other / vocals), then
DSP refinement: bass -> sub (< preset sub_cutoff) + mid-bass via a zero-phase crossover.
method "dsp" (no ML): HPSS (median filtering) -> percussive = drums; harmonic content split by
crossover into bass (< bass_split Hz) and other; REPET-SIM-style soft mask removes repeating
background from 'other' into 'pads' when enabled.
The lead/pads split of 'other' is done in the `lead` module (needs the pitch track).
"""
from __future__ import annotations

import numpy as np

from ..core import Module, register
from ..dsp import EPS, crossover, write_wav
from ..ml import MLUnavailable, demucs_separate, torch_device

STEM_COLORS = {"drums": "#ff5d5d", "bass": "#3ecf8e", "sub": "#2a9d6f", "midbass": "#7ee0b5", "other": "#48b0ff",
               "vocals": "#c77dff", "pads": "#8fa8ff"}


def hpss_split(x: np.ndarray, sr: int, bass_split: float = 180.0):
    import librosa

    outs = {"drums": [], "harm": []}
    for ch in x:
        D = librosa.stft(ch, n_fft=4096, hop_length=1024)
        H, P = librosa.decompose.hpss(D, kernel_size=(31, 31), margin=(1.0, 2.0))
        R = D - H - P
        # residual: transient-ish noise goes to drums, the rest to harmonic
        outs["drums"].append(librosa.istft(P + 0.5 * R, hop_length=1024, length=len(ch)))
        outs["harm"].append(librosa.istft(H + 0.5 * R, hop_length=1024, length=len(ch)))
    drums = np.array(outs["drums"], dtype=np.float32)
    harm = np.array(outs["harm"], dtype=np.float32)
    bass, other = crossover(harm, bass_split, sr)
    return {"drums": drums, "bass": bass, "other": other}


@register
class Separation(Module):
    name = "separation"
    title = "Stem separation"
    deps = ("preprocess",)
    version = "2"

    def default_params(self, preset):
        cuda = torch_device() == "cuda"
        return {"method": "auto", "model": "htdemucs_ft", "shifts": 2 if cuda else 1, "overlap": 0.25,
                "sub_cutoff": float(preset.get("sub_cutoff", 60.0)), "dsp_bass_split": 180.0}

    def run(self, ctx):
        p = ctx.params
        x, sr = ctx.load_audio("preprocess", "mix.wav")
        method = p["method"]
        stems = None
        note = None
        if method in ("auto", "demucs"):
            try:
                ctx.progress(0.02, f"Demucs {p['model']} ({torch_device()})")
                st = demucs_separate(x, sr, p["model"], shifts=p["shifts"], overlap=p["overlap"], progress=ctx.progress)
                stems = {"drums": st["drums"], "bass": st["bass"], "other": st["other"], "vocals": st.get("vocals")}
                method = "demucs"
            except MLUnavailable as e:
                if method == "demucs":
                    raise
                note = f"Demucs unavailable ({e}); used classical HPSS."
        if stems is None:
            ctx.progress(0.1, "HPSS")
            stems = hpss_split(x, sr, p["dsp_bass_split"])
            method = "dsp"
        ctx.progress(0.85, "refining & writing stems")
        sub, mid = crossover(stems["bass"], p["sub_cutoff"], sr)
        stems["sub"], stems["midbass"] = sub, mid
        mix_e = float((x ** 2).sum()) + EPS
        out, energies = [], {}
        desc = {"drums": "all percussion", "bass": "bass (full)", "sub": f"bass below {p['sub_cutoff']:.0f} Hz",
                "midbass": f"bass above {p['sub_cutoff']:.0f} Hz", "other": "synths, leads, pads, FX",
                "vocals": "vocals / vocal chops / anything voice-like"}
        for name in ["drums", "bass", "sub", "midbass", "other", "vocals"]:
            y = stems.get(name)
            if y is None:
                continue
            e = float((y ** 2).sum()) / mix_e
            energies[name] = e
            if name == "vocals" and e < 0.002:
                continue  # effectively silent: don't clutter the mixer
            write_wav(ctx.out_dir / f"{name}.wav", y, sr)
            out.append({"name": name, "file": f"{name}.wav", "color": STEM_COLORS.get(name), "desc": desc.get(name, ""),
                        "energy_pct": 100 * e})
        recon = stems["drums"] + stems["bass"] + stems["other"] + (stems["vocals"] if stems.get("vocals") is not None else 0)
        resid = float(((x - recon) ** 2).sum()) / mix_e
        return {"method": method, "model": p["model"] if method == "demucs" else None, "stems": out,
                "energy_share": energies, "residual_db": 10 * np.log10(resid + 1e-12),
                "notes": [n for n in [note, "Stems are ML estimates: expect some bleed between drums/bass/other, "
                          "especially on distorted synths with noisy attacks." if method == "demucs" else
                          "Classical separation: drums leak into 'other' and the kick's body into 'bass'."] if n]}
