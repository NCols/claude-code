"""Bass: sub vs mid-bass, transcription (torchcrepe/pYIN + octave fix + note segmentation), MIDI,
wobble / LFO rate with tempo sync, distortion flag and low-confidence regions."""
from __future__ import annotations

import numpy as np

from ..core import Module, ModuleSkipped, register
from ..drumdetect import candidates
from ..dsp import EPS, note_div_name, rms_frames
from ..midi import write_midi
from ..pitch import f0_for_ui, low_conf_regions, octave_fix, quantize_notes_to_scale, segment_notes, track_f0


def lfo_segments(y, sr, bpm, notes, min_beats=1.0, target="amplitude"):
    """Modulation inside sustained notes: periodic movement of loudness (amp) or brightness (filter)."""
    import librosa

    hop = sr // 200  # 200 fps
    if target == "amplitude":
        feat = 20 * np.log10(rms_frames(y, hop * 2, hop) + EPS)
    else:
        S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
        f = np.fft.rfftfreq(2048, 1 / sr)
        feat = np.log2((S * f[:, None]).sum(0) / (S.sum(0) + EPS) + 1)
    fps = sr / hop
    beat_s = 60.0 / bpm
    segs = []
    for nt in notes:
        dur = nt["e"] - nt["s"]
        if dur < min_beats * beat_s or dur < 0.3:
            continue
        a, b = int((nt["s"] + 0.03) * fps), int(nt["e"] * fps)
        x = feat[a:b]
        if len(x) < 40:
            continue
        x = x - np.polyval(np.polyfit(np.arange(len(x)), x, 1), np.arange(len(x)))
        n = 4096
        X = np.abs(np.fft.rfft(x * np.hanning(len(x)), n))
        fr = np.fft.rfftfreq(n, 1 / fps)
        band = (fr >= 0.7) & (fr <= 20)
        if not band.any():
            continue
        k = int(np.argmax(X * band))
        prom = X[k] / (np.median(X[band]) + EPS)
        depth = float(np.percentile(x, 95) - np.percentile(x, 5))
        if prom < 6 or (target == "amplitude" and depth < 3) or (target != "amplitude" and depth < 0.25):
            continue
        rate = float(fr[k])
        div, err = note_div_name(1.0 / (rate * beat_s))
        if abs(err) > 0.08:
            continue  # not tempo-locked: more likely note-rate filter envelopes than an LFO
        segs.append({"s": nt["s"], "e": nt["e"], "rate_hz": rate, "division": div, "sync_error_pct": err * 100,
                     "depth_db" if target == "amplitude" else "depth_oct": depth, "target": target, "prominence": float(prom)})
    # merge consecutive segments with the same division
    merged = []
    for s in segs:
        if merged and merged[-1]["division"] == s["division"] and s["s"] - merged[-1]["e"] < beat_s * 2:
            merged[-1]["e"] = s["e"]
        else:
            merged.append(dict(s))
    for m in merged:
        m.setdefault("depth_db", m.get("depth_oct", 0) * 12)
    return merged


@register
class Bass(Module):
    name = "bass"
    title = "Bass"
    deps = ("separation", "tempo")
    optional_deps = ("harmony",)
    version = "4"

    def default_params(self, preset):
        return {"fmin": 28.0, "fmax": float(preset.get("bass_fmax", 400.0)), "conf_thr": 0.45, "method": "auto",
                "sub_cutoff": float(preset.get("sub_cutoff", 60.0))}

    def run(self, ctx):
        p = ctx.params
        T = ctx.dep("tempo")
        y, sr = ctx.load_audio("separation", "bass.wav", mono=True)
        if np.sqrt(np.mean(y ** 2)) < 1e-4:
            raise ModuleSkipped("bass stem is silent")
        ctx.progress(0.05, "pitch tracking")
        t, f0, conf, e, used = track_f0(y, sr, p["fmin"], p["fmax"], method=p["method"])
        ctx.progress(0.55, "octave check & notes")
        f0, nfix = octave_fix(y, sr, t, f0, p["fmin"])
        on, _, _ = candidates(y, sr, (30, 600), delta=0.08, min_rise_db=4.0, gate_db=30.0, wait_s=0.06)
        notes = segment_notes(t, f0, conf, e, onsets=on, conf_thr=p["conf_thr"])
        H = ctx.dep_results.get("harmony")
        tonic = H["key"]["tonic_pc"] if H else None
        from .harmony import MODES

        scale = MODES.get(H["key"]["mode"]) if H else None
        ints = quantize_notes_to_scale(notes, tonic, scale)
        for x, m in zip(notes, ints):
            x["pitch"] = m
        regions = low_conf_regions(t, f0, conf, e, conf_thr=p["conf_thr"])
        # sub vs mid
        try:
            sub, _ = ctx.load_audio("separation", "sub.wav", mono=True)
            sub_share = float((sub ** 2).sum() / ((y ** 2).sum() + EPS))
        except Exception:
            sub_share = None
        # wobble / LFO (filter + amplitude) inside sustained notes
        ctx.progress(0.75, "LFO / wobble")
        bpm = T["bpm"]
        lfo = lfo_segments(y, sr, bpm, notes, target="filter") + lfo_segments(y, sr, bpm, notes, target="amplitude")
        lfo.sort(key=lambda s: s["s"])
        # rhythm description
        nb = len(T["bars"]) or 1
        grid = np.array(T["grid16"])
        steps = [int(np.argmin(np.abs(grid - x["s"]))) % 4 for x in notes]
        off = float(np.mean([s != 0 for s in steps])) if steps else 0
        durs16 = [round((x["e"] - x["s"]) / (60 / bpm / 4)) for x in notes]
        common = int(np.bincount([d for d in durs16 if d > 0] or [1]).argmax())
        rhythm = f"mostly {common}/16-long notes, {off * 100:.0f}% start off the beat"
        # distortion: spectral flatness of the mid-bass region (harmonic density)
        import librosa

        S = np.abs(librosa.stft(y[:: 2], n_fft=2048, hop_length=1024))
        f = np.fft.rfftfreq(2048, 2 / sr)
        hd = S[(f > 300) & (f < 3000)].sum() / (S[(f > 30) & (f < 300)].sum() + EPS)
        dist = "clean / sine-like" if hd < 0.05 else "warm / saturated" if hd < 0.25 else "heavily distorted (dense upper harmonics)"
        # MIDI
        mnotes = [(x["s"], x["e"], x["pitch"], int(30 + 97 * x["v"])) for x in notes]
        write_midi(ctx.out_dir / "bass.mid", T["beats"], [{"name": "Bass", "channel": 1, "program": 38, "notes": mnotes}], meter=T["meter"])
        write_midi(ctx.out_dir / "bass_quantized.mid", T["beats"], [{"name": "Bass", "channel": 1, "program": 38, "notes": mnotes}],
                   quantize_grid=grid, meter=T["meter"])
        pitches = [x["pitch"] for x in notes]
        conf_all = float(np.mean([x["c"] for x in notes])) if notes else 0.0
        return {
            "method": used, "notes": notes, "f0": f0_for_ui(t, f0, conf), "octave_fixes": nfix,
            "range": [min(pitches), max(pitches)] if pitches else None, "notes_per_bar": len(notes) / nb,
            "confidence": conf_all, "low_conf_regions": regions,
            "low_conf_fraction": float(sum(r["e"] - r["s"] for r in regions) / (len(y) / sr)),
            "sub_share": sub_share, "lfo_segments": lfo, "rhythm_desc": rhythm, "harmonic_density": float(hd),
            "distortion_desc": dist,
            "midi": [{"file": "bass.mid", "label": "bass, played timing"}, {"file": "bass_quantized.mid", "label": "bass, quantised to 16ths"}],
        }
