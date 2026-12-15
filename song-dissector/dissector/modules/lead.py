"""Lead / arps / pads from the 'other' stem.

Basic Pitch (polyphonic, ONNX) gives note events; long overlapping notes are pads, the rest are lead
candidates and the top voice of those (skyline) is the lead line. CREPE on the same stem gives a pitch
curve whose agreement with each lead note is that note's confidence. Arpeggios = bars of regular,
grid-locked notes cycling over several pitches; reported with rate, gate length and direction.
Fallback without Basic Pitch: onset spectral-difference notes (dissector.pitch.onset_diff_notes).
"""
from __future__ import annotations

import numpy as np

from ..core import Module, ModuleSkipped, register
from ..dsp import EPS, NOTE_NAMES, hz_to_midi, midi_name, note_div_name
from ..midi import write_midi
from ..ml import MLUnavailable, basic_pitch_notes
from ..pitch import f0_for_ui, onset_diff_notes, track_f0


def split_pads(notes, beat_s):
    """notes: list of dicts {s, e, m, v}. Long notes overlapping >= 1 other long note = pad voice."""
    long_ = [n for n in notes if n["e"] - n["s"] >= 1.5 * beat_s]
    pads = set()
    for i, a in enumerate(long_):
        ov = sum(1 for j, b in enumerate(long_) if j != i and min(a["e"], b["e"]) - max(a["s"], b["s"]) > 0.5 * beat_s)
        if ov >= 1:
            pads.add(id(a))
    return [n for n in notes if id(n) in pads], [n for n in notes if id(n) not in pads]


def skyline(notes, tol=0.03):
    """Keep the top note of simultaneous attacks and drop notes mostly covered by a higher sounding note."""
    notes = sorted(notes, key=lambda n: (n["s"], -n["m"]))
    out = []
    for n in notes:
        dur = n["e"] - n["s"]
        covered = 0.0
        for o in notes:
            if o is n or o["m"] <= n["m"]:
                continue
            if abs(o["s"] - n["s"]) <= tol:
                covered = dur
                break
            covered += max(0.0, min(o["e"], n["e"]) - max(o["s"], n["s"]))
        if covered < 0.5 * dur:
            out.append(n)
    return out


def direction(ms):
    d = np.sign(np.diff(ms))
    d = d[d != 0]
    if len(d) == 0:
        return "repeated note"
    up = np.mean(d > 0)
    changes = np.mean(d[1:] != d[:-1]) if len(d) > 1 else 0
    if up > 0.7:
        return "rising (up pattern)"
    if up < 0.3:
        return "falling (down pattern)"
    if changes > 0.6:
        return "zig-zag (up-down / converge pattern)"
    return "mixed / ordered pattern"


def find_arps(notes, bars, bpm):
    beat_s = 60.0 / bpm
    segs = []
    for b in bars:
        ns = [n for n in notes if b["start"] - 0.02 <= n["s"] < b["end"] - 0.02]
        if len(ns) < 6:
            continue
        on = np.array([n["s"] for n in ns])
        ioi = np.diff(on)
        med = float(np.median(ioi))
        if med <= 0:
            continue
        reg = float(np.mean(np.abs(ioi - med) < 0.15 * med))
        pitches = sorted(set(int(round(n["m"])) for n in ns))
        if reg < 0.7 or len(pitches) < 2:
            continue
        gates = [min((n["e"] - n["s"]) / med, 1.5) for n in ns]
        segs.append({"s": b["start"], "e": b["end"], "ioi": med, "gate": float(np.median(gates)), "pitches": pitches,
                     "seq": [n["m"] for n in ns], "reg": reg})
    merged = []
    for s in segs:
        if merged and abs(merged[-1]["e"] - s["s"]) < 0.05 and abs(merged[-1]["ioi"] - s["ioi"]) < 0.1 * s["ioi"]:
            m = merged[-1]
            m["e"] = s["e"]
            m["gates"].append(s["gate"])
            m["pitches"] = sorted(set(m["pitches"]) | set(s["pitches"]))
            m["seq"] += s["seq"]
        else:
            merged.append({**s, "gates": [s["gate"]]})
    out = []
    for m in merged:
        div, err = note_div_name(m["ioi"] / beat_s)
        gate = float(np.median(m["gates"]))
        names = " ".join(midi_name(p) for p in m["pitches"][:8])
        bars_n = round((m["e"] - m["s"]) / (beat_s * 4))
        out.append({"s": m["s"], "e": m["e"], "division": div, "rate_notes_per_beat": beat_s / m["ioi"], "gate": gate,
                    "pitches": m["pitches"], "pattern": direction(m["seq"][:32]), "bars": bars_n,
                    "desc": f"{div} arpeggio for {bars_n} bar(s), gate {gate * 100:.0f}% "
                            f"({'staccato' if gate < 0.6 else 'legato' if gate > 0.9 else 'medium'}), "
                            f"{direction(m['seq'][:32])} over {names}"})
    return out


@register
class Lead(Module):
    name = "lead"
    title = "Lead & arps"
    deps = ("separation", "tempo")
    optional_deps = ("harmony",)
    version = "2"

    def default_params(self, preset):
        return {"onset_threshold": 0.5, "frame_threshold": 0.3, "min_note_ms": 35.0, "fmin": 80.0, "fmax": 2500.0,
                "crepe": True}

    def run(self, ctx):
        p = ctx.params
        T = ctx.dep("tempo")
        y, sr = ctx.load_audio("separation", "other.wav", mono=True)
        if np.sqrt(np.mean(y ** 2)) < 1e-4:
            raise ModuleSkipped("'other' stem is silent")
        bpm = T["bpm"]
        beat_s = 60.0 / bpm
        method = "basic-pitch"
        ctx.progress(0.05, "polyphonic notes (Basic Pitch)")
        f0ui, t, f0, conf = None, None, None, None
        try:
            ev = basic_pitch_notes(y, sr, onset_threshold=p["onset_threshold"], frame_threshold=p["frame_threshold"],
                                   min_note_ms=p["min_note_ms"], fmin=p["fmin"], fmax=p["fmax"])
            notes = [{"s": s, "e": e, "m": float(m), "v": float(a)} for s, e, m, a in ev]
        except MLUnavailable:
            notes = None
            method = "monophonic f0"
        if p["crepe"]:
            ctx.progress(0.45, "lead pitch curve")
            t, f0, conf, _e, _used = track_f0(y, sr, p["fmin"], min(p["fmax"], 1975.0))
            f0ui = f0_for_ui(t, f0, conf)
        if notes is None:
            # attack-driven fallback: pitch of what is new at each onset (robust to pads underneath)
            notes = [n for n in onset_diff_notes(y, sr, fmin=max(p["fmin"], 120.0), fmax=p["fmax"]) if n["c"] > 0.2]
            method = "onset spectral-difference (Basic Pitch unavailable)"
        ctx.progress(0.75, "pads / lead / arps")
        pads, rest = split_pads(notes, beat_s)
        lead = skyline(rest)
        # per-note confidence: CREPE agreement (pitch class) weighted by its periodicity
        for n in lead:
            if t is not None:
                a, b = np.searchsorted(t, [n["s"] + 0.01, max(n["e"] - 0.005, n["s"] + 0.02)])
                seg_f, seg_c = f0[a:b], conf[a:b]
                if len(seg_f):
                    mm = hz_to_midi(np.maximum(seg_f, 1.0))
                    agree = np.abs(((mm - n["m"]) + 6) % 12 - 6) < 0.6
                    n["c"] = float(np.mean(agree * seg_c)) if len(seg_c) else 0.5
                    continue
            n["c"] = 0.6
        for n in pads:
            n["c"] = 0.6
        # velocities 0..1 from Basic Pitch amplitude
        allv = np.array([n["v"] for n in notes]) if notes else np.array([1.0])
        hi = np.percentile(allv, 98) + EPS
        for n in notes:
            n["v"] = float(np.clip(n["v"] / hi, 0.05, 1))
        arps = find_arps(lead, T["bars"], bpm)
        # rate + gate over the whole lead line
        on = np.array(sorted(n["s"] for n in lead))
        ioi = np.diff(on)
        ioi = ioi[(ioi > 0.03) & (ioi < 2 * beat_s)]
        rate = float(beat_s / np.median(ioi)) if len(ioi) else 0.0
        gate = float(np.median([(n["e"] - n["s"]) / np.median(ioi) for n in lead])) if len(ioi) else None
        pitches = [int(round(n["m"])) for n in lead]
        # pitch classes used by the lead vs key
        H = ctx.dep_results.get("harmony")
        inkey = None
        if H and pitches:
            from .harmony import MODES

            sc = MODES[H["key"]["mode"]]
            inkey = float(np.mean([((m - H["key"]["tonic_pc"]) % 12) in sc for m in pitches]))
        pc_hist = np.bincount([m % 12 for m in pitches], minlength=12).tolist() if pitches else [0] * 12
        top_pcs = [NOTE_NAMES[i] for i in np.argsort(pc_hist)[::-1][:5] if pc_hist[i] > 0]
        # MIDI
        grid = np.array(T["grid16"])
        lead_m = [(n["s"], n["e"], int(round(n["m"])), int(30 + 97 * n["v"])) for n in lead]
        pad_m = [(n["s"], n["e"], int(round(n["m"])), int(30 + 97 * n["v"])) for n in pads]
        all_m = [(n["s"], n["e"], int(round(n["m"])), int(30 + 97 * n["v"])) for n in notes]
        write_midi(ctx.out_dir / "lead.mid", T["beats"], [{"name": "Lead", "channel": 2, "program": 81, "notes": lead_m}],
                   meter=T["meter"])
        write_midi(ctx.out_dir / "lead_quantized.mid", T["beats"], [{"name": "Lead", "channel": 2, "program": 81, "notes": lead_m}],
                   quantize_grid=grid, meter=T["meter"])
        tracks = [{"name": "Lead", "channel": 2, "program": 81, "notes": lead_m}]
        if pad_m:
            tracks.append({"name": "Pads", "channel": 3, "program": 89, "notes": pad_m})
        write_midi(ctx.out_dir / "music_split.mid", T["beats"], tracks, meter=T["meter"])
        write_midi(ctx.out_dir / "music_all.mid", T["beats"], [{"name": "All notes", "channel": 2, "program": 0, "notes": all_m}],
                   meter=T["meter"])
        conf_all = float(np.mean([n["c"] for n in lead])) if lead else 0.0
        # lead notes whose pitch CREPE does not confirm (layered / chordal / noisy material)
        low = [{"s": n["s"], "e": n["e"]} for n in lead if n["c"] < 0.25]
        for n in lead + pads:
            n["m"] = round(n["m"], 2)
        return {
            "method": method, "notes": lead, "poly_notes": [n for n in notes if n not in lead], "pad_notes": len(pads),
            "f0": f0ui, "range": [min(pitches), max(pitches)] if pitches else None, "confidence": conf_all,
            "note_rate_per_beat": rate, "gate": gate, "arps": arps, "in_key_fraction": inkey, "top_pitch_classes": top_pcs,
            "low_conf_regions": low,
            "midi": [{"file": "lead.mid", "label": "lead line (top voice), played timing"},
                     {"file": "lead_quantized.mid", "label": "lead line, quantised to 16ths"},
                     {"file": "music_split.mid", "label": "lead + pads on separate tracks"},
                     {"file": "music_all.mid", "label": "every note found in the music stem"}],
        }
