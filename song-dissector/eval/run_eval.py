"""Synthetic ground-truth evaluation.

    python eval/run_eval.py [--modules tempo,drums,...] [--cases base,swing,...] [--out eval/out]

Renders each synthetic case (dissector.synth), runs the pipeline and scores every module against
the ground truth. Writes eval/out/results.json and prints a markdown table (copied into
eval/RESULTS.md by hand when updating the README).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dissector import modules  # noqa: E402,F401
from dissector.core import Track, run_pipeline  # noqa: E402
from dissector.synth import SynthSpec, save  # noqa: E402

CASES = {
    "base": SynthSpec(),
    "swing": SynthSpec(bpm=122, swing=0.6, key="D minor", chords=["D:min", "Bb:maj", "F:maj", "C:maj"], hat_offset_ms=0,
                       seed=2),
    "fast": SynthSpec(bpm=174, key="F minor", chords=["F:min", "Db:maj", "Ab:maj", "Eb:maj"], seed=3,
                      sidechain_db=6, hat_offset_ms=-5),
    "slow_major": SynthSpec(bpm=100, key="C major", chords=["C:maj", "A:min", "F:maj", "G:maj"], seed=4,
                            tempo_drift_bpm=1.0, sidechain_db=12, hat_offset_ms=12),
    "acid": SynthSpec(bpm=130, key="E minor", chords=["E:min", "E:min", "C:maj", "D:maj"], acid=True, seed=5),
}


def f_measure(est, ref, win):
    import mir_eval

    est, ref = np.asarray(est, float), np.asarray(ref, float)
    if len(est) == 0 or len(ref) == 0:
        return 0.0, 0.0, 0.0
    m = mir_eval.util.match_events(ref, est, win)
    p = len(m) / len(est)
    r = len(m) / len(ref)
    return (2 * p * r / (p + r) if p + r else 0.0), p, r


def eval_tempo(res, truth):
    t = res["tempo"]
    lo, hi = t["tracked_beat_range"]
    beats = np.array(t["beats"])
    est = beats[(beats >= truth["beats"][0] - 0.1) & (beats <= truth["beats"][-1] + 0.1)]
    f, _, _ = f_measure(est, truth["beats"], 0.07)
    import mir_eval

    m = mir_eval.util.match_events(np.array(truth["beats"]), est, 0.07)
    off = [1000 * (est[j] - truth["beats"][i]) for i, j in m]
    fd, _, _ = f_measure([d for d in t["downbeats"] if truth["beats"][0] - 0.1 <= d <= truth["beats"][-1]],
                         truth["downbeats"], 0.07)
    tb = truth["bpm"] + truth["spec"].get("tempo_drift_bpm", 0) / 2
    return {"bpm_true": tb, "bpm_est": round(t["bpm"], 3), "bpm_err": round(t["bpm"] - tb, 3),
            "beat_F": round(f, 3), "downbeat_F": round(fd, 3),
            "beat_offset_ms_mean": round(float(np.mean(off)), 2) if off else None,
            "beat_offset_ms_abs": round(float(np.mean(np.abs(off))), 2) if off else None,
            "top_reading": t["readings"][0]["label"], "meter": t["meter"]}


TRUTH_MAP = {"kick": "kick", "clap": "clap", "snare": "snare", "hat_closed": "hat_closed", "hat_open": "hat_open",
             "perc": "perc"}


def eval_drums(res, truth):
    import mir_eval

    D = res["drums"]
    out = {"method": D["method"], "rows": [r["label"] for r in D["rows"]]}
    hits = D["hits"]
    allf = []
    for cls in ["kick", "clap", "snare", "hat_closed", "hat_open", "perc"]:
        ref = np.array([h["t"] for h in truth["hits"] if h["cls"] == cls])
        est = np.array([h["t"] for h in hits if h["cls"] == cls])
        if len(ref) == 0 and len(est) == 0:
            continue
        f, p, r = f_measure(est, ref, 0.03)
        # timing error on matched hits
        m = mir_eval.util.match_events(ref, est, 0.03) if len(ref) and len(est) else []
        err = [1000 * (est[j] - ref[i]) for i, j in m]
        out[cls] = {"F": round(f, 3), "P": round(p, 3), "R": round(r, 3), "n_ref": len(ref), "n_est": len(est),
                    "timing_err_ms": round(float(np.mean(np.abs(err))), 2) if err else None}
        allf.append(f)
    # any-class onset detection (class-agnostic)
    ref = np.unique(np.round([h["t"] for h in truth["hits"]], 3))
    est = np.unique(np.round([h["t"] for h in hits], 3))
    out["any_onset_F"] = round(f_measure(est, ref, 0.03)[0], 3)
    out["mean_class_F"] = round(float(np.mean(allf)), 3) if allf else None
    return out


def eval_groove(res, truth):
    G = res["groove"]
    sp = truth["spec"]
    pc = G["per_class"]
    # hats are offset relative to the (kick-anchored) grid; claps too
    return {"swing16_true": sp["swing"], "swing16_est": round(G["swing"]["ratio16"], 3) if G["swing"]["ratio16"] else None,
            "hat_offset_true_ms": sp["hat_offset_ms"], "hat_offset_est_ms": round(pc.get("hat_closed", {}).get("median_ms", float("nan")), 2),
            "clap_offset_true_ms": sp["clap_offset_ms"], "clap_offset_est_ms": round(pc.get("clap", {}).get("median_ms", float("nan")), 2),
            "syncopation": round(G["syncopation"]["mean"], 2), "families": G["repetition"]["n_families"]}


def eval_kick(res, truth):
    K = res["kick"]
    t = truth["spec"]["kick_hz"]
    return {"kick_hz_true": t, "kick_hz_est": round(K["fundamental_hz"], 2), "err_cents": round(1200 * np.log2(K["fundamental_hz"] / t), 1),
            "decay20_ms": K["decay_20db_ms"], "confidence": round(K["confidence"], 2)}


PC = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9,
      "A#": 10, "Bb": 10, "B": 11}
MINQ = {"min", "min7", "dim"}


def harmonic_spans(truth):
    """Time spans where pitched material (pad / bass / arp) plays: chords are only scorable there."""
    spans, bar = [], 0
    beats = truth["beats"]
    for name, n, els in truth["spec"]["sections"]:
        if any(e in els for e in ("pad", "bass", "arp")):
            spans.append((beats[bar * 4], beats[min((bar + n) * 4, len(beats) - 1)]))
        bar += n
    return spans


def eval_harmony(res, truth):
    H = res["harmony"]
    tk, tm = truth["key"].split()
    key_ok = H["key"]["tonic_pc"] == PC[tk] and H["key"]["minor"] == (tm == "minor")
    rel_ok = (not key_ok) and ((H["key"]["tonic_pc"] - PC[tk]) % 12 == (3 if tm == "minor" else 9)) and H["key"]["minor"] != (tm == "minor")
    spans = harmonic_spans(truth)
    tt = np.concatenate([np.arange(a, b, 0.05) for a, b in spans]) if spans else np.array([])
    ok_root = ok_mm = n = 0
    for t in tt:
        ref = next((c for c in truth["chords"] if c["start"] <= t < c["end"]), None)
        est = next((c for c in H["chords"] if c["s"] <= t < c["e"]), None)
        if ref is None:
            continue
        n += 1
        if est is None or est.get("root") is None:
            continue
        r, q = ref["chord"].split(":")
        if est["root"] == PC[r]:
            ok_root += 1
            if (est["quality"] in MINQ) == (q == "min") or est["quality"] == "5":
                ok_mm += 1
    return {"key_true": truth["key"], "key_est": H["key"]["label"], "key_correct": bool(key_ok), "relative": bool(rel_ok),
            "key_conf": round(H["key"]["confidence"], 2), "chord_root_acc": round(ok_root / max(n, 1), 3),
            "chord_majmin_acc": round(ok_mm / max(n, 1), 3), "n_chords_est": len(H["chords"])}


def eval_notes(est_notes, ref_notes, onset_tol=0.05):
    """Note F-measure (onset within 50 ms, pitch exact semitone; offsets ignored) + pitch-class accuracy."""
    import mir_eval

    if not est_notes or not ref_notes:
        return {"note_F": 0.0, "n_ref": len(ref_notes), "n_est": len(est_notes)}
    ri = np.array([[n["start"], n["end"]] for n in ref_notes])
    rp = mir_eval.util.midi_to_hz(np.array([n["midi"] for n in ref_notes], float))
    ei = np.array([[n["s"], max(n["e"], n["s"] + 0.01)] for n in est_notes])
    ep = mir_eval.util.midi_to_hz(np.array([n["pitch"] for n in est_notes], float))
    p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep, onset_tolerance=onset_tol,
                                                                    pitch_tolerance=50, offset_ratio=None)
    po, ro, fo = mir_eval.transcription.onset_precision_recall_f1(ri, ei, onset_tolerance=onset_tol)
    # octave errors among onset-matched notes
    m = mir_eval.util.match_events(ri[:, 0], ei[:, 0], onset_tol)
    oct_err = sum(1 for i, j in m if (round(np.log2(ep[j] / rp[i]) * 12) % 12 == 0) and round(np.log2(ep[j] / rp[i]) * 12) != 0)
    pc_ok = sum(1 for i, j in m if round(np.log2(ep[j] / rp[i]) * 12) % 12 == 0)
    return {"note_F": round(f, 3), "note_P": round(p, 3), "note_R": round(r, 3), "onset_F": round(fo, 3),
            "pitch_class_acc": round(pc_ok / max(len(m), 1), 3), "octave_errors": oct_err, "n_ref": len(ref_notes), "n_est": len(est_notes)}


def eval_bass(res, truth):
    B = res["bass"]
    out = eval_notes(B["notes"], truth["bass_notes"])
    out["slides_est"] = sum(1 for n in B["notes"] if n.get("slide"))
    out["lfo_segments"] = len(B["lfo_segments"])
    return out


def eval_lead(res, truth):
    L = res["lead"]
    est = [{"s": n["s"], "e": n["e"], "pitch": int(round(n["m"]))} for n in L["notes"]]
    out = eval_notes(est, truth["lead_notes"])
    out["arps"] = [a["desc"] for a in L["arps"]][:3]
    out["gate_true"] = truth["spec"]["arp_gate"]
    out["gate_est"] = round(L["gate"], 2) if L["gate"] else None
    return out


def eval_acid(res, truth):
    A = res["acid"]
    return {"acid_true": bool(truth["spec"]["acid"]), "acid_score": round(A["acid_score"], 2), "source": A["source"],
            "resonance_db": round(A["resonance_db_median"], 1), "cutoff_range_hz": [round(x) for x in A["cutoff_range_hz"]],
            "env_sweep_oct": round(A["env_sweep_oct"], 2)}


def eval_structure(res, truth):
    S = res["structure"]
    ref = [x["start"] for x in truth["sections"][1:]]
    est = [x["s"] for x in S["sections"][1:]]
    beat = 60.0 / truth["spec"]["bpm"]
    f, p, r = f_measure(est, ref, beat * 2)
    # function accuracy over time
    tt = np.arange(truth["sections"][0]["start"], truth["duration"] - 1, 0.25)
    rs = [(x["start"], x["name"]) for x in truth["sections"]]
    ok = 0
    for t in tt:
        rn = [n for s0, n in rs if s0 <= t][-1]
        en = next((x["func"] for x in S["sections"] if x["s"] <= t < x["e"]), None)
        ok += rn == en
    return {"boundary_F": round(f, 3), "n_ref": len(ref), "n_est": len(est),
            "funcs_true": [x["name"] for x in truth["sections"]], "funcs_est": [f"{x['func']}({x['n_bars']})" for x in S["sections"]],
            "func_acc": round(ok / len(tt), 3), "transitions": [f"{x['type']}@{x['t']:.1f}" for x in S["transitions"]]}


def eval_mix(res, truth):
    M = res["mix"]
    sc = M["sidechain"] or {}
    return {"sc_depth_true_db": truth["sidechain"]["depth_db"], "sc_depth_est_db": round(sc.get("depth_db", 0), 1),
            "sc_release_true_ms": truth["sidechain"]["release_ms"], "sc_release_est_ms": round(sc.get("release_ms", 0)),
            "sc_shape": sc.get("shape"), "sc_source": sc.get("source"), "lufs": round(M["lufs_integrated"], 1),
            "width": round(M["width"]["overall"], 3)}


EVALS = {"tempo": eval_tempo, "drums": eval_drums, "groove": eval_groove, "kick": eval_kick, "harmony": eval_harmony,
         "bass": eval_bass, "lead": eval_lead, "acid": eval_acid, "structure": eval_structure, "mix": eval_mix}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modules", default="tempo")
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--out", default=str(ROOT / "eval" / "out"))
    ap.add_argument("--force", default="")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    mods = [m for m in a.modules.split(",") if m]
    allres = {}
    for case in a.cases.split(","):
        wav = out / "audio" / f"{case}.wav"
        tj = wav.with_suffix(".truth.json")
        if not wav.exists() or not tj.exists():
            save(str(wav), CASES[case])
        truth = json.loads(tj.read_text())
        tr = Track.import_file(wav, out / "library")
        t0 = time.time()
        run_pipeline(tr, mods, force=[m for m in a.force.split(",") if m], log=lambda s: None)
        res = tr.all_results()
        allres[case] = {"_elapsed_s": round(time.time() - t0, 1)}
        for m in mods:
            if m in EVALS:
                try:
                    allres[case][m] = EVALS[m](res, truth) if m in res else {"error": tr.state.get(m, {}).get("error")}
                except Exception as e:  # report, don't crash the eval
                    allres[case][m] = {"eval_error": repr(e)}
        print(case, json.dumps(allres[case], indent=1))
    prev = json.loads((out / "results.json").read_text()) if (out / "results.json").exists() else {}
    for c, r in allres.items():
        prev.setdefault(c, {}).update(r)
    (out / "results.json").write_text(json.dumps(prev, indent=1))


if __name__ == "__main__":
    main()
