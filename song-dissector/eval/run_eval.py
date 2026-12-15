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


EVALS = {"tempo": eval_tempo}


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
