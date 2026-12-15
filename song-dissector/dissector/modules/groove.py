"""Groove: swing, per-hit microtiming, accents, syncopation, bar repetition/variation.

Swing ratio (MPC-style %): position of off-beat 16ths inside their 8th note, 50 % = straight,
66.7 % = triplet. Measured from hits on odd 16th steps relative to the *straight* grid.
Syncopation: Longuet-Higgins & Lee (1984) metric-weight model on each bar's salient onsets
(kick, snare, clap, perc), normalised by onsets per bar.
"""
from __future__ import annotations

import numpy as np

from ..core import Module, ModuleSkipped, register

# LHL metrical weights for 16 steps in 4/4 (0 strongest)
LHL16 = np.array([0, -4, -3, -4, -2, -4, -3, -4, -1, -4, -3, -4, -2, -4, -3, -4], dtype=float)


def lhl_syncopation(steps: np.ndarray, n: int = 16) -> float:
    """Sum of syncopations: a note at a weaker position followed by a rest at a stronger one."""
    w = LHL16 if n == 16 else np.tile(LHL16[:4], n // 4)
    on = np.zeros(n, bool)
    on[np.asarray(steps, int) % n] = True
    if not on.any():
        return 0.0
    s = 0.0
    idx = np.where(on)[0]
    for k, i in enumerate(idx):
        nxt = idx[k + 1] if k + 1 < len(idx) else idx[0] + n
        # strongest rest position between this note and the next one
        rests = [j % n for j in range(i + 1, nxt)]
        if not rests:
            continue
        strongest = max(rests, key=lambda j: w[j])
        if w[strongest] > w[i]:
            s += w[strongest] - w[i]
    return s / on.sum()


@register
class Groove(Module):
    name = "groove"
    title = "Groove & microtiming"
    deps = ("drums", "tempo")
    version = "4"

    def default_params(self, preset):
        return {"salient": ["kick", "snare", "clap", "perc", "tom"], "max_abs_ms": 60.0}

    def run(self, ctx):
        D = ctx.dep("drums")
        T = ctx.dep("tempo")
        hits = [h for h in D["hits"] if abs(h["off"]) <= ctx.params["max_abs_ms"]]
        if len(hits) < 8:
            raise ModuleSkipped("too few drum hits")
        spb = D["steps_per_bar"]
        beats = np.array(T["beats"])
        ibi = float(np.median(np.diff(beats)))
        sixteenth_ms = ibi / 4 * 1000
        # ---------------------------------------------------------------- swing
        cand = [h for h in hits if h["cls"] in ("hat_closed", "hat_open", "perc", "snare", "clap")] or hits
        # swing per instrument class, relative to that class's own on-grid hits (a hat played 8 ms late
        # everywhere is a pocket offset, not swing); classes then combined weighted by hit count
        def class_swing(odd_steps, even_mod, unit_ms):
            vals, wts, offs = [], [], []
            for cls in {h["cls"] for h in cand}:
                hs = [h for h in cand if h["cls"] == cls]
                odd = [h["off"] for h in hs if h["step"] % 4 in odd_steps]
                # reference = this class's on-grid hits; prefer the off-beat 8ths (step 2), because hits that share
                # the beat with a kick are often timed by the kick's attack rather than their own
                even = [h["off"] for h in hs if h["step"] % 4 == 2] if even_mod == 2 else []
                if len(even) < 4:
                    even = [h["off"] for h in hs if h["step"] % even_mod == 0]
                if len(odd) >= 4:
                    ref = float(np.median(even)) if len(even) >= 4 else 0.0
                    vals.append(0.5 + (float(np.median(odd)) - ref) / unit_ms)
                    wts.append(len(odd))
                    offs.append(ref)
            if not vals:
                return None, 0, 0.0
            order = np.argsort(vals)
            cw = np.cumsum(np.array(wts)[order])
            med = vals[order[int(np.searchsorted(cw, cw[-1] / 2))]]
            return float(med), int(sum(wts)), float(np.average(offs, weights=wts))

        r16, n16, on_off = class_swing((1, 3), 2, sixteenth_ms * 2)
        r8, n8, _ = class_swing((2,), 4, sixteenth_ms * 4)
        desc = "straight"
        if r16 is not None:
            pct = r16 * 100
            desc = ("straight" if pct < 52.5 else "light swing" if pct < 57 else "medium swing" if pct < 62 else
                    "heavy swing" if pct < 65 else "triplet feel")
        # ---------------------------------------------------------------- per-class timing, steps, accents
        per_class, step_off, accents = {}, {}, {}
        for cls in sorted({h["cls"] for h in hits}):
            hs = [h for h in hits if h["cls"] == cls]
            offs = np.array([h["off"] for h in hs])
            q1, q3 = np.percentile(offs, [25, 75])
            per_class[cls] = {"median_ms": float(np.median(offs)), "spread_ms": float((q3 - q1) / 2), "n": len(hs),
                              "mean_abs_ms": float(np.mean(np.abs(offs)))}
            so, ac = [], []
            for s in range(spb):
                v = [h for h in hs if h["step"] % spb == s]
                so.append(float(np.mean([h["off"] for h in v])) if v else None)
                ac.append(float(np.mean([h["vel"] for h in v])) if v else 0.0)
            step_off[cls] = so
            accents[cls] = ac
        # ---------------------------------------------------------------- syncopation per bar
        sal = set(ctx.params["salient"])
        bars = sorted({h["bar"] for h in hits if h["bar"] >= 1})
        sync = []
        for b in bars:
            st = sorted({h["step"] % spb for h in hits if h["bar"] == b and h["cls"] in sal})
            if st:
                sync.append({"bar": b, "value": lhl_syncopation(np.array(st), spb)})
        sv = np.array([s["value"] for s in sync]) if sync else np.zeros(1)
        smean = float(sv.mean())
        sdesc = "on the grid (no syncopation)" if smean < 0.3 else "lightly syncopated" if smean < 1.0 else \
            "syncopated" if smean < 2.0 else "heavily syncopated"
        # ---------------------------------------------------------------- repetition / variation
        pats = D.get("patterns", [])
        fam_count = {}
        for pt in pats:
            fam_count[pt["family"]] = fam_count.get(pt["family"], 0) + 1
        per_bar = [{"bar": pt["bar"], "family": pt["family"], "similarity": pt["similarity"]} for pt in pats]
        variations = [{"bar": pt["bar"], "family": pt["family"], "similarity": pt["similarity"],
                       "kind": "one-off fill" if fam_count[pt["family"]] <= 2 else "variation"}
                      for pt in pats if pt["similarity"] < 0.8 or fam_count[pt["family"]] <= 2]
        # pocket: how tight is the timing overall (excluding swing positions)
        straight = [h["off"] for h in hits if h["step"] % 2 == 0]
        pocket = float(np.std(straight)) if straight else None
        return {
            "swing": {"ratio16": r16, "ratio8": r8, "n16": n16, "n8": n8, "desc": desc, "grid_offset_ms": float(on_off)},
            "per_class": per_class, "step_offsets": step_off, "accents": accents,
            "syncopation": {"mean": smean, "per_bar": sync, "desc": sdesc},
            "repetition": {"n_families": len(fam_count), "per_bar": per_bar, "variations": variations,
                           "mean_similarity": float(np.mean([p["similarity"] for p in pats])) if pats else None},
            "timing_spread_ms": pocket, "sixteenth_ms": sixteenth_ms,
        }
