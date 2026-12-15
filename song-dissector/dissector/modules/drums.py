"""Drum breakdown: per-piece onsets, classification, sound variants, per-bar grid, pattern families, MIDI.

Pipeline
  1. Detection + classification on the Demucs drum stem with band-limited onset detection
     (see dissector/drumdetect.py): low band -> kick/tom, mid band -> snare/clap/perc (clap = 2+
     distinct noise bursts, perc = tonal), high band -> closed/open hat/cymbal by decay. Every
     candidate must show a real energy rise in its band and pass a level gate.
     (LarsNet was evaluated as the detector but it is trained on acoustic kits and splits 808/909-style
     electronic kicks between its kick and tom outputs, so it is only used for listening stems.)
  2. Kit stems for the mixer: LarsNet (kick/snare/toms/hihat/cymbals) or, without it, semi-supervised
     NMF with kick/snare/hat templates learned from the detected hits.
  3. Variants: k-means (k=2..3) over timbre features inside a class, kept only if well separated
     (silhouette > 0.35) and each cluster is big enough.
  4. Grid: nearest 16th of the tempo grid -> bar, step and microtiming offset (ms).
"""
from __future__ import annotations

import numpy as np

from ..core import Module, register
from ..dsp import EPS, to_mono, write_wav
from ..midi import write_midi
from ..ml import MLUnavailable, larsnet_separate

GM = {"kick": 36, "snare": 38, "clap": 39, "rim": 37, "hat_closed": 42, "hat_open": 46, "cymbal": 49, "ride": 51,
      "tom": 45, "perc": 75}
VAR_SHIFT = {"kick": [36, 35, 36], "perc": [75, 76, 77], "tom": [45, 47, 50], "snare": [38, 40, 38], "clap": [39, 39, 39]}
CLASS_ORDER = ["kick", "snare", "clap", "rim", "tom", "hat_closed", "hat_open", "cymbal", "ride", "perc"]
NICE = {"hat_closed": "closed hat", "hat_open": "open hat"}

def kmeans_variants(F: np.ndarray, min_size: int):
    """Return labels (0..k-1) if a well-separated clustering exists, else zeros."""
    n = len(F)
    if n < 2 * min_size or n < 8:
        return np.zeros(n, int)
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    Z = (F - F.mean(0)) / (F.std(0) + 1e-6)
    best = (0.35, None)
    for k in (2, 3):
        if n < k * min_size:
            break
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Z)
        sizes = np.bincount(km.labels_, minlength=k)
        if sizes.min() < min_size:
            continue
        s = silhouette_score(Z, km.labels_, sample_size=min(n, 2000), random_state=0)
        if s > best[0]:
            best = (s, km.labels_)
    if best[1] is None:
        return np.zeros(n, int)
    lab = best[1]
    # order variants by frequency (A = most common)
    order = np.argsort(-np.bincount(lab))
    remap = {old: new for new, old in enumerate(order)}
    return np.array([remap[v] for v in lab])


def nmf_kit(drums: np.ndarray, sr: int, delta: float) -> dict[str, np.ndarray]:
    """Classical fallback: semi-supervised NMF with kick/snare/hat templates -> per-class signals.
    Returns pseudo-stems (Wiener-masked from NMF activations) so the rest of the pipeline is shared."""
    import librosa

    mono = to_mono(drums)
    n_fft, hop = 2048, 256
    D = librosa.stft(mono, n_fft=n_fft, hop_length=hop)
    V = np.abs(D) + EPS
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    bands = {"kick": (30, 150), "snare": (200, 4000), "hihat": (6000, 16000)}
    W = []
    for name, (lo, hi) in bands.items():
        from ..drumdetect import candidates

        on, _, _ = candidates(mono, sr, (lo, hi), delta)
        fr = sr / hop
        cols = [V[:, int(t * fr):int(t * fr) + 6].mean(1) for t in on[:200] if int(t * fr) + 6 < V.shape[1]]
        w = np.mean(cols, 0) if cols else np.exp(-0.5 * ((np.log(f + 1) - np.log((lo * hi) ** 0.5)) / 0.6) ** 2)
        W.append(w / (w.sum() + EPS))
    W = np.array(W).T
    rng = np.random.default_rng(0)
    Wf = rng.random((V.shape[0], 2)) + 0.1
    Wall = np.hstack([W, Wf])
    H = rng.random((Wall.shape[1], V.shape[1])) + 0.1
    for _ in range(80):  # KL multiplicative updates; template columns stay fixed
        WH = Wall @ H + EPS
        H *= (Wall.T @ (V / WH)) / (Wall.sum(0)[:, None] + EPS)
        WH = Wall @ H + EPS
        Wf_new = Wall[:, 3:] * ((V / WH) @ H[3:].T) / (H[3:].sum(1)[None, :] + EPS)
        Wall[:, 3:] = Wf_new / (Wf_new.sum(0, keepdims=True) + EPS)
    out = {}
    comps = [Wall[:, [i]] @ H[[i]] for i in range(Wall.shape[1])]
    total = sum(comps) + EPS
    for i, name in enumerate(["kick", "snare", "hihat"]):
        mask = comps[i] / total
        out[name] = np.stack([librosa.istft(librosa.stft(ch, n_fft=n_fft, hop_length=hop) * mask, hop_length=hop,
                                            length=len(ch)) for ch in np.atleast_2d(drums)]).astype(np.float32)
    return out


@register
class Drums(Module):
    name = "drums"
    title = "Drum breakdown"
    deps = ("separation", "tempo")
    optional_deps = ("preprocess",)
    version = "5"

    def default_params(self, preset):
        return {"method": "auto", "onset_delta": float(preset.get("onset_delta", 0.06)),
                "open_hat_min_s": float(preset.get("open_hat_min_s", 0.12)), "gate_db": 28.0,
                "variants": True, "kit_stems": True}

    def run(self, ctx):
        from ..drumdetect import detect_kit

        p = ctx.params
        T = ctx.dep("tempo")
        drums, sr = ctx.load_audio("separation", "drums.wav")
        fmax = ctx.dep_results.get("preprocess", {}).get("analysis_fmax") if ctx.has("preprocess") else None
        ctx.progress(0.05, "band-limited onset detection")
        final = detect_kit(drums, sr, fmax=fmax, delta=p["onset_delta"], open_hat_min_s=p["open_hat_min_s"], gate_db=p["gate_db"])
        # ---- kit stems for listening
        stems_out = []
        kit_method = None
        if p["kit_stems"]:
            kit = None
            try:
                ctx.progress(0.35, "LarsNet kit stems")
                kit = larsnet_separate(drums, sr)
                kit_method = "larsnet"
            except MLUnavailable:
                ctx.progress(0.35, "NMF kit stems")
                kit = nmf_kit(drums, sr, p["onset_delta"])
                kit_method = "nmf"
            names = {"kick": "kit_kick", "snare": "kit_snare_clap", "toms": "kit_toms", "hihat": "kit_hats", "cymbals": "kit_cymbals"}
            colors = {"kick": "#ff5d5d", "snare": "#ffb84d", "toms": "#ff8c5d", "hihat": "#5dd3ff", "cymbals": "#b483ff"}
            for stem, y2 in kit.items():
                if np.sqrt(np.mean(y2 ** 2)) < 1e-5:
                    continue
                write_wav(ctx.out_dir / f"{names[stem]}.wav", y2, sr)
                stems_out.append({"name": names[stem], "file": f"{names[stem]}.wav", "color": colors[stem], "desc": f"{stem} ({kit_method})"})
        method = "band-onsets"
        ctx.progress(0.7, "variants")
        classes = {}
        for x in final:
            classes.setdefault(x["cls"], []).append(x)
        for cls, hs in classes.items():
            db = np.array([x["peak_db"] for x in hs])
            lo, hi = np.percentile(db, 5), np.percentile(db, 98)
            for x in hs:
                x["vel"] = float(np.clip(0.25 + 0.75 * (x["peak_db"] - lo) / max(hi - lo, 3.0), 0.05, 1.0))
                x["stem"] = x["band"]
            if p["variants"]:
                F = np.array([x["bands"] + [np.log(x["centroid"] + 1), np.log(x["t20"] + 1e-3) * 2, x["flatness"]] for x in hs])
                lab = kmeans_variants(F, max(4, int(0.05 * len(hs))))
            else:
                lab = np.zeros(len(hs), int)
            for x, l in zip(hs, lab):
                x["var"] = "ABC"[l]
        # ------------------------------------------------------------ grid assignment
        grid = np.array(T["grid16"])
        meter = int(T["meter"])
        first_db = int(T["first_downbeat_index"])
        spb = meter * 4
        hits = []
        for x in final:
            g = int(np.argmin(np.abs(grid - x["t"])))
            beat = g // 4
            bar = (beat - first_db) // meter + 1
            step = ((beat - first_db) % meter) * 4 + g % 4
            ncls = len({y["var"] for y in classes[x["cls"]]})
            key = x["cls"] if ncls == 1 else f"{x['cls']}:{x['var']}"
            lab = NICE.get(x["cls"], x["cls"]) + ("" if ncls == 1 else f" {x['var']}")
            hits.append({"t": x["t"], "cls": x["cls"], "var": x["var"], "key": key, "label": lab, "vel": x["vel"],
                         "bar": int(bar), "step": int(step), "off": (x["t"] - grid[g]) * 1000.0,
                         "stem": x["stem"], "t20_ms": x["t20"] * 1000, "centroid": x["centroid"], "peak_hz": x["peak_hz"]})
        hits.sort(key=lambda z: z["t"])
        # rows
        rows = {}
        for x in hits:
            r = rows.setdefault(x["key"], {"key": x["key"], "cls": x["cls"], "variant": x["var"], "label": x["label"], "count": 0,
                                           "_t20": [], "_cen": [], "_hz": []})
            r["count"] += 1
            r["_t20"].append(x["t20_ms"]); r["_cen"].append(x["centroid"]); r["_hz"].append(x["peak_hz"])  # noqa: E702
        for r in rows.values():
            r["desc"] = f"decay {np.median(r.pop('_t20')):.0f} ms · centroid {np.median(r.pop('_cen')) / 1000:.1f} kHz" + \
                (f" · pitch ~{np.median(r['_hz']):.0f} Hz" if r["cls"] in ("tom", "perc", "kick") else "")
            r.pop("_hz")
        rows = sorted(rows.values(), key=lambda r: (CLASS_ORDER.index(r["cls"]) if r["cls"] in CLASS_ORDER else 99, r["variant"]))
        # ------------------------------------------------------------ per-bar patterns + families
        nbars = len(T["bars"])
        keys = [r["key"] for r in rows]
        mat = np.zeros((nbars + 1, len(keys), spb))
        for x in hits:
            if 0 <= x["bar"] <= nbars and x["key"] in keys:
                ki = keys.index(x["key"])
                mat[x["bar"], ki, x["step"] % spb] = max(mat[x["bar"], ki, x["step"] % spb], x["vel"])
        patterns, fam_of = [], {}
        active = [b for b in range(1, nbars + 1) if mat[b].sum() > 0]
        vecs = {b: mat[b].ravel() / (np.linalg.norm(mat[b].ravel()) + EPS) for b in active}
        unassigned = set(active)
        families = []
        while unassigned:
            cand = sorted(unassigned)
            V = np.array([vecs[b] for b in cand])
            sim = V @ V.T
            centre = cand[int(np.argmax((sim > 0.9).sum(1)))]
            members = [b for b in cand if vecs[b] @ vecs[centre] >= 0.85]
            fid = len(families)
            proto = mat[members].mean(0)
            families.append({"family": fid, "bars": members, "cells": {k: np.round(proto[i], 2).tolist() for i, k in enumerate(keys)}})
            for b in members:
                fam_of[b] = (fid, float(vecs[b] @ vecs[centre]))
            unassigned -= set(members)
        for b in active:
            patterns.append({"bar": b, "family": fam_of[b][0], "similarity": fam_of[b][1],
                             "cells": {k: np.round(mat[b, i], 2).tolist() for i, k in enumerate(keys) if mat[b, i].any()}})
        families.sort(key=lambda f: -len(f["bars"]))
        # ------------------------------------------------------------ MIDI
        ctx.progress(0.9, "MIDI")
        notes = []
        for x in hits:
            base = VAR_SHIFT.get(x["cls"], [GM.get(x["cls"], 75)] * 3)["ABC".index(x["var"])]
            notes.append((x["t"], x["t"] + 0.08, base, int(30 + 97 * x["vel"])))
        tr = [{"name": "Drums", "channel": 9, "program": None, "notes": notes}]
        write_midi(ctx.out_dir / "drums.mid", T["beats"], tr, meter=meter)
        write_midi(ctx.out_dir / "drums_quantized.mid", T["beats"], tr, quantize_grid=grid, meter=meter)
        return {"method": method, "kit_stems": kit_method, "rows": rows, "hits": hits, "patterns": patterns, "main_patterns": families[:8],
                "n_families": len(families), "steps_per_bar": spb, "stems": stems_out,
                "midi": [{"file": "drums.mid", "label": "drums, played timing (GM map)"},
                         {"file": "drums_quantized.mid", "label": "drums, quantised to 16ths"}],
                "gm_map": {k: v for k, v in GM.items()}}
