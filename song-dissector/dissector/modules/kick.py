"""Kick: fundamental (tuning), pitch sweep, decay, click, and kick/sub-bass overlap.

The main kick variant's clean hits (no other kick within 150 ms) are aligned on their attack and
median-averaged, which cancels most bass bleed. Pitch is tracked on the averaged template with
a zero-padded STFT peak (parabolic interpolation) between 30 and 200 Hz.
"""
from __future__ import annotations

import numpy as np

from ..core import Module, register
from ..dsp import EPS, NOTE_NAMES, hz_to_midi, lowpass, midi_name


def note_of(hz: float) -> tuple[str, float]:
    m = float(hz_to_midi(hz))
    n = int(round(m))
    return midi_name(n), (m - n) * 100


@register
class Kick(Module):
    name = "kick"
    title = "Kick analysis"
    deps = ("drums", "separation")
    optional_deps = ("harmony", "bass")
    version = "5"

    def default_params(self, preset):
        lo, hi = preset.get("kick_band", (30, 150))
        return {"fmin": float(lo), "fmax": 200.0, "max_hits": 64, "template_ms": 600}

    def run(self, ctx):
        p = ctx.params
        D = ctx.dep("drums")
        kicks = [h for h in D["hits"] if h["cls"] == "kick"]
        if len(kicks) < 4:
            from ..core import ModuleSkipped

            raise ModuleSkipped("fewer than 4 kick hits detected")
        main_var = max({h["var"] for h in kicks}, key=lambda v: sum(1 for h in kicks if h["var"] == v))
        kt = np.array([h["t"] for h in kicks])
        cand = [h for h in kicks if h["var"] == main_var]
        # isolated & loud hits
        iso = [h for h in cand if np.sum(np.abs(kt - h["t"]) < 0.15) == 1]
        iso.sort(key=lambda h: -h["vel"])
        sel = iso[: p["max_hits"]] or cand[: p["max_hits"]]
        drums, sr = ctx.load_audio("separation", "drums.wav", mono=True)
        L = int(p["template_ms"] / 1000 * sr)
        segs = []
        for h in sel:
            i = int(h["t"] * sr) - int(0.002 * sr)
            if 0 <= i and i + L <= len(drums):
                segs.append(drums[i:i + L])
        if not segs:
            from ..core import ModuleSkipped

            raise ModuleSkipped("no usable kick segments")
        S = np.array(segs)
        # sign/polarity is consistent for the same sample; median keeps the common waveform
        tmpl = np.median(S, axis=0)
        np.save(ctx.out_dir / "kick_template.npy", tmpl.astype(np.float32))
        # envelope (1 ms)
        hop = sr // 1000
        env = np.sqrt(np.convolve(tmpl ** 2, np.ones(hop) / hop, mode="same")[::hop] + EPS)
        edb = 20 * np.log10(env / env.max() + EPS)
        pk = int(np.argmax(edb))
        d20 = np.where(edb[pk:] < -20)[0]
        d40 = np.where(edb[pk:] < -40)[0]
        # pitch track on the body (low-passed)
        body = lowpass(tmpl, 400, sr)
        n_fft, step = 8192, int(0.004 * sr)
        win = int(0.06 * sr)  # >= 3 cycles of a 50 Hz body
        times, freqs, levels = [], [], []
        for i in range(0, len(body) - win, step):
            seg = body[i:i + win] * np.hanning(win)
            X = np.abs(np.fft.rfft(seg, n_fft))
            f = np.fft.rfftfreq(n_fft, 1 / sr)
            band = (f >= p["fmin"]) & (f <= p["fmax"])
            k = int(np.argmax(X * band))
            if 0 < k < len(X) - 1:
                a, b, c = np.log(X[k - 1] + EPS), np.log(X[k] + EPS), np.log(X[k + 1] + EPS)
                k = k + 0.5 * (a - c) / (a - 2 * b + c + EPS)
            times.append((i + win / 2) / sr)
            freqs.append(k * sr / n_fft)
            levels.append(20 * np.log10(np.sqrt(np.mean(body[i:i + win] ** 2)) + EPS))
        times, freqs, levels = np.array(times), np.array(freqs), np.array(levels)
        lv_ok = levels > levels.max() - 25
        # the settled pitch = the late half of the audible body (the sweep is still moving early on)
        t_end = times[lv_ok].max() if lv_ok.any() else times.max()
        settle = (times > max(0.06, 0.5 * t_end)) & lv_ok
        f0 = float(np.median(freqs[settle])) if settle.any() else float(np.median(freqs[lv_ok]))
        f_start = float(freqs[np.argmax(lv_ok)]) if lv_ok.any() else f0
        within = np.where((np.abs(freqs - f0) < 0.1 * f0) & lv_ok)[0]
        sweep_ms = float(times[within[0]] * 1000) if len(within) else 0.0
        # robust spread (MAD): low-level tail frames with drum bleed shouldn't dominate
        stab = float(1.4826 * np.median(np.abs(freqs[settle] - f0))) if settle.sum() > 2 else 99.0
        conf = float(np.clip(1 - stab / max(f0 * 0.08, 1e-3), 0, 1)) * float(np.clip(len(segs) / 16, 0.3, 1))
        note, cents = note_of(f0)
        # click vs body
        X = np.abs(np.fft.rfft(tmpl[: int(0.012 * sr)] * np.hanning(int(0.012 * sr)), 4096)) ** 2
        fx = np.fft.rfftfreq(4096, 1 / sr)
        click_db = 10 * np.log10((X[fx > 1000].sum() + EPS) / (X[(fx > 30) & (fx < 200)].sum() + EPS))
        out = {
            "fundamental_hz": f0, "note": f"{note} {cents:+.0f}c", "midi": float(hz_to_midi(f0)), "sweep_start_hz": f_start,
            "sweep_ms": sweep_ms, "decay_20db_ms": float(d20[0]) if len(d20) else None,
            "decay_40db_ms": float(d40[0]) if len(d40) else None, "click_db": float(click_db), "n_hits_averaged": len(segs),
            "variant": main_var, "confidence": conf, "envelope_db": np.round(edb[:500:4], 1),
            "pitch_track": {"t_ms": np.round(times * 1000, 1), "hz": np.round(freqs, 1)},
        }
        # relation to the key
        H = ctx.dep_results.get("harmony")
        if H and H.get("key"):
            tonic = NOTE_NAMES.index(H["key"]["tonic"]) if H["key"]["tonic"] in NOTE_NAMES else None
            if tonic is not None:
                iv = (int(round(hz_to_midi(f0))) - tonic) % 12
                names = {0: "tonic", 7: "fifth", 5: "fourth", 3: "minor third", 4: "major third", 10: "minor seventh",
                         9: "sixth", 8: "minor sixth", 2: "second", 1: "minor second", 11: "major seventh", 6: "tritone"}
                out["key_relation"] = f"{names[iv]} of {H['key']['label']}"
                out["key_interval"] = iv
                from .harmony import MODES

                out["in_key"] = iv in MODES.get(H["key"]["mode"], MODES["aeolian"])
        # ---- kick / sub-bass overlap
        try:
            bass, _ = ctx.load_audio("separation", "bass.wav", mono=True)
            out["bass_clash"] = self._clash(bass, drums, sr, kt, f0, out.get("decay_20db_ms") or 200, ctx.dep_results.get("bass"))
        except Exception as e:  # bass stem missing: skip quietly
            out["bass_clash"] = {"summary": f"not measured ({e})", "clash": False}
        return out

    @staticmethod
    def _clash(bass, drums, sr, kick_times, f0, decay_ms, B):
        lp_b = lowpass(bass, 150, sr)
        lp_k = lowpass(drums, 150, sr)
        w = int(min(decay_ms, 250) / 1000 * sr)
        pre = int(0.12 * sr)
        ratios, ducks = [], []
        for t in kick_times:
            i = int(t * sr)
            if i - pre < 0 or i + w + pre > len(bass):
                continue
            eb = np.mean(lp_b[i:i + w] ** 2) + EPS
            ek = np.mean(lp_k[i:i + w] ** 2) + EPS
            eb_pre = np.mean(lp_b[i - pre:i - int(0.01 * sr)] ** 2) + EPS
            ratios.append(10 * np.log10(eb / ek))
            ducks.append(10 * np.log10(eb / eb_pre))
        if not ratios:
            return {"summary": "not enough kicks", "clash": False}
        r = float(np.median(ratios))
        duck = float(np.median(ducks))
        interval = None
        if B and B.get("notes"):
            # most common bass pitch-class sounding during kicks
            pcs = []
            for t in kick_times:
                for n in B["notes"]:
                    if n["s"] <= t + 0.02 and n["e"] > t:
                        pcs.append(int(round(n["m"])) % 12)
                        break
            if pcs:
                kpc = int(round(hz_to_midi(f0))) % 12
                interval = int(np.bincount([(pc - kpc) % 12 for pc in pcs]).argmax())
        clash = r > -6 and duck > -3 and (interval is None or interval not in (0, 5, 7))
        parts = [f"sub-bass is {r:+.1f} dB vs the kick during the kick's body",
                 f"bass level during kicks {duck:+.1f} dB vs just before (ducking)" if duck < -1 else "bass is not ducked under the kick"]
        if interval is not None:
            parts.append(f"typical kick→bass interval: {interval} semitones")
        verdict = "potential clash (both occupy the sub at once, not consonant)" if clash else \
            ("kick owns the sub (bass ducked/absent under it)" if r < -6 or duck < -3 else "overlap is consonant")
        return {"bass_vs_kick_db": r, "bass_duck_db": duck, "interval": interval, "clash": bool(clash),
                "summary": f"{verdict}; " + "; ".join(parts)}
