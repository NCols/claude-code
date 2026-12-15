"""Print markdown tables from eval/out/results.json (pasted into README.md / eval/RESULTS.md)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

res = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "out" / "results.json").read_text())
cases = [c for c in ("base", "swing", "fast", "slow_major", "acid") if c in res]


def g(c, m, k, fmt="{:.2f}"):
    v = res[c].get(m, {}).get(k)
    if v is None:
        return "–"
    if isinstance(v, bool):
        return "✓" if v else "✗"
    if isinstance(v, (int, float)):
        return fmt.format(v)
    return str(v)


rows = [
    ("Tempo: BPM error", "tempo", "bpm_err", "{:+.3f}"),
    ("Beat F (±70 ms)", "tempo", "beat_F", "{:.2f}"),
    ("Downbeat F", "tempo", "downbeat_F", "{:.2f}"),
    ("Mean abs beat offset (ms)", "tempo", "beat_offset_ms_abs", "{:.1f}"),
    ("Drums: any-onset F", "drums", "any_onset_F", "{:.2f}"),
    ("Drums: mean class F", "drums", "mean_class_F", "{:.2f}"),
    ("Kick pitch error (cents)", "kick", "err_cents", "{:+.0f}"),
    ("Swing 16th true → est", "groove", None, None),
    ("Hat offset true → est (ms)", "groove", None, None),
    ("Key correct", "harmony", "key_correct", None),
    ("Chord root accuracy", "harmony", "chord_root_acc", "{:.2f}"),
    ("Bass note F", "bass", "note_F", "{:.2f}"),
    ("Lead note F", "lead", "note_F", "{:.2f}"),
    ("Lead onset F", "lead", "onset_F", "{:.2f}"),
    ("Acid score (only 'acid' is acid)", "acid", "acid_score", "{:.2f}"),
    ("Structure boundary F", "structure", "boundary_F", "{:.2f}"),
    ("Section function accuracy", "structure", "func_acc", "{:.2f}"),
    ("Sidechain depth true → est (dB)", "mix", None, None),
    ("Sidechain release true → est (ms)", "mix", None, None),
]
print("| metric | " + " | ".join(cases) + " |")
print("|---|" + "---|" * len(cases))
for label, m, k, fmt in rows:
    cells = []
    for c in cases:
        if k is None:
            r = res[c].get(m, {})
            if label.startswith("Swing"):
                cells.append(f"{r.get('swing16_true', '–')} → {r.get('swing16_est', '–')}")
            elif label.startswith("Hat"):
                cells.append(f"{r.get('hat_offset_true_ms', '–')} → {r.get('hat_offset_est_ms', '–')}")
            elif "depth" in label:
                cells.append(f"{r.get('sc_depth_true_db', '–')} → {r.get('sc_depth_est_db', '–')}")
            else:
                cells.append(f"{r.get('sc_release_true_ms', '–')} → {r.get('sc_release_est_ms', '–')}")
        else:
            cells.append(g(c, m, k, fmt) if fmt else g(c, m, k))
    print(f"| {label} | " + " | ".join(cells) + " |")
print()
print("Per drum class F (±30 ms):")
print()
classes = ["kick", "clap", "snare", "hat_closed", "hat_open", "perc"]
print("| case | " + " | ".join(classes) + " |")
print("|---|" + "---|" * len(classes))
for c in cases:
    d = res[c].get("drums", {})
    print(f"| {c} | " + " | ".join(f"{d.get(k, {}).get('F', 0):.2f}" if isinstance(d.get(k), dict) else "–" for k in classes) + " |")
