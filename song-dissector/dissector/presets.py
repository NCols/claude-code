"""Genre presets: frequency bands, tempo priors and detection thresholds.

A preset is chosen automatically by the `genre` module (rule-based, with confidence) and can be
overridden per track in the UI. Modules read the values they need in `default_params(preset)`;
because the cache key includes the *effective* params, switching presets only re-runs modules
whose parameters actually change.
"""
from __future__ import annotations

BASE = {
    "label": "Generic electronic",
    # tempo prior for choosing between half/double readings (log-normal centre, width in octaves)
    "tempo_center": 125.0,
    "tempo_width": 0.5,
    "half_time_feel": False,
    # drum bands (Hz)
    "kick_band": (30, 150),
    "snare_band": (150, 4000),
    "hat_band": (6000, 16000),
    "open_hat_min_s": 0.12,       # hat decay longer than this => open hat
    "onset_delta": 0.08,          # peak-picking threshold (normalised novelty units)
    "sub_cutoff": 60.0,           # sub / mid-bass split
    "bass_fmax": 400.0,
    "expect_wobble": False,
    "expect_acid": False,
    "swing_expected": False,
    "phrase_bars": 16,
}


def _p(**kw):
    d = dict(BASE)
    d.update(kw)
    return d


PRESETS: dict[str, dict] = {
    "generic": _p(),
    "techno": _p(label="Techno", tempo_center=132, tempo_width=0.3, phrase_bars=16),
    "electro": _p(label="Electro / electroclash", tempo_center=128, tempo_width=0.3),
    "house": _p(label="House", tempo_center=124, tempo_width=0.25, swing_expected=True, phrase_bars=8),
    "trance": _p(label="Trance", tempo_center=138, tempo_width=0.25, phrase_bars=16),
    "acid": _p(label="Acid", tempo_center=130, tempo_width=0.3, expect_acid=True, bass_fmax=800.0),
    "dubstep": _p(label="Dubstep / bass music (half-time)", tempo_center=140, tempo_width=0.2,
                  half_time_feel=True, expect_wobble=True, kick_band=(35, 120), bass_fmax=600.0,
                  phrase_bars=16),
    "dnb": _p(label="Drum & bass", tempo_center=172, tempo_width=0.15, kick_band=(35, 140),
              open_hat_min_s=0.09, onset_delta=0.06),
    "synthwave": _p(label="Synthwave / retro", tempo_center=100, tempo_width=0.3, phrase_bars=8,
                    open_hat_min_s=0.15),
    "breaks": _p(label="Breakbeat / electro-breaks", tempo_center=130, tempo_width=0.3, swing_expected=True),
}
