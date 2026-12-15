"""Fast end-to-end smoke tests on a short synthetic track (DSP separation, so no Demucs run).

    .venv/bin/python -m pytest tests -q        (Windows: .venv\\Scripts\\python.exe -m pytest tests -q)

The full accuracy evaluation (with Demucs, all cases) is eval/run_eval.py; these tests only check that
every module runs, the cache works and the headline numbers are sane.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from dissector import modules  # noqa: F401  (registers modules)
from dissector.core import Track, run_pipeline
from dissector.synth import SynthSpec, save

SPEC = SynthSpec(bpm=126, key="A minor", sections=[("intro", 4, ["kick", "hats"]),
                                                   ("drop", 8, ["kick", "clap", "hats", "ohats", "perc", "bass", "arp", "pad"])],
                 seed=11)


@pytest.fixture(scope="module")
def track(tmp_path_factory):
    d = tmp_path_factory.mktemp("sd")
    wav = d / "smoke.wav"
    save(str(wav), SPEC)
    t = Track.import_file(wav, d / "library")
    t.save_json("settings.json", {"params": {"separation": {"method": "dsp"}, "lead": {"crepe": False}}})
    rep = run_pipeline(t, None, log=lambda s: None)
    assert not rep.failed, rep.failed
    return t


def test_tempo(track):
    T = track.result("tempo")
    assert abs(T["bpm"] - 126) < 0.5
    assert T["meter"] == 4


def test_drums_and_groove(track):
    D = track.result("drums")
    classes = {h["cls"] for h in D["hits"]}
    assert "kick" in classes and ({"hat_closed", "hat_open"} & classes)
    G = track.result("groove")
    assert 0.45 < G["swing"]["ratio16"] < 0.56


def test_harmony_and_bass(track):
    H = track.result("harmony")
    assert H["key"]["tonic"] in ("A", "C")  # A minor or its relative major on such a short excerpt
    B = track.result("bass")
    assert len(B["notes"]) > 10


def test_report_and_html(track):
    R = track.result("report")
    assert R["items"] and R["summary"]
    from dissector.report_html import build_report

    html = build_report(track)
    assert html.startswith("<!DOCTYPE html>") and "Why it works" in html


def test_cache_reuse(track):
    rep = run_pipeline(track, None, log=lambda s: None)
    assert not rep.ran, f"expected everything cached, re-ran {rep.ran}"


def test_results_are_json(track):
    for m, r in track.all_results().items():
        json.dumps(r)
        assert isinstance(r, dict), m
    assert np.isfinite(track.result("mix")["lufs_integrated"])
