# Song Dissector

A local, open-source tool that takes an audio file (focus: EDM, techno, electro, bass music, dubstep, acid,
synthwave) and breaks it down the way a producer would: stems, tempo grid, groove, the drum kit piece by
piece, kick tuning, bass and lead lines as MIDI, key and chords, acid filter behaviour, arrangement,
mix (loudness, width, sidechain) and sound design. Everything ends in a "why it works" report where every
claim is backed by a number you can click to hear on the timeline.

Everything runs on your machine. No uploads, no accounts. Only free / open-source software and models.

## Contents

- [Quick start (Windows 10/11)](#quick-start-windows-1011)
- [Using it](#using-it)
- [What it measures and how](#what-it-measures-and-how)
- [Measured accuracy](#measured-accuracy-synthetic-tracks-with-known-ground-truth)
- [Known limits](#known-limits)
- [Development](#development)
- [Licenses](#licenses)

## Quick start (Windows 10/11)

1. Put this folder where you want it (e.g. `D:\SongDissector`). **Everything is installed inside it**:
   Python, packages, ffmpeg, model weights and caches. Nothing goes to `C:\` or your user profile, except
   the files you analyse. Count on about 6 GB with CUDA PyTorch.
2. Double-click **`setup.bat`**. It runs `setup.ps1`, which:
   - downloads `uv` (Python manager) and installs Python 3.12 into `tools\`
   - downloads a static ffmpeg into `tools\ffmpeg` (falls back to `winget` if that fails)
   - creates `.venv` and installs PyTorch with CUDA if `nvidia-smi` finds a GPU (else CPU)
   - installs the Python packages
   - downloads the models (Demucs, Beat This!, LarsNet; ~1.1 GB) into `models\`
   - runs a self-check

   Options: `setup.ps1 -Cpu` (force CPU), `-SkipModels`, `-Reinstall`.
3. Double-click **`start.bat`**. The server starts on `http://127.0.0.1:8765` and your browser opens.
   Only localhost is served.

Linux/macOS (used for development): `./setup.sh` then `./start.sh`.

**Speed.** Estimate, not yet measured on a GPU: a 6-minute track should take a few minutes on an RTX-class GPU. Most of that is Demucs with 2
shifts. On CPU (measured here) expect roughly 3–5× the track length. Every result is cached, and changing one setting re-runs only
the modules affected.

## Using it

- **Library page.** Drag & drop files (or pick a folder for batch analysis). Each track shows its BPM,
  key, genre preset and analysis state.
- **Track page.**
  - **Timeline.** One synced view with click-to-seek and a playhead. Lanes: waveform with sections and
    transition markers, spectrogram (with f0 / filter-cutoff overlays), drum grid, bass and lead piano
    rolls, chord/key lane, energy curves, acid filter curves, sidechain pump, microtiming.
  - **Navigation.** Shift-drag on the timeline to loop a bar range (snapped to bars). Keys: `Space`
    play/pause, `L` loop on/off, `F` follow.
  - **Stem mixer.** Solo/mute/volume per stem: drums, bass, sub, mid-bass, music, vocals, plus the drum
    kit stems. Playback is sample-synced.
  - **Panels.** Overview, the "why it works" report (claims with jump links), drums, groove, harmony,
    bass & lead & acid, mix & sound design, corrections, export.
  - **Confidence.** Shown everywhere as coloured bars; low-confidence pitch regions are shaded in the
    piano rolls.
  - **Genre preset.** Auto-detected (techno, electro, house, trance, acid, dubstep, dnb, synthwave,
    breaks, generic), with an override. Presets change detector defaults (tempo prior, kick band,
    phrase length, wobble/acid expectations).
  - **Corrections.** Fix the downbeat, BPM or meter, or the key. Only the modules that depend on the
    correction re-run.
- **Downloads.**
  - every stem as 24-bit WAV
  - MIDI: drums (GM map, played and quantised), bass, lead, lead+pads, all notes, chords
  - all results as JSON
  - a self-contained HTML report (one file, no internet needed)
  - everything as a single zip
- **Compare mode.** Two tracks side by side: tempo, groove, structure bars, spectral balance, hat
  timing.
- **Command line.**

  ```
  .venv\Scripts\python.exe -m dissector analyze "my track.mp3"
  .venv\Scripts\python.exe -m dissector analyze "my track.mp3" --modules drums,groove --preset techno
  .venv\Scripts\python.exe -m dissector list
  ```

  Results go to `library\<track-id>\` (`cache\<module>\<settings-hash>\result.json` plus WAV/MIDI files).

## What it measures and how

| Module | Method (all classical DSP unless noted) | Outputs |
|---|---|---|
| preprocess | ffmpeg decode → 44.1 kHz float; mid/side; LUFS; lowpass detection (spots MP3 band-limits, so codec artifacts aren't read as musical features) | levels, codec cutoff, analysis band, spectrogram |
| tempo | **Beat This!** (ML) activations → metrical level; DP beat tracker; constant-tempo line fit or drift curve; kick-attack phase anchoring; downbeats from the ML downbeat activation + 4/4 prior | BPM, drift, beats, downbeats, bars, half/double readings with confidence |
| genre | rules on BPM, kick pattern, backbeat, sub share, timbre | preset + scores |
| separation | **Demucs htdemucs_ft** (ML, 2 shifts on GPU) + DSP sub/mid-bass crossover; HPSS fallback without ML | drums, bass, sub, mid-bass, other, vocals (24-bit WAV) |
| drums | band-limited onset detection on the drum stem (low / mid / high), energy-rise gates, decay measured to the background level, clap burst test, k-means variants; **LarsNet** (ML) for kit listening stems | every hit with class/variant/velocity/microtiming, per-bar grid, pattern families, drum MIDI |
| kick | median template of isolated kicks: pitch track (sweep + settled fundamental), envelope, click/body ratio, key relation, kick/sub overlap | tuning, decay, clash report |
| groove | per-class swing (relative to the class's own on-grid hits), microtiming medians/spreads per step, accents, LHL syncopation, bar-pattern repetition | swing %, ms offsets, syncopation, variations |
| harmony | CQT chroma (tuning-corrected) of music + bass stems; key from Krumhansl/Temperley profiles re-ranked by tonic-chord evidence; 9 chord qualities, beat-synchronous Viterbi HMM | key/mode + confidence, Camelot/Open Key, chords, Roman numerals, loop, chord MIDI |
| bass | **torchcrepe** (ML; pYIN fallback) + sub-octave fix + onset-split note segmentation, slides; LFO/wobble rate vs tempo divisions | notes + MIDI, f0 curve, low-confidence regions, sub share, wobble sync |
| lead | **Basic Pitch** (ML, ONNX) → pads vs lead split → skyline; CREPE agreement as confidence; arp detection (regular grid-locked notes over ≥2 pitches) | lead/pad MIDI, arps with rate/gate/direction |
| acid | harmonic amplitudes at k·f0 × k (removes the saw roll-off) → resonant peak and cutoff per frame; per-note envelope sweep; accents; slides | acid score, cutoff/resonance curves |
| structure | bar self-similarity (MFCC, chroma, stem levels, kick/bass presence) + element-change novelty, 4/8-bar phrase prior, clustering → A/B/C, rule-based functions | sections (intro/build/drop/breakdown/...), phrasing, transitions (risers, sweeps, rolls, impacts, pre-drop gaps), energy/density curves |
| mix | EBU R128 integrated/LRA, 4× oversampled true peak, crest, PLR; side/mid per band and per stem; spectral balance per section; sidechain from kick-aligned envelopes per octave band of the non-drum stems | loudness, width, balance, sidechain depth/attack/release/shape |
| sounddesign | onset-aligned envelopes, harmonic density (distortion), harmonic-peak width (detune/unison in cents), free-decay slopes (RT60), plateau-then-cut test (gated reverb) | per-element metrics + descriptions |
| report | rules over all results; every claim lists its evidence and confidence | "why it works" |

Every module can be run on its own (`--modules`). Each declares its dependencies and caches its result under
a hash of its own settings plus its inputs.

## Measured accuracy (synthetic tracks with known ground truth)

`eval/run_eval.py` renders five synthetic tracks with `dissector/synth.py`. Each comes with exact ground
truth: every hit, note, chord, section, swing amount, microtiming offset and sidechain setting. The
full pipeline runs on the **mix**, including Demucs, and is scored against that truth.

| case | content |
|---|---|
| base | 128 BPM, A minor |
| swing | 122 BPM, 60% swing, D minor |
| fast | 174 BPM, F minor |
| slow_major | 100 BPM, C major, ±1 BPM drift |
| acid | 130 BPM, E minor, 303-style line |

All five use a distorted bass, a detuned pad, a quiet 16th-note arp, sidechain, risers and rolls.

| metric | base | swing | fast | slow_major | acid |
|---|---|---|---|---|---|
| Tempo: BPM error | +0.000 | +0.000 | +0.003 | -0.015 | +0.000 |
| Beat F (±70 ms) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Downbeat F | 0.99 | 0.99 | 0.99 | 1.00 | 0.99 |
| Mean abs beat offset (ms) | 0.1 | 0.1 | 2.1 | 2.7 | 0.1 |
| Drums: any-onset F | 0.92 | 0.85 | 0.90 | 0.93 | 0.91 |
| Drums: mean class F | 0.90 | 0.92 | 0.89 | 0.95 | 0.76 |
| Kick pitch error (cents) | +2 | +2 | +96 | +0 | +14 |
| Swing 16th true → est | 0.5 → 0.5 | 0.6 → 0.6 | 0.5 → 0.494 | 0.5 → 0.5 | 0.5 → 0.5 |
| Hat offset true → est (ms) | 8.0 → 7.86 | 0 → 0.15 | -5 → -2.57 | 12 → 12.04 | 8.0 → 7.82 |
| Key correct | ✓ | ✓ | ✓ | ✓ | ✓ |
| Chord root accuracy | 0.93 | 0.94 | 0.93 | 0.92 | 0.78 |
| Bass note F | 1.00 | 1.00 | 1.00 | 1.00 | 0.89 |
| Lead note F | 0.52 | 0.52 | 0.42 | 0.57 | 0.46 |
| Lead onset F | 0.73 | 0.78 | 0.71 | 0.72 | 0.71 |
| Acid score (only 'acid' is acid) | 0.16 | 0.17 | 0.22 | 0.09 | 0.82 |
| Structure boundary F | 0.89 | 0.89 | 0.89 | 0.89 | 0.89 |
| Section function accuracy | 0.97 | 0.97 | 0.81 | 0.97 | 0.97 |
| Sidechain depth true → est (dB) | 9.0 → 4.8 | 9.0 → 6.4 | 6 → 1.9 | 12 → 5.9 | 9.0 → 2.1 |
| Sidechain release true → est (ms) | 180.0 → 122 | 180.0 → 129 | 180.0 → 10 | 180.0 → 173 | 180.0 → 15 |

Per drum class F (±30 ms):

| case | kick | clap | snare | hat_closed | hat_open | perc |
|---|---|---|---|---|---|---|
| base | 0.94 | 0.91 | 0.74 | 0.90 | 0.98 | 0.91 |
| swing | 0.97 | 0.78 | 0.86 | 0.90 | 0.98 | 1.00 |
| fast | 0.93 | 0.94 | 0.79 | 0.85 | 0.97 | 0.86 |
| slow_major | 0.98 | 0.96 | 0.91 | 0.90 | 0.98 | 0.96 |
| acid | 0.96 | 0.82 | 0.89 | 0.90 | 0.98 | 0.00 |

A real-track run (the Vitalic reference) is written up in [eval/RESULTS.md](eval/RESULTS.md).

Matching windows:
- **Beats:** ±70 ms F-measure.
- **Drums:** ±30 ms F-measure per class.
- **Notes:** onset within 50 ms and the exact semitone (mir_eval).
- **Chords:** root accuracy per 50 ms frame, scored where harmonic instruments play.
- **Structure:** boundaries within ±2 beats.

Reference track (Vitalic, "Follow Me" intro, 186 s MP3), which has no ground truth: see
[`eval/RESULTS.md`](eval/RESULTS.md) for what the tool reports and how plausible it is.

## Known limits

- **Separation drives everything downstream.** Demucs stems leak, so drum classes, sidechain depth
  and lead notes suffer when elements overlap in frequency. Sidechain depth reads about 50–70% of the
  true value on Demucs stems, because bleed fills the duck. Treat it as a lower bound.
- **Lead transcription** under loud sustained pads is the weakest part: note F ≈ 0.4–0.6 on the
  synthetic cases, mostly octave and pad-note confusions. Arp rate and gate are reliable even when
  individual pitches aren't.
- **Drums.**
  - Snare vs clap is decided by the multi-burst test. Layered snare+clap reads as clap.
  - Toms only come from the low-band peak frequency.
  - Ride vs crash isn't separated: both read as "cymbal".
  - A tonal perc can be missed when an acid line occupies the same band.
- **Harmony.** Major/minor quality is ambiguous for power chords and open fifths (reported as "5").
  Modes other than major/minor are suggested from the pitch profile and are only as good as the
  chroma. Key confidence is low for atonal or very distorted tracks, and the report says so.
- **Kick tuning** is the settled pitch of the body. Very short kicks (<60 ms) give low confidence.
- **Structure labels** are rule-based for EDM forms (intro/build/drop/breakdown/outro/verse). Pop
  verse/chorus forms get "verse"/"drop".
- **Tempo** assumes 4/4 by default. Other meters are detected from downbeats but are less tested.
  Tempo ramps are followed by the DP tracker but aren't modelled explicitly.
- **MP3/AAC inputs.** The codec lowpass (e.g. 16 kHz) is detected and the spectral analyses stop
  there. "Air" and brightness values above the cutoff aren't reported as musical.
- **LarsNet** drum-kit stems are for listening only. On electronic kits they are poor, so drum
  detection doesn't use them.
- **CPU-only.** Allow ~3–4× the track length for the full pipeline. CREPE uses its tiny model on CPU
  (full on CUDA).

## Development

- Tests:
  - `python -m pytest tests -q`: fast end-to-end smoke test (DSP separation, ~1 min).
  - `python eval/run_eval.py ...`: full accuracy evaluation.
- Add a module: create `dissector/modules/<name>.py` with a `Module` subclass, then add it to `MODULES`
  in `dissector/modules/__init__.py`. Bump `version` whenever its output changes.
- The UI is plain ES modules in `web/js` (no build step).
- `CLAUDE.md` has notes for continuing development with Claude Code.

### VS Code

Run `setup.bat` once, then open the folder in VS Code (*File → Open Folder*). `.vscode/` already holds:

- **Interpreter.** It points to `.venv\Scripts\python.exe`. If VS Code asks, pick it: *Python: Select Interpreter*.
- **Terminal environment.** New terminals get `ffmpeg` from `tools\ffmpeg\bin` on PATH and
  `TORCH_HOME=models\torch`.
- **Run and Debug (F5).** Three launch targets:
  - **Server**: open http://127.0.0.1:8765 yourself.
  - **Analyze a file**: asks for a path.
  - **Synthetic eval**.
- **Testing panel.** Runs pytest on `tests/`.
- **Recommended extensions.** Python, Python Debugger, Claude Code.

## Licenses

**This project.** No license file has been added yet: pick one before sharing the code. Third-party models and code keep their own licenses:

- **Demucs:** MIT.
- **Beat This!:** MIT.
- **Basic Pitch:** Apache-2.0.
- **torchcrepe:** MIT.
- **LarsNet:** weights are CC BY-NC 4.0, which means non-commercial use only. Its code is downloaded
  to `third_party/` at setup and isn't redistributed here.
- **ffmpeg:** GPL build, downloaded at setup.
