# Song Dissector – notes for Claude Code

Local tool that dissects an audio file (electronic music focus) into stems, groove, drums, bass/lead,
harmony, structure, mix and sound design, with a browser UI. Everything runs locally; free/open-source
only. Read README.md for user-facing setup/usage and the accuracy table.

## Layout
- `dissector/` – analysis library (no web code)
  - `core.py` – module registry, `Track` (library folder), `Context`, cache keys, `run_pipeline`
  - `modules/*.py` – one file per analysis module; `modules/__init__.py` `MODULES` sets import order
  - `dsp.py` (I/O + DSP helpers), `ml.py` (all ML model wrappers, optional), `pitch.py`, `drumdetect.py`,
    `midi.py`, `presets.py` (genre presets), `synth.py` (synthetic tracks with ground truth), `report_html.py`
- `server/app.py` – FastAPI + background worker; `web/` – plain ES-module JS UI (no build step)
- `eval/run_eval.py` – renders synthetic cases, runs the pipeline, scores against ground truth
- `setup.ps1` / `start.ps1` (Windows), `setup.sh` / `start.sh` (Linux/mac); all tools, Python, caches
  and models live inside this folder (`tools/`, `.venv/`, `models/`, `third_party/` – all git-ignored)

## Conventions
- A module = class with `name`, `deps`, `optional_deps`, `version`, `default_params(preset)`, `run(ctx)`
  returning a JSON-able dict; files go to `ctx.out_dir`. Expose stems as `"stems": [...]` and MIDI as
  `"midi": [{"file", "label"}]` – the server lists/downloads those automatically.
- **Bump `version` whenever a module's output changes**: the cache key is (version, params, corrections,
  dep keys, source hash). Changes in helper files (`dsp.py`, `pitch.py`, ...) do NOT invalidate caches
  by themselves – bump the versions of the modules that use them (or run with `--force <module>`).
- Every module must run (or raise `ModuleSkipped`) when optional deps / ML models are missing.
- Numbers shown to the user should come with a confidence or evidence; the report module only states
  claims backed by module results.
- Don't commit audio, stems, model weights, `third_party/` code (LarsNet has no license file).

## Commands
- Analyse: `.venv/bin/python -m dissector analyze <file> [--modules a,b] [--force a] [--preset techno]`
  (Windows: `.venv\Scripts\python.exe -m dissector ...`)
- Server: `./start.sh` or `start.bat` → http://127.0.0.1:8765
- Eval: `.venv/bin/python eval/run_eval.py --modules tempo,drums,harmony,bass,lead,acid,kick,groove,structure,mix`
  (add `--cases base,acid`, `--force drums`); results in `eval/out/results.json`
- Self-check: `python -m dissector.selfcheck`; lint: `pyflakes dissector server eval`

## Known weak spots (good next steps)
- Lead transcription under loud pads (Basic Pitch skyline, note F ~0.5 on the synthetic mixes).
- Sidechain depth on Demucs stems reads ~half the true depth (stem bleed fills the duck).
- Perc detection when an acid line shares the mid band; LarsNet stems are poor on synthetic kits.
- Structure function labels are rule-based (EDM-centric: intro/build/drop/breakdown/outro).
