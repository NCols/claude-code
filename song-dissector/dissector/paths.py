"""Filesystem locations. Everything lives inside the app folder unless overridden.

Environment overrides (all optional):
  SD_LIBRARY_DIR  - where analyses/stems are stored   (default: <app>/library)
  SD_MODELS_DIR   - where ML weights are stored       (default: <app>/models)
  SD_FFMPEG       - path to ffmpeg executable          (default: <app>/tools/ffmpeg/bin/ffmpeg[.exe] or PATH)
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
LIBRARY_DIR = Path(os.environ.get("SD_LIBRARY_DIR", APP_DIR / "library"))
MODELS_DIR = Path(os.environ.get("SD_MODELS_DIR", APP_DIR / "models"))
THIRD_PARTY_DIR = APP_DIR / "third_party"
WEB_DIR = APP_DIR / "web"

# Keep torch hub downloads (Demucs weights) inside the app folder.
os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "torch"))
os.environ.setdefault("HF_HOME", str(MODELS_DIR / "hf"))
os.environ.setdefault("TQDM_DISABLE", "1")


def ffmpeg_exe() -> str:
    env = os.environ.get("SD_FFMPEG")
    if env:
        return env
    exe = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    local = APP_DIR / "tools" / "ffmpeg" / "bin" / exe
    if local.exists():
        return str(local)
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise RuntimeError("ffmpeg not found. Run setup.ps1 (Windows) or install ffmpeg and put it on PATH.")


def ffprobe_exe() -> str:
    ff = Path(ffmpeg_exe())
    probe = ff.with_name(ff.name.replace("ffmpeg", "ffprobe"))
    return str(probe) if probe.exists() else (shutil.which("ffprobe") or "ffprobe")
