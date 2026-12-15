#!/usr/bin/env bash
# Linux/macOS setup (used for development and CI). Mirrors setup.ps1: everything inside this folder.
set -euo pipefail
APP="$(cd "$(dirname "$0")" && pwd)"
export UV_PYTHON_INSTALL_DIR="$APP/tools/python" UV_CACHE_DIR="$APP/tools/uv-cache" TORCH_HOME="$APP/models/torch"
command -v uv >/dev/null || python3 -m pip install --user uv
uv python install 3.12
[ -x "$APP/.venv/bin/python" ] || uv venv "$APP/.venv" --python 3.12
PY="$APP/.venv/bin/python"
"$PY" -c "import torch, torchaudio" 2>/dev/null || uv pip install --python "$PY" torch torchaudio
uv pip install --python "$PY" -r "$APP/requirements.txt"
uv pip install --python "$PY" --no-deps "basic-pitch==0.4.0"
command -v ffmpeg >/dev/null || echo "WARNING: install ffmpeg (apt install ffmpeg / brew install ffmpeg)"
[ "${1:-}" = "--skip-models" ] || "$PY" "$APP/scripts/download_models.py" || true
"$PY" -m dissector.selfcheck
