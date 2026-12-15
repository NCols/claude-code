#!/usr/bin/env bash
APP="$(cd "$(dirname "$0")" && pwd)"
export TORCH_HOME="$APP/models/torch"
cd "$APP" && exec "$APP/.venv/bin/python" -m server --host 127.0.0.1 --port "${PORT:-8765}" "$@"
