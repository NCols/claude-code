"""Self-contained HTML report (filled in by the report module; placeholder until it exists)."""
from __future__ import annotations

import html
import json


def build_report(track) -> str:
    res = track.all_results()
    return f"<!DOCTYPE html><meta charset=utf-8><title>{html.escape(track.meta.get('filename', ''))}</title><pre>{html.escape(json.dumps({k: {kk: vv for kk, vv in v.items() if not isinstance(vv, list)} for k, v in res.items()}, indent=1))}</pre>"
