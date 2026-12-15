"""CLI:  python -m dissector analyze <file> [--modules tempo,drums] [--force tempo] [--library DIR]
       python -m dissector list
       python -m dissector show <track_id> <module>
Every module is individually runnable: --modules X runs X and (cached) dependencies only."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    from . import modules  # noqa: F401  (register)
    from .core import REGISTRY, Track, run_pipeline
    from .paths import LIBRARY_DIR

    ap = argparse.ArgumentParser(prog="dissector")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("file")
    a.add_argument("--modules", default="")
    a.add_argument("--force", default="")
    a.add_argument("--library", default=None)
    a.add_argument("--preset", default=None)
    sub.add_parser("list")
    s = sub.add_parser("show")
    s.add_argument("track")
    s.add_argument("module")
    args = ap.parse_args(argv)
    lib = Path(args.library) if getattr(args, "library", None) else LIBRARY_DIR
    if args.cmd == "analyze":
        t = Track.import_file(Path(args.file), lib)
        if args.preset:
            st = t.settings
            st["preset"] = args.preset
            t.save_json("settings.json", st)
        targets = [m for m in args.modules.split(",") if m] or None
        rep = run_pipeline(t, targets, force=[m for m in args.force.split(",") if m])
        print(json.dumps({"track": t.id, "ran": rep.ran, "cached": rep.cached, "failed": rep.failed,
                          "skipped": rep.skipped}, indent=1))
        return 1 if rep.failed else 0
    if args.cmd == "list":
        for d in sorted(lib.iterdir()) if lib.exists() else []:
            if (d / "meta.json").exists():
                print(d.name, json.loads((d / "meta.json").read_text()).get("filename"))
        return 0
    if args.cmd == "show":
        r = Track(args.track, lib).result(args.module)
        print(json.dumps(r, indent=1)[:20000])
        return 0


if __name__ == "__main__":
    sys.exit(main())
