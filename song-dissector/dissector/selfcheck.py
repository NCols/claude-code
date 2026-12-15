"""`python -m dissector.selfcheck` - verify ffmpeg, packages and models after setup."""
from __future__ import annotations

import sys


def main() -> int:
    ok = True
    from . import paths

    try:
        ff = paths.ffmpeg_exe()
        print(f"[ok]   ffmpeg: {ff}")
    except RuntimeError as e:
        print(f"[FAIL] {e}")
        ok = False
    for mod in ["numpy", "scipy", "librosa", "soundfile", "soxr", "pyloudnorm", "mido", "fastapi", "uvicorn"]:
        try:
            m = __import__(mod)
            print(f"[ok]   {mod} {getattr(m, '__version__', '')}")
        except ImportError as e:
            print(f"[FAIL] {mod}: {e}")
            ok = False
    from .ml import status

    st = status()
    print(f"[info] torch device: {st['device']}")
    for k in ["demucs", "beat_this", "larsnet", "torchcrepe", "basic_pitch"]:
        print(f"[{'ok' if st[k] else 'warn'}]{' ' if st[k] else ''} {k}{'' if st[k] else ' missing -> classical fallback'}")
    print("Self-check", "passed" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
