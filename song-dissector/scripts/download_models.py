"""Download all ML model weights (and LarsNet's source) into the app folder.

Idempotent: files already present are skipped. Run via setup.ps1 / setup.sh, or:
    python scripts/download_models.py [--only demucs,beat_this,larsnet]
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dissector.paths import MODELS_DIR, THIRD_PARTY_DIR  # noqa: E402  (also sets TORCH_HOME)

LARSNET_RAW = "https://raw.githubusercontent.com/polimi-ispl/larsnet/main/"
LARSNET_FILES = ["larsnet.py", "unet.py", "config.yaml"]
LARSNET_WEIGHTS_ID = "1U8-5924B1ii1cjv9p0MTPzayb00P4qoL"
BEAT_THIS_URL = "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt"


def _download(url: str, dest: Path, desc: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {desc}: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "song-dissector-setup"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
        print()
    tmp.replace(dest)


def get_demucs(names=("htdemucs_ft", "htdemucs")) -> None:
    from demucs.pretrained import get_model

    for n in names:
        print(f"[demucs] fetching {n} (cached in {MODELS_DIR / 'torch'})")
        get_model(n)


def get_beat_this() -> None:
    dest = MODELS_DIR / "beat_this" / "final0.ckpt"
    if dest.exists():
        print("[beat_this] present")
        return
    _download(BEAT_THIS_URL, dest, "Beat This! final0 checkpoint")


def get_larsnet() -> None:
    code_dir = THIRD_PARTY_DIR / "larsnet"
    for fn in LARSNET_FILES:
        if not (code_dir / fn).exists():
            _download(LARSNET_RAW + fn, code_dir / fn, f"LarsNet source {fn}")
    wdir = MODELS_DIR / "larsnet"
    if (wdir / "pretrained_larsnet_models" / "kick").exists():
        print("[larsnet] weights present")
        return
    z = wdir / "larsnet_models.zip"
    if not z.exists():
        url = f"https://drive.usercontent.google.com/download?id={LARSNET_WEIGHTS_ID}&export=download&confirm=t"
        _download(url, z, "LarsNet weights (562 MB, CC BY-NC 4.0)")
    print("[larsnet] extracting")
    with zipfile.ZipFile(z) as zf:
        zf.extractall(wdir)
    # Normalise layout to <wdir>/pretrained_larsnet_models/<stem>/*.pth
    if not (wdir / "pretrained_larsnet_models").exists():
        for p in wdir.rglob("pretrained_larsnet_models"):
            shutil.move(str(p), str(wdir / "pretrained_larsnet_models"))
            break
    z.unlink()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="demucs,beat_this,larsnet")
    args = ap.parse_args()
    want = set(args.only.split(","))
    failed = []
    for name, fn in [("demucs", get_demucs), ("beat_this", get_beat_this), ("larsnet", get_larsnet)]:
        if name in want:
            try:
                fn()
            except Exception as e:  # keep going; the pipeline has classical fallbacks
                print(f"[{name}] FAILED: {e}")
                failed.append(name)
    if failed:
        print("Some models failed to download:", ", ".join(failed))
        print("The app still works; those modules fall back to classical DSP.")
        sys.exit(1)
    print("All models ready.")


if __name__ == "__main__":
    main()
