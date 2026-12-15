"""Thin wrappers around the open-source ML models. Each loader is lazy and cached; callers catch
`MLUnavailable` and fall back to classical DSP.

Models (all run locally):
  - Demucs htdemucs_ft  (MIT)        : drums / bass / other / vocals
  - Beat This! final0   (MIT)        : beat + downbeat activations
  - LarsNet             (CC BY-NC 4.0 weights): kick / snare / toms / hihat / cymbals from a drum stem
  - torchcrepe full     (MIT)        : monophonic f0 + periodicity
  - Basic Pitch (ONNX)  (Apache-2.0) : polyphonic note events
"""
from __future__ import annotations

import functools
import sys
import tempfile
from pathlib import Path

import numpy as np

from .paths import MODELS_DIR, THIRD_PARTY_DIR


class MLUnavailable(RuntimeError):
    pass


@functools.lru_cache(None)
def torch_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def status() -> dict:
    """Which models are installed (used by the UI and selfcheck)."""
    out = {"device": torch_device()}
    try:
        import torch  # noqa: F401

        out["torch"] = True
    except ImportError:
        out["torch"] = False
    hub = MODELS_DIR / "torch" / "hub" / "checkpoints"
    out["demucs"] = hub.exists() and any(hub.glob("*.th"))
    out["beat_this"] = (MODELS_DIR / "beat_this" / "final0.ckpt").exists()
    out["larsnet"] = (MODELS_DIR / "larsnet" / "pretrained_larsnet_models" / "kick").exists() and \
        (THIRD_PARTY_DIR / "larsnet" / "larsnet.py").exists()
    try:
        import torchcrepe  # noqa: F401

        out["torchcrepe"] = True
    except ImportError:
        out["torchcrepe"] = False
    try:
        import basic_pitch  # noqa: F401
        import onnxruntime  # noqa: F401

        out["basic_pitch"] = True
    except ImportError:
        out["basic_pitch"] = False
    return out


# ----------------------------------------------------------------------------- Demucs

@functools.lru_cache(2)
def _demucs_model(name: str):
    try:
        from demucs.pretrained import get_model
    except ImportError as e:
        raise MLUnavailable(f"demucs not installed: {e}")
    import os

    # weights are downloaded once by setup; never hit the network at analysis time
    prev = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        m = get_model(name)
    except Exception as e:
        raise MLUnavailable(f"demucs model {name} unavailable: {e}")
    finally:
        if prev is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev
    m.eval()
    return m


def demucs_separate(x: np.ndarray, sr: int, model: str = "htdemucs_ft", shifts: int = 1,
                    overlap: float = 0.25, progress=None) -> dict[str, np.ndarray]:
    import torch
    from demucs.apply import apply_model

    from .dsp import resample

    m = _demucs_model(model)
    if sr != m.samplerate:
        x = resample(x, sr, m.samplerate)
    if x.shape[0] == 1:
        x = np.repeat(x, 2, 0)
    wav = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    wav = (wav - mean) / std
    dev = torch_device()
    if progress:
        progress(0.05, f"Demucs {model} on {dev}")
    with torch.no_grad():
        out = apply_model(m, wav[None], shifts=shifts, split=True, overlap=overlap, progress=False,
                          device=dev, num_workers=0)[0]
    out = out * std + mean
    res = {}
    for i, s in enumerate(m.sources):
        y = out[i].cpu().numpy().astype(np.float32)
        res[s] = resample(y, m.samplerate, sr) if sr != m.samplerate else y
    return res


# ----------------------------------------------------------------------------- Beat This!

@functools.lru_cache(1)
def _beat_this():
    try:
        from beat_this.inference import Audio2Frames
    except ImportError as e:
        raise MLUnavailable(f"beat_this not installed: {e}")
    ckpt = MODELS_DIR / "beat_this" / "final0.ckpt"
    if not ckpt.exists():
        raise MLUnavailable("Beat This! checkpoint missing (run scripts/download_models.py)")
    return Audio2Frames(checkpoint_path=str(ckpt), device=torch_device(), float16=False)


def beat_this_activations(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Returns (beat_prob, downbeat_prob, frame_rate=50)."""
    import torch

    a2f = _beat_this()
    mono = x.mean(0) if x.ndim == 2 else x
    beat_logits, db_logits = a2f(mono.astype(np.float32), sr)
    sig = lambda t: torch.sigmoid(t.float()).cpu().numpy()  # noqa: E731
    return sig(beat_logits), sig(db_logits), 50.0


# ----------------------------------------------------------------------------- LarsNet

@functools.lru_cache(1)
def _larsnet():
    code = THIRD_PARTY_DIR / "larsnet"
    wdir = MODELS_DIR / "larsnet"
    if not (code / "larsnet.py").exists() or not (wdir / "pretrained_larsnet_models").exists():
        raise MLUnavailable("LarsNet not installed (run scripts/download_models.py)")
    import yaml

    cfg = yaml.safe_load((code / "config.yaml").read_text())
    for stem, rel in cfg["inference_models"].items():
        cfg["inference_models"][stem] = str(wdir / rel)
    tmp_cfg = Path(tempfile.gettempdir()) / "sd_larsnet_config.yaml"
    tmp_cfg.write_text(yaml.safe_dump(cfg))
    sys.path.insert(0, str(code))
    try:
        from larsnet import LarsNet  # type: ignore
    finally:
        sys.path.remove(str(code))
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        return LarsNet(wiener_filter=True, wiener_exponent=1.0, config=str(tmp_cfg), device=torch_device())


def larsnet_separate(drums: np.ndarray, sr: int) -> dict[str, np.ndarray]:
    """Split a drum stem into kick/snare/toms/hihat/cymbals (Wiener-filtered so stems sum to input)."""
    import torch

    from .dsp import resample

    net = _larsnet()
    x = resample(drums, sr, net.sr) if sr != net.sr else drums
    if x.ndim == 1:
        x = np.stack([x, x])
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        out = net(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)))
    res = {}
    for k, v in out.items():
        y = v.cpu().numpy().astype(np.float32)
        res[k] = resample(y, net.sr, sr) if sr != net.sr else y
    return res


# ----------------------------------------------------------------------------- torchcrepe

def crepe_f0(x: np.ndarray, sr: int, fmin: float = 30.0, fmax: float = 1000.0, hop_s: float = 0.01,
             model: str = "auto", batch: int = 2048) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (times, f0_hz, periodicity in [0,1]). model "auto" = full on CUDA, tiny on CPU (~15x faster)."""
    try:
        import torch
        import torchcrepe
    except ImportError as e:
        raise MLUnavailable(f"torchcrepe not installed: {e}")
    from .dsp import resample

    mono = x.mean(0) if x.ndim == 2 else x
    y = resample(mono, sr, 16000)
    # digital silence makes CREPE's per-frame normalisation divide 0/0 -> NaN, which the Viterbi decoder
    # then spreads over the whole track: add inaudible dither
    y = y + np.random.default_rng(0).standard_normal(len(y)) * 1e-6
    hop = int(round(hop_s * 16000))
    audio = torch.from_numpy(y.astype(np.float32))[None]
    dev = torch_device()
    if model == "auto":
        model = "full" if dev == "cuda" else "tiny"
    # CREPE's lowest pitch bin is 31.7 Hz (B0 is 30.9 Hz); a lower fmin indexes out of range and returns -inf
    fmin = max(float(fmin), 32.0)
    with torch.no_grad():
        f0, per = torchcrepe.predict(audio, 16000, hop, fmin, fmax, model, return_periodicity=True,
                                     batch_size=batch, device=dev, decoder=torchcrepe.decode.weighted_argmax)
    f0 = f0[0].cpu().numpy()
    per = per[0].cpu().numpy()
    f0 = np.nan_to_num(f0)
    per = np.nan_to_num(per)
    # weighted-argmax + 5-frame median on log-f0 instead of torchcrepe's Viterbi: its banded transition
    # (max ~11 bins / frame) turns legato jumps into glides, and it returned all -inf on some real stems
    from scipy.ndimage import median_filter

    f0 = np.exp(median_filter(np.log(np.maximum(f0, 1.0)), size=5, mode="nearest"))
    per = torchcrepe.filter.median(torch.from_numpy(per)[None], 3)[0].numpy()
    t = np.arange(len(f0)) * hop / 16000
    return t, f0, per


# ----------------------------------------------------------------------------- Basic Pitch

def basic_pitch_notes(x: np.ndarray, sr: int, onset_threshold: float = 0.5, frame_threshold: float = 0.3,
                      min_note_ms: float = 80, fmin: float | None = None, fmax: float | None = None):
    """Polyphonic note events [(start, end, midi, amplitude)] using the bundled ONNX model."""
    try:
        import logging

        logging.getLogger().setLevel(logging.ERROR)
        import basic_pitch
        from basic_pitch.inference import predict
    except ImportError as e:
        raise MLUnavailable(f"basic-pitch not installed: {e}")
    from .dsp import write_wav

    onnx = Path(basic_pitch.__file__).parent / "saved_models" / "icassp_2022" / "nmp.onnx"
    if not onnx.exists():
        raise MLUnavailable("Basic Pitch ONNX model missing")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "in.wav"
        write_wav(p, x.mean(0) if x.ndim == 2 else x, sr, subtype="FLOAT")
        _, _, events = predict(str(p), str(onnx), onset_threshold=onset_threshold,
                               frame_threshold=frame_threshold, minimum_note_length=min_note_ms,
                               minimum_frequency=fmin, maximum_frequency=fmax, multiple_pitch_bends=False,
                               melodia_trick=True)
    return [(float(s), float(e), int(p), float(a)) for (s, e, p, a, *_rest) in events]
