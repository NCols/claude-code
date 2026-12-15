"""Pipeline core: module registry, per-track storage, settings-hash caching, job runner.

Every analysis step is a `Module` subclass registered with `@register`. A module declares
- `name`, `deps` (other module names), `version`
- `default_params(preset)` -> dict of tunables (may depend on the genre preset)
- `corrections` -> which user-correction keys it consumes
- `run(ctx)` -> JSON-serialisable dict; may write artifacts (WAV/MIDI/NPY) into `ctx.out_dir`.

Cache key = sha1(version, effective params, used corrections, keys of deps). A re-analysis only
re-runs modules whose key changed (because their own settings changed, or an upstream key did).
Results live in  library/<track_id>/cache/<module>/<key>/result.json  (+ artifacts).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .paths import LIBRARY_DIR

REGISTRY: dict[str, type["Module"]] = {}


def register(cls):
    REGISTRY[cls.name] = cls
    return cls


class ModuleSkipped(Exception):
    """Raise from run() when a module cannot apply (e.g. no drums present)."""


class Module:
    name: str = ""
    deps: tuple[str, ...] = ()
    optional_deps: tuple[str, ...] = ()  # used if available, otherwise ignored
    version: str = "1"
    corrections: tuple[str, ...] = ()
    uses_preset: bool = True
    title: str = ""

    def default_params(self, preset: dict) -> dict:
        return {}

    def run(self, ctx: "Context") -> dict:  # pragma: no cover - abstract
        raise NotImplementedError


# ----------------------------------------------------------------------------- JSON helpers

def to_jsonable(o: Any, nd: int = 4) -> Any:
    if isinstance(o, dict):
        return {str(k): to_jsonable(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v, nd) for v in o]
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist(), nd)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        if not np.isfinite(f):
            return None
        return round(f, nd)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    return o


def _hash(obj: Any) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


# ----------------------------------------------------------------------------- Track storage

class Track:
    """A track folder in the library: source file, settings, corrections, cached module outputs."""

    def __init__(self, track_id: str, library: Path | None = None):
        self.id = track_id
        self.dir = (library or LIBRARY_DIR) / track_id
        self._lock = threading.Lock()

    # --- creation
    @classmethod
    def import_file(cls, src: Path, library: Path | None = None, copy: bool = True) -> "Track":
        src = Path(src)
        tid = file_sha1(src)
        t = cls(tid, library)
        t.dir.mkdir(parents=True, exist_ok=True)
        dst = t.dir / ("source" + src.suffix.lower())
        if not dst.exists():
            if copy:
                shutil.copy2(src, dst)
            else:
                dst = src
        meta = t.meta
        meta.setdefault("filename", src.name)
        meta.setdefault("imported_at", time.time())
        meta["source"] = dst.name if dst.parent == t.dir else str(dst)
        t.save_json("meta.json", meta)
        return t

    @property
    def source_path(self) -> Path:
        src = self.meta.get("source", "")
        p = Path(src)
        return p if p.is_absolute() else self.dir / src

    # --- small JSON files
    def load_json(self, name: str, default=None):
        p = self.dir / name
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
        return {} if default is None else default

    def save_json(self, name: str, data) -> None:
        p = self.dir / name
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(to_jsonable(data), indent=1), encoding="utf-8")
        tmp.replace(p)

    @property
    def meta(self) -> dict:
        return self.load_json("meta.json")

    @property
    def settings(self) -> dict:
        return self.load_json("settings.json")

    @property
    def corrections(self) -> dict:
        return self.load_json("corrections.json")

    @property
    def state(self) -> dict:
        return self.load_json("state.json")

    def update_state(self, module: str, **kw) -> None:
        with self._lock:
            st = self.state
            st.setdefault(module, {}).update(kw)
            self.save_json("state.json", st)

    # --- module outputs
    def module_dir(self, module: str, key: str) -> Path:
        return self.dir / "cache" / module / key

    def current_dir(self, module: str) -> Path | None:
        s = self.state.get(module, {})
        if s.get("status") == "done" and s.get("key"):
            d = self.module_dir(module, s["key"])
            if d.exists():
                return d
        return None

    def result(self, module: str) -> dict | None:
        d = self.current_dir(module)
        if d is None:
            return None
        p = d / "result.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def all_results(self) -> dict:
        return {m: r for m in REGISTRY if (r := self.result(m)) is not None}

    def artifact(self, module: str, name: str) -> Path | None:
        d = self.current_dir(module)
        if d is None:
            return None
        p = d / name
        return p if p.exists() else None

    def prune_cache(self) -> None:
        """Delete cached module outputs that are not current."""
        st = self.state
        root = self.dir / "cache"
        if not root.exists():
            return
        for mdir in root.iterdir():
            keep = st.get(mdir.name, {}).get("key")
            for kdir in mdir.iterdir():
                if kdir.name != keep:
                    shutil.rmtree(kdir, ignore_errors=True)


# ----------------------------------------------------------------------------- execution context

@dataclass
class Context:
    track: Track
    module: Module
    params: dict
    preset: dict
    corrections: dict
    out_dir: Path
    dep_dirs: dict[str, Path]
    dep_results: dict[str, dict]
    progress_cb: Callable[[float, str], None] = lambda f, m: None
    _cache: dict = field(default_factory=dict)

    def progress(self, frac: float, msg: str = "") -> None:
        self.progress_cb(max(0.0, min(1.0, frac)), msg)

    def dep(self, name: str) -> dict:
        if name not in self.dep_results:
            raise ModuleSkipped(f"dependency '{name}' not available")
        return self.dep_results[name]

    def has(self, name: str) -> bool:
        return name in self.dep_results

    def dep_file(self, name: str, fname: str) -> Path:
        d = self.dep_dirs.get(name)
        if d is None or not (d / fname).exists():
            raise ModuleSkipped(f"artifact {name}/{fname} not available")
        return d / fname

    def load_audio(self, name: str, fname: str, mono: bool = False):
        """Load a WAV artifact of a dependency as float32 (channels, samples)."""
        import soundfile as sf

        k = (name, fname, mono)
        if k not in self._cache:
            x, sr = sf.read(self.dep_file(name, fname), dtype="float32", always_2d=True)
            x = x.T
            if mono:
                x = x.mean(0)
            self._cache[k] = (x, sr)
        return self._cache[k]


# ----------------------------------------------------------------------------- runner

def topo_order(targets: list[str] | None = None) -> list[str]:
    targets = targets or list(REGISTRY)
    order: list[str] = []
    seen: set[str] = set()

    def visit(n: str, stack=()):
        if n in seen:
            return
        if n in stack:
            raise RuntimeError(f"dependency cycle at {n}")
        cls = REGISTRY[n]
        # preset-dependent modules run after genre detection (ordering only; not part of the cache key)
        order_deps = ("genre",) if cls.uses_preset and n != "genre" and "genre" in REGISTRY else ()
        for d in (*cls.deps, *cls.optional_deps, *order_deps):
            if d in REGISTRY:
                visit(d, (*stack, n))
        seen.add(n)
        order.append(n)

    for t in targets:
        visit(t)
    return order


def resolve_preset(track: Track, results: dict) -> tuple[str, dict]:
    from .presets import PRESETS

    s = track.settings
    name = s.get("preset") or "auto"
    if name == "auto":
        name = (results.get("genre") or {}).get("preset", "generic")
    return name, PRESETS.get(name, PRESETS["generic"])


@dataclass
class RunReport:
    ran: list[str] = field(default_factory=list)
    cached: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)


def run_pipeline(
    track: Track,
    targets: list[str] | None = None,
    force: list[str] | None = None,
    on_event: Callable[[str, dict], None] | None = None,
    log: Callable[[str], None] = print,
) -> RunReport:
    """Run (or reuse cached) modules for a track in dependency order."""
    on_event = on_event or (lambda m, d: None)
    force = set(force or [])
    rep = RunReport()
    settings = track.settings
    overrides = settings.get("params", {})
    corrections = track.corrections
    keys: dict[str, str] = {}
    dirs: dict[str, Path] = {}
    results: dict[str, dict] = {}
    order = topo_order(targets)
    src_hash = track.id

    for name in order:
        cls = REGISTRY[name]
        mod = cls()
        missing = [d for d in cls.deps if d not in results]
        if missing:
            msg = "needs " + ", ".join(missing)
            rep.skipped[name] = msg
            track.update_state(name, status="skipped", error=msg, key=None)
            on_event(name, {"status": "skipped", "error": msg})
            continue
        preset_name, preset = resolve_preset(track, results) if cls.uses_preset else ("-", {})
        params = {**mod.default_params(preset), **overrides.get(name, {})}
        used_corr = {k: corrections[k] for k in cls.corrections if k in corrections}
        avail_opt = [d for d in cls.optional_deps if d in results]
        key = _hash({
            "v": cls.version, "p": params, "c": used_corr, "src": src_hash,
            "deps": {d: keys[d] for d in (*cls.deps, *avail_opt)},
        })
        keys[name] = key
        out = track.module_dir(name, key)
        dirs[name] = out
        res_file = out / "result.json"
        if res_file.exists() and name not in force:
            results[name] = json.loads(res_file.read_text(encoding="utf-8"))
            track.update_state(name, status="done", key=key, error=None, progress=1.0)
            rep.cached.append(name)
            on_event(name, {"status": "cached", "progress": 1.0})
            continue

        if out.exists():
            shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)

        def cb(frac, msg, _n=name):
            track.update_state(_n, progress=frac, message=msg)
            on_event(_n, {"status": "running", "progress": frac, "message": msg})

        ctx = Context(
            track=track, module=mod, params=params, preset=preset, corrections=used_corr,
            out_dir=out, dep_dirs={d: dirs[d] for d in (*cls.deps, *avail_opt)},
            dep_results={d: results[d] for d in (*cls.deps, *avail_opt)}, progress_cb=cb,
        )
        track.update_state(name, status="running", key=key, progress=0.0, error=None, started=time.time())
        on_event(name, {"status": "running", "progress": 0.0})
        log(f"[{name}] running (key {key}, preset {preset_name})")
        t0 = time.time()
        try:
            res = mod.run(ctx) or {}
            res = to_jsonable(res)
            res["_meta"] = {"module": name, "version": cls.version, "key": key, "params": params,
                            "preset": preset_name, "elapsed_s": round(time.time() - t0, 2)}
            res_file.write_text(json.dumps(res), encoding="utf-8")
            results[name] = res
            track.update_state(name, status="done", progress=1.0, elapsed=time.time() - t0, message="")
            rep.ran.append(name)
            on_event(name, {"status": "done", "progress": 1.0})
            log(f"[{name}] done in {time.time() - t0:.1f}s")
        except ModuleSkipped as e:
            shutil.rmtree(out, ignore_errors=True)
            rep.skipped[name] = str(e)
            track.update_state(name, status="skipped", error=str(e), key=None)
            on_event(name, {"status": "skipped", "error": str(e)})
            log(f"[{name}] skipped: {e}")
        except Exception as e:  # keep the rest of the pipeline going
            shutil.rmtree(out, ignore_errors=True)
            tb = traceback.format_exc()
            rep.failed[name] = f"{e}"
            track.update_state(name, status="error", error=f"{type(e).__name__}: {e}", traceback=tb, key=None)
            on_event(name, {"status": "error", "error": str(e)})
            log(f"[{name}] FAILED: {e}\n{tb}")
    return rep
