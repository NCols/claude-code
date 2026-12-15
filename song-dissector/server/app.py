"""FastAPI server: local-only REST API + static web UI.

Analysis runs in one background worker thread (GPU-friendly, one track at a time); the UI polls
/api/tracks/{id}/status for per-module progress.
"""
from __future__ import annotations

import io
import json
import queue
import shutil
import tempfile
import threading
import time
import zipfile
from pathlib import Path

from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from dissector import modules  # noqa: F401  (registers modules)
from dissector.core import REGISTRY, Track, run_pipeline, topo_order
from dissector.ml import status as ml_status
from dissector.paths import LIBRARY_DIR, WEB_DIR
from dissector.presets import PRESETS

AUDIO_EXT = {".mp3", ".wav", ".flac", ".aiff", ".aif", ".ogg", ".m4a", ".opus", ".wma", ".aac"}


# ----------------------------------------------------------------------------- job worker

class Worker:
    def __init__(self):
        self.q: queue.Queue = queue.Queue()
        self.jobs: dict[str, dict] = {}  # track_id -> job record
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, track_id: str, targets=None, force=None) -> dict:
        with self.lock:
            job = self.jobs.get(track_id)
            if job and job["state"] in ("queued", "running"):
                job["pending_rerun"] = True
                return job
            order = topo_order(targets)
            job = {"track": track_id, "state": "queued", "queued_at": time.time(), "targets": targets,
                   "force": force or [], "modules": {m: {"status": "pending", "progress": 0.0} for m in order},
                   "log": []}
            self.jobs[track_id] = job
        self.q.put(track_id)
        return job

    def _loop(self):
        while True:
            tid = self.q.get()
            job = self.jobs[tid]
            job["state"] = "running"
            job["started_at"] = time.time()
            tr = Track(tid)

            def on_event(m, d, job=job):
                job["modules"].setdefault(m, {}).update(d)

            def log(s, job=job):
                job["log"] = (job["log"] + [s])[-200:]
                print(s, flush=True)

            try:
                rep = run_pipeline(tr, job["targets"], force=job["force"], on_event=on_event, log=log)
                job["report"] = {"ran": rep.ran, "cached": rep.cached, "failed": rep.failed, "skipped": rep.skipped}
                job["state"] = "done"
            except Exception as e:  # pragma: no cover
                job["state"] = "error"
                job["error"] = str(e)
            job["finished_at"] = time.time()
            if job.pop("pending_rerun", False):
                self.jobs.pop(tid, None)
                self.submit(tid, job["targets"])


WORKER: Worker | None = None


def worker() -> Worker:
    global WORKER
    if WORKER is None:
        WORKER = Worker()
    return WORKER


# ----------------------------------------------------------------------------- app

app = FastAPI(title="Song Dissector", docs_url="/api/docs")
_ML_STATUS: dict = {}


def _warm():
    _ML_STATUS.update(ml_status())  # importing torch & friends takes a few seconds; do it once at startup


threading.Thread(target=_warm, daemon=True).start()


def _track(tid: str) -> Track:
    if "/" in tid or "\\" in tid or ".." in tid:
        raise HTTPException(400, "bad id")
    t = Track(tid)
    if not (t.dir / "meta.json").exists():
        raise HTTPException(404, "unknown track")
    return t


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/info")
def info():
    return {"ml": _ML_STATUS or ml_status(), "presets": {k: v["label"] for k, v in PRESETS.items()},
            "modules": [{"name": n, "title": REGISTRY[n].title or n, "deps": list(REGISTRY[n].deps)} for n in topo_order()],
            "library": str(LIBRARY_DIR)}


@app.get("/api/tracks")
def list_tracks():
    out = []
    if LIBRARY_DIR.exists():
        for d in LIBRARY_DIR.iterdir():
            if not (d / "meta.json").exists():
                continue
            t = Track(d.name)
            meta, st = t.meta, t.state
            summ = {"id": d.name, "filename": meta.get("filename"), "imported_at": meta.get("imported_at"),
                    "modules_done": sum(1 for v in st.values() if v.get("status") == "done"),
                    "modules_total": len(REGISTRY)}
            for m, keys in [("tempo", ["bpm"]), ("harmony", ["key"]), ("genre", ["preset", "confidence"]),
                            ("preprocess", ["duration", "lufs_integrated"])]:
                r = t.result(m)
                if r:
                    for k in keys:
                        summ[f"{m}.{k}"] = r.get(k)
            job = worker().jobs.get(d.name)
            summ["job"] = job["state"] if job else None
            out.append(summ)
    out.sort(key=lambda s: -(s.get("imported_at") or 0))
    return out


@app.post("/api/tracks")
async def upload(file: UploadFile = File(...), analyze: bool = True):
    suffix = Path(file.filename or "audio").suffix.lower()
    if suffix not in AUDIO_EXT:
        raise HTTPException(400, f"unsupported file type {suffix}")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / (Path(file.filename).name)
        with open(p, "wb") as f:
            shutil.copyfileobj(file.file, f)
        t = Track.import_file(p)
    if analyze:
        worker().submit(t.id)
    return {"id": t.id}


@app.post("/api/batch")
def batch(body: dict = Body(...)):
    folder = Path(body.get("folder", "")).expanduser()
    if not folder.is_dir():
        raise HTTPException(400, f"not a folder: {folder}")
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in AUDIO_EXT)
    ids = []
    for p in files:
        t = Track.import_file(p, copy=bool(body.get("copy", False)))
        worker().submit(t.id)
        ids.append({"id": t.id, "file": p.name})
    return {"queued": ids}


@app.get("/api/tracks/{tid}")
def get_track(tid: str):
    t = _track(tid)
    return JSONResponse({"id": tid, "meta": t.meta, "settings": t.settings, "corrections": t.corrections,
                         "state": {k: {kk: vv for kk, vv in v.items() if kk != "traceback"} for k, v in t.state.items()},
                         "results": t.all_results()})


@app.get("/api/tracks/{tid}/status")
def status(tid: str):
    t = _track(tid)
    job = worker().jobs.get(tid)
    return {"job": job, "state": {k: {kk: vv for kk, vv in v.items() if kk != "traceback"} for k, v in t.state.items()}}


@app.post("/api/tracks/{tid}/analyze")
def analyze(tid: str, body: dict = Body(default={})):
    t = _track(tid)
    s = t.settings
    if "preset" in body:
        s["preset"] = body["preset"]
    if "params" in body:
        s.setdefault("params", {})
        for m, pv in body["params"].items():
            s["params"].setdefault(m, {}).update(pv)
    t.save_json("settings.json", s)
    job = worker().submit(tid, body.get("modules"), body.get("force"))
    return {"job": job["state"]}


@app.post("/api/tracks/{tid}/corrections")
def corrections(tid: str, body: dict = Body(...)):
    """Merge user corrections (e.g. {"grid": {"downbeat_shift": 1}}, {"key": "A minor"}) and re-run."""
    t = _track(tid)
    c = t.corrections
    for k, v in body.items():
        if v is None:
            c.pop(k, None)
        elif isinstance(v, dict) and isinstance(c.get(k), dict):
            c[k].update(v)
            c[k] = {kk: vv for kk, vv in c[k].items() if vv is not None}
        else:
            c[k] = v
    t.save_json("corrections.json", c)
    worker().submit(tid)
    return {"corrections": c}


@app.delete("/api/tracks/{tid}")
def delete_track(tid: str):
    t = _track(tid)
    shutil.rmtree(t.dir)
    return {"deleted": tid}


@app.delete("/api/tracks/{tid}/stems")
def delete_stems(tid: str):
    """Free disk space: delete WAV stems but keep the analysis results."""
    t = _track(tid)
    n = 0
    for p in (t.dir / "cache").rglob("*.wav"):
        if p.name != "mix.wav":
            p.unlink()
            n += 1
    return {"deleted_files": n}


@app.get("/api/tracks/{tid}/source")
def source(tid: str):
    t = _track(tid)
    return FileResponse(t.source_path)


@app.get("/api/tracks/{tid}/files/{module}/{name}")
def artifact(tid: str, module: str, name: str):
    t = _track(tid)
    if "/" in name or ".." in name:
        raise HTTPException(400)
    p = t.artifact(module, name)
    if p is None:
        raise HTTPException(404, "artifact not available")
    return FileResponse(p)


def stems_index(t: Track) -> list[dict]:
    """All stem WAVs produced by any module (module results list them under 'stems')."""
    out = []
    for m, r in t.all_results().items():
        for s in r.get("stems", []) if isinstance(r, dict) else []:
            out.append({**s, "module": m, "url": f"/api/tracks/{t.id}/files/{m}/{s['file']}"})
    return out


@app.get("/api/tracks/{tid}/stems")
def stems(tid: str):
    return stems_index(_track(tid))


@app.get("/api/tracks/{tid}/download/{kind}")
def download(tid: str, kind: str):
    t = _track(tid)
    buf = io.BytesIO()
    base = Path(t.meta.get("filename", tid)).stem
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        if kind in ("stems", "all"):
            for s in stems_index(t):
                p = t.artifact(s["module"], s["file"])
                if p:
                    z.write(p, f"stems/{s['name']}.wav", compress_type=zipfile.ZIP_STORED)
        if kind in ("midi", "all"):
            for m, r in t.all_results().items():
                for f in r.get("midi", []):
                    p = t.artifact(m, f["file"])
                    if p:
                        z.write(p, f"midi/{f['file']}")
        if kind in ("json", "all"):
            z.writestr("analysis.json", json.dumps(t.all_results(), indent=1))
        if kind in ("report", "all"):
            from dissector.report_html import build_report

            z.writestr(f"{base}-report.html", build_report(t))
    buf.seek(0)
    return StreamingResponse(buf, media_type="application/zip",
                             headers={"Content-Disposition": f'attachment; filename="{base}-{kind}.zip"'})


@app.get("/api/tracks/{tid}/report.html")
def report_html(tid: str, download: bool = False):
    from dissector.report_html import build_report

    t = _track(tid)
    html = build_report(t)
    if download:
        base = Path(t.meta.get("filename", tid)).stem
        return Response(html, media_type="text/html",
                        headers={"Content-Disposition": f'attachment; filename="{base}-report.html"'})
    return HTMLResponse(html)


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


app.mount("/web", StaticFiles(directory=str(WEB_DIR)), name="web")
