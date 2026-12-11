"""FastAPI web panel for the local VC4K generator.

Run on the GPU host and access it through an SSH tunnel:

    uvicorn vc4k.web:app --host 127.0.0.1 --port 8000
    ssh -L 8000:127.0.0.1:8000 <gpu-host>
"""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from .inference import ChartGenerator, GenerateRequest
from .osz import set_audio_filename

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
JOB_TTL_SECONDS = 60 * 60
CHECKPOINT = Path(os.environ.get("VC4K_CHECKPOINT", "exports/models/v5_stage2.pt"))
STATIC = Path(__file__).with_name("web") / "index.html"

app = FastAPI(title="VC4K", version="0.1")
_executor = ThreadPoolExecutor(max_workers=1)
_generator: ChartGenerator | None = None
_generator_error: str | None = None
_jobs: dict[str, "Job"] = {}
_lock = threading.Lock()


@dataclass
class Job:
    id: str
    mode: str
    status: str = "queued"
    message: str = "queued"
    created: float = field(default_factory=time.time)
    result: dict | None = None
    error: str | None = None
    work_dir: Path | None = None


def _get_generator() -> ChartGenerator:
    global _generator, _generator_error
    if _generator is not None:
        return _generator
    if _generator_error is not None:
        raise RuntimeError(_generator_error)
    try:
        _generator = ChartGenerator(CHECKPOINT, "auto")
        return _generator
    except Exception as error:
        _generator_error = str(error)
        raise


def _prune() -> None:
    now = time.time()
    stale = [job_id for job_id, job in _jobs.items() if now - job.created > JOB_TTL_SECONDS]
    for job_id in stale:
        job = _jobs.pop(job_id, None)
        if job and job.work_dir:
            shutil.rmtree(job.work_dir, ignore_errors=True)


async def _save_upload(upload: UploadFile, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with target.open("wb") as handle:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                handle.close()
                target.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="file too large (max 50 MB)")
            handle.write(chunk)
    if total == 0:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="empty upload")


def _run_job(job: Job, request: GenerateRequest) -> None:
    job.status = "running"
    job.message = "preparing input"
    try:
        generator = _get_generator()
        result = generator.generate(request, progress=lambda message: setattr(job, "message", message))
        job.status = "done"
        job.message = "done"
        job.result = {
            "output": str(result.output),
            "notes": result.notes,
            "bars": result.bars,
            "requested_star": result.requested_star,
            "estimated_star": result.estimated_star,
            "repair": None if result.gap_report is None else result.gap_report.summary(),
            "mode": result.mode,
        }
    except BaseException as error:
        job.status = "error"
        job.error = str(error)
        job.message = "failed"


def _extract_osz(path: Path, target: Path) -> Path:
    target.mkdir(parents=True, exist_ok=True)
    total = 0
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            total += info.file_size
            if total > 200 * 1024 * 1024:
                raise ValueError("osz expands to more than 200 MB")
            name = info.filename.replace("\\", "/")
            if name.startswith("/") or ".." in name.split("/"):
                raise ValueError("unsafe path in osz")
            dest = (target / name).resolve()
            if target.resolve() not in dest.parents and dest != target.resolve():
                raise ValueError("unsafe path in osz")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, dest.open("wb") as out:
                shutil.copyfileobj(source, out)
    charts = sorted(target.rglob("*.osu"))
    if not charts:
        raise ValueError("osz contains no .osu chart")
    return charts[0]


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return STATIC.read_text(encoding="utf-8")


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "checkpoint": str(CHECKPOINT), "jobs": len(_jobs)}


@app.post("/api/jobs")
async def create_job(
    mode: str = Form(...),
    file: UploadFile = File(...),
    chart_audio: UploadFile | None = File(None),
    star: float = Form(...),
    bpm: float | None = Form(None),
    offset_ms: float = Form(0.0),
    meter: int = Form(4),
    title: str | None = Form(None),
    artist: str | None = Form(None),
    creator: str = Form("VC4K"),
    seed: int = Form(0),
    style: str | None = Form(None),
    repair_min_gap: bool = Form(True),
    bar_gate: float = Form(0.5),
    bar_gate_min_rows: int = Form(1),
) -> dict:
    if mode not in ("audio", "chart"):
        raise HTTPException(status_code=400, detail="mode must be audio or chart")
    if not 0.1 <= star <= 12.0:
        raise HTTPException(status_code=400, detail="star must be between 0.1 and 12.0")
    if mode == "audio" and (bpm is None or bpm <= 0):
        raise HTTPException(status_code=400, detail="audio mode requires bpm > 0")
    if not 0.0 <= bar_gate < 1.0:
        raise HTTPException(status_code=400, detail="bar_gate must be in [0, 1)")
    if bar_gate_min_rows < 0:
        raise HTTPException(status_code=400, detail="bar_gate_min_rows must be >= 0")
    _prune()
    job_id = uuid.uuid4().hex
    work_dir = Path(tempfile.mkdtemp(prefix="vc4k-web-"))
    suffix = Path(file.filename or "upload").suffix.lower()
    if mode == "audio":
        target = work_dir / ("input" + (suffix or ".mp3"))
        request = GenerateRequest(
            star=star, audio=target, bpm=bpm, offset_ms=offset_ms, meter=meter,
            title=title, artist=artist, creator=creator, seed=seed, style=style,
            repair_min_gap=repair_min_gap, bar_gate=bar_gate,
            bar_gate_min_rows=bar_gate_min_rows, output=work_dir / "output.osz",
            work_dir=work_dir, device="auto", keep_work_dir=True,
        )
    else:
        if suffix not in (".osu", ".osz"):
            raise HTTPException(status_code=400, detail="chart mode expects a .osz or .osu file")
        beatmap_dir = work_dir / "beatmap"
        beatmap_dir.mkdir(parents=True, exist_ok=True)
        upload = work_dir / ("input" + suffix)
        await _save_upload(file, upload)
        if suffix == ".osz":
            target = _extract_osz(upload, beatmap_dir)
        else:
            target = beatmap_dir / "input.osu"
            shutil.copy2(upload, target)
            if chart_audio is not None and chart_audio.filename:
                audio_name = Path(chart_audio.filename).name or "audio.mp3"
                audio_path = beatmap_dir / audio_name
                await _save_upload(chart_audio, audio_path)
                text = target.read_text(encoding="utf-8-sig")
                target.write_text(set_audio_filename(text, audio_name), encoding="utf-8")
            else:
                raise HTTPException(
                    status_code=400,
                    detail="chart .osu mode needs the matching audio file, or upload an .osz",
                )
        request = GenerateRequest(
            star=star, chart=target, title=title, artist=artist, creator=creator,
            seed=seed, style=style, repair_min_gap=repair_min_gap,
            bar_gate=bar_gate, bar_gate_min_rows=bar_gate_min_rows,
            output=work_dir / "output.osz", work_dir=work_dir, device="auto",
            keep_work_dir=True,
        )
    if mode == "audio":
        await _save_upload(file, target)
    job = Job(id=job_id, mode=mode, work_dir=work_dir)
    with _lock:
        _jobs[job_id] = job
    _executor.submit(_run_job, job, request)
    return {"id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return {
        "id": job.id,
        "mode": job.mode,
        "status": job.status,
        "message": job.message,
        "elapsed": max(0.0, time.time() - job.created),
        "result": job.result,
        "error": job.error,
    }


@app.get("/api/jobs/{job_id}/download")
def download(job_id: str) -> FileResponse:
    job = _jobs.get(job_id)
    if job is None or job.status != "done" or job.work_dir is None:
        raise HTTPException(status_code=404, detail="result not ready")
    output = job.work_dir / "output.osz"
    if not output.exists():
        raise HTTPException(status_code=404, detail="output missing")
    return FileResponse(output, filename="vc4k-{}.osz".format(job.id[:8]), media_type="application/octet-stream")
