# services/api/main.py  — fixed StaticFiles mount + backward-compat audio_path/video_path keys
import uuid, json, os
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from typing import Optional, List
import redis

app = FastAPI(title="SynesthAI")

# Mount static assets at /static only — never mount StaticFiles at "/"
# (a root mount intercepts ALL paths including POST /jobs → 404)
static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
if os.path.isdir(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
OUTPUT_DIR = "/output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_redis():
    return redis.Redis(
        host=REDIS_HOST, port=REDIS_PORT,
        socket_timeout=None, socket_connect_timeout=10,
        decode_responses=False,
    )


@app.get("/")
async def index():
    path = os.path.join(static_dir, "index.html")
    if not os.path.exists(path):
        raise HTTPException(404, "index.html not found in static/")
    return FileResponse(path)


@app.post("/jobs")
async def create_job(
    audio_files:      List[UploadFile] = File(...),
    video_files:      List[UploadFile] = File(...),
    user_prompt:      str            = Form(""),
    style_preset:     str            = Form("euphoric"),
    cut_density:      str            = Form("moderate"),
    chaos_factor:     float          = Form(0.5),
    effect_intensity: float          = Form(0.7),
    linearity:        float          = Form(75.0),
    target_duration:  int            = Form(240),
    resolution:       str            = Form("1920x1080"),
    fps:              int            = Form(24),
    transition_style: str            = Form("dissolve"),
    vfx_pack:         Optional[str]  = Form(None),
    clip_markers:     Optional[str]  = Form(None),
):
    job_id = str(uuid.uuid4())
    r = get_redis()

    # Parse clip_markers safely
    parsed_markers = []
    if clip_markers:
        try:
            parsed_markers = json.loads(clip_markers)
            if not isinstance(parsed_markers, list):
                parsed_markers = []
        except (json.JSONDecodeError, ValueError):
            parsed_markers = []

    # Save uploaded files to shared /data volume
    job_dir = f"/data/jobs/{job_id}"
    os.makedirs(job_dir, exist_ok=True)

    audio_paths, video_paths = [], []
    for f in audio_files:
        p = os.path.join(job_dir, f.filename)
        with open(p, "wb") as out:
            out.write(await f.read())
        audio_paths.append(p)

    for f in video_files:
        p = os.path.join(job_dir, f.filename)
        with open(p, "wb") as out:
            out.write(await f.read())
        video_paths.append(p)

    config = {
        "job_id":           job_id,

        # ── Singular keys for backward compatibility with existing agents ──
        # audio_agent/main.py uses job["audio_path"] (singular string)
        # video_agent/main.py uses job["video_path"] (singular string)
        # Keep these so existing agent code doesn't KeyError on startup.
        "audio_path":       audio_paths[0] if audio_paths else "",
        "video_path":       video_paths[0] if video_paths else "",

        # ── Plural keys for multi-file support ─────────────────────────────
        "audio_paths":      audio_paths,
        "video_paths":      video_paths,

        "user_prompt":      user_prompt,
        "style_preset":     style_preset,
        "cut_density":      cut_density,
        "chaos_factor":     chaos_factor,
        "effect_intensity": effect_intensity,
        "linearity":        linearity / 100.0,
        "target_duration":  target_duration,
        "resolution":       resolution,
        "fps":              fps,
        "transition_style": transition_style,
        "vfx_pack":         vfx_pack or "",
        "clip_markers":     parsed_markers,
    }

    r.set(f"job:status:{job_id}", "queued")
    r.rpush("jobs:audio", json.dumps(config))

    return JSONResponse({
        "job_id":           job_id,
        "status":           "queued",
        "markers_received": len(parsed_markers),
    })


@app.get("/jobs/{job_id}")
async def get_job(job_id: str):
    r = get_redis()
    status = r.get(f"job:status:{job_id}")
    if status is None:
        raise HTTPException(404, "Job not found")
    status = status.decode() if isinstance(status, bytes) else status
    result = {"job_id": job_id, "status": status}
    if status == "failed":
        err = r.get(f"job:error:{job_id}")
        result["error"] = err.decode() if err else "unknown"
    return JSONResponse(result)


@app.get("/jobs/{job_id}/download")
async def download_job(job_id: str):
    path = os.path.join(OUTPUT_DIR, f"{job_id}.mp4")
    if not os.path.exists(path):
        raise HTTPException(404, "Output not ready yet")
    return FileResponse(
        path,
        media_type="video/mp4",
        filename=f"synesthai_{job_id[:8]}.mp4",
    )
