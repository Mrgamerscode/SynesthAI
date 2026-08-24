import os
import json
import time
import redis
from renderer import render_edl
from shared.schemas import EditDecisionList

REDIS_URL = os.environ.get("REDIS_URL", "redis://redis:6379")
INPUT_QUEUE = "jobs:render"
OUTPUT_PREFIX = "result:render"

r = redis.Redis.from_url(REDIS_URL, decode_responses=True, socket_timeout=None)

print("[renderer] Connected to Redis. Listening for jobs...", flush=True)

while True:
    try:
        result = r.blpop(INPUT_QUEUE, timeout=0)
    except Exception as e:
        print(f"[renderer] Redis error, retrying in 3s: {e}", flush=True)
        time.sleep(3)
        continue

    if result is None:
        continue

    _, raw = result

    try:
        job = json.loads(raw)
        job_id = job["job_id"]

        # audio_path: renderer expects singular path; sync agent may send
        # 'audio_path' (str) or 'audio_paths' (list) depending on version.
        audio_path = job.get("audio_path") or ""
        if not audio_path:
            ap = job.get("audio_paths", [])
            if isinstance(ap, list) and ap:
                audio_path = ap[0]
            elif isinstance(ap, str):
                audio_path = ap
        if not audio_path:
            raise ValueError("No audio_path in render payload. Keys: " + str(list(job.keys())))

        print(f"[renderer] Processing job {job_id}", flush=True)

        # Load EDL from sync agent result
        edl_raw = r.get(f"result:sync:{job_id}")
        if not edl_raw:
            raise ValueError("Sync EDL result not found in Redis")

        edl_data = json.loads(edl_raw)
        if edl_data.get("status") == "error":
            raise ValueError(f"Sync agent failed: {edl_data.get('message')}")

        # Unwrap: sync agent stores {"result": <edl>}
        edl_inner = edl_data.get("result", edl_data)
        # If syncer returned {"status":"ok","result":{...}} and was stored as-is, unwrap again
        if isinstance(edl_inner, dict) and edl_inner.get("status") == "ok":
            edl_inner = edl_inner.get("result", edl_inner)

        edl = EditDecisionList(**edl_inner)

        config = job.get("config", {})
        resolution = config.get("resolution", "1280:720")
        fps = int(config.get("fps", 30))

        print(f"[renderer] Rendering {len(edl.entries)} clips @ {resolution} {fps}fps", flush=True)

        output_path = render_edl(
            edl=edl,
            job_id=job_id,
            audio_path=audio_path,
            target_resolution=resolution,
            target_fps=fps,
        )

        output = {
            "status": "ok",
            "output_path": output_path,
            "duration": edl.total_duration,
            "clip_count": len(edl.entries),
        }
        print(f"[renderer] Job {job_id} done -> {output_path}", flush=True)

    except Exception as e:
        job_id = job_id if 'job_id' in dir() else "unknown"
        print(f"[renderer] ERROR on job {job_id}: {e}", flush=True)
        output = {"status": "error", "message": str(e)}

    r.set(f"{OUTPUT_PREFIX}:{job_id}", json.dumps(output), ex=7200)
    r.lpush(f"jobs:render_done:{job_id}", "1")
    r.set(f"job:status:{job_id}", "done" if output.get("status") == "ok" else "render_error")
