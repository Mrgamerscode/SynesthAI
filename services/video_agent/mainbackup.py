import os
import json
import time
import redis
from analyzer import analyze_video_library

REDIS_URL = os.environ.get("REDIS_URL", "redis://redis:6379")
INPUT_QUEUE = "jobs:video"
OUTPUT_PREFIX = "result:video"

r = redis.Redis.from_url(REDIS_URL, decode_responses=True, socket_timeout=None)

print("[video_agent] Connected to Redis. Listening for jobs...")

while True:
    try:
        result = r.blpop(INPUT_QUEUE, timeout=0)
    except Exception as e:
        print(f"[video_agent] Redis error, retrying in 3s: {e}")
        time.sleep(3)
        continue

    if result is None:
        continue

    _, raw = result
    job = json.loads(raw)
    job_id = job["job_id"]
    video_paths = job["video_paths"]  # list of file paths

    print(f"[video_agent] Processing job {job_id}: {len(video_paths)} video(s)")

    try:
        library = analyze_video_library(video_paths)
        output = library.model_dump()
        output["status"] = "ok"
    except Exception as e:
        print(f"[video_agent] ERROR on job {job_id}: {e}")
        output = {"status": "error", "message": str(e)}

    r.set(f"{OUTPUT_PREFIX}:{job_id}", json.dumps(output), ex=3600)
    r.lpush(f"jobs:video_done:{job_id}", "1")
    print(f"[video_agent] Job {job_id} complete. {len(output.get('clips', []))} segments stored.")
