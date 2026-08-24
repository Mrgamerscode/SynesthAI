# services/video_agent/main.py  — crash-resistant, handles both key formats
import json, os, sys, traceback, subprocess
import redis

REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))


def get_redis():
    return redis.Redis(
        host=REDIS_HOST, port=REDIS_PORT,
        socket_timeout=None, socket_connect_timeout=10,
        decode_responses=False,
    )


def ffprobe_info(path: str) -> dict:
    """Return parsed ffprobe JSON for a video file."""
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_format", "-show_streams",
        path,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    return json.loads(r.stdout) if r.stdout.strip() else {}


def detect_scenes(path: str, threshold: float = 0.30) -> list:
    """Return sorted list of scene-change timestamps (seconds)."""
    cmd = [
        "ffmpeg", "-i", path,
        "-vf", f"select='gt(scene,{threshold})',showinfo",
        "-vsync", "vfr", "-f", "null", "-",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    timestamps = [0.0]
    for line in r.stderr.splitlines():
        if "pts_time:" in line:
            try:
                ts = float(line.split("pts_time:")[1].split()[0])
                timestamps.append(ts)
            except (ValueError, IndexError):
                pass
    return sorted(set(timestamps))


def analyze_video(path: str) -> dict:
    """Analyse a single video file; return clip metadata."""
    info = ffprobe_info(path)

    # Pull duration and stream info
    duration = float(info.get("format", {}).get("duration", 0) or 0)
    fps = 24.0
    width, height = 1920, 1080

    for stream in info.get("streams", []):
        if stream.get("codec_type") == "video":
            try:
                num, den = stream["r_frame_rate"].split("/")
                fps = round(int(num) / int(den), 3)
            except Exception:
                pass
            width  = int(stream.get("width",  1920))
            height = int(stream.get("height", 1080))
            if not duration:
                duration = float(stream.get("duration", 0) or 0)
            break

    # Scene detection
    try:
        scene_ts = detect_scenes(path)
    except Exception as e:
        print(f"[video_agent] scene detection failed for {path}: {e}", flush=True)
        scene_ts = [0.0]

    # Build clip segments from scene boundaries
    clips = []
    for i, start in enumerate(scene_ts):
        end = scene_ts[i + 1] if i + 1 < len(scene_ts) else duration
        seg_dur = end - start
        if seg_dur > 0.1:          # skip sub-frame artifacts
            clips.append({
                "path":     path,
                "start":    round(start, 4),
                "end":      round(end, 4),
                "duration": round(seg_dur, 4),
            })

    return {
        "path":             path,
        "duration":         round(duration, 4),
        "fps":              fps,
        "width":            width,
        "height":           height,
        "scene_timestamps": scene_ts,
        "clips":            clips,
    }


def main():
    r = get_redis()
    print("[video_agent] Connected to Redis. Listening for jobs...", flush=True)

    while True:          # NEVER EXIT — catch all errors, keep listening
        job_id = None
        try:
            _, raw = r.blpop("jobs:video", timeout=0)
            job = json.loads(raw)
            job_id = job["job_id"]

            # ── Handle both old (video_path) and new (video_paths) key formats ──
            video_paths = job.get("video_paths") or []
            if not video_paths and job.get("video_path"):
                video_paths = [job["video_path"]]
            if not video_paths:
                raise ValueError("No video files found in job config")

            print(f"[video_agent] Job {job_id}: analysing {len(video_paths)} video(s)", flush=True)
            r.set(f"job:status:{job_id}", "video_processing")

            analyses = []
            for vp in video_paths:
                print(f"[video_agent]   → {os.path.basename(vp)}", flush=True)
                analyses.append(analyze_video(vp))

            result = {
                "videos":       analyses,
                "total_clips":  sum(len(a["clips"]) for a in analyses),
                "total_duration": sum(a["duration"] for a in analyses),
            }

            result_key = f"result:video:{job_id}"
            r.set(result_key, json.dumps(result))
            r.set(f"job:status:{job_id}", "video_done")

            job["video_result_key"] = result_key
            r.rpush("jobs:sync", json.dumps(job))

            total_clips = result["total_clips"]
            total_dur   = result["total_duration"]
            print(
                f"[video_agent] ✓ job {job_id} — "
                f"{len(video_paths)} file(s), {total_clips} clips, "
                f"{total_dur:.1f}s total footage",
                flush=True,
            )

        except Exception as exc:
            print(f"[video_agent] ERROR on job {job_id}: {exc}", flush=True)
            traceback.print_exc()
            try:
                if job_id:
                    r.set(f"job:status:{job_id}", "failed")
                    r.set(f"job:error:{job_id}", str(exc))
            except Exception:
                pass
            print("[video_agent] Continuing to listen for next job...", flush=True)


if __name__ == "__main__":
    main()
