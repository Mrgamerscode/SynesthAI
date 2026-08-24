import os
import sys
import json
import time
import random
import redis

REDIS_URL = os.environ.get("REDIS_URL", "redis://redis:6379")


def get_redis():
    return redis.from_url(REDIS_URL, socket_timeout=None, socket_connect_timeout=10)


def _unwrap(val):
    """Redis result values may be wrapped in {"result": ...} or be the raw value."""
    if isinstance(val, dict) and "result" in val:
        return val["result"]
    return val


def to_float(v, default=0.5):
    """Coerce string config values like 'moderate' to floats."""
    if isinstance(v, (int, float)):
        return float(v)
    mapping = {"low": 0.2, "moderate": 0.5, "medium": 0.5, "high": 0.8, "none": 0.0}
    if isinstance(v, str):
        return mapping.get(v.lower().strip(), default)
    return default


def adapt_video_for_syncer(video_result):
    """
    syncer.py expects: {filename: {duration, motion_score, ...}, ...}
    video_agent returns: {videos: [{path, duration, ...}, ...]}
    Returns (adapted_dict, name_to_path) where name_to_path maps
    basename -> full path for resolving syncer string clips later.
    """
    videos = video_result.get("videos", [])
    out = {}
    name_to_path = {}
    for v in videos:
        path = v.get("path", "")
        name = os.path.basename(path)
        out[name] = {
            "duration": float(v.get("duration", 0)),
            "motion_score": float(v.get("motion_score", 0.5)),
            "brightness": float(v.get("brightness", 0.5)),
            "path": path,
        }
        name_to_path[name] = path
    return out, name_to_path


def make_clip_segment(clip: dict) -> dict:
    """
    Build a VideoClipSegment dict matching the renderer's pydantic schema.
    Schema fields: source_file (str), start (float), end (float)
    """
    return {
        "source_file": clip.get("source_file", clip.get("path", "")),
        "start": float(clip.get("start", 0.0)),
        "end": float(clip.get("end", clip.get("duration", 0.0))),
    }


def try_syncer_build_edl(audio_data, video_data, config):
    """
    Attempt to call syncer.py's build_edl.
    Returns (edl_dict, name_to_path) or raises.
    edl_dict is the raw EDL with entries/total_duration at the top level.
    """
    sys.path.insert(0, "/app")
    from syncer import build_edl  # noqa: PLC0415

    adapted_video, name_to_path = adapt_video_for_syncer(video_data)

    # syncer.py's build_edl signature:
    #   build_edl(audio_data, video_data, config, transition_style, vfx_pack)
    # Pass chaos/density/linearity inside the config dict.
    syncer_config = dict(config)
    syncer_config.setdefault("chaos_factor", to_float(config.get("chaos_factor", 0.5)))
    syncer_config.setdefault("cut_density", to_float(config.get("cut_density", 0.5)))
    syncer_config.setdefault("linearity", to_float(config.get("linearity", 0.75)))
    syncer_config.setdefault("effect_intensity", to_float(config.get("effect_intensity", 0.5)))

    raw = build_edl(
        audio_data=audio_data,
        video_data=adapted_video,
        config=syncer_config,
    )

    # syncer.py wraps result as {"status": "ok", "result": {...}}
    # Unwrap to get the plain {"entries": [...], "total_duration": ...} dict
    if isinstance(raw, dict) and raw.get("status") == "ok":
        edl = raw.get("result", raw)
    elif isinstance(raw, dict) and "entries" in raw:
        edl = raw
    else:
        raise ValueError(f"Unexpected syncer output shape: {list(raw.keys()) if isinstance(raw, dict) else type(raw)}")

    return edl, name_to_path


def _fix_edl_clips(edl, name_to_path):
    """
    Ensure every entry's 'clip' field is a VideoClipSegment dict
    with source_file, start, end.
    syncer.py returns clip as a bare filename string; resolve to full path.
    """
    for entry in edl.get("entries", []):
        clip = entry.get("clip", {})
        if isinstance(clip, str):
            # syncer returned just the filename basename
            full_path = name_to_path.get(clip, clip)
            entry["clip"] = {
                "source_file": full_path,
                "start": float(entry.get("_marker_clip_start", 0.0)),
                "end": float(entry.get("audio_end", entry.get("audio_start", 0.0) + 1.0)),
            }
        elif isinstance(clip, dict):
            if "source_file" not in clip:
                # has 'path' or similar key
                resolved_path = clip.get("path", "")
                if not resolved_path and "source_file" not in clip:
                    # try basename lookup
                    name = os.path.basename(clip.get("path", clip.get("name", "")))
                    resolved_path = name_to_path.get(name, name)
                entry["clip"] = make_clip_segment({**clip, "path": resolved_path})
            else:
                # already correct shape — just coerce types
                entry["clip"] = {
                    "source_file": str(clip["source_file"]),
                    "start": float(clip.get("start", 0.0)),
                    "end": float(clip.get("end", clip.get("duration", 0.0))),
                }
    return edl


def fallback_edl(audio_data, video_data, config):
    """
    Rule-based fallback EDL that produces VideoClipSegment-compatible entries.
    Uses the renderer schema: {source_file, start, end}
    """
    beats = audio_data.get("beats", [])
    total_duration = float(audio_data.get("duration", 30.0))
    clips = video_data.get("clips", video_data.get("videos", []))

    if not clips:
        raise RuntimeError("No video clips available for EDL")

    density = to_float(config.get("cut_density", 0.5))
    chaos = to_float(config.get("chaos_factor", 0.5))
    effect_intensity = to_float(config.get("effect_intensity", 0.5))

    # Determine cut points from beats
    beat_times = []
    for b in beats:
        if isinstance(b, dict):
            t = b.get("timestamp", b.get("time", None))
            if t is not None:
                beat_times.append(float(t))
        elif isinstance(b, (int, float)):
            beat_times.append(float(b))

    # Thin beats based on density
    skip = max(1, int(round(1.0 / max(density, 0.01))))
    cut_times = [0.0] + beat_times[::skip]
    if not cut_times or cut_times[-1] < total_duration - 0.5:
        cut_times.append(total_duration)

    # Effect palette based on intensity
    if effect_intensity >= 0.7:
        fx_pool = ["zoom_pulse", "flash", "chromatic_aberration", "glitch", "sat_surge"]
    elif effect_intensity >= 0.4:
        fx_pool = ["color_warm", "color_cool", "vignette", "bloom", "motion_blur"]
    else:
        fx_pool = ["desaturate", "vignette", "color_cool"]

    transition_pool = ["fade", "dissolve", "wipeleft", "wiperight", "cut"]

    entries = []
    clip_index = 0
    rng = random.Random(42 + int(chaos * 100))

    for i, audio_start in enumerate(cut_times[:-1]):
        audio_end = cut_times[i + 1]
        seg_dur = audio_end - audio_start
        if seg_dur <= 0:
            continue

        # Pick a clip, cycle with optional chaos shuffle
        if chaos > 0.6:
            clip = rng.choice(clips)
        else:
            clip = clips[clip_index % len(clips)]
            clip_index += 1

        clip_path = clip.get("path", "")
        clip_total = float(clip.get("duration", seg_dur))
        max_start = max(0.0, clip_total - seg_dur)
        clip_start = rng.uniform(0, max_start) if chaos > 0.3 else 0.0
        clip_end = clip_start + seg_dur

        # Effects
        effects = []
        if rng.random() < effect_intensity:
            effects = [rng.choice(fx_pool)]

        # Transition
        if i == 0:
            transition = "cut"
        elif rng.random() < chaos:
            transition = rng.choice(transition_pool)
        else:
            transition = "cut"

        entries.append({
            "clip": {
                "source_file": clip_path,
                "start": round(clip_start, 4),
                "end": round(clip_end, 4),
            },
            "audio_start": round(audio_start, 4),
            "audio_end": round(audio_end, 4),
            "clip_playback_speed": 1.0,
            "effects": effects,
            "transition_in": transition if transition != "cut" else "cut",
            "transition_duration": 0.3 if transition != "cut" else 0.0,
        })

    return {
        "entries": entries,
        "total_duration": round(total_duration, 4),
    }


def process_job(r, job_id, config):
    print(f"[sync_agent] Building EDL for job {job_id}", flush=True)

    audio_key = config.get("audio_result_key", f"result:audio:{job_id}")
    video_key = config.get("video_result_key", f"result:video:{job_id}")

    raw_audio = r.get(audio_key)
    raw_video = r.get(video_key)

    if raw_audio is None:
        raise RuntimeError(f"Audio result not found: {audio_key}")
    if raw_video is None:
        raise RuntimeError(f"Video result not found: {video_key}")

    audio_data = _unwrap(json.loads(raw_audio))
    video_data = _unwrap(json.loads(raw_video))

    # Try syncer.py first; fall back to rule-based on any failure
    used_syncer = False
    edl = None
    name_to_path = {}

    try:
        edl, name_to_path = try_syncer_build_edl(audio_data, video_data, config)
        edl = _fix_edl_clips(edl, name_to_path)
        used_syncer = True
        print(f"[sync_agent] syncer.py OK — {len(edl.get('entries', []))} entries", flush=True)
    except Exception as e:
        print(f"[sync_agent] syncer.py failed ({e}), using rule-based fallback", flush=True)
        edl = fallback_edl(audio_data, video_data, config)

    entries = edl.get("entries", [])
    source = "syncer" if used_syncer else "fallback"
    print(f"[sync_agent] EDL ({source}): {len(entries)} entries", flush=True)

    result = {"result": edl}
    edl_key = config.get("edl_result_key", f"result:sync:{job_id}")
    r.set(edl_key, json.dumps(result))

    # Push to renderer queue
    render_payload = dict(config)
    render_payload["job_id"] = job_id
    render_payload["edl_result_key"] = edl_key

    # renderer/main.py expects singular 'audio_path'; config carries 'audio_paths' (list)
    if "audio_path" not in render_payload:
        ap = render_payload.get("audio_paths", [])
        if isinstance(ap, list) and ap:
            render_payload["audio_path"] = ap[0]
        elif isinstance(ap, str) and ap:
            render_payload["audio_path"] = ap

    r.rpush("jobs:render", json.dumps(render_payload))
    r.set(f"job:status:{job_id}", "sync_done")

    print(
        f"[sync_agent] ✓ job {job_id} — {len(entries)} EDL entries, "
        f"duration={edl.get('total_duration', '?')}s",
        flush=True,
    )


def main():
    r = get_redis()
    print("[sync_agent] Connected to Redis. Listening for jobs...", flush=True)
    while True:
        try:
            item = r.blpop("jobs:sync", timeout=0)
            if item is None:
                continue
            _, raw = item
            config = json.loads(raw)
            job_id = config.get("job_id", "unknown")
            r.set(f"job:status:{job_id}", "sync_processing")
            try:
                process_job(r, job_id, config)
            except Exception as e:
                print(f"[sync_agent] ERROR job {job_id}: {e}", flush=True)
                r.set(f"job:status:{job_id}", "failed")
                r.set(f"job:error:{job_id}", str(e))
        except Exception as e:
            print(f"[sync_agent] loop error: {e}", flush=True)
            time.sleep(2)


if __name__ == "__main__":
    main()
