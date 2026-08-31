"""
sync_agent/main.py  v9  (100% local: CLIP + MediaPipe + Ollama)

Key fixes over v8:
  - Properly constructs AudioAnalysis / VideoLibrary Pydantic objects from
    raw Redis dicts, eliminating the 'unhashable type: dict' crash.
  - Removed ALL Gemini / OpenAI dependencies.
  - llm_client.py now routes through local Ollama (http://ollama:11434).
  - CLIP prompt scoring injected into clip summaries before Ollama sees them.
  - Clip overrides from v8 are preserved.
"""
import json
import sys
import time
import traceback
import os

import redis

# Shared schemas live one level up via PYTHONPATH or the /data volume symlink.
sys.path.insert(0, "/app")
sys.path.insert(0, "/data")

from shared.schemas import (
    AudioAnalysis, BeatEvent, AudioSegment,
    VideoLibrary, VideoClipSegment,
    EDLEntry, EditDecisionList,
    ClipOverride,
)
from syncer import build_edl
from llm_client import llm_available, wait_for_ollama

# ── Redis ─────────────────────────────────────────────────────────────────
REDIS_URL = os.environ.get("REDIS_URL", "redis://redis:6379")
r = redis.from_url(REDIS_URL, decode_responses=True)


# ── Pydantic builders ────────────────────────────────────────────────────────

def _build_audio(data: dict) -> AudioAnalysis:
    """Convert raw dict from audio_agent Redis result into AudioAnalysis."""
    def _beat(b):
        if isinstance(b, dict):
            return BeatEvent(
                timestamp=float(b.get("timestamp", 0)),
                strength=float(b.get("strength", 0.5)),
                beat_number=int(b.get("beat_number", 1)),
                bar_number=int(b.get("bar_number", 1)),
            )
        return BeatEvent(timestamp=float(b), strength=0.5)

    def _seg(s):
        return AudioSegment(
            label=str(s.get("label", "verse")),
            start=float(s.get("start", 0)),
            end=float(s.get("end", 30)),
            energy=float(s.get("energy", 0.5)),
            valence=float(s.get("valence", 0.5)),
            tempo=float(s.get("tempo", 120)),
        )

    return AudioAnalysis(
        duration=float(data.get("duration", 60)),
        global_tempo=float(data.get("global_tempo", data.get("tempo", 120))),
        beats=[_beat(b) for b in data.get("beats", [])],
        sub_bass_hits=[float(x) for x in data.get("sub_bass_hits", [])],
        transient_hits=[float(x) for x in data.get("transient_hits", [])],
        segments=[_seg(s) for s in data.get("segments", [])],
    )


def _build_video(data: dict) -> VideoLibrary:
    """Convert raw dict from video_agent Redis result into VideoLibrary."""
    raw_clips = []
    for video in data.get("videos", []):
        src = video.get("path", "")
        for clip in video.get("clips", []):
            if not clip.get("source_file"):
                clip = dict(clip, source_file=src)
            raw_clips.append(clip)
    clips = []
    for c in raw_clips:
        if not isinstance(c, dict):
            continue
        clips.append(VideoClipSegment(
            source_file=str(c.get("source_file", "")),
            start=float(c.get("start", 0)),
            end=float(c.get("end", 1)),
            energy=float(c.get("energy", 0.5)),
            motion_intensity=float(c.get("motion_intensity", 0.5)),
            color_temperature=float(c.get("color_temperature", 6000)),
            dominant_hue=str(c.get("dominant_hue", "neutral")),
            mood_tags=list(c.get("mood_tags", [])),
            # v2 fields (populated by new video_agent, empty list/dict otherwise)
            clip_embedding=list(c.get("clip_embedding", [])),
            pose_motion=dict(c.get("pose_motion", {})),
        ))
    return VideoLibrary(clips=clips)


# ── Clip overrides ─────────────────────────────────────────────────────────────

def _apply_clip_overrides(
    edl: EditDecisionList,
    overrides: list,
    library: VideoLibrary,
    max_override_dur: float = 3.5,
) -> EditDecisionList:
    """Replace EDL entries within a pinned override window.

    Duration cap: slots longer than max_override_dur are split — the override
    clip plays the capped portion, then the original LLM clip fills the tail.
    """
    if not overrides:
        return edl

    parsed = []
    for ov in overrides:
        try:
            co = ClipOverride(**ov) if isinstance(ov, dict) else ov
            if isinstance(co, ClipOverride):
                parsed.append(co)
        except Exception as e:
            print(f"[sync_agent] Bad override: {e}", flush=True)

    if not parsed:
        return edl

    new_entries = []
    for entry in edl.entries:
        override = next(
            (o for o in parsed
             if o.audio_start <= entry.audio_start < o.audio_end),
            None,
        )
        if not override:
            new_entries.append(entry)
            continue

        match = next(
            (c for c in library.clips
             if os.path.basename(c.source_file) == os.path.basename(override.source_file)),
            None,
        )
        if not match:
            new_entries.append(entry)
            continue

        full_slot  = entry.audio_end - entry.audio_start
        ov_max     = float(getattr(override, 'max_duration', 0) or max_override_dur)
        use_dur    = min(full_slot, ov_max, max_override_dur)
        clip_avail = max(0.05, (match.end - match.start) - float(override.clip_start))
        use_dur    = min(use_dur, clip_avail)

        clip_copy = match.model_copy(update={
            "start": match.start + float(override.clip_start),
            "end":   match.start + float(override.clip_start) + use_dur,
        })
        new_entries.append(EDLEntry(
            clip=clip_copy,
            audio_start=entry.audio_start,
            audio_end=entry.audio_start + use_dur,
            clip_playback_speed=entry.clip_playback_speed,
            effects=entry.effects,
            transition_in=entry.transition_in,
            transition_duration=entry.transition_duration,
        ))
        print(
            f"[sync_agent] Override @ {entry.audio_start:.1f}s "
            f"({use_dur:.2f}s/{full_slot:.2f}s) -> "
            f"{os.path.basename(override.source_file)}", flush=True,
        )

        # Tail: restore original LLM clip for remaining slot time
        tail = full_slot - use_dur
        if tail > 0.5:
            new_entries.append(EDLEntry(
                clip=entry.clip,
                audio_start=entry.audio_start + use_dur,
                audio_end=entry.audio_end,
                clip_playback_speed=entry.clip_playback_speed,
                effects=[],
                transition_in="cut",
                transition_duration=0.0,
            ))

    return EditDecisionList(
        entries=new_entries,
        total_duration=edl.total_duration,
        chaos_factor=edl.chaos_factor,
    )


# ── Job processing ──────────────────────────────────────────────────────────────

def process_job(job: dict):
    job_id  = job.get("job_id", "unknown")
    config  = job  # all config keys are at the top level (v8 flattening)

    print(f"[sync_agent] Job {job_id} received.", flush=True)
    r.hset(f"job:{job_id}", mapping={"status": "syncing"})
    r.delete(f"result:sync:{job_id}")  # clear stale data from any previous run

    # — Fetch audio + video results from Redis —
    audio_raw = r.get(f"result:audio:{job_id}")
    video_raw = r.get(f"result:video:{job_id}")

    if not audio_raw or not video_raw:
        raise ValueError(
            f"Job {job_id}: missing audio_result or video_result in Redis."
        )

    audio_data = json.loads(audio_raw)
    video_data = json.loads(video_raw)

    # — Build Pydantic objects (fixes 'unhashable type: dict' crash) —
    audio   = _build_audio(audio_data)
    library = _build_video(video_data)

    print(f"[sync_agent] Audio: {audio.duration:.1f}s, "
          f"{len(audio.beats)} beats, {len(audio.segments)} sections.", flush=True)
    print(f"[sync_agent] Video library: {len(library.clips)} clips.", flush=True)

    # — Overrides —
    overrides = []
    raw_ov = config.get("clip_overrides", "[]")
    try:
        overrides = json.loads(raw_ov) if isinstance(raw_ov, str) else raw_ov
    except Exception:
        pass

    # — Enrich user_prompt with override notes, clip notes, coverage directive —
    base_prompt = config.get("user_prompt") or config.get("prompt") or ""
    prompt_parts = [base_prompt] if base_prompt else []

    ov_notes = [
        f"[override @ {o.get('audio_start', 0):.1f}s]: {o['note']}"
        for o in (overrides if isinstance(overrides, list) else [])
        if isinstance(o, dict) and o.get('note')
    ]
    if ov_notes:
        prompt_parts.append(
            "OVERRIDE CONTEXT NOTES (set matching mood/energy/transitions):\n"
            + "\n".join(ov_notes)
        )

    clip_catalog_raw = config.get("clip_catalog", "[]")
    if isinstance(clip_catalog_raw, str):
        try:    clip_catalog_raw = json.loads(clip_catalog_raw)
        except: clip_catalog_raw = []
    clip_notes = [
        f"[clip {c.get('filename', '?')}]: {c['notes']}"
        for c in (clip_catalog_raw if isinstance(clip_catalog_raw, list) else [])
        if c.get('notes')
    ]
    if clip_notes:
        prompt_parts.append("CLIP NOTES (mood/placement hints):\n" + "\n".join(clip_notes))

    if config.get("ensure_all_clips"):
        prompt_parts.append(
            f"COVERAGE RULE: Every one of the {len(library.clips)} clips must appear "
            "at least once. Spread low-weight clips into build/breakdown sections."
        )

    enriched_prompt = "\n\n".join(filter(None, prompt_parts)) or None

    # — Build EDL via syncer (uses Ollama LLM + CLIP scoring) —
    use_llm = llm_available()
    if not use_llm:
        print("[sync_agent] Ollama not ready — using rule-based EDL.", flush=True)

    edl = build_edl(
        audio=audio,
        library=library,
        chaos_factor=float(config.get("chaos_factor", 0.3)),
        cut_density=str(config.get("cut_density", "medium")),
        effect_intensity=float(config.get("effect_intensity", 0.7)),
        style_preset=str(config.get("style_preset", "cinematic")),
        target_duration=float(config.get("target_duration", audio.duration)),
        use_llm=use_llm,
        user_prompt=enriched_prompt,
        linearity=float(config.get("linearity", 0.5)),
        transition_style=str(config.get("transition_style", "dissolve")),
        vfx_pack=str(config.get("vfx_pack", "")),
    )

    # — Apply clip overrides —
    edl = _apply_clip_overrides(
        edl, overrides, library,
        max_override_dur=float(config.get("max_override_dur", 3.5)),
    )

    # — Serialize & push to renderer —
    edl_dict = edl.model_dump()
    r.hset(f"job:{job_id}", mapping={
        "edl":    json.dumps(edl_dict),
        "status": "synced",
    })
    # Store EDL where renderer expects it
    r.set(f"result:sync:{job_id}", json.dumps({"result": edl_dict}))
    # Build render payload with audio path
    _audio_path = config.get("audio_path") or ""
    if not _audio_path:
        _ap = config.get("audio_paths", [])
        _audio_path = _ap[0] if isinstance(_ap, list) and _ap else (str(_ap) if _ap else "")
    r.rpush("jobs:render", json.dumps({
        "job_id":      job_id,
        "audio_path":  _audio_path,
        "audio_paths": config.get("audio_paths", []),
    }))
    print(f"[sync_agent] Job {job_id} synced: {len(edl.entries)} EDL entries.", flush=True)


# ── Worker loop ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("[sync_agent] Starting (v9 — local: CLIP + MediaPipe + Ollama).", flush=True)

    # Give Ollama a moment to be ready (non-blocking after timeout)
    wait_for_ollama(retries=15, delay=4.0)

    # Flush any stale entries from previous run
    _stale = r.llen("jobs:render")
    if _stale:
        r.delete("jobs:render")
        print(f"[sync_agent] Cleared {_stale} stale jobs from jobs:render queue", flush=True)
    print("[sync_agent] Listening on jobs:sync ...", flush=True)
    while True:
        try:
            try:
                item = r.blpop("jobs:sync", timeout=5)
            except redis.exceptions.TimeoutError:
                continue  # normal: no job in 5s poll window (redis-py 8.x)
            if item is None:
                continue
            _, payload = item
            job = json.loads(payload)
            process_job(job)
        except KeyboardInterrupt:
            print("[sync_agent] Stopped.", flush=True)
            break
        except Exception as exc:
            print(f"[sync_agent] ERROR: {exc}", flush=True)
            traceback.print_exc()
            # Try to mark job as failed
            try:
                jid = json.loads(payload).get("job_id", "?")
                r.hset(f"job:{jid}", mapping={
                    "status": "failed",
                    "error":  str(exc),
                })
            except Exception:
                pass
