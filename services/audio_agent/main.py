# services/audio_agent/main.py  — schema-matched to AudioAnalysis pydantic model
import json, os, traceback
import redis
import librosa
import numpy as np

REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))


def get_redis():
    return redis.Redis(
        host=REDIS_HOST, port=REDIS_PORT,
        socket_timeout=None, socket_connect_timeout=10,
        decode_responses=False,
    )


def analyze_audio(audio_path: str) -> dict:
    """
    Returns a dict that maps exactly onto the AudioAnalysis pydantic model:

        global_tempo : float
        duration     : float
        beats        : List[{timestamp, strength, beat_number, bar_number, energy}]
        sub_bass_hits: List[float]   ← plain timestamps, NOT dicts
        transient_hits: List[float]  ← plain timestamps, NOT dicts
        segments     : List[{start, end, energy, beat_count, label, valence}]
        sample_rate  : int
    """
    y, sr = librosa.load(audio_path, mono=True)
    duration = float(librosa.get_duration(y=y, sr=sr))

    # ─ Tempo + beat grid ───────────────────────────────────────────────
    tempo_raw, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    global_tempo = float(np.atleast_1d(tempo_raw)[0])
    beat_times   = librosa.frames_to_time(beat_frames, sr=sr)

    hop_length = 512
    rms        = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    avg_rms    = float(np.mean(rms)) if len(rms) else 0.01

    # Beat-level onset strength (used for the 'strength' field the schema requires)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)

    # ─ beats  ───────────────────────────────────────────────────────────
    # Schema: List[{timestamp, strength, beat_number, bar_number, energy}]
    beats = []
    for i, (frame, t) in enumerate(zip(beat_frames, beat_times)):
        energy   = float(rms[min(int(frame), len(rms) - 1)])
        strength = float(onset_env[min(int(frame), len(onset_env) - 1)])
        beats.append({
            "timestamp":   float(t),
            "strength":    strength,   # ← required by schema
            "beat_number": i + 1,
            "bar_number":  (i // 4) + 1,
            "energy":      energy,
        })

    # ─ Onset detection ────────────────────────────────────────────────
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr, units="frames",
                                              hop_length=hop_length)
    onset_times  = librosa.frames_to_time(onset_frames, sr=sr,
                                          hop_length=hop_length)
    onset_strs   = [
        float(onset_env[min(int(f), len(onset_env) - 1)]) for f in onset_frames
    ]

    # sub_bass_hits — schema: List[float] (plain timestamps, NOT dicts)
    threshold     = float(np.percentile(onset_strs, 50)) if onset_strs else 0.0
    sub_bass_hits = [
        float(t)
        for t, s in zip(onset_times, onset_strs)
        if s >= threshold
    ]

    # transient_hits — schema: List[float] (plain timestamps, NOT dicts)
    transient_hits = [float(t) for t in onset_times]

    # ─ Segments with label + valence ────────────────────────────────────
    beats_per_seg = 16
    beat_pairs    = list(zip(beat_times,
                            [rms[min(int(f), len(rms) - 1)] for f in beat_frames]))
    segments      = []

    for i in range(0, max(1, len(beat_pairs)), beats_per_seg):
        chunk = beat_pairs[i : i + beats_per_seg]
        if not chunk:
            continue

        seg_start = float(chunk[0][0])
        seg_end   = float(chunk[-1][0]) if len(chunk) > 1 else min(
            seg_start + (60.0 / global_tempo) * beats_per_seg, duration
        )
        chunk_nrg = float(np.mean([e for _, e in chunk])) if chunk else 0.0
        position  = seg_start / max(duration, 1.0)

        if position < 0.08:
            label = "intro"
        elif position > 0.92:
            label = "outro"
        elif chunk_nrg > avg_rms * 1.35:
            label = "chorus"
        elif chunk_nrg > avg_rms * 1.10:
            label = "build"
        elif chunk_nrg < avg_rms * 0.65:
            label = "breakdown"
        else:
            label = "verse"

        valence = round(min(1.0, max(0.0, chunk_nrg / (avg_rms * 2.0))), 4)

        segments.append({
            "start":      round(seg_start, 4),
            "end":        round(min(seg_end, duration), 4),
            "energy":     round(chunk_nrg, 6),
            "beat_count": len(chunk),
            "label":      label,
            "valence":    valence,
        })

    return {
        "global_tempo":   global_tempo,
        "duration":       round(duration, 4),
        "beats":          beats,          # List[{timestamp, strength, beat_number, bar_number, energy}]
        "sub_bass_hits":  sub_bass_hits,  # List[float]  ← plain timestamps
        "transient_hits": transient_hits, # List[float]  ← plain timestamps
        "segments":       segments,
        "sample_rate":    int(sr),
    }


def main():
    r = get_redis()
    print("[audio_agent] Connected to Redis. Listening for jobs...", flush=True)

    while True:
        job_id = None
        try:
            _, raw = r.blpop("jobs:audio", timeout=0)
            job    = json.loads(raw)
            job_id = job["job_id"]

            audio_paths = job.get("audio_paths") or []
            if not audio_paths and job.get("audio_path"):
                audio_paths = [job["audio_path"]]
            if not audio_paths:
                raise ValueError("No audio file in job config")

            audio_path = audio_paths[0]
            print(f"[audio_agent] Job {job_id}: analysing {os.path.basename(audio_path)}",
                  flush=True)
            r.set(f"job:status:{job_id}", "audio_processing")

            result     = analyze_audio(audio_path)
            result_key = f"result:audio:{job_id}"
            r.set(result_key, json.dumps(result))
            r.set(f"job:status:{job_id}", "audio_done")

            job["audio_result_key"] = result_key
            r.rpush("jobs:video", json.dumps(job))

            print(
                f"[audio_agent] \u2713 job {job_id} — "
                f"tempo={result['global_tempo']:.1f} BPM, "
                f"duration={result['duration']:.1f}s, "
                f"{len(result['beats'])} beats, "
                f"{len(result['segments'])} segments",
                flush=True,
            )

        except Exception as exc:
            print(f"[audio_agent] ERROR on job {job_id}: {exc}", flush=True)
            traceback.print_exc()
            try:
                if job_id:
                    r.set(f"job:status:{job_id}", "failed")
                    r.set(f"job:error:{job_id}",  str(exc))
            except Exception:
                pass
            print("[audio_agent] Continuing...", flush=True)


if __name__ == "__main__":
    main()
