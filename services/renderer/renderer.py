import os
import subprocess
import tempfile
from typing import List, Optional, Tuple
from shared.schemas import EditDecisionList, EDLEntry

OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/data/output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Effect filter chains ───────────────────────────────────────────────────
EFFECT_FILTERS = {
    "zoom_pulse":           "zoompan=z='min(zoom+0.08,1.18)':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=hd720",
    "flash":                "curves=all='0/0.9 0.5/1 1/1'",
    "chromatic_aberration": "rgbashift=rh=6:rv=0:gh=-3:gv=0:bh=-6:bv=0",
    "sat_surge":            "eq=saturation=2.2:contrast=1.1",
    "motion_blur":          "tmix=frames=4:weights='4 3 2 1'",
    "vignette_pulse":       "vignette=angle=PI/4:mode=backward",
    "color_warm":           "colorbalance=rs=0.2:gs=0.05:bs=-0.15:rm=0.1:gm=0.02:bm=-0.08",
    "color_cool":           "colorbalance=rs=-0.15:gs=0.02:bs=0.2:rm=-0.08:gm=0.01:bm=0.1",
    "desaturate":           "eq=saturation=0.08",
    "speed_ramp_up":        None,
    "speed_ramp_down":      None,
    "vignette":             "vignette=PI/5:mode=forward",
    "halation":             "gblur=sigma=8,colorbalance=rs=0.3:gs=-0.1:bs=-0.2,eq=brightness=0.06",
    "bloom":                "gblur=sigma=4,eq=brightness=0.06:contrast=1.12:saturation=1.15",
    "lut_orange_teal":      "colorbalance=rs=0.15:gs=-0.05:bs=-0.2:rm=0.1:gm=-0.02:bm=-0.15:rh=0.08:gh=0.04:bh=-0.08",
    "lut_horror":           "colorbalance=rs=-0.1:gs=0.15:bs=-0.1:rm=-0.05:gm=0.1:bm=-0.05,eq=saturation=0.65:contrast=1.2",
    "lut_bleach":           "curves=r='0/0.05 0.5/0.55 1/1':g='0/0.02 0.5/0.5 1/0.95':b='0/0 0.5/0.48 1/0.9',eq=saturation=0.75",
    "lut_cold_crush":       "colorbalance=rs=-0.2:gs=0.05:bs=0.25:rm=-0.1:gm=0.02:bm=0.15,eq=contrast=1.15:saturation=0.8",
    "glitch":               "noise=alls=30:allf=t,rgbashift=rh=10:rv=2:gh=-6:gv=-2:bh=4:bv=2",
    "glitch_heavy":         "noise=alls=60:allf=t,rgbashift=rh=18:rv=4:gh=-12:gv=-4:bh=8:bv=4",
    "scan_lines":           "drawgrid=width=0:height=4:thickness=1:color=black@0.3",
    "contrast_crush":       "curves=all='0/0 0.25/0.35 0.75/0.88 1/1',eq=contrast=1.3:brightness=-0.05",
    "overexpose":           "eq=brightness=0.2:contrast=1.4:saturation=0.6",
}

SPEED_EFFECTS = {
    "speed_ramp_up":   0.5,
    "speed_ramp_down": 2.0,
}

XFADE_TRANSITIONS = {
    "fade", "fadeblack", "fadewhite", "fadegrays", "fadefast",
    "dissolve", "pixelize", "distance", "radial", "zoomin",
    "wipeleft", "wiperight", "wipeup", "wipedown",
    "wipetl", "wipetr", "wipebl", "wipebr",
    "slideleft", "slideright", "slideup", "slidedown",
    "circlecrop", "rectcrop", "diagtl", "diagtr",
    "squeezeh", "squeezev",
}

# Forced timescale and fps for all segment MP4s so xfade sees uniform headers.
SEGMENT_TIMESCALE = "15360"

# Tiny safety margin subtracted from each xfade offset so the transition never
# starts at the exact frame boundary (avoids off-by-one rounding in FFmpeg).
# We keep this at 1 ms instead of a full frame (33 ms) to minimise timeline drift.
XFADE_SAFETY_S = 0.001


# ── Main entry ─────────────────────────────────────────────────────────────

def render_edl(
    edl: EditDecisionList,
    job_id: str,
    audio_path: str,
    output_filename: Optional[str] = None,
    target_resolution: str = "1280:720",
    target_fps: int = 30,
) -> str:
    output_filename = output_filename or f"{job_id}.mp4"
    output_path = os.path.join(OUTPUT_DIR, output_filename)

    print(f"[renderer] Rendering {len(edl.entries)} clips -> {output_path}", flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        segment_paths, good_entries = _render_segments(
            edl.entries, tmpdir, target_resolution, target_fps
        )

        if not segment_paths:
            raise RuntimeError("No segments rendered successfully")

        has_xfade = any(
            getattr(e, "transition_in", "cut") not in ("cut", "", None)
            for e in good_entries[1:]
        )

        if has_xfade and len(segment_paths) <= 50:
            print(f"[renderer] xfade mode ({len(segment_paths)} clips)", flush=True)
            _xfade_concat_with_audio(
                segment_paths, good_entries, audio_path, output_path,
                edl.total_duration, target_fps
            )
        else:
            if has_xfade:
                print(f"[renderer] {len(segment_paths)} clips > 50 — falling back to simple concat", flush=True)
            else:
                print(f"[renderer] concat mode ({len(segment_paths)} clips)", flush=True)
            concat_list = _write_concat_list(tmpdir, segment_paths)
            _concat_with_audio(concat_list, audio_path, output_path, edl.total_duration)

    print(f"[renderer] Output ready: {output_path}", flush=True)
    return output_path


# ── Segment rendering ───────────────────────────────────────────────────────

def _compute_transition_duration(entry: EDLEntry, fps: int,
                                  prev_clip_dur: float, next_clip_dur: float) -> float:
    """Return the actual xfade transition duration that will be used for `entry`."""
    t_type = (getattr(entry, "transition_in", "cut") or "cut").strip()
    if t_type in ("", "cut"):
        return 2.0 / fps  # near-instant hard cut
    t_dur = float(getattr(entry, "transition_duration", 0.3) or 0.3)
    frame_dur = 1.0 / fps
    max_t = min(prev_clip_dur * 0.40, next_clip_dur * 0.40, 1.5)
    return max(min(t_dur, max_t), 2 * frame_dur)


def _render_segments(
    entries: List[EDLEntry],
    tmpdir: str,
    resolution: str,
    fps: int,
) -> Tuple[List[str], List[EDLEntry]]:
    """
    Render each EDL clip to a temp MP4.

    KEY FIX (freeze bug): Each segment except the last is extended by the
    duration of the *outgoing* xfade transition.  Without this, every transition
    steals that many seconds from the total video timeline, causing the xfade
    chain to run out of video content well before total_duration ends.

    Example: 47 transitions × 0.1 s = ~4.7 s of video stolen; with a 40 s song
    the video chain ends around 35 s and FFmpeg freezes the last frame.

    By pre-extending each segment the math cancels cleanly:
        offset advance = clip_dur + out_t − out_t − safety = clip_dur − safety
    so after N steps the last xfade starts at sum(clip_durs) − N×safety,
    which is only milliseconds short of total_duration.
    """
    paths: List[str] = []
    good: List[EDLEntry] = []

    for i, entry in enumerate(entries):
        clip_dur = max(entry.clip.end - entry.clip.start, 2.0 / fps)
        next_clip_dur = clip_dur  # safe fallback for last entry

        # Compute how much extra content this segment must provide for the
        # outgoing transition into the NEXT segment.
        out_t = 0.0
        if i < len(entries) - 1:
            next_entry = entries[i + 1]
            next_clip_dur = max(next_entry.clip.end - next_entry.clip.start, 2.0 / fps)
            out_t = _compute_transition_duration(
                next_entry, fps, clip_dur, next_clip_dur
            )

        out_path = os.path.join(tmpdir, f"seg_{i:04d}.mp4")
        try:
            _render_one_segment(entry, out_path, resolution, fps, extra_duration=out_t)
            paths.append(out_path)
            good.append(entry)
        except subprocess.CalledProcessError as e:
            stderr = (e.stderr or "")[:400]
            print(f"[renderer] WARNING: segment {i} failed — {stderr}", flush=True)
        except Exception as e:
            print(f"[renderer] WARNING: segment {i} error: {e}", flush=True)

    return paths, good


def _render_one_segment(
    entry: EDLEntry,
    out_path: str,
    resolution: str,
    fps: int,
    extra_duration: float = 0.0,
) -> None:
    clip = entry.clip
    base_dur = clip.end - clip.start
    if base_dur <= 0:
        base_dur = 0.5  # [PATCH] clamped negative duration

    # Render the clip's own duration + extra content for the outgoing transition.
    # Minimum of 2 frames so xfade math never underflows.
    seg_dur = max(float(entry.audio_end - entry.audio_start), base_dur)
    render_dur = max(seg_dur + extra_duration, 2.0 / fps)

    speed = entry.clip_playback_speed
    for fx in entry.effects:
        if fx in SPEED_EFFECTS:
            speed = SPEED_EFFECTS[fx]
            break

    vf_parts = []
    # fps= converts decoded frames to target rate.
    # -r below stamps the MP4 container-level frame-rate header.
    vf_parts.append(f"fps={fps}")
    vf_parts.append(f"scale={resolution}:force_original_aspect_ratio=decrease")
    vf_parts.append(f"pad={resolution}:(ow-iw)/2:(oh-ih)/2")

    if speed != 1.0:
        vf_parts.append(f"setpts={1.0 / speed:.4f}*PTS")

    for fx in entry.effects:
        flt = EFFECT_FILTERS.get(fx)
        if flt:
            vf_parts.append(flt)

    vf_chain = ",".join(vf_parts)
    # Fix 1a: clone last frame if source clip is shorter than render_dur.
    vf_chain += f",tpad=stop_mode=clone:stop_duration={render_dur:.4f}"
    atempo   = _build_atempo(speed)

    cmd = [
        "ffmpeg", "-y",
        *(["-stream_loop", "-1"] if seg_dur > base_dur else []),
        "-ss", str(clip.start),
        "-t",  str(render_dur),
        "-i",  clip.source_file,
        "-vf", vf_chain,
    ]
    if speed != 1.0 and atempo:
        cmd += ["-af", atempo]
    cmd += [
        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
        "-r", str(fps),                   # Fix A: container-level fps header
        "-video_track_timescale", SEGMENT_TIMESCALE,  # Fix B: uniform timescale
        "-c:a", "aac", "-ar", "44100",
        "-pix_fmt", "yuv420p",
        "-t", str(render_dur),  # Fix 1b: output trim � exact segment length
        out_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def _build_atempo(speed: float) -> Optional[str]:
    if speed == 1.0:
        return None
    filters, remaining = [], speed
    while remaining > 2.0:
        filters.append("atempo=2.0"); remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.5"); remaining /= 0.5
    filters.append(f"atempo={remaining:.4f}")
    return ",".join(filters)


# ── xfade transition concat ─────────────────────────────────────────────────

def _seg_duration(entry: EDLEntry, fps: int = 30) -> float:
    """Natural clip display duration (base_dur only, no extra transition content)."""
    raw = float(entry.audio_end - entry.audio_start)
    # Round DOWN to nearest frame (what FFmpeg actually outputs).
    frames = max(int(raw * fps), 2)
    return frames / fps


def _xfade_concat_with_audio(
    segment_paths: List[str],
    entries: List[EDLEntry],
    audio_path: str,
    output_path: str,
    total_duration: float,
    fps: int = 30,
) -> None:
    """
    Build a chained xfade filter complex.  Because each segment was rendered
    with extra_duration = outgoing_transition_dur, the cumulative offset now
    advances by (clip_dur - XFADE_SAFETY_S) per step instead of
    (clip_dur - t_dur - frame_dur), so the video chain correctly reaches
    total_duration with only milliseconds of drift.
    """
    frame_dur = 1.0 / fps
    durations = [_seg_duration(e, fps) for e in entries[:len(segment_paths)]]

    filter_parts: List[str] = []
    cumulative   = 0.0
    last_label   = "0:v"

    for i in range(1, len(segment_paths)):
        t_type = (getattr(entries[i], "transition_in", "cut") or "cut").strip()
        t_dur  = float(getattr(entries[i], "transition_duration", 0.3) or 0.3)

        if t_type not in XFADE_TRANSITIONS:
            t_type = "dissolve" if t_type not in ("", "cut") else "fade"
            if t_type == "fade":
                t_dur = 2 * frame_dur

        max_t = min(durations[i - 1] * 0.40, durations[i] * 0.40, 1.5)
        t_dur = max(min(t_dur, max_t), 2 * frame_dur)

        # With the segment pre-extended by t_dur, the rendered_duration[i-1] =
        # durations[i-1] + t_dur.  So:
        #   offset = cumulative + (durations[i-1] + t_dur) - t_dur - SAFETY
        #          = cumulative + durations[i-1] - SAFETY
        # This means the offset advances by clip_dur each step, not clip_dur−t_dur.
        offset = cumulative + durations[i - 1] - XFADE_SAFETY_S
        offset = max(offset, cumulative + XFADE_SAFETY_S)  # always advance
        offset = max(offset, 0.0)
        cumulative = offset

        out_label = f"v{i}"
        filter_parts.append(
            f"[{last_label}][{i}:v]"
            f"xfade=transition={t_type}:duration={t_dur:.4f}:offset={offset:.4f}"
            f"[{out_label}]"
        )
        last_label = out_label

    # Fix 2: pad final xfade output to cover total_duration.
    # Prevents freeze when xfade chain ends before audio finishes.
    _tpad_f = "[{}]tpad=stop_mode=clone:stop_duration={:.4f}[_vpad]".format(
        last_label, total_duration + 1.0)
    filter_parts.append(_tpad_f)
    last_label = "_vpad"

    audio_idx = len(segment_paths)

    cmd = ["ffmpeg", "-y"]
    for p in segment_paths:
        cmd += ["-i", p]
    cmd += ["-i", audio_path]
    cmd += [
        "-filter_complex", ";".join(filter_parts),
        "-map", f"[{last_label}]",
        "-map", f"{audio_idx}:a:0",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
        "-t", str(total_duration),
        "-movflags", "+faststart",
        "-pix_fmt", "yuv420p",
        output_path,
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        stderr = (e.stderr or "")[-2000:]
        print(f"[renderer] FFmpeg xfade stderr (last 2000 chars):\n{stderr}", flush=True)
        raise


# ── Simple concat + audio mix ────────────────────────────────────────────────

def _write_concat_list(tmpdir: str, segment_paths: List[str]) -> str:
    concat_path = os.path.join(tmpdir, "concat.txt")
    with open(concat_path, "w") as f:
        for p in segment_paths:
            f.write(f"file '{p}'\n")
    return concat_path


def _concat_with_audio(
    concat_list: str,
    audio_path: str,
    output_path: str,
    total_duration: float,
) -> None:
    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0", "-i", concat_list,
        "-i", audio_path,
        "-vf", f"tpad=stop_mode=clone:stop_duration={total_duration + 1.0:.4f}",
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
        "-t", str(total_duration),
        "-movflags", "+faststart",
        "-pix_fmt", "yuv420p",
        output_path,
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        stderr = (e.stderr or "")[-2000:]
        print(f"[renderer] FFmpeg concat stderr (last 2000 chars):\n{stderr}", flush=True)
        raise
