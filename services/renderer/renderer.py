import math
import os
import subprocess
import tempfile
from typing import List, Optional, Tuple
from shared.schemas import EditDecisionList, EDLEntry

OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/data/output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Effect filter chains ───────────────────────────────────────────────────
# Each value is an FFmpeg -vf filter string (or None for code-handled effects).

EFFECT_FILTERS = {
    # ── Original effects ──────────────────────────────────────────────────
    "zoom_pulse":           "zoompan=z='min(zoom+0.08,1.18)':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=hd720",
    "flash":                "curves=all='0/0.9 0.5/1 1/1'",
    "chromatic_aberration": "rgbashift=rh=6:rv=0:gh=-3:gv=0:bh=-6:bv=0",
    "sat_surge":            "eq=saturation=2.2:contrast=1.1",
    "motion_blur":          "tmix=frames=4:weights='4 3 2 1'",
    "vignette_pulse":       "vignette=angle=PI/4:mode=backward",
    "color_warm":           "colorbalance=rs=0.2:gs=0.05:bs=-0.15:rm=0.1:gm=0.02:bm=-0.08",
    "color_cool":           "colorbalance=rs=-0.15:gs=0.02:bs=0.2:rm=-0.08:gm=0.01:bm=0.1",
    "desaturate":           "eq=saturation=0.08",
    "speed_ramp_up":        None,   # handled via setpts
    "speed_ramp_down":      None,

    # ── New VFX ───────────────────────────────────────────────────────────
    # Atmosphere
    "vignette":             "vignette=PI/5:mode=forward",
    "halation":             "gblur=sigma=8,colorbalance=rs=0.3:gs=-0.1:bs=-0.2,eq=brightness=0.06",
    "bloom":                "gblur=sigma=4,eq=brightness=0.06:contrast=1.12:saturation=1.15",

    # Color grades (LUT-style via FFmpeg colorbalance + eq)
    "lut_orange_teal":      "colorbalance=rs=0.15:gs=-0.05:bs=-0.2:rm=0.1:gm=-0.02:bm=-0.15:rh=0.08:gh=0.04:bh=-0.08",
    "lut_horror":           "colorbalance=rs=-0.1:gs=0.15:bs=-0.1:rm=-0.05:gm=0.1:bm=-0.05,eq=saturation=0.65:contrast=1.2",
    "lut_bleach":           "curves=r='0/0.05 0.5/0.55 1/1':g='0/0.02 0.5/0.5 1/0.95':b='0/0 0.5/0.48 1/0.9',eq=saturation=0.75",
    "lut_cold_crush":       "colorbalance=rs=-0.2:gs=0.05:bs=0.25:rm=-0.1:gm=0.02:bm=0.15,eq=contrast=1.15:saturation=0.8",

    # Digital corruption / glitch
    "glitch":               "noise=alls=30:allf=t,rgbashift=rh=10:rv=2:gh=-6:gv=-2:bh=4:bv=2",
    "glitch_heavy":         "noise=alls=60:allf=t,rgbashift=rh=18:rv=4:gh=-12:gv=-4:bh=8:bv=4",
    "scan_lines":           "drawgrid=width=0:height=4:thickness=1:color=black@0.3",

    # Contrast / punch
    "contrast_crush":       "curves=all='0/0 0.25/0.35 0.75/0.88 1/1',eq=contrast=1.3:brightness=-0.05",
    "overexpose":           "eq=brightness=0.2:contrast=1.4:saturation=0.6",
}

# Speed multipliers for speed-ramp effects
SPEED_EFFECTS = {
    "speed_ramp_up":   0.5,   # 2x faster
    "speed_ramp_down": 2.0,   # half speed
}

# Valid FFmpeg xfade transition names (subset — full list is longer)
XFADE_TRANSITIONS = {
    "fade", "fadeblack", "fadewhite", "fadegrays", "fadefast",
    "dissolve", "pixelize", "distance", "radial", "zoomin",
    "wipeleft", "wiperight", "wipeup", "wipedown",
    "wipetl", "wipetr", "wipebl", "wipebr",
    "slideleft", "slideright", "slideup", "slidedown",
    "circlecrop", "rectcrop", "diagtl", "diagtr",
    "squeezeh", "squeezev",
}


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

    print(f"[renderer] Rendering {len(edl.entries)} clips -> {output_path}")

    with tempfile.TemporaryDirectory() as tmpdir:
        segment_paths, good_entries = _render_segments(
            edl.entries, tmpdir, target_resolution, target_fps
        )

        if not segment_paths:
            raise RuntimeError("No segments rendered successfully")

        # Detect if any transitions are non-cut xfades
        has_xfade = any(
            getattr(e, "transition_in", "cut") not in ("cut", "", None)
            for e in good_entries[1:]
        )

        if has_xfade and len(segment_paths) <= 50:
            print(f"[renderer] xfade mode ({len(segment_paths)} clips)")
            _xfade_concat_with_audio(
                segment_paths, good_entries, audio_path, output_path, edl.total_duration
            )
        else:
            if has_xfade:
                print(f"[renderer] {len(segment_paths)} clips > 50 — falling back to simple concat")
            concat_list = _write_concat_list(tmpdir, segment_paths)
            _concat_with_audio(concat_list, audio_path, output_path, edl.total_duration)

    print(f"[renderer] Output ready: {output_path}")
    return output_path


# ── Segment rendering ───────────────────────────────────────────────────────

def _render_segments(
    entries: List[EDLEntry],
    tmpdir: str,
    resolution: str,
    fps: int,
) -> Tuple[List[str], List[EDLEntry]]:
    """Returns (paths_of_successful_segments, corresponding_entries)."""
    paths: List[str] = []
    good: List[EDLEntry] = []
    for i, entry in enumerate(entries):
        out_path = os.path.join(tmpdir, f"seg_{i:04d}.mp4")
        try:
            _render_one_segment(entry, out_path, resolution, fps)
            paths.append(out_path)
            good.append(entry)
        except subprocess.CalledProcessError as e:
            stderr = e.stderr[:300] if e.stderr else ""
            print(f"[renderer] WARNING: segment {i} failed — {stderr}")
        except Exception as e:
            print(f"[renderer] WARNING: segment {i} error: {e}")
    return paths, good


def _render_one_segment(
    entry: EDLEntry,
    out_path: str,
    resolution: str,
    fps: int,
) -> None:
    clip = entry.clip
    source_duration = clip.end - clip.start   # actual footage available
    if source_duration <= 0:
        raise ValueError(f"Invalid clip duration: {source_duration}")

    # Target: how long this segment should be in the final edit (audio slot size)
    target_duration = float(entry.audio_end - entry.audio_start)
    if target_duration <= 0:
        target_duration = source_duration

    # Determine playback speed
    speed = entry.clip_playback_speed
    for fx in entry.effects:
        if fx in SPEED_EFFECTS:
            speed = SPEED_EFFECTS[fx]
            break

    vf_parts = []

    # 1. Normalise: fps → scale → pad
    vf_parts.append(f"fps={fps}")
    vf_parts.append(f"scale={resolution}:force_original_aspect_ratio=decrease")
    vf_parts.append(f"pad={resolution}:(ow-iw)/2:(oh-ih)/2")

    # 2. Speed ramp
    if speed != 1.0:
        vf_parts.append(f"setpts={1.0 / speed:.4f}*PTS")

    # 3. Named visual effects
    for fx in entry.effects:
        flt = EFFECT_FILTERS.get(fx)
        if flt:
            vf_parts.append(flt)

    # 4. If the source clip is shorter than its audio slot, extend the input read
    #    to use as much source footage as possible before resorting to looping.
    #    This avoids micro-looping short clips (e.g. 6 repetitions of 0.2s = stutter).
    #    output_of_source = playback duration of extracted footage after speed.
    output_of_source = source_duration / speed if speed != 1.0 else source_duration
    needs_loop = output_of_source < target_duration * 0.98   # more than 2% short
    input_duration = source_duration  # how much source footage to read

    if needs_loop:
        # Read enough source to fill the slot naturally:
        #   target_duration * speed seconds of source == target_duration seconds of output.
        # The loop filter stays as a single-cycle safety net for genuinely short files.
        # size= is large so all available frames buffer before any loop fires.
        # Extended read: give the loop filter as many real frames as possible.
        # loop_frames is based on the extended read so output -t target_duration
        # cuts before any visible repetition when the source file has footage.
        # loop_count is the WORST-CASE guarantee: if the file truly ends at
        # clip.end (original source_duration), this many repetitions still cover
        # the full slot. When the file has more footage, the extra loops never
        # fire because the output -t cuts first.
        # tpad is a last-resort failsafe: if EOF limits both the read AND the
        # loop, clone the last frame rather than leaving the segment short.
        input_duration = max(source_duration,
                             target_duration * (speed if speed != 1.0 else 1.0))
        loop_frames = max(1, int(round(input_duration * fps)))
        loop_count  = max(1, math.ceil(target_duration / max(output_of_source, 0.01)) - 1)
        vf_parts.append(f"loop=loop={loop_count}:size={loop_frames}:start=0")
        # tpad removed: loop_count already guarantees loop total >= target_duration.
        # A tpad here caused visible still-frame freezes when EOF limited source footage.
        # Freeze safety is handled at the concat level (_xfade_concat_with_audio / _concat_with_audio).

    vf_chain = ",".join(vf_parts)
    atempo   = _build_atempo(speed)

    cmd = [
        "ffmpeg", "-y",
        "-ss", str(clip.start),
        "-t",  str(input_duration),
        "-i",  clip.source_file,
        "-vf", vf_chain,
    ]
    if needs_loop:
        # Strip audio entirely when looping video: the loop filter makes the
        # video stream infinite but the audio stream ends at source_duration,
        # causing ffmpeg to deadlock waiting for both streams to finish muxing.
        # Segment audio is discarded by _xfade_concat_with_audio (music track
        # replaces it), so -an has no effect on the final output.
        cmd += ["-an"]
    else:
        if speed != 1.0 and atempo:
            cmd += ["-af", atempo]
        cmd += ["-c:a", "aac", "-ar", "44100"]
    cmd += [
        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
        "-pix_fmt", "yuv420p",
        "-t", str(target_duration),   # hard cap: never longer than the slot
        out_path,
    ]
    subprocess.run(
        cmd, check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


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

def _seg_duration(entry: EDLEntry) -> float:
    # Use the EDL audio slot duration — this matches the actual rendered segment
    # length (each segment is now padded/trimmed to its audio slot in
    # _render_one_segment). Using clip duration here caused xfade offsets to
    # be calculated on short clips, making clips overlap or skip sections.
    slot = float(entry.audio_end - entry.audio_start)
    return max(slot, 0.1)


def _xfade_concat_with_audio(
    segment_paths: List[str],
    entries: List[EDLEntry],
    audio_path: str,
    output_path: str,
    total_duration: float,
) -> None:
    durations = [_seg_duration(e) for e in entries[:len(segment_paths)]]

    filter_parts: List[str] = []
    cumulative   = 0.0
    last_label   = "0:v"

    for i in range(1, len(segment_paths)):
        t_type = (getattr(entries[i], "transition_in", "cut") or "cut").strip()
        t_dur  = float(getattr(entries[i], "transition_duration", 0.3) or 0.3)

        # Map "cut" or unknown names to a near-instant fade so the chain stays intact
        if t_type not in XFADE_TRANSITIONS:
            t_type = "dissolve" if t_type not in ("", "cut") else "fade"
            if t_type == "fade":
                t_dur = 0.04   # ~1 frame — visually a hard cut

        # Clamp transition duration to half of either clip (max 1.5 s)
        t_dur = max(min(t_dur, durations[i - 1] * 0.45, durations[i] * 0.45, 1.5), 0.04)

        # offset = time in the current output where the transition should START
        # Derivation: offset[i] = offset[i-1] + d[i-1] - t_dur[i]
        offset     = cumulative + durations[i - 1] - t_dur
        offset     = max(offset, 0.0)
        cumulative = offset

        out_label = f"v{i}"
        filter_parts.append(
            f"[{last_label}][{i}:v]"
            f"xfade=transition={t_type}:duration={t_dur:.3f}:offset={offset:.3f}"
            f"[{out_label}]"
        )
        last_label = out_label

    # Pad the final video stream so the last frame holds through the full audio
    # duration. Without this, if clips end before total_duration the video
    # track runs out and the player freezes on the last frame while audio plays.
    pad_stop = 5.0  # small safety buffer only; -t output cap handles the rest
    pad_label = f"{last_label}_pad"
    filter_parts.append(
        f"[{last_label}]tpad=stop_mode=clone:stop_duration={pad_stop:.3f}[{pad_label}]"
    )
    last_label = pad_label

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
    subprocess.run(
        cmd, check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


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
    # tpad clones the last frame so the video track is never shorter than the
    # audio track — prevents the freeze-on-last-frame bug.
    pad_stop = 5.0  # small safety buffer only; -t output cap handles the rest
    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0", "-i", concat_list,
        "-i", audio_path,
        "-filter_complex",
            f"[0:v]tpad=stop_mode=clone:stop_duration={pad_stop:.3f}[vout]",
        "-map", "[vout]", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
        "-t", str(total_duration),
        "-movflags", "+faststart",
        "-pix_fmt", "yuv420p",
        output_path,
    ]
    subprocess.run(
        cmd, check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
