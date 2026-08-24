# services/sync_agent/syncer.py
import json, os, re, random
from typing import Optional

# ── LLM client (lazy, Gemini with rule-based fallback) ──────────────────────
_client = None

def _get_client():
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY", "")
        if not api_key:
            return None
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            _client = genai.GenerativeModel("gemini-1.5-flash")
        except Exception:
            _client = None
    return _client


def _llm(prompt: str) -> str:
    client = _get_client()
    if not client:
        return ""
    try:
        resp = client.generate_content(prompt)
        return resp.text or ""
    except Exception as e:
        print(f"[syncer] LLM error: {e}")
        return ""


# ── Marker helpers ──────────────────────────────────────────────────────────

def _format_markers_for_prompt(clip_markers: list) -> str:
    """Convert marker list to a readable string for LLM context."""
    if not clip_markers:
        return ""
    lines = ["\n## USER-PLACED CLIP MARKERS\n"
             "The user has manually scrubbed their video clips and placed the "
             "following markers to guide the edit. Treat these as high-priority "
             "editorial instructions:\n"]
    # Group by filename
    by_file = {}
    for m in clip_markers:
        fn = m.get("filename", "unknown")
        by_file.setdefault(fn, []).append(m)

    tag_instructions = {
        "HIGH_POINT":    "PRIORITIZE — use this segment, it is a visual or emotional peak",
        "ANCHOR":        "MUST INCLUDE — this segment must appear in the final edit",
        "ESTABLISHING":  "Good establishing/intro shot for this clip",
        "COMBAT":        "Action/combat footage — good for beat-synced rapid cuts",
        "CUT_HERE":      "Suggested cut point — consider starting or ending a segment here",
        "AVOID":         "SKIP — do not use footage near this timestamp",
    }

    for filename, marks in by_file.items():
        lines.append(f"### {filename}")
        for m in sorted(marks, key=lambda x: x.get("timestamp", 0)):
            ts = m.get("timestamp", 0)
            tag = m.get("tag", "HIGH_POINT")
            intensity = m.get("intensity", 3)
            note = m.get("note", "")
            dur = m.get("duration", 3.0)
            instruction = tag_instructions.get(tag, "")
            mins = int(ts // 60)
            secs = ts % 60
            ts_str = f"{mins}:{secs:05.2f}"
            intensity_str = f" [Intensity {intensity}/5]" if tag in ("HIGH_POINT", "COMBAT", "ANCHOR") else ""
            note_str = f" — '{note}'" if note else ""
            lines.append(f"  - {ts_str}{intensity_str} | {tag}{note_str}: {instruction}")
        lines.append("")

    lines.append("When building the EDL, ANCHOR and HIGH_POINT markers take "
                 "precedence over algorithmic segment selection. "
                 "AVOID markers define excluded timestamp ranges (±5 seconds). "
                 "Intensity 5 markers should appear at or near the song's loudest beats.")
    return "\n".join(lines)


def _apply_marker_constraints(segments: list, clip_markers: list,
                              video_data: dict) -> list:
    """
    Rule-based: enforce ANCHOR markers (must include),
    boost HIGH_POINT markers, remove AVOID ranges.
    `segments` is a list of dicts with keys: clip, audio_start, audio_end,
    clip_start (optional).
    """
    if not clip_markers:
        return segments

    avoid_ranges = []   # [(filename, ts_start, ts_end)]
    anchor_segments = []  # segments we MUST inject

    for m in clip_markers:
        fn  = m.get("filename", "")
        ts  = float(m.get("timestamp", 0))
        dur = float(m.get("duration", 3.0))
        tag = m.get("tag", "")

        if tag == "AVOID":
            avoid_ranges.append((fn, max(0, ts - 5), ts + dur + 5))

        elif tag in ("ANCHOR", "HIGH_POINT") and m.get("intensity", 1) >= 4:
            # Build a required segment for this clip near this timestamp
            anchor_segments.append({
                "clip": fn,
                "clip_start": max(0, ts - 0.5),
                "clip_duration": dur,
                "tag": tag,
                "intensity": m.get("intensity", 3),
                "note": m.get("note", ""),
            })

    # Filter out avoid ranges from existing segments
    def is_avoided(seg):
        clip = seg.get("clip", "")
        cs   = seg.get("clip_start", 0)
        for fn, a_start, a_end in avoid_ranges:
            if fn in clip and a_start <= cs <= a_end:
                return True
        return False

    filtered = [s for s in segments if not is_avoided(s)]
    return filtered, anchor_segments


# ── Main EDL builder ────────────────────────────────────────────────────────

EFFECT_SELECTOR_SYSTEM = """
You are an expert video editor AI called SynesthAI. Your job is to create an
Edit Decision List (EDL) that synchronises video clips to a music track.

You will receive:
1. Audio analysis (beats, tempo, segments, energy profile)
2. Video clip metadata (filenames, durations, detected scenes)
3. A creative prompt from the user
4. Optional user-placed clip markers with timestamps and tags
5. Edit parameters (linearity, chaos, VFX, transition style)

Output a single JSON object matching this schema exactly:
{
  "entries": [
    {
      "clip": "<filename>",
      "audio_start": <float, seconds into the song>,
      "audio_end": <float>,
      "clip_playback_speed": <float, 1.0 = normal>,
      "effects": ["<effect_name>", ...],
      "transition_in": "<xfade_type or cut>",
      "transition_duration": <float, seconds>
    }
  ],
  "total_duration": <float>
}

Available effects: zoom_pulse, flash, chromatic_aberration, sat_surge,
motion_blur, vignette_pulse, color_warm, color_cool, desaturate,
speed_ramp_up, speed_ramp_down, vignette, lut_orange_teal, lut_horror,
lut_bleach, lut_cold_crush, bloom, glitch, glitch_heavy, scan_lines,
contrast_crush, halation, overexpose

Rules:
- Match cuts to beat timestamps when possible
- ANCHOR markers MUST appear in the EDL near their timestamp
- HIGH_POINT (intensity 4-5) should align with the loudest beats
- AVOID markers define excluded clip regions (±5 seconds)
- Respect linearity: 1.0 = strict chronological clip order,
  0.0 = any clip at any time
- Ensure total_duration matches the target
"""


def build_edl(
    audio_data: dict,
    video_data: dict,
    config: dict,
    transition_style: str = "dissolve",
    vfx_pack: str = "",
) -> dict:
    """
    Build an Edit Decision List.
    config may contain 'clip_markers': list of marker dicts.
    Returns {"status": "ok", "result": <edl dict>}.
    """
    clip_markers = config.get("clip_markers", [])
    user_prompt  = config.get("user_prompt", "")
    linearity    = float(config.get("linearity", 0.75))
    chaos        = float(config.get("chaos_factor", 0.5))
    intensity    = float(config.get("effect_intensity", 0.7))
    target_dur   = int(config.get("target_duration", 240))

    marker_context = _format_markers_for_prompt(clip_markers)

    # ── Stage 1: Scene/mood analysis ───────────────────────────────────────
    analysis_prompt = f"""
Analyse this audio and video data for a music video edit.

AUDIO DATA:
{json.dumps(audio_data, indent=2)[:3000]}

VIDEO CLIPS:
{json.dumps(list(video_data.keys()), indent=2)}

USER PROMPT:
{user_prompt or 'No specific prompt provided.'}
{marker_context}

Return a JSON object with:
- "mood": one word
- "dominant_energy": float 0-1
- "recommended_cut_density": "sparse" | "moderate" | "dense" | "frantic"
- "key_moments": list of {{"audio_time": float, "description": str}}
- "anchor_timestamps": list of audio timestamps where ANCHOR/HIGH_POINT markers should appear
Return only the JSON, no other text.
"""
    analysis_raw = _llm(analysis_prompt)
    try:
        analysis = json.loads(_extract_json(analysis_raw))
    except Exception:
        analysis = {"mood": "neutral", "dominant_energy": 0.6,
                    "recommended_cut_density": "moderate",
                    "key_moments": [], "anchor_timestamps": []}

    # ── Stage 2: Segment plan ──────────────────────────────────────────────
    segment_prompt = f"""
You are planning a music video edit. Given the analysis below, create a
high-level segment plan showing which video clips should play during which
parts of the song.

ANALYSIS:
{json.dumps(analysis, indent=2)}

VIDEO CLIPS AVAILABLE:
{json.dumps({k: v.get('duration', 0) for k, v in video_data.items()}, indent=2)}

AUDIO SEGMENTS:
{json.dumps(audio_data.get('segments', [])[:20], indent=2)}

USER PROMPT: {user_prompt or 'No prompt.'}
{marker_context}

Linearity: {linearity} (1.0=strict chronological, 0.0=free)
Target duration: {target_dur} seconds
Transition style: {transition_style}

Return JSON: {{"plan": [{{"audio_start": float, "audio_end": float,
"clip": str, "description": str, "priority": "anchor"|"high"|"normal"}}]}}
"""
    plan_raw = _llm(segment_prompt)
    try:
        plan = json.loads(_extract_json(plan_raw)).get("plan", [])
    except Exception:
        plan = []

    # ── Stage 3: Full EDL generation ───────────────────────────────────────
    vfx_list = [v.strip() for v in vfx_pack.split(",") if v.strip()] if vfx_pack else []

    edl_prompt = f"""
{EFFECT_SELECTOR_SYSTEM}

AUDIO DATA:
{json.dumps(audio_data, indent=2)[:4000]}

VIDEO CLIPS:
{json.dumps({k: {{"duration": v.get('duration',0)}} for k,v in video_data.items()}, indent=2)}

SEGMENT PLAN:
{json.dumps(plan, indent=2)}

USER PROMPT: {user_prompt or 'No prompt.'}
{marker_context}

PARAMETERS:
- linearity: {linearity}
- chaos_factor: {chaos}
- effect_intensity: {intensity}
- transition_style: {transition_style}
- vfx_pack: {vfx_list}
- target_duration: {target_dur}

Generate the full EDL JSON now. Output ONLY valid JSON matching the schema.
"""
    edl_raw = _llm(edl_prompt)
    try:
        edl = json.loads(_extract_json(edl_raw))
        if "entries" in edl and len(edl["entries"]) > 0:
            return {"status": "ok", "result": edl}
    except Exception:
        pass

    # ── Fallback: rule-based EDL ───────────────────────────────────────────
    print("[syncer] LLM EDL failed, using rule-based fallback")
    edl = _rule_based_edl(audio_data, video_data, config,
                          transition_style, vfx_list, clip_markers)
    return {"status": "ok", "result": edl}


def _rule_based_edl(
    audio_data: dict,
    video_data: dict,
    config: dict,
    transition_style: str,
    vfx_list: list,
    clip_markers: list,
) -> dict:
    """Deterministic fallback EDL builder with marker awareness."""
    beats       = audio_data.get("beats", [])
    segments    = audio_data.get("segments", [])
    clip_names  = list(video_data.keys())
    target_dur  = int(config.get("target_duration", 240))
    linearity   = float(config.get("linearity", 0.75))
    chaos       = float(config.get("chaos_factor", 0.5))
    intensity   = float(config.get("effect_intensity", 0.7))

    if not clip_names:
        return {"entries": [], "total_duration": 0}

    # Build beat-boundary timestamps
    beat_times = [float(b) for b in beats if float(b) <= target_dur]
    if not beat_times:
        beat_times = list(range(0, target_dur + 4, 4))

    # Group markers by type for quick lookup
    anchor_markers = [m for m in clip_markers
                      if m.get("tag") in ("ANCHOR", "HIGH_POINT")
                      and m.get("intensity", 0) >= 4]
    avoid_ranges   = [(m.get("filename",""),
                       float(m.get("timestamp",0)) - 5,
                       float(m.get("timestamp",0)) + float(m.get("duration",3)) + 5)
                      for m in clip_markers if m.get("tag") == "AVOID"]

    entries = []
    clip_idx = 0
    n = len(clip_names)

    def next_clip(current_idx):
        if linearity >= 0.9:
            return (current_idx + 1) % n
        elif linearity <= 0.1:
            return random.randint(0, n - 1)
        else:
            if random.random() < linearity:
                return (current_idx + 1) % n
            else:
                return random.randint(0, n - 1)

    def is_avoided(clip_name, ts):
        for fn, a, b in avoid_ranges:
            if fn in clip_name and a <= ts <= b:
                return True
        return False

    def pick_effects(energy: float, section: str) -> list:
        fx = []
        if vfx_list:
            fx = [v for v in vfx_list
                  if random.random() < (intensity * energy)]
        if not fx and energy > 0.7:
            fx = ["chromatic_aberration"] if intensity > 0.5 else []
        return fx[:3]

    def transition_for_section(section: str) -> tuple:
        """Returns (transition_in, duration)."""
        section_map = {
            "intro":  ("fadeblack", 0.5),
            "verse":  (transition_style, 0.3),
            "chorus": (transition_style, 0.25),
            "bridge": ("dissolve",  0.5),
            "outro":  ("fadeblack", 0.8),
        }
        return section_map.get(section, (transition_style, 0.3))

    # Pre-compute audio segment map
    seg_map = {}  # beat_time -> {label, energy}
    for seg in segments:
        seg_start = float(seg.get("start", 0))
        seg_end   = float(seg.get("end", seg_start + 10))
        label     = seg.get("label", "verse")
        energy    = float(seg.get("energy", 0.5))
        for bt in beat_times:
            if seg_start <= bt <= seg_end:
                seg_map[bt] = {"label": label, "energy": energy}

    # Build entries at each beat boundary
    prev_audio_end = 0.0
    for i, bt in enumerate(beat_times):
        if bt >= target_dur:
            break
        next_bt = beat_times[i + 1] if i + 1 < len(beat_times) else min(bt + 4, target_dur)
        seg_info = seg_map.get(bt, {"label": "verse", "energy": 0.5})
        label  = seg_info["label"]
        energy = seg_info["energy"]

        clip = clip_names[clip_idx % n]
        # Skip avoided timestamps at start of clip
        clip_ts = 0.0
        if is_avoided(clip, clip_ts):
            clip_ts = float(video_data.get(clip, {}).get("duration", 10)) * 0.3

        trans_in, trans_dur = transition_for_section(label)
        effects = pick_effects(energy, label)

        entries.append({
            "clip": clip,
            "audio_start": round(bt, 3),
            "audio_end":   round(next_bt, 3),
            "clip_playback_speed": 1.0,
            "effects": effects,
            "transition_in": trans_in,
            "transition_duration": trans_dur,
        })

        prev_audio_end = next_bt
        clip_idx = next_clip(clip_idx)

    # Inject ANCHOR / HIGH_POINT markers into the EDL
    # Find the closest entry to each marker's expected audio position
    # and replace with the marker's clip+timestamp
    for m in sorted(anchor_markers, key=lambda x: x.get("intensity", 0), reverse=True):
        filename  = m.get("filename", "")
        clip_ts   = float(m.get("timestamp", 0))
        dur       = float(m.get("duration", 3.0))
        intensity_m = m.get("intensity", 4)

        # Find anchor_timestamps from analysis or place at proportional position
        # Use intensity to determine where in the song this should appear
        # Intensity 5 → near end (climax), intensity 1 → early
        song_position = (intensity_m / 5.0) * target_dur * 0.8 + target_dur * 0.05

        # Find nearest entry
        best_idx = 0
        best_dist = float("inf")
        for idx, e in enumerate(entries):
            d = abs(e["audio_start"] - song_position)
            if d < best_dist:
                best_dist = d
                best_idx = idx

        if entries:
            entry = entries[best_idx].copy()
            entry["clip"] = filename
            entry["_marker_clip_start"] = clip_ts
            entry["_marker_tag"] = m.get("tag", "")
            if m.get("tag") == "HIGH_POINT" and intensity_m >= 4:
                entry["effects"] = [v for v in vfx_list][:4] or ["bloom", "chromatic_aberration"]
            entries[best_idx] = entry

    total = entries[-1]["audio_end"] if entries else 0
    return {"entries": entries, "total_duration": round(total, 3)}


def _extract_json(text: str) -> str:
    """Extract first JSON object or array from text."""
    text = text.strip()
    # Remove markdown code fences
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = re.sub(r"```\s*", "", text)
    text = text.strip()
    # Find first { or [
    for i, ch in enumerate(text):
        if ch in ("{", "["):
            return text[i:]
    return text


def _merge_edl(edl_llm: dict, edl_rule: dict) -> dict:
    """Merge LLM EDL with rule-based fallback entries where LLM is sparse."""
    llm_entries  = edl_llm.get("entries", [])
    rule_entries = edl_rule.get("entries", [])
    if len(llm_entries) >= len(rule_entries) * 0.7:
        return edl_llm
    merged = llm_entries + rule_entries[len(llm_entries):]
    total  = merged[-1]["audio_end"] if merged else 0
    return {"entries": merged, "total_duration": round(total, 3)}
