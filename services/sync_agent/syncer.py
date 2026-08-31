import json
import random
from typing import List, Dict, Optional
from shared.schemas import (
    AudioAnalysis, VideoLibrary, VideoClipSegment,
    EDLEntry, EditDecisionList
)
from llm_client import call_llm_json

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _linearity_description(v: float) -> str:
    if v >= 0.9:
        return ("FULLY LINEAR (1.0): Clips MUST play in their exact sequential order "
                "from the source video. No jumps. Long takes. Treat it as a single "
                "continuous playback of the source material, timed to the music.")
    elif v >= 0.75:
        return (f"NEAR-LINEAR ({v:.0%}): Clips mostly follow the sequential order of the "
                "source video. Only allow non-sequential jumps at major section "
                "boundaries (drop, climax, breakdown). No random jumping mid-section.")
    elif v >= 0.55:
        return (f"MOSTLY LINEAR ({v:.0%}): Clips follow the source order as a backbone, "
                "but you may jump non-sequentially for dramatic effect at key moments "
                "(up to 20% of cuts). Prefer returning to where you left off after a jump.")
    elif v >= 0.45:
        return (f"BALANCED ({v:.0%}): Mix of sequential and non-sequential clips. "
                "Roughly half the cuts advance the source sequentially; half jump "
                "freely based on energy and mood matching.")
    elif v >= 0.25:
        return (f"MOSTLY NON-LINEAR ({v:.0%}): Clips may come from any point in the "
                "source video. Prefer energy/mood matching over sequential order. "
                "Use the sequential fallback only during rest/anchor moments.")
    elif v >= 0.1:
        return (f"HIGHLY NON-LINEAR ({v:.0%}): Clips are drawn almost entirely by "
                "energy and mood match, with no regard for their original position.")
    else:
        return ("COMPLETELY NON-LINEAR (0.0): Ignore all sequential ordering. "
                "Each clip is chosen purely by energy/mood match. Pure audio-reactive visual chaos.")


# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM PROMPTS
# ─────────────────────────────────────────────────────────────────────────────

DIRECTOR_BRIEF_SYSTEM = """
You are a visionary music video director. Read the audio analysis, video clip
library, and user parameters, then write a complete DIRECTOR'S BRIEF.

A great music video has:
1. A VISUAL THROUGHLINE: one or two anchor clips the viewer returns to.
2. AN ESCALATION ARC: visual intensity tracks the music.
3. COLOR COHERENCY: sections share a temperature; jumps are intentional.
4. MOTIF DEVELOPMENT: a visual idea introduced, developed, paid off.
5. REST MOMENTS: quiet after intensity for emotional contrast.

Assign every clip a ROLE: anchor / escalation / peak / rest / wildcard.

If a USER DIRECTIVE is provided, it takes absolute priority over defaults.
If a LINEARITY value is provided, it governs how clips are ordered -- honor it strictly.

Output valid JSON only.
"""

STRUCTURE_INTERPRETER_SYSTEM = """
You are a film editor with 20 years of experience cutting music videos.
You receive a director's brief and produce a detailed EDITORIAL PLAN.

Your plan must map each audio section to a visual strategy, specifying:
cut density, emotional intent, color direction, transition style, and
whether to use sequential or non-sequential clips (per the linearity setting).

Coherency rules:
- Anchor clip bookends (intro and outro)
- Peak clip reserved for single highest-energy moment
- After every peak section, next section uses rest/anchor clips
- Cuts shorten as energy rises, lengthen as energy falls
- Linearity setting governs sequential vs. free-jump clip selection

Output valid JSON only.
"""

EDL_GENERATOR_SYSTEM = """
You are an AI film editor assembling a music video.
You have: director's brief, editorial plan, beat grid, clip library.

HARD RULES:
1. Every cut MUST land on a beat_grid timestamp.
2. Clip duration = distance to next beat cut.
3. Clips with role 'peak' only when audio energy > 0.7.
4. Clips with role 'rest' only when audio energy < 0.45.
5. Anchor clip at start, after every peak section, and at end.
6. No more than 3 consecutive clips from the same source file.
7. Min clip duration: 1.0s. Max: 8.0s. No exceptions.
8. LINEARITY RULE: see the linearity instruction in the brief.
   At high linearity: clip IDs advance sequentially through the library.
   At low linearity: clip IDs chosen freely by energy/mood.
9. TRANSITION RULE: use the preferred_transition_style at section boundaries.
   Use "cut" within fast sections. Reserve slow transitions for emotional beats.
   Always set transition_duration (0.2-1.0s). First clip MUST use "cut".
10. SPEED RULE: set playback_speed on clips for dramatic effect.
    - Slow sections (energy < 0.4): playback_speed 0.5-0.75
    - Normal sections: playback_speed 1.0
    - Drop/peak sections: playback_speed 1.5-2.0
    - Stutter pattern: playback_speed 2.5, duration 0.2-0.35s, same clip_id x 3-5
11. COVERAGE RULE: Every clip_id in the library MUST appear at least once
    unless total video is under 10s. Spread low-weight clips into build/breakdown.
12. WEIGHT RULE: clip weight controls selection FREQUENCY only - never duration.
    weight 0.1=rare (once, rest/build only)  0.5=normal  1.0=featured  2.0+=hero
    No single clip may occupy more than 30% of total screen time at any weight.
13. CLIP NOTES: if CLIP NOTES appear in the directive, use them as mood/placement
    hints. e.g. "[clip foo.mp4]: use at emotional peak" -> feature at energy > 0.8.
14. OVERRIDE NOTES: if OVERRIDE CONTEXT NOTES appear in the directive, set matching
    energy, transition, and effect context for those timestamps.

SOFT RULES:
- Match clip color_temperature to section color direction.
- Vary clip duration within each section.
- High motion_intensity clips on sub_bass_hits.

Output valid JSON only.
"""
EFFECT_SELECTOR_SYSTEM = """
You are a VFX supervisor creating audio-tactile synesthesia.
Goal: the viewer physically FEELS the music through visual effects.

--- AVAILABLE EFFECTS ---

PER-CLIP VISUAL EFFECTS (set in 'effects' array):
  zoom_pulse         - zoom in burst. ONLY on sub_bass_hits. Max 1 per 2s.
  zoom_pulse_out     - zoom out burst. ONLY on sub_bass_hits. Alternate with zoom_pulse.
  flash              - white flash. ONLY on sharp transients. Very brief clips only.
  chromatic_aberration - RGB split. ONCE or TWICE at the climactic peak only.
  sat_surge          - saturation spike. Use at chorus / emotional release.
  motion_blur        - trailing blur. Use on fast-motion clips.
  vignette_pulse     - edge darkening. Use on intimate/close-up clips.
  color_warm         - warm color shift. Use during high-energy sections.
  color_cool         - cool color shift. Use during breakdown/rest sections.
  desaturate         - near black-and-white. Use at tension peaks before a drop.

CYBER PACK (dark, digital, glitchy):
  cyber_glitch       - heavy digital glitch. Reserve for single hardest hit.
  cyber_rgb          - RGB channel split, cleaner than chromatic_aberration.
  cyber_scanlines    - CRT horizontal scan lines. Use for tech/cold sections.
  cyber_neon         - blown-out neon saturation. Use at peak energy moments.

MOODY PACK (cinematic, emotional):
  duotone            - two-tone color wash. Use during breakdown/emotional sections.
  cross_process      - film cross-processing look. Use at section boundaries.
  desaturate_pop     - near-mono with contrast pop. Use before major drops.
  teal_shadow        - teal shadow grade. Use for cool/dark sections.

KINETIC PACK (motion, speed, energy):
  radial_blur        - soft radial glow blur. Use on fast transitions.
  motion_smear       - frame blending smear. Use on high-motion clips.
  speed_lines        - white speed lines. Use at peak energy moments.
  sharp_edge         - hyper-sharp edges. Use on crisp beat hits.

LUT / GRADE EFFECTS (color grading, one per section):
  lut_orange_teal    - cinematic orange/teal split-tone.
  lut_horror         - desaturated green-gray horror tone.
  lut_bleach         - bleach bypass high-contrast look.
  lut_cold_crush     - cold blue crushed shadows.
  halation           - film halation glow. Use on dreamy/slow sections.
  bloom              - subtle glow bloom. Use on warm emotional sections.
  scan_lines         - light CRT scanlines (lighter than cyber_scanlines).
  contrast_crush     - crushed blacks with punchy contrast.
  overexpose         - blown-out whites. Use at the single highest peak.

SPEED EFFECTS (set in 'playback_speed' field, range 0.25–3.0):
  0.25               - extreme slow motion. Use for key emotional reveals.
  0.5                - slow motion (speed_ramp_up). Use for buildup moments.
  1.0                - normal speed (default).
  2.0                - 2x fast (speed_ramp_down). Use for chaos/drop sections.
  2.5                - stutter speed. Combine with short clip duration (0.2–0.4s)
                       and 3–5 consecutive clips from the same clip_id for stutter cut.
  3.0                - fast cut speed. Very short clips, high-energy sections only.

--- RULES ---
- Most clips get NO effects. Silence is contrast.
- Max 2 effects per clip total.
- First clip: NO effects, NO speed change.
- LUT effects (lut_*, halation, bloom, contrast_crush, overexpose): ONE grade per
  video section, never mixed within the same section.
- cyber_glitch and glitch_heavy: max once per video, at the single climactic moment.
- Only use effects present in the enabled_vfx_pack (if provided).
- Stutter cut pattern: set playback_speed=2.5, clip duration 0.2–0.35s,
  repeat same clip_id 3–5 times consecutively (use audio_start values matching
  sub_bass_hits timestamps for maximum impact).

Output valid JSON only.
"""


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
# CLIP PROMPT SCORING  (100% local, runs in-process)
# ─────────────────────────────────────────────────────────────────────────────

def _score_clips_with_prompt(
    clips: List[VideoClipSegment],
    prompt: str,
) -> List[float]:
    """
    Encode the user prompt with CLIP text encoder and compute cosine similarity
    against each clip's pre-computed image embedding (stored by video_agent).
    Returns a list of scores in [0, 1] (0.5 = neutral / no embedding).
    """
    if not prompt or not any(c.clip_embedding for c in clips):
        return [0.5] * len(clips)
    try:
        import torch
        import open_clip
        import numpy as np
        model, _, _ = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')
        tokenizer   = open_clip.get_tokenizer('ViT-B-32')
        model.eval()
        tokens  = tokenizer([prompt])
        with torch.no_grad():
            txt_emb = model.encode_text(tokens)
            txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)
        txt_vec = txt_emb[0].numpy().astype(np.float32)

        scores = []
        for clip in clips:
            if clip.clip_embedding and len(clip.clip_embedding) == 512:
                img_vec = np.array(clip.clip_embedding, dtype=np.float32)
                # Both vectors are already L2-normalised; dot = cosine similarity
                raw   = float(np.dot(txt_vec, img_vec))
                score = (raw + 1.0) / 2.0   # map [-1, 1] → [0, 1]
            else:
                score = 0.5
            scores.append(round(score, 4))

        best  = sorted(scores, reverse=True)[:3]
        print(f"[sync_agent] CLIP prompt scores — top 3: {best}", flush=True)
        return scores
    except Exception as e:
        print(f"[sync_agent] CLIP scoring skipped: {e}", flush=True)
        return [0.5] * len(clips)


def build_edl(
    audio: AudioAnalysis,
    library: VideoLibrary,
    chaos_factor:      float          = 0.3,
    cut_density:       str            = "medium",
    effect_intensity:  float          = 0.7,
    style_preset:      str            = "horror",
    target_duration:   Optional[float]= None,
    use_llm:           bool           = True,
    user_prompt:       Optional[str]  = None,
    linearity:         float          = 0.5,
    transition_style:  str            = "dissolve",
    vfx_pack:          str            = "",
) -> EditDecisionList:
    target_duration  = target_duration or audio.duration
    linearity        = max(0.0, min(1.0, linearity))
    vfx_list         = [v.strip() for v in vfx_pack.split(",") if v.strip()] if vfx_pack else []
    print(f"[sync_agent] Building EDL — {target_duration:.1f}s "
          f"chaos={chaos_factor} style={style_preset} "
          f"linearity={linearity:.0%} transition={transition_style} "
          f"vfx={vfx_list or 'default'}")
    if user_prompt:
        print(f"[sync_agent] User directive: '{user_prompt[:100]}'")

    candidate_map = _map_candidates(audio, library, chaos_factor)
    sorted_clips  = sorted(library.clips, key=lambda c: (c.source_file, c.start))
    # CLIP prompt scoring (local, optional)
    clip_scores = _score_clips_with_prompt(sorted_clips, user_prompt or '') if user_prompt else [0.5] * len(sorted_clips)

    if use_llm and library.clips:
        edl = _llm_edl_pass(
            audio, library, sorted_clips, candidate_map,
            chaos_factor, cut_density, effect_intensity,
            style_preset, target_duration, user_prompt,
            linearity, transition_style, vfx_list,
            clip_scores=clip_scores,
        )
    else:
        print("[sync_agent] LLM disabled — rule-based EDL")
        edl = _rule_based_edl(
            audio, library, sorted_clips, candidate_map,
            chaos_factor, target_duration, user_prompt,
            linearity, transition_style, vfx_list
        )

    print(f"[sync_agent] EDL built: {len(edl.entries)} entries")
    return edl


# ─────────────────────────────────────────────────────────────────────────────
# LLM PIPELINE (4 stages)
# ─────────────────────────────────────────────────────────────────────────────

def _llm_edl_pass(
    audio: AudioAnalysis,
    library: VideoLibrary,
    sorted_clips: List[VideoClipSegment],
    candidate_map: Dict,
    chaos_factor: float,
    cut_density: str,
    effect_intensity: float,
    style_preset: str,
    target_duration: float,
    user_prompt: Optional[str],
    linearity: float,
    transition_style: str,
    vfx_list: List[str],
    clip_scores: Optional[List[float]] = None,
) -> EditDecisionList:

    _scores = clip_scores or [0.5] * len(sorted_clips)
    clip_summaries = []
    for i, c in enumerate(sorted_clips[:30]):  # show up to 30 clips for better diversity
        pm = c.pose_motion or {}
        entry = {
            "id":         i,
            "seq_index":  i,
            "file":       c.source_file.split("/")[-1],
            "start":      round(c.start, 2),
            "end":        round(c.end, 2),
            "duration":   round(c.end - c.start, 2),
            "energy":     round(c.energy, 2),
            "motion":     round(c.motion_intensity, 2),
            "color_temp": round(c.color_temperature),
            "hue":        c.dominant_hue,
            "mood":       c.mood_tags,
            "clip_score": _scores[i] if i < len(_scores) else 0.5,
        }
        if pm.get("pose_detected"):
            entry["hip_osc_hz"]    = pm.get("hip_osc_hz", 0)
            entry["hip_amp"]       = pm.get("hip_osc_amplitude", 0)
            entry["hand_speed"]    = pm.get("hand_speed", 0)
        clip_summaries.append(entry)

    audio_summary = {
        "duration":  round(audio.duration, 1),
        "tempo":     round(audio.global_tempo, 1),
        "sections":  [
            {
                "label":   s.label,
                "start":   round(s.start, 2),
                "end":     round(s.end, 2),
                "energy":  round(s.energy, 2),
                "valence": round(s.valence, 2),
                "tempo":   round(s.tempo, 1),
            }
            for s in audio.segments
        ],
        "peak_energy_at": round(
            max(audio.segments, key=lambda s: s.energy).start, 2
        ) if audio.segments else 0,
        "sub_bass_hits_sample": audio.sub_bass_hits[:5],
        "transients_sample":    audio.transient_hits[:5],
    }

    linearity_desc = _linearity_description(linearity)

    directive_parts = []
    if user_prompt:
        directive_parts.append(
            f"\n===== USER DIRECTIVE (highest priority) =====\n"
            f"{user_prompt}\n"
            f"============================================="
        )
    directive_parts.append(
        f"\n===== LINEARITY SETTING: {linearity:.0%} =====\n"
        f"{linearity_desc}\n"
        f"The clip library is already sorted in sequential source order (seq_index 0, 1, 2...).\n"
        f"================================================"
    )
    directive_parts.append(
        f"\n===== TRANSITION & VFX =====\n"
        f"preferred_transition_style: {transition_style}\n"
        f"Use this transition at section boundaries. Use 'cut' within fast sections.\n"
        + (
            f"enabled_vfx_pack: {', '.join(vfx_list)}\n"
            f"ONLY assign effects from this list.\n"
            if vfx_list else
            f"enabled_vfx_pack: all effects available\n"
        ) +
        f"============================"
    )
    directive_parts.append(
    "\n===== CLIP WEIGHT GUIDE =====\n"
    "weight 0.1=rare  0.5=normal  1.0=featured  2.0+=hero\n"
    "Weight = appearance FREQUENCY only, never clip duration.\n"
    "No clip may use >30% screen time regardless of weight.\n"
    "============================="
    )
    directive_block = "\n".join(directive_parts)

    # ── Stage 0: Director's Brief ────────────────────────────────────────
    print("[sync_agent] Stage 0: Director's brief...")
    brief_user = json.dumps({
        "style_preset":  style_preset,
        "chaos_factor":  chaos_factor,
        "linearity":     linearity,
        "audio_summary": audio_summary,
        "clip_library":  clip_summaries,
        "instruction":
            "Assign every clip a role (anchor/escalation/peak/rest/wildcard). "
            "Define the visual throughline. Name the ANCHOR and PEAK clips by id. "
            "Describe the color arc. Honor the linearity and user directive.",
    })
    brief_schema = {
        "visual_throughline": "string",
        "color_arc": "string",
        "anchor_clip_id": 0,
        "peak_clip_id": 1,
        "clip_roles": {"0": "anchor", "1": "peak"},
        "style_notes": "string",
        "linearity_applied": "brief description",
        "user_directive_applied": "brief description",
    }
    brief_user += directive_block
    brief_user += f"\n\nReturn JSON matching: {json.dumps(brief_schema)}"
    director_brief = call_llm_json(DIRECTOR_BRIEF_SYSTEM, brief_user, max_tokens=2048)
    print(f"[sync_agent] Throughline: '{director_brief.get('visual_throughline','N/A')[:80]}'")

    # ── Stage 1: Structure Interpreter ───────────────────────────────────
    print("[sync_agent] Stage 1: Editorial plan...")
    plan_user = json.dumps({
        "director_brief":           director_brief,
        "audio_summary":            audio_summary,
        "style_preset":             style_preset,
        "cut_density":              cut_density,
        "linearity":                linearity,
        "preferred_transition":     transition_style,
        "instruction":
            "Create a section-by-section editorial plan. "
            "For each section specify: clip roles, cut density, color direction, "
            "transition style, emotional intent, and whether clips should be drawn "
            "sequentially or freely (per the linearity setting).",
    })
    plan_schema = {
        "emotional_arc": "one sentence",
        "section_plans": [{
            "label":              "drop",
            "start":              45.2,
            "end":                72.0,
            "clip_roles_allowed": ["peak", "escalation"],
            "cut_density_beats":  1,
            "color_direction":    "blown-out warm",
            "transition":         "cut",
            "transition_duration": 0.3,
            "emotional_intent":   "cathartic explosion",
            "clip_selection":     "sequential",
            "use_anchor_at_end":  True,
        }],
        "key_moments": [{"timestamp": 45.2, "type": "drop", "treatment": "string"}],
    }
    plan_user += directive_block
    plan_user += f"\n\nReturn JSON matching: {json.dumps(plan_schema)}"
    editorial_plan = call_llm_json(STRUCTURE_INTERPRETER_SYSTEM, plan_user, max_tokens=2048)
    print(f"[sync_agent] Arc: '{editorial_plan.get('emotional_arc','N/A')[:80]}'")

    # ── Stage 2: EDL Generator ──────────────────────────────────────────
    print("[sync_agent] Stage 2: EDL generation...")
    beat_grid = [round(b.timestamp, 3) for b in audio.beats[:10]]

    # Slim editorial plan for Stage 2 to stay within Ollama context limit
    _slim_plan = {
        "emotional_arc": editorial_plan.get("emotional_arc", ""),
        "section_plans": editorial_plan.get("section_plans", [])[:3],
        "key_moments":   editorial_plan.get("key_moments",   [])[:4],
    }
    _slim_brief = {k: director_brief.get(k) for k in ("visual_throughline", "anchor_clip_id", "peak_clip_id", "linearity_applied")}
    edl_user = json.dumps({
        "director_brief":          _slim_brief,
        "editorial_plan":          _slim_plan,
        "beat_grid":               beat_grid,
        "clip_library":            clip_summaries,
        "target_duration":         target_duration,
        "chaos_factor":            chaos_factor,
        "linearity":               linearity,
        "preferred_transition":    transition_style,
        "instruction":
            "Generate the full EDL. Every cut on a beat_grid timestamp. "
            "Apply all hard rules. Honor linearity and transition rules. "
            "Anchor clip at start and end. First entry must have transition_in='cut'. "
            "DIVERSITY: Spread entries across ALL available clip_ids. Strongly prefer "
            "unused clip_ids over any already-used ones. No clip_id may appear in more "
            "than 30% of entries unless it is the anchor or peak clip.",
    })
    edl_schema = {
        "edl": [{
            "audio_start":        0.0,
            "audio_end":          2.4,
            "clip_id":            0,
            "clip_start_offset":  0.0,
            "playback_speed":     1.0,
            "transition_in":      "cut",
            "transition_duration": 0.3,
    
        }]
    }
    edl_user += directive_block
    edl_user += f"\n\nReturn JSON matching: {json.dumps(edl_schema)}"
    raw_edl = call_llm_json(EDL_GENERATOR_SYSTEM, edl_user, max_tokens=1600)
    print(f"[sync_agent] Raw EDL entries: {len(raw_edl.get('edl', []))}")
        # ── Coverage guard: scale EDL to span full audio duration ────────────
    _edl_list = raw_edl.get("edl", [])
    if _edl_list:
        _covered = max(float(e.get("audio_end", 0)) for e in _edl_list)
        if _covered < audio.duration * 0.95:
            _scale = audio.duration / max(_covered, 0.01)
            for _e in _edl_list:
                _e["audio_start"] = round(float(_e.get("audio_start", 0)) * _scale, 3)
                _e["audio_end"]   = round(float(_e.get("audio_end",   0)) * _scale, 3)
            print(f"[sync_agent] EDL coverage scaled {_covered:.1f}s -> {audio.duration:.1f}s (x{_scale:.3f})")
    # ─────────────────────────────────────────────────────────────────────
    # ── Stage 3: Effect Selector ──────────────────────────────────────────
    print("[sync_agent] Stage 3: Effect selection...")
    fx_user = json.dumps({
        "director_brief":  director_brief,
        "editorial_plan":  _slim_plan,
        "edl_preview":     raw_edl.get("edl", [])[:20],
        "audio_events": {
            "sub_bass_hits": audio.sub_bass_hits[:20],
            "transients":    audio.transient_hits[:20],
            "sections":      [{"label": s.label, "start": s.start, "energy": s.energy}
                              for s in audio.segments],
        },
        "effect_intensity":   effect_intensity,
        "enabled_vfx_pack":   vfx_list or "all",
        "instruction":
            "Assign effects. Most clips get none. First clip: no effects. "
            "Reserve chromatic_aberration and glitch_heavy for the single climactic moment. "
            "LUT effects (lut_*): pick one grade per section, not mixed. "
            "Honor the enabled_vfx_pack constraint.",
    })
    fx_schema = {
        "enriched_edl": [{
            "audio_start":         0.0,
            "effects":             [],
            "playback_speed":      1.0,
            "transition_in":       "cut",
            "transition_duration": 0.3,
        }]
    }
    fx_user += directive_block
    fx_user += f"\n\nReturn JSON matching: {json.dumps(fx_schema)}"
    enriched = call_llm_json(EFFECT_SELECTOR_SYSTEM, fx_user, max_tokens=2048)

    return _merge_edl(raw_edl, enriched, sorted_clips, audio)


# ─────────────────────────────────────────────────────────────────────────────
# MERGE
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# DIVERSITY ENFORCEMENT  (post-LLM guardrail)
# ─────────────────────────────────────────────────────────────────────────────

def _enforce_diversity(
    entries: List[EDLEntry],
    sorted_clips: List[VideoClipSegment],
    audio: "AudioAnalysis",
) -> List[EDLEntry]:
    """
    Post-process the EDL to enforce clip diversity:
    - No source file may occupy > 30% of total screen time.
    - Every source file in the library is pushed toward at least one appearance.
    Clips mentioned via overrides/tagging (high weight) are replaced last.
    """
    if not entries or len(sorted_clips) <= 1:
        return entries

    total_duration = float(audio.duration)
    MAX_SHARE = 0.30
    max_allowed = total_duration * MAX_SHARE

    # ── Screen time per source file ──────────────────────────────────────────
    time_per_file: Dict[str, float] = {}
    for e in entries:
        f = e.clip.source_file
        time_per_file[f] = time_per_file.get(f, 0.0) + (e.audio_end - e.audio_start)

    all_files = {c.source_file for c in sorted_clips}
    unused_files = all_files - set(time_per_file.keys())

    # Quick exit if already diverse
    if not unused_files and all(t <= max_allowed * 1.05 for t in time_per_file.values()):
        return entries

    def _clip_usage(c: VideoClipSegment) -> float:
        return time_per_file.get(c.source_file, 0.0)

    # Sort replacement pool: least-used (including unused) first
    replacement_pool = sorted(sorted_clips, key=_clip_usage)

    new_entries = list(entries)
    for i, entry in enumerate(new_entries):
        src = entry.clip.source_file
        if time_per_file.get(src, 0.0) <= max_allowed * 1.05:
            continue  # within limit — skip

        # Find least-used clip from a different source file
        repl = next((c for c in replacement_pool if c.source_file != src), None)
        if repl is None:
            continue

        seg_dur = entry.audio_end - entry.audio_start
        clip_copy = repl.model_copy(update={
            "start": repl.start,
            "end":   min(repl.end, repl.start + seg_dur),
        })

        # Update tracking
        time_per_file[src] = time_per_file.get(src, 0.0) - seg_dur
        time_per_file[repl.source_file] = time_per_file.get(repl.source_file, 0.0) + seg_dur

        new_entries[i] = EDLEntry(
            clip=clip_copy,
            audio_start=entry.audio_start,
            audio_end=entry.audio_end,
            clip_playback_speed=entry.clip_playback_speed,
            effects=entry.effects,
            transition_in=entry.transition_in,
            transition_duration=entry.transition_duration,
        )
        # Re-sort after usage change
        replacement_pool.sort(key=_clip_usage)

    # Diagnostic log
    _unused_after = all_files - {e.clip.source_file for e in new_entries}
    if _unused_after:
        _n = len(_unused_after)
        print(f"[sync_agent] Diversity: {_n} clip(s) still unused (library larger than EDL slots)")
    else:
        _max_pct = max(time_per_file.values()) / total_duration if time_per_file else 0
        print(f"[sync_agent] Diversity enforced — peak share: {_max_pct:.0%}")

    return new_entries


def _merge_edl(
    raw_edl: dict,
    enriched: dict,
    sorted_clips: List[VideoClipSegment],
    audio: AudioAnalysis,
) -> EditDecisionList:
    # Build a lookup from audio_start -> enriched entry (effects, transition overrides)
    effects_map: Dict[float, dict] = {
        float(e.get("audio_start", -1)): e
        for e in enriched.get("enriched_edl", [])
    }

    entries: List[EDLEntry] = []
    for raw in raw_edl.get("edl", []):
        clip_id = raw.get("clip_id", 0)
        clip    = sorted_clips[clip_id % len(sorted_clips)] if sorted_clips else None
        if clip is None:
            continue

        clip_start_offset = float(raw.get("clip_start_offset", 0.0))
        # Clamp offset so clip always has positive duration
        # Reserve at least 1.5 s of footage after the offset so the renderer
        # always has genuine motion to loop. 0.1 s was too permissive and let
        # the LLM push clips to near-EOF, causing still-frame artifacts.
        _min_remaining = 1.5
        _clip_avail = max(0.0, clip.end - clip.start - _min_remaining)
        clip_start_offset = max(0.0, min(clip_start_offset, _clip_avail))
        audio_start  = float(raw.get("audio_start", 0.0))
        audio_end    = float(raw.get("audio_end", audio_start + 2.0))
        seg_duration = audio_end - audio_start

        clip_copy = clip.model_copy(update={
            "start": clip.start + clip_start_offset,
            "end":   min(clip.end, clip.start + clip_start_offset + seg_duration),
        })

        ef   = effects_map.get(audio_start, {})
        efx_raw = ef.get("effects", []) or raw.get("effects", [])
        efx = [e.get("name", str(e)) if isinstance(e, dict) else str(e) for e in efx_raw]
        spd  = float(ef.get("playback_speed", raw.get("playback_speed", 1.0)))

        # Prefer enriched stage's transition_in (Stage 3) over raw EDL (Stage 2)
        # Fall back through: enriched -> raw -> "cut"
        t_in  = (ef.get("transition_in")
                 or raw.get("transition_in")
                 or raw.get("transition")  # backward compat
                 or "cut")
        t_dur = float(
            ef.get("transition_duration")
            or raw.get("transition_duration")
            or 0.3
        )

        entries.append(EDLEntry(
            clip=clip_copy,
            audio_start=audio_start,
            audio_end=audio_end,
            clip_playback_speed=spd,
            effects=efx,
            transition_in=t_in,
            transition_duration=t_dur,
        ))

    if not entries:
        print("[sync_agent] LLM returned empty EDL — falling back")
        return _rule_based_edl(
            type('A', (), {
                'duration': 60, 'beats': [], 'segments': [],
                'sub_bass_hits': [], 'transient_hits': []
            })(),
            type('L', (), {'clips': sorted_clips})(),
            sorted_clips, {}, 0.3, 60, None, 0.5, "dissolve", []
        )

    entries = _enforce_diversity(entries, sorted_clips, audio)

    # ── Full coverage enforcement ─────────────────────────────────────────────
    # The LLM often produces entries with interior gaps (covers start + end of
    # the song but skips the middle), or doesn't reach audio.duration at all.
    # checking only the tail misses interior gaps, so we do a full pass:
    #   1. Sort by audio_start so gaps are detectable in order.
    #   2. Walk forward; wherever consecutive entries have a gap > 0.1s, or
    #      the sequence starts late, insert round-robin filler clips.
    #   3. After the last entry, fill any remaining tail up to audio.duration.
    # Round-robin through sorted_clips ensures no clip gets more screen time
    # than any other during the fill — bias only comes from prompt/tag/override.
    if entries and sorted_clips:
        entries.sort(key=lambda e: e.audio_start)

        filled: List[EDLEntry] = []
        clip_idx = 0
        SLOT = 4.0   # max seconds per filler clip
        EPSILON = 0.1

        def _make_filler(t_start: float, t_end: float) -> List[EDLEntry]:
            nonlocal clip_idx
            result = []
            safety = 0
            t = t_start
            while t < t_end - EPSILON:
                clip = sorted_clips[clip_idx % len(sorted_clips)]
                avail = clip.end - clip.start
                seg_dur = min(avail, t_end - t, SLOT)
                if seg_dur < EPSILON:
                    clip_idx += 1
                    safety += 1
                    if safety > len(sorted_clips) * 2:
                        break
                    continue
                safety = 0
                clip_copy = clip.model_copy(update={
                    "start": clip.start,
                    "end":   clip.start + seg_dur,
                })
                result.append(EDLEntry(
                    clip=clip_copy,
                    audio_start=t,
                    audio_end=t + seg_dur,
                    clip_playback_speed=1.0,
                    effects=[],
                    transition_in="dissolve",
                    transition_duration=0.3,
                ))
                t += seg_dur
                clip_idx += 1
            return result

        # Fill any gap before the first LLM entry
        if entries[0].audio_start > EPSILON:
            gap = entries[0].audio_start
            print(f"[sync_agent] Leading gap {gap:.1f}s — filling with round-robin clips")
            filled.extend(_make_filler(0.0, entries[0].audio_start))

        for i, entry in enumerate(entries):
            filled.append(entry)
            # Check gap to next entry
            next_start = entries[i + 1].audio_start if i + 1 < len(entries) else audio.duration
            gap = next_start - entry.audio_end
            if gap > EPSILON:
                label = "interior" if i + 1 < len(entries) else "tail"
                print(f"[sync_agent] {label.capitalize()} gap {gap:.1f}s at t={entry.audio_end:.1f}s — filling with round-robin clips")
                filled.extend(_make_filler(entry.audio_end, next_start))

        entries = filled

        # ── Video content duration check ──────────────────────────────────────
        # The audio-timeline gap fill ensures entries span 0..audio.duration in
        # planned audio time, but each clip's usable footage can be shorter
        # than its audio slot: the LLM sets audio_end - audio_start longer than
        # what the clip contains after clip_start_offset, so the clamped
        # clip.end - clip.start ends up less than the slot.  The renderer only
        # outputs actual clip footage, so total rendered video is:
        #   sum((e.clip.end - e.clip.start) / e.clip_playback_speed)
        # If that is less than audio.duration the video freezes on the last
        # frame.  Pad with round-robin filler clips until we have enough.
        total_video = sum(
            (e.clip.end - e.clip.start) / max(e.clip_playback_speed, 0.1)
            for e in entries
        )
        if total_video < audio.duration - EPSILON:
            shortage = audio.duration - total_video
            print(f"[sync_agent] Video content short by {shortage:.1f}s — appending filler clips")
            t_audio = entries[-1].audio_end if entries else 0.0
            safety2 = 0
            while total_video < audio.duration - EPSILON:
                clip = sorted_clips[clip_idx % len(sorted_clips)]
                avail = clip.end - clip.start
                seg_dur = min(avail, audio.duration - total_video, SLOT)
                if seg_dur < EPSILON:
                    clip_idx += 1
                    safety2 += 1
                    if safety2 > len(sorted_clips) * 2:
                        break
                    continue
                safety2 = 0
                clip_copy = clip.model_copy(update={
                    "start": clip.start,
                    "end":   clip.start + seg_dur,
                })
                entries.append(EDLEntry(
                    clip=clip_copy,
                    audio_start=t_audio,
                    audio_end=t_audio + seg_dur,
                    clip_playback_speed=1.0,
                    effects=[],
                    transition_in="dissolve",
                    transition_duration=0.3,
                ))
                total_video += seg_dur
                t_audio += seg_dur
                clip_idx += 1

    return EditDecisionList(entries=entries, total_duration=audio.duration, chaos_factor=0.3)


# ─────────────────────────────────────────────────────────────────────────────
# CANDIDATE MAPPING
# ─────────────────────────────────────────────────────────────────────────────

def _map_candidates(
    audio: AudioAnalysis,
    library: VideoLibrary,
    chaos_factor: float
) -> Dict[str, List[VideoClipSegment]]:
    ENERGY_MAP = {
        "intro":     (0.0, 0.45), "verse":     (0.2, 0.60),
        "buildup":   (0.4, 0.80), "drop":      (0.65, 1.0),
        "chorus":    (0.55, 1.0), "breakdown": (0.0, 0.35),
        "outro":     (0.0, 0.40),
    }
    MOOD_MAP = {
        "intro":     ["static", "serene", "moody", "neutral"],
        "verse":     ["neutral", "moody", "static"],
        "buildup":   ["intense", "neutral", "chaotic"],
        "drop":      ["intense", "chaotic", "bright"],
        "chorus":    ["intense", "bright", "chaotic"],
        "breakdown": ["serene", "static", "moody"],
        "outro":     ["serene", "moody", "static"],
    }
    result = {}
    all_clips = library.clips
    for label, (e_min, e_max) in ENERGY_MAP.items():
        moods   = MOOD_MAP.get(label, [])
        primary = [c for c in all_clips
                   if e_min <= c.energy <= e_max and any(m in c.mood_tags for m in moods)]
        second  = [c for c in all_clips if e_min <= c.energy <= e_max and c not in primary]
        tertiary= [c for c in all_clips if c not in primary and c not in second]
        pool = primary[:]
        if chaos_factor > 0.3: pool += second[:max(1, int(len(second)*chaos_factor))]
        if chaos_factor > 0.6: pool += tertiary[:max(1, int(len(tertiary)*(chaos_factor-0.5)))]
        result[label] = pool or all_clips
    return result


# ─────────────────────────────────────────────────────────────────────────────
# RULE-BASED FALLBACK
# ─────────────────────────────────────────────────────────────────────────────

def _rule_based_edl(
    audio: AudioAnalysis,
    library: VideoLibrary,
    sorted_clips: List[VideoClipSegment],
    candidate_map: Dict,
    chaos_factor: float,
    target_duration: float,
    user_prompt: Optional[str],
    linearity: float,
    transition_style: str = "dissolve",
    vfx_list: List[str] = None,
) -> EditDecisionList:
    if user_prompt:
        print("[sync_agent] Rule-based: user directive logged (requires LLM for full effect).")
    vfx_list = vfx_list or []

    # Section-boundary transitions: slow if energy < 0.5, cut if energy >= 0.5
    SLOW_SECTION_LABELS = {"intro", "outro", "breakdown"}

    CUTS_PER_BEAT = {"high": 1, "mid": 2, "low": 4}
    entries:       List[EDLEntry] = []
    beat_times   = [b.timestamp for b in audio.beats]
    all_clips    = library.clips or sorted_clips

    if not all_clips:
        return EditDecisionList(entries=[], total_duration=target_duration, chaos_factor=chaos_factor)

    anchor = min(all_clips, key=lambda c: abs(c.energy - 0.4))
    peak   = max(all_clips, key=lambda c: c.energy)

    seq_pointer      = 0
    consecutive_same = 0
    last_file        = None
    prev_section     = None

    for seg in audio.segments:
        if seg.start >= target_duration:
            break
        seg_beats = [t for t in beat_times
                     if seg.start <= t < min(seg.end, target_duration)]
        if not seg_beats:
            seg_beats = [seg.start]

        energy_tier = "high" if seg.energy > 0.6 else ("low" if seg.energy < 0.3 else "mid")
        step        = CUTS_PER_BEAT.get(energy_tier, 2)
        cut_points  = seg_beats[::step]
        pool        = candidate_map.get(seg.label, all_clips)

        section_changed = (prev_section != seg.label)
        prev_section    = seg.label

        for i, cut_time in enumerate(cut_points):
            audio_end = (cut_points[i + 1] if i + 1 < len(cut_points)
                         else min(seg.end, target_duration))
            if cut_time >= target_duration:
                break

            # —— Clip selection (linearity-aware) ——
            use_sequential = random.random() < linearity

            if seg.label in ("intro", "outro") and i == 0:
                clip = anchor
            elif peak and seg.label in ("drop", "chorus") and seg.energy > 0.7 and i == 0:
                clip = peak
            elif use_sequential and sorted_clips:
                clip = sorted_clips[seq_pointer % len(sorted_clips)]
                seq_pointer += 1
            elif random.random() < chaos_factor:
                clip = random.choice(all_clips)
            else:
                filtered = [c for c in pool if c.source_file != last_file] or pool
                clip = random.choice(filtered)

            # Variety enforcement
            if clip.source_file == last_file:
                consecutive_same += 1
            else:
                consecutive_same = 0
            last_file = clip.source_file

            if consecutive_same >= 3 and linearity < 0.9:
                alt = [c for c in all_clips if c.source_file != last_file]
                if alt:
                    clip = random.choice(alt)
                    consecutive_same = 0

            clip_dur  = min(audio_end - cut_time, clip.end - clip.start)
            clip_copy = clip.model_copy(update={
                "start": clip.start,
                "end":   min(clip.end, clip.start + clip_dur)
            })

            # —— Transition assignment ——
            # First clip always cut; section boundary gets transition_style;
            # slow/emotional sections get transition_style; fast gets cut.
            t_in  = "cut"
            t_dur = 0.3
            if len(entries) > 0:
                if section_changed and i == 0:
                    if seg.label in SLOW_SECTION_LABELS or seg.energy < 0.4:
                        t_in  = transition_style
                        t_dur = 0.5
                    elif seg.energy >= 0.6:
                        t_in  = "fadeblack" if transition_style != "fadeblack" else "cut"
                        t_dur = 0.2

            # —— VFX effects ——
            effects = []
            if len(entries) > 0:  # no effects on first clip
                if any(abs(t - cut_time) < 0.1 for t in audio.sub_bass_hits):
                    fx = "zoom_pulse"
                    if not vfx_list or fx in vfx_list:
                        effects.append(fx)
                if any(abs(t - cut_time) < 0.05 for t in audio.transient_hits):
                    fx = "flash"
                    if not vfx_list or fx in vfx_list:
                        effects.append(fx)
                if seg.label == "drop" and seg.energy > 0.75 and i == 0:
                    ca = "glitch" if (vfx_list and "glitch" in vfx_list) else "chromatic_aberration"
                    if not vfx_list or ca in vfx_list:
                        effects = [ca]
                # Add a VFX pack effect to some clips based on section
                if vfx_list and not effects:
                    lut_effects = [v for v in vfx_list if v.startswith("lut_")]
                    atmo_effects = [v for v in vfx_list if v in ("vignette", "bloom", "halation", "glitch")]
                    if lut_effects and random.random() < 0.4:
                        effects.append(random.choice(lut_effects))
                    elif atmo_effects and random.random() < 0.25:
                        effects.append(random.choice(atmo_effects))

            entries.append(EDLEntry(
                clip=clip_copy,
                audio_start=cut_time,
                audio_end=audio_end,
                clip_playback_speed=1.0,
                effects=effects,
                transition_in=t_in,
                transition_duration=t_dur,
            ))

    return EditDecisionList(
        entries=entries,
        total_duration=target_duration,
        chaos_factor=chaos_factor,
    )
