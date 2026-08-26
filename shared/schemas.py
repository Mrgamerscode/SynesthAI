from pydantic import BaseModel, Field
from typing import List, Optional


class BeatEvent(BaseModel):
    timestamp: float
    strength: float
    beat_number: int = 1
    bar_number: int = 1


class AudioSegment(BaseModel):
    label: str
    start: float
    end: float
    energy: float
    valence: float
    tempo: float = 120.0


class AudioAnalysis(BaseModel):
    duration: float
    global_tempo: float
    beats: List[BeatEvent]
    sub_bass_hits: List[float]
    transient_hits: List[float]
    segments: List[AudioSegment]


class VideoClipSegment(BaseModel):
    source_file: str
    start: float
    end: float
    energy: float = 0.5
    motion_intensity: float = 0.5
    color_temperature: float = 6000.0
    dominant_hue: str = "neutral"
    mood_tags: List[str] = Field(default_factory=list)
    # --- Local AI stack (v2) ---
    # CLIP ViT-B/32 image embedding (512 floats, L2-normalised).
    # Empty list means CLIP was unavailable during video analysis.
    clip_embedding: List[float] = Field(default_factory=list)
    # MediaPipe Pose motion analysis for this scene.
    # Keys: pose_detected, hip_osc_hz, hip_osc_amplitude, hip_lateral_amplitude,
    #        hip_motion_score, shoulder_motion_score, hand_speed, hand_speed_max,
    #        detection_rate
    pose_motion: dict = Field(default_factory=dict)


class VideoLibrary(BaseModel):
    clips: List[VideoClipSegment] = Field(default_factory=list)


class EDLEntry(BaseModel):
    clip: VideoClipSegment
    audio_start: float
    audio_end: float
    clip_playback_speed: float = 1.0
    effects: List[str] = Field(default_factory=list)
    transition_in: str = "cut"
    transition_duration: float = 0.3


class EditDecisionList(BaseModel):
    entries: List[EDLEntry]
    total_duration: float
    chaos_factor: float = 0.3


class ClipOverride(BaseModel):
    """Pin a specific source clip to a range of the output timeline."""
    audio_start: float
    audio_end: float
    source_file: str
    clip_start: float = 0.0
    note: str = ""
