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


class VideoLibrary(BaseModel):
    clips: List[VideoClipSegment] = Field(default_factory=list)


class EDLEntry(BaseModel):
    clip: VideoClipSegment
    audio_start: float
    audio_end: float
    clip_playback_speed: float = 1.0
    effects: List[str] = Field(default_factory=list)
    # Transition into this clip from the previous one.
    # Valid values: "cut" or any FFmpeg xfade transition name
    # (dissolve, fadeblack, pixelize, radial, wipeleft, etc.)
    transition_in: str = "cut"
    transition_duration: float = 0.3   # seconds of overlap for xfade


class EditDecisionList(BaseModel):
    entries: List[EDLEntry]
    total_duration: float
    chaos_factor: float = 0.3
