import numpy as np
import librosa
from typing import List
from shared.schemas import AudioAnalysis, AudioSegment, BeatEvent


def analyze_audio(audio_path: str) -> AudioAnalysis:
    """Full audio analysis pipeline. Returns an AudioAnalysis object."""
    print(f"[audio_agent] Loading: {audio_path}")
    y, sr = librosa.load(audio_path, sr=None, mono=True)
    duration = float(librosa.get_duration(y=y, sr=sr))
    print(f"[audio_agent] Duration: {duration:.1f}s  SR: {sr}")

    # Beat tracking
    # librosa 0.10+ returns tempo as ndarray shape (1,) — always extract scalar
    tempo_raw, beat_frames = librosa.beat.beat_track(y=y, sr=sr, units="frames")
    global_tempo = float(np.atleast_1d(tempo_raw)[0])
    print(f"[audio_agent] Tempo: {global_tempo:.1f} BPM")

    # Onset envelope for beat strength
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)

    beats: List[BeatEvent] = []
    for i, (bt, bf) in enumerate(zip(beat_times, beat_frames)):
        strength = float(onset_env[min(int(bf), len(onset_env) - 1)])
        beats.append(BeatEvent(
            timestamp=float(bt),
            strength=strength,
            beat_number=(i % 4) + 1,
            bar_number=(i // 4) + 1,
        ))

    # Sub-bass hits
    sub_bass_hits = _detect_sub_bass_hits(y, sr)
    print(f"[audio_agent] Sub-bass hits: {len(sub_bass_hits)}")

    # Transients
    transient_frames = librosa.onset.onset_detect(y=y, sr=sr, units="frames", delta=0.4)
    transient_hits = [float(t) for t in librosa.frames_to_time(transient_frames, sr=sr)]
    print(f"[audio_agent] Transients: {len(transient_hits)}")

    # Structural segmentation
    segments = _segment_audio(y, sr, duration, global_tempo)
    print(f"[audio_agent] Segments: {len(segments)}")

    return AudioAnalysis(
        duration=duration,
        global_tempo=global_tempo,
        beats=beats,
        sub_bass_hits=sub_bass_hits,
        transient_hits=transient_hits,
        segments=segments,
    )


def _detect_sub_bass_hits(y: np.ndarray, sr: int) -> List[float]:
    frame_length = 2048
    hop_length = 512
    cutoff_hz = 150
    cutoff_bin = int(cutoff_hz * frame_length / sr)

    frames = librosa.util.frame(y, frame_length=frame_length, hop_length=hop_length)
    sub_energy = np.zeros(frames.shape[1])
    for i in range(frames.shape[1]):
        spectrum = np.abs(np.fft.rfft(frames[:, i]))
        sub_energy[i] = float(np.sum(spectrum[:cutoff_bin] ** 2))

    max_e = float(np.max(sub_energy))
    if max_e > 0:
        sub_energy = sub_energy / max_e

    threshold = 0.55
    hit_frames = []
    for i in range(1, len(sub_energy) - 1):
        if (sub_energy[i] > threshold
                and sub_energy[i] >= sub_energy[i - 1]
                and sub_energy[i] >= sub_energy[i + 1]):
            hit_frames.append(i)

    times = librosa.frames_to_time(np.array(hit_frames), sr=sr, hop_length=hop_length)
    return [float(t) for t in times]


def _segment_audio(
    y: np.ndarray,
    sr: int,
    duration: float,
    global_tempo: float,
) -> List[AudioSegment]:
    hop_length = 512
    frame_length = 2048

    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, hop_length=hop_length)
    contrast_mean = np.mean(contrast, axis=0)

    n_frames = len(rms)
    times = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop_length)

    n_sections = min(8, max(2, int(duration / 15)))
    section_size = n_frames // n_sections

    segments: List[AudioSegment] = []
    LABELS = ["intro", "verse", "buildup", "drop",
              "chorus", "breakdown", "verse", "outro"]

    for i in range(n_sections):
        start_frame = i * section_size
        end_frame = min((i + 1) * section_size, n_frames - 1)

        section_rms = rms[start_frame:end_frame]
        section_contrast = contrast_mean[start_frame:end_frame]

        if len(section_rms) == 0:
            continue

        mean_rms = float(np.mean(section_rms))
        max_rms = float(np.max(rms)) if float(np.max(rms)) > 0 else 1.0
        energy = float(min(1.0, mean_rms / max_rms))

        mean_contrast = float(np.mean(section_contrast))
        max_contrast = float(np.max(contrast_mean)) if float(np.max(contrast_mean)) > 0 else 1.0
        valence = float(min(1.0, mean_contrast / max_contrast))

        start_time = float(times[start_frame])
        end_time = float(times[min(end_frame, len(times) - 1)])

        label = LABELS[i % len(LABELS)]
        if energy > 0.75:
            label = "drop" if i > 1 else "chorus"
        elif energy < 0.2:
            label = "breakdown" if i > 2 else "intro"

        # Per-section tempo: estimate from the section's audio slice
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        y_section = y[start_sample:end_sample]
        if len(y_section) > sr * 2:  # need at least 2 seconds for reliable estimate
            sec_tempo_raw, _ = librosa.beat.beat_track(y=y_section, sr=sr)
            section_tempo = float(np.atleast_1d(sec_tempo_raw)[0])
        else:
            section_tempo = global_tempo

        segments.append(AudioSegment(
            label=label,
            start=round(start_time, 3),
            end=round(end_time, 3),
            energy=round(energy, 4),
            valence=round(valence, 4),
            tempo=round(section_tempo, 2),
        ))

    return segments
