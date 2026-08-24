import cv2
import numpy as np
from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector
from typing import List, Tuple
from shared.schemas import VideoClipSegment, VideoLibrary


def analyze_video_library(file_paths: List[str]) -> VideoLibrary:
    """Analyze all input video files and return a unified clip library."""
    all_segments: List[VideoClipSegment] = []
    for path in file_paths:
        print(f"[video_agent] Analyzing: {path}")
        try:
            segments = analyze_single_video(path)
            all_segments.extend(segments)
            print(f"[video_agent] {path} -> {len(segments)} segments")
        except Exception as e:
            print(f"[video_agent] ERROR analyzing {path}: {e}")
    print(f"[video_agent] Total clip segments: {len(all_segments)}")
    return VideoLibrary(clips=all_segments)


def analyze_single_video(path: str) -> List[VideoClipSegment]:
    """Split a video into scenes and score each one."""
    video = open_video(path)
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=27.0, min_scene_len=15))
    scene_manager.detect_scenes(video, show_progress=False)
    scene_list = scene_manager.get_scene_list()

    if not scene_list:
        # No cuts detected - treat whole video as one segment
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 24
        total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = total_frames / fps
        cap.release()

        class FakeTC:
            def __init__(self, s): self._s = s
            def get_seconds(self): return self._s

        scene_list = [(FakeTC(0.0), FakeTC(duration))]

    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    segments: List[VideoClipSegment] = []

    for start_tc, end_tc in scene_list:
        start_sec = start_tc.get_seconds()
        end_sec = end_tc.get_seconds()
        seg_duration = end_sec - start_sec

        if seg_duration < 0.5:
            continue

        frames = _extract_frames(cap, start_sec, end_sec, fps, n=12)
        if not frames:
            continue

        energy = _compute_visual_energy(frames)
        motion = _compute_optical_flow_score(frames)
        color_temp, dominant_hue = _analyze_color(frames)
        mood_tags = _tag_mood(energy, motion, color_temp)

        segments.append(VideoClipSegment(
            source_file=path,
            start=round(start_sec, 3),
            end=round(end_sec, 3),
            energy=round(energy, 4),
            motion_intensity=round(motion, 4),
            color_temperature=round(color_temp, 1),
            dominant_hue=dominant_hue,
            mood_tags=mood_tags
        ))

    cap.release()
    return segments


def _extract_frames(
    cap: cv2.VideoCapture,
    start_sec: float,
    end_sec: float,
    fps: float,
    n: int = 12
) -> List[np.ndarray]:
    """Sample n frames evenly across a time range."""
    duration = end_sec - start_sec
    if duration <= 0:
        return []
    sample_times = np.linspace(start_sec, end_sec - 0.05, min(n, max(2, int(duration * fps))))
    frames = []
    for t in sample_times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ret, frame = cap.read()
        if ret and frame is not None:
            frame = cv2.resize(frame, (320, 180))
            frames.append(frame)
    return frames


def _compute_optical_flow_score(frames: List[np.ndarray]) -> float:
    """Mean optical flow magnitude. Returns 0.0-1.0."""
    if len(frames) < 2:
        return 0.0
    scores = []
    step = max(1, len(frames) // 6)
    for i in range(0, len(frames) - step, step):
        prev_gray = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(frames[i + step], cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None,
            pyr_scale=0.5, levels=2, winsize=12,
            iterations=2, poly_n=5, poly_sigma=1.1, flags=0
        )
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        scores.append(float(np.mean(mag)))
    if not scores:
        return 0.0
    return float(min(1.0, np.mean(scores) / 18.0))


def _compute_visual_energy(frames: List[np.ndarray]) -> float:
    """Normalized luminance std-dev. Returns 0.0-1.0."""
    energies = []
    for f in frames:
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        energies.append(float(np.std(gray)))
    return float(min(1.0, np.mean(energies) / 80.0))


def _analyze_color(frames: List[np.ndarray]) -> Tuple[float, str]:
    """Estimate color temperature (K) and dominant hue name."""
    b_vals, r_vals = [], []
    hue_hist = np.zeros(12, dtype=np.float32)

    for frame in frames:
        b, g, r = cv2.split(frame.astype(np.float32))
        b_vals.append(float(np.mean(b)))
        r_vals.append(float(np.mean(r)))
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h_channel = hsv[:, :, 0]
        for i in range(12):
            hue_hist[i] += float(np.sum((h_channel >= i * 15) & (h_channel < (i + 1) * 15)))

    ratio = np.mean(r_vals) / (np.mean(b_vals) + 1e-6)
    if ratio > 1.4:
        color_temp = 3200.0
    elif ratio > 1.1:
        color_temp = 4500.0
    elif ratio > 0.9:
        color_temp = 6000.0
    else:
        color_temp = 8000.0

    hue_names = [
        "red", "orange", "yellow", "yellow-green",
        "green", "teal", "cyan", "sky-blue",
        "blue", "indigo", "purple", "magenta"
    ]
    dominant_hue = hue_names[int(np.argmax(hue_hist)) % 12]
    return color_temp, dominant_hue


def _tag_mood(energy: float, motion: float, color_temp: float) -> List[str]:
    """Assign mood tags from scored metrics."""
    tags = []
    if energy > 0.65:
        tags.append("intense")
    elif energy < 0.25:
        tags.append("serene")
    if motion > 0.65:
        tags.append("chaotic")
    elif motion < 0.15:
        tags.append("static")
    if color_temp <= 3800:
        tags.append("moody")
    elif color_temp >= 6500:
        tags.append("bright")
    if not tags:
        tags.append("neutral")
    return tags
