"""
video_agent/analyzer.py  —  v2 (local AI stack)

New in v2:
  - CLIP ViT-B/32 image embedding per scene (stored for prompt scoring in sync_agent)
  - MediaPipe Pose motion analysis per scene (hip oscillation, hand speed, etc.)

Both are optional — failures are caught per-clip so one bad clip never blocks the job.
"""
import os
import cv2
import numpy as np
from typing import List, Tuple
from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector
from shared.schemas import VideoClipSegment, VideoLibrary

# ── Lazy model singletons ──────────────────────────────────────────────────────

_CLIP_MODEL      = None
_CLIP_PREPROCESS = None
_CLIP_AVAILABLE  = None   # None = untested, True/False = result cached

_MP_POSE         = None
_MP_AVAILABLE    = None


def _get_clip():
    global _CLIP_MODEL, _CLIP_PREPROCESS, _CLIP_AVAILABLE
    if _CLIP_AVAILABLE is False:
        return None, None
    if _CLIP_MODEL is not None:
        return _CLIP_MODEL, _CLIP_PREPROCESS
    try:
        import torch
        import open_clip
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai"
        )
        model.eval()
        _CLIP_MODEL      = model
        _CLIP_PREPROCESS = preprocess
        _CLIP_AVAILABLE  = True
        print("[video_agent] CLIP ViT-B/32 loaded.", flush=True)
        return model, preprocess
    except Exception as e:
        _CLIP_AVAILABLE = False
        print(f"[video_agent] CLIP unavailable: {e}", flush=True)
        return None, None


def _get_pose():
    global _MP_POSE, _MP_AVAILABLE
    if _MP_AVAILABLE is False:
        return None
    if _MP_POSE is not None:
        return _MP_POSE
    try:
        import mediapipe as mp
        _MP_POSE = mp.solutions.pose.Pose(
            static_image_mode=True,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
        )
        _MP_AVAILABLE = True
        print("[video_agent] MediaPipe Pose loaded.", flush=True)
        return _MP_POSE
    except Exception as e:
        _MP_AVAILABLE = False
        print(f"[video_agent] MediaPipe unavailable: {e}", flush=True)
        return None


# ── Library entry point ─────────────────────────────────────────────────────

def analyze_video_library(file_paths: List[str]) -> VideoLibrary:
    """Analyze all input video files and return a unified clip library."""
    # Warm up models once before processing clips
    _get_clip()
    _get_pose()

    all_segments: List[VideoClipSegment] = []
    for path in file_paths:
        print(f"[video_agent] Analyzing: {path}", flush=True)
        try:
            segments = analyze_single_video(path)
            all_segments.extend(segments)
            print(f"[video_agent] {os.path.basename(path)} -> {len(segments)} segments", flush=True)
        except Exception as e:
            print(f"[video_agent] ERROR analyzing {path}: {e}", flush=True)
    print(f"[video_agent] Total clip segments: {len(all_segments)}", flush=True)
    return VideoLibrary(clips=all_segments)


def analyze_single_video(path: str) -> List[VideoClipSegment]:
    """Split a video into scenes and score each one."""
    video = open_video(path)
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=27.0, min_scene_len=15))
    scene_manager.detect_scenes(video, show_progress=False)
    scene_list = scene_manager.get_scene_list()

    if not scene_list:
        cap  = cv2.VideoCapture(path)
        fps  = cap.get(cv2.CAP_PROP_FPS) or 24
        dur  = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        cap.release()

        class _TC:
            def __init__(self, s): self._s = s
            def get_seconds(self): return self._s

        scene_list = [(_TC(0.0), _TC(dur))]

    cap      = cv2.VideoCapture(path)
    fps      = cap.get(cv2.CAP_PROP_FPS) or 24
    segments: List[VideoClipSegment] = []

    for start_tc, end_tc in scene_list:
        start_sec = start_tc.get_seconds()
        end_sec   = end_tc.get_seconds()
        if end_sec - start_sec < 0.5:
            continue

        frames = _extract_frames(cap, start_sec, end_sec, fps, n=12)
        if not frames:
            continue

        # Classic features (always run)
        energy       = _compute_visual_energy(frames)
        motion       = _compute_optical_flow_score(frames)
        color_temp, dominant_hue = _analyze_color(frames)
        mood_tags    = _tag_mood(energy, motion, color_temp)

        # CLIP embedding (optional)
        clip_emb = _compute_clip_embedding(frames)

        # MediaPipe pose motion (optional)
        pose_mot = _compute_pose_motion(frames, fps)

        segments.append(VideoClipSegment(
            source_file=path,
            start=round(start_sec, 3),
            end=round(end_sec, 3),
            energy=round(energy, 4),
            motion_intensity=round(motion, 4),
            color_temperature=round(color_temp, 1),
            dominant_hue=dominant_hue,
            mood_tags=mood_tags,
            clip_embedding=clip_emb,
            pose_motion=pose_mot,
        ))

    cap.release()
    return segments


# ── Frame utilities ──────────────────────────────────────────────────────────

def _extract_frames(
    cap: cv2.VideoCapture,
    start_sec: float,
    end_sec: float,
    fps: float,
    n: int = 12,
) -> List[np.ndarray]:
    duration = end_sec - start_sec
    if duration <= 0:
        return []
    n_actual = min(n, max(2, int(duration * fps)))
    sample_times = np.linspace(start_sec, end_sec - 0.05, n_actual)
    frames = []
    for t in sample_times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ret, frame = cap.read()
        if ret and frame is not None:
            frames.append(cv2.resize(frame, (320, 180)))
    return frames


# ── Classic CV features ─────────────────────────────────────────────────────

def _compute_optical_flow_score(frames: List[np.ndarray]) -> float:
    if len(frames) < 2:
        return 0.0
    scores = []
    step = max(1, len(frames) // 6)
    for i in range(0, len(frames) - step, step):
        prev_gray = cv2.cvtColor(frames[i],      cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(frames[i+step], cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None,
            pyr_scale=0.5, levels=2, winsize=12,
            iterations=2, poly_n=5, poly_sigma=1.1, flags=0,
        )
        scores.append(float(np.mean(np.sqrt(flow[...,0]**2 + flow[...,1]**2))))
    return float(min(1.0, np.mean(scores) / 18.0)) if scores else 0.0


def _compute_visual_energy(frames: List[np.ndarray]) -> float:
    energies = [float(np.std(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)))
                for f in frames]
    return float(min(1.0, np.mean(energies) / 80.0))


def _analyze_color(frames: List[np.ndarray]) -> Tuple[float, str]:
    b_vals, r_vals = [], []
    hue_hist = np.zeros(12, dtype=np.float32)
    for frame in frames:
        b, g, r = cv2.split(frame.astype(np.float32))
        b_vals.append(float(np.mean(b)))
        r_vals.append(float(np.mean(r)))
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h   = hsv[:, :, 0]
        for i in range(12):
            hue_hist[i] += float(np.sum((h >= i*15) & (h < (i+1)*15)))
    ratio = np.mean(r_vals) / (np.mean(b_vals) + 1e-6)
    color_temp = 3200.0 if ratio > 1.4 else (4500.0 if ratio > 1.1 else (6000.0 if ratio > 0.9 else 8000.0))
    hue_names = ["red","orange","yellow","yellow-green","green","teal",
                 "cyan","sky-blue","blue","indigo","purple","magenta"]
    return color_temp, hue_names[int(np.argmax(hue_hist)) % 12]


def _tag_mood(energy: float, motion: float, color_temp: float) -> List[str]:
    tags = []
    if energy > 0.65:  tags.append("intense")
    elif energy < 0.25: tags.append("serene")
    if motion > 0.65:  tags.append("chaotic")
    elif motion < 0.15: tags.append("static")
    if color_temp <= 3800: tags.append("moody")
    elif color_temp >= 6500: tags.append("bright")
    return tags or ["neutral"]


# ── CLIP image embedding ─────────────────────────────────────────────────────

def _compute_clip_embedding(frames: List[np.ndarray]) -> List[float]:
    """
    Encode the middle frame of the scene with CLIP ViT-B/32.
    Returns a 512-float L2-normalised vector, or [] if CLIP is unavailable.
    """
    model, preprocess = _get_clip()
    if model is None or not frames:
        return []
    try:
        import torch
        from PIL import Image
        frame = frames[len(frames) // 2]           # representative middle frame
        pil   = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        tensor = preprocess(pil).unsqueeze(0)      # (1, 3, 224, 224)
        with torch.no_grad():
            emb = model.encode_image(tensor)
            emb = emb / emb.norm(dim=-1, keepdim=True)  # L2-normalise
        return emb[0].tolist()
    except Exception as e:
        print(f"[video_agent] CLIP embed error: {e}", flush=True)
        return []


# ── MediaPipe Pose motion analysis ────────────────────────────────────────────

# MediaPipe landmark indices
_LM = {
    "left_hip":       23, "right_hip":      24,
    "left_shoulder":  11, "right_shoulder": 12,
    "left_wrist":     15, "right_wrist":    16,
    "left_ankle":     27, "right_ankle":    28,
}


def _compute_pose_motion(frames: List[np.ndarray], src_fps: float = 24.0) -> dict:
    """
    Run MediaPipe Pose on each sampled frame.  Returns a dict with:
        pose_detected      bool
        detection_rate     float  fraction of frames with a detected pose
        hip_osc_hz         float  dominant hip oscillation frequency (Hz)
        hip_osc_amplitude  float  std-dev of hip Y position (normalised 0-1)
        hip_lateral_amp    float  std-dev of hip X position (normalised 0-1)
        hip_motion_score   float  mean absolute frame-to-frame hip Y change
        shoulder_motion    float  std-dev of shoulder Y position
        hand_speed         float  mean wrist speed per frame
        hand_speed_max     float  peak wrist speed
        ankle_motion       float  std-dev of ankle Y (gait / footwork)
    """
    pose = _get_pose()
    if pose is None or len(frames) < 3:
        return {"pose_detected": False}

    # We sampled ~12 frames across the clip duration.
    # Estimate the time step between sampled frames.
    n = len(frames)

    hip_y, hip_x         = [], []
    shoulder_y           = []
    ankle_y              = []
    wrist_speeds         = []
    prev_wrist_y: float  = None
    detected             = 0

    for frame in frames:
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Scale up for better landmark detection accuracy
        rgb_lg = cv2.resize(rgb, (640, 360))
        try:
            res = pose.process(rgb_lg)
        except Exception:
            continue

        if not res.pose_landmarks:
            continue
        detected += 1
        lm = res.pose_landmarks.landmark

        def vis(idx): return lm[idx].visibility > 0.4

        # Hips
        if vis(_LM["left_hip"]) and vis(_LM["right_hip"]):
            hy = (lm[_LM["left_hip"]].y  + lm[_LM["right_hip"]].y)  / 2
            hx = (lm[_LM["left_hip"]].x  + lm[_LM["right_hip"]].x)  / 2
            hip_y.append(hy)
            hip_x.append(hx)

        # Shoulders
        if vis(_LM["left_shoulder"]) and vis(_LM["right_shoulder"]):
            sy = (lm[_LM["left_shoulder"]].y + lm[_LM["right_shoulder"]].y) / 2
            shoulder_y.append(sy)

        # Wrists / hands
        wy = None
        if vis(_LM["left_wrist"]):
            wy = lm[_LM["left_wrist"]].y
        if vis(_LM["right_wrist"]):
            wy = (wy + lm[_LM["right_wrist"]].y) / 2 if wy is not None else lm[_LM["right_wrist"]].y
        if wy is not None and prev_wrist_y is not None:
            wrist_speeds.append(abs(wy - prev_wrist_y))
        prev_wrist_y = wy

        # Ankles
        if vis(_LM["left_ankle"]) and vis(_LM["right_ankle"]):
            ay = (lm[_LM["left_ankle"]].y + lm[_LM["right_ankle"]].y) / 2
            ankle_y.append(ay)

    if detected < 2:
        return {"pose_detected": False}

    out = {
        "pose_detected":  True,
        "detection_rate": round(detected / n, 3),
    }

    # Hip oscillation via FFT
    if len(hip_y) >= 4:
        arr_y  = np.array(hip_y, dtype=np.float32)
        arr_x  = np.array(hip_x, dtype=np.float32)
        # Assume uniform sampling at ~10 fps (12 frames over clip)
        fps_s  = 10.0
        fft_y  = np.abs(np.fft.rfft(arr_y - arr_y.mean()))
        freqs  = np.fft.rfftfreq(len(arr_y), d=1.0 / fps_s)
        if len(fft_y) > 1:
            dom_idx = int(np.argmax(fft_y[1:])) + 1
            out["hip_osc_hz"]        = round(float(freqs[dom_idx]), 3)
            out["hip_osc_amplitude"] = round(float(np.std(arr_y)), 4)
            out["hip_lateral_amp"]   = round(float(np.std(arr_x)), 4)
            out["hip_motion_score"]  = round(float(np.mean(np.abs(np.diff(arr_y)))), 4)

    if len(shoulder_y) >= 3:
        out["shoulder_motion"] = round(float(np.std(np.array(shoulder_y))), 4)

    if wrist_speeds:
        out["hand_speed"]     = round(float(np.mean(wrist_speeds)), 4)
        out["hand_speed_max"] = round(float(np.max(wrist_speeds)), 4)

    if len(ankle_y) >= 3:
        out["ankle_motion"] = round(float(np.std(np.array(ankle_y))), 4)

    return out
