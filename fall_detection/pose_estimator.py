"""Pose estimation using MediaPipe Tasks PoseLandmarker (mediapipe >= 0.10.14)."""

from __future__ import annotations

import os
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

_DEFAULT_MODEL_PATH = "models/pose_landmarker_lite.task"
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)

# All 33 MediaPipe Pose landmarks (indices 0-32)
# 0-10:  face (nose, eyes, ears, mouth)
# 11-16: shoulders, elbows, wrists
# 17-22: fingers (pinky, index, thumb - both sides)
# 23-24: hips
# 25-26: knees
# 27-28: ankles
# 29-30: heels
# 31-32: foot index
LANDMARK_INDICES = list(range(33))           # all 33 landmarks
KEYPOINT_DIM     = len(LANDMARK_INDICES) * 3  # 33 × 3 = 99

# Skeleton connections for drawing (all 33 landmarks)
_POSE_CONNECTIONS = [
    # Face
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    # Arms
    (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16),
    # Hands
    (15, 17), (15, 19), (15, 21),
    (16, 18), (16, 20), (16, 22),
    # Torso
    (11, 23), (12, 24), (23, 24),
    # Legs
    (23, 25), (25, 27), (27, 29), (29, 31),
    (24, 26), (26, 28), (28, 30), (30, 32),
]


def _ensure_model(model_path: str) -> None:
    if os.path.exists(model_path):
        return
    print(f"[PoseEstimator] Downloading model to {model_path} ...")
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    urllib.request.urlretrieve(_MODEL_URL, model_path)
    print("[PoseEstimator] Download complete.")


class PoseEstimator:
    """Wraps MediaPipe PoseLandmarker to extract a flat 69-D keypoint vector per frame.

    Landmarks used: 0-16 (upper body) + 23-28 (hips, knees, ankles) = 23 joints × 3 = 69.
    """

    def __init__(
        self,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        model_path: str = _DEFAULT_MODEL_PATH,
    ) -> None:
        _ensure_model(model_path)

        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = mp_vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        )
        self._landmarker = mp_vision.PoseLandmarker.create_from_options(options)

    def extract_keypoints(self, frame: np.ndarray) -> np.ndarray | None:
        """Extract a (69,) float32 keypoint vector from a BGR frame.

        Returns None if no person is detected. Does NOT mutate the input frame.
        """
        h, w = frame.shape[:2]
        if h < 480:
            proc_frame = cv2.resize(frame, (int(w * 480 / h), 480))
        else:
            proc_frame = frame

        rgb      = cv2.cvtColor(proc_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = self._landmarker.detect(mp_image)

        if not result.pose_landmarks:
            return None

        landmarks = result.pose_landmarks[0]
        keypoints = np.zeros(KEYPOINT_DIM, dtype=np.float32)

        for out_i, lm_i in enumerate(LANDMARK_INDICES):
            lm = landmarks[lm_i]
            keypoints[out_i * 3]     = float(np.clip(lm.x, 0.0, 1.0))
            keypoints[out_i * 3 + 1] = float(np.clip(lm.y, 0.0, 1.0))
            keypoints[out_i * 3 + 2] = float(lm.z)

        return keypoints

    def draw_landmarks(self, frame: np.ndarray, keypoints: np.ndarray) -> np.ndarray:
        """Return a new frame (copy) with skeleton overlay drawn. Does NOT mutate input."""
        output = frame.copy()
        h, w   = output.shape[:2]

        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = self._landmarker.detect(mp_image)

        if not result.pose_landmarks:
            return output

        landmarks = result.pose_landmarks[0]
        points = []
        for lm_i in LANDMARK_INDICES:
            cx = int(landmarks[lm_i].x * w)
            cy = int(landmarks[lm_i].y * h)
            points.append((cx, cy))

        for a, b in _POSE_CONNECTIONS:
            if a < len(points) and b < len(points):
                cv2.line(output, points[a], points[b], (0, 255, 0), 2)

        for pt in points:
            cv2.circle(output, pt, 4, (0, 0, 255), -1)

        return output

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "PoseEstimator":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
