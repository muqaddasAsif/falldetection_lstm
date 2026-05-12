"""
Prepare a keypoint sequence dataset from a folder of labelled videos.

Expected folder structure:
    videos/
    ├── fall/      ← .mp4 files  →  label 0
    └── normal/    ← .mp4 files  →  label 1

Usage:
    python scripts/prepare_dataset.py --videos videos --output data/sequences.npz
    python scripts/prepare_dataset.py --videos videos --output data/sequences.npz --window-size 30
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# Class label mapping
CLASS_MAP = {"fall": 0, "normal": 1}

# All 33 MediaPipe Pose landmarks (indices 0-32), 33 × 3 = 99 features
LANDMARK_INDICES   = list(range(33))
KEYPOINT_DIM       = len(LANDMARK_INDICES) * 3  # 99


def _download_model(model_path: str) -> None:
    """Download the pose landmarker model if not present."""
    if os.path.exists(model_path):
        return
    import urllib.request
    url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    print(f"Downloading pose landmarker model to {model_path} ...")
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    urllib.request.urlretrieve(url, model_path)
    print("Download complete.")


def build_landmarker(model_path: str):
    """Build a MediaPipe PoseLandmarker for image-by-image inference."""
    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = mp_vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp_vision.PoseLandmarker.create_from_options(options)


def extract_keypoints_from_frame(
    landmarker,
    frame: np.ndarray,
) -> np.ndarray:
    """Extract a (51,) float32 keypoint vector from a BGR frame."""
    # Upscale small frames so MediaPipe can detect the pose reliably
    h, w = frame.shape[:2]
    if h < 480:
        scale = 480 / h
        frame = cv2.resize(frame, (int(w * scale), 480))

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)

    keypoints = np.zeros(KEYPOINT_DIM, dtype=np.float32)

    if not result.pose_landmarks:
        return keypoints

    landmarks = result.pose_landmarks[0]
    for out_i, lm_i in enumerate(LANDMARK_INDICES):
        lm = landmarks[lm_i]
        keypoints[out_i * 3]     = float(np.clip(lm.x, 0.0, 1.0))
        keypoints[out_i * 3 + 1] = float(np.clip(lm.y, 0.0, 1.0))
        keypoints[out_i * 3 + 2] = float(lm.z)

    return keypoints


def extract_sequences_from_video(
    video_path: str,
    landmarker,
    window_size: int,
    step: int,
) -> list[np.ndarray]:
    """Extract sliding-window keypoint sequences from a single video."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [WARN] Cannot open video: {video_path}")
        return []

    frame_keypoints: list[np.ndarray] = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        kp = extract_keypoints_from_frame(landmarker, frame)
        frame_keypoints.append(kp)

    cap.release()

    if len(frame_keypoints) < window_size:
        print(f"  [WARN] Too short ({len(frame_keypoints)} frames < {window_size}): {video_path}")
        return []

    sequences = []
    for start in range(0, len(frame_keypoints) - window_size + 1, step):
        seq = np.array(frame_keypoints[start : start + window_size], dtype=np.float32)
        sequences.append(seq)

    return sequences


def prepare_dataset(
    videos_dir: str,
    output_path: str,
    window_size: int,
    step: int,
    model_path: str,
) -> None:
    _download_model(model_path)

    videos_root = Path(videos_dir)
    all_X: list[np.ndarray] = []
    all_y: list[int] = []

    with build_landmarker(model_path) as landmarker:
        for class_name, label in CLASS_MAP.items():
            class_dir = videos_root / class_name
            if not class_dir.exists():
                print(f"[WARN] Class folder not found: {class_dir}")
                continue

            video_files = sorted(class_dir.glob("*.mp4"))
            if not video_files:
                print(f"[WARN] No .mp4 files found in: {class_dir}")
                continue

            # Use smaller step for normal class to generate more sequences
            class_step = step if class_name == "fall" else max(1, step // 3)
            print(f"\nProcessing '{class_name}' (label={label}) — {len(video_files)} videos, step={class_step}")

            for vf in video_files:
                print(f"  {vf.name} ...", end=" ", flush=True)
                seqs = extract_sequences_from_video(str(vf), landmarker, window_size, class_step)
                print(f"{len(seqs)} sequences")
                for seq in seqs:
                    all_X.append(seq)
                    all_y.append(label)

    if not all_X:
        print("\n[ERROR] No sequences extracted. Check your video folder structure.")
        return

    X = np.array(all_X, dtype=np.float32)
    y = np.array(all_y, dtype=np.int32)

    # Shuffle
    indices = np.random.permutation(len(X))
    X, y = X[indices], y[indices]

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    np.savez(output_path, X=X, y=y)

    fall_count   = int(np.sum(y == 0))
    normal_count = int(np.sum(y == 1))
    print(f"\nDataset saved to : {output_path}")
    print(f"  Total sequences : {len(X)}")
    print(f"  Fall   (label 0): {fall_count}")
    print(f"  Normal (label 1): {normal_count}")
    print(f"  Shape X         : {X.shape}")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract keypoint sequences from labelled video folders."
    )
    parser.add_argument("--videos", default="videos",
                        help="Root folder with 'fall/' and 'normal/' subfolders (default: videos)")
    parser.add_argument("--output", default="data/sequences.npz",
                        help="Output .npz file path (default: data/sequences.npz)")
    parser.add_argument("--window-size", type=int, default=30, dest="window_size",
                        help="Frames per sequence window (default: 30)")
    parser.add_argument("--step", type=int, default=15,
                        help="Stride between windows in frames (default: 15)")
    parser.add_argument("--model", default="models/pose_landmarker_lite.task", dest="model",
                        help="Path to MediaPipe pose landmarker .task model file")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    prepare_dataset(
        videos_dir=args.videos,
        output_path=args.output,
        window_size=args.window_size,
        step=args.step,
        model_path=args.model,
    )
