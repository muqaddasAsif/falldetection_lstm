"""
One-click retrain script.
Extracts keypoints from videos, balances the dataset, and trains the LSTM model.

Usage:
    python scripts/retrain.py
    python scripts/retrain.py --videos videos --output models/fall_detection_lstm.h5 --epochs 100
"""

from __future__ import annotations

import argparse
import os
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential

# ── Constants ─────────────────────────────────────────────────────────────────
CLASS_MAP        = {"fall": 0, "normal": 1}
# All 33 MediaPipe Pose landmarks (indices 0-32), 33 × 3 = 99 features
LANDMARK_INDICES = list(range(33))
KEYPOINT_DIM     = len(LANDMARK_INDICES) * 3  # 99
POSE_MODEL_PATH  = "models/pose_landmarker_lite.task"
POSE_MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)


# ── Step 0: Download pose model if needed ─────────────────────────────────────
def _ensure_pose_model() -> None:
    if os.path.exists(POSE_MODEL_PATH):
        return
    print(f"Downloading pose model to {POSE_MODEL_PATH} ...")
    os.makedirs(os.path.dirname(POSE_MODEL_PATH), exist_ok=True)
    urllib.request.urlretrieve(POSE_MODEL_URL, POSE_MODEL_PATH)
    print("Download complete.\n")


# ── Step 1: Build MediaPipe landmarker ────────────────────────────────────────
def _build_landmarker():
    base = mp_python.BaseOptions(model_asset_path=POSE_MODEL_PATH)
    opts = mp_vision.PoseLandmarkerOptions(
        base_options=base,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3,
    )
    return mp_vision.PoseLandmarker.create_from_options(opts)


# ── Step 2: Extract keypoints from one frame ──────────────────────────────────
def _extract_frame_kp(landmarker, frame: np.ndarray) -> np.ndarray:
    """Returns (51,) float32 vector. Zeros if no person detected."""
    h, w = frame.shape[:2]
    if h < 480:
        frame = cv2.resize(frame, (int(w * 480 / h), 480))

    rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_img)

    kp = np.zeros(KEYPOINT_DIM, dtype=np.float32)
    if not result.pose_landmarks:
        return kp
    for out_i, lm_i in enumerate(LANDMARK_INDICES):
        lm = result.pose_landmarks[0][lm_i]
        kp[out_i*3]   = float(np.clip(lm.x, 0, 1))
        kp[out_i*3+1] = float(np.clip(lm.y, 0, 1))
        kp[out_i*3+2] = float(lm.z)
    return kp


# ── Step 3: Extract sequences from one video ──────────────────────────────────
def _extract_video_sequences(
    video_path: str,
    landmarker,
    window_size: int,
    step: int,
) -> list[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"    [WARN] Cannot open: {video_path}")
        return []

    frames_kp: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames_kp.append(_extract_frame_kp(landmarker, frame))
    cap.release()

    if len(frames_kp) < window_size:
        print(f"    [WARN] Too short ({len(frames_kp)} frames): {video_path}")
        return []

    seqs = []
    for start in range(0, len(frames_kp) - window_size + 1, step):
        seqs.append(np.array(frames_kp[start:start + window_size], dtype=np.float32))
    return seqs


# ── Step 4: Extract full dataset ──────────────────────────────────────────────
def extract_dataset(
    videos_dir: str,
    window_size: int,
    step: int,
) -> tuple[np.ndarray, np.ndarray]:
    _ensure_pose_model()
    videos_root = Path(videos_dir)
    all_X, all_y = [], []

    with _build_landmarker() as landmarker:
        for class_name, label in CLASS_MAP.items():
            class_dir = videos_root / class_name
            if not class_dir.exists():
                print(f"[WARN] Folder not found: {class_dir}")
                continue

            video_files = sorted(class_dir.glob("*.mp4"))
            if not video_files:
                print(f"[WARN] No .mp4 files in: {class_dir}")
                continue

            print(f"\n[{class_name.upper()}] {len(video_files)} videos  (label={label})")
            for vf in video_files:
                print(f"  {vf.name} ...", end=" ", flush=True)
                seqs = _extract_video_sequences(str(vf), landmarker, window_size, step)
                print(f"{len(seqs)} sequences")
                all_X.extend(seqs)
                all_y.extend([label] * len(seqs))

    X = np.array(all_X, dtype=np.float32)
    y = np.array(all_y, dtype=np.int32)
    return X, y


# ── Step 5: Balance classes ───────────────────────────────────────────────────
def balance_dataset(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fall_idx   = np.where(y == 0)[0]
    normal_idx = np.where(y == 1)[0]
    min_count  = min(len(fall_idx), len(normal_idx))

    print(f"\nBefore balancing — Fall: {len(fall_idx)}  Normal: {len(normal_idx)}")
    fall_idx   = np.random.choice(fall_idx,   min_count, replace=False)
    normal_idx = np.random.choice(normal_idx, min_count, replace=False)
    idx = np.concatenate([fall_idx, normal_idx])
    np.random.shuffle(idx)
    print(f"After  balancing — Fall: {min_count}  Normal: {min_count}")
    return X[idx], y[idx]


# ── Step 6: Build LSTM model ──────────────────────────────────────────────────
def build_model(window_size: int, keypoint_dim: int) -> Sequential:
    return Sequential([
        LSTM(64, return_sequences=True, input_shape=(window_size, keypoint_dim)),
        Dropout(0.3),
        LSTM(64, return_sequences=False),
        Dropout(0.3),
        Dense(32, activation="relu"),
        Dense(2, activation="softmax"),   # 0=fall, 1=normal
    ])


# ── Step 7: Train ─────────────────────────────────────────────────────────────
def train_model(
    X: np.ndarray,
    y: np.ndarray,
    window_size: int,
    output_path: str,
    epochs: int,
    batch_size: int,
    val_split: float,
) -> None:
    keypoint_dim = X.shape[2]
    y_cat = tf.keras.utils.to_categorical(y, num_classes=2)

    model = build_model(window_size, keypoint_dim)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    early_stop = EarlyStopping(monitor="val_accuracy", patience=10, restore_best_weights=True)

    print(f"\nTraining on {len(X)} sequences ({window_size} frames × {keypoint_dim} features)...")
    history = model.fit(
        X, y_cat,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=val_split,
        callbacks=[early_stop],
        verbose=1,
    )

    val_acc = history.history.get("val_accuracy", [])
    if val_acc:
        print(f"\nBest val_accuracy: {max(val_acc):.4f}")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    model.save(output_path)
    print(f"Model saved to: {output_path}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main(args: argparse.Namespace) -> None:
    print("=" * 55)
    print("  FALL DETECTION — RETRAIN PIPELINE")
    print("=" * 55)

    # Step 1: Extract
    print("\n[STEP 1] Extracting keypoints from videos...")
    X, y = extract_dataset(args.videos, args.window_size, args.step)
    print(f"\nExtracted — Total: {len(X)}  Fall: {(y==0).sum()}  Normal: {(y==1).sum()}")

    if len(X) == 0:
        print("ERROR: No sequences extracted. Check your videos folder.")
        return

    # Step 2: Balance
    print("\n[STEP 2] Balancing dataset...")
    X, y = balance_dataset(X, y)

    # Optionally save dataset
    if args.save_dataset:
        np.savez(args.save_dataset, X=X, y=y)
        print(f"Dataset saved to: {args.save_dataset}")

    # Step 3: Train
    print("\n[STEP 3] Training LSTM model...")
    train_model(X, y, args.window_size, args.output, args.epochs, args.batch_size, args.val_split)

    print("\n" + "=" * 55)
    print("  DONE! Run: python app.py")
    print("=" * 55)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract + balance + train in one step.")
    parser.add_argument("--videos",       default="videos",
                        help="Root folder with fall/ and normal/ subfolders (default: videos)")
    parser.add_argument("--output",       default="models/fall_detection_lstm.h5",
                        help="Output model path (default: models/fall_detection_lstm.h5)")
    parser.add_argument("--window-size",  type=int, default=30, dest="window_size",
                        help="Frames per sequence (default: 30)")
    parser.add_argument("--step",         type=int, default=15,
                        help="Stride between windows (default: 15)")
    parser.add_argument("--epochs",       type=int, default=100,
                        help="Training epochs (default: 100)")
    parser.add_argument("--batch-size",   type=int, default=32, dest="batch_size",
                        help="Batch size (default: 32)")
    parser.add_argument("--val-split",    type=float, default=0.2, dest="val_split",
                        help="Validation split (default: 0.2)")
    parser.add_argument("--save-dataset", default="data/sequences_xyz.npz", dest="save_dataset",
                        help="Also save .npz dataset (default: data/sequences_xyz.npz)")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
