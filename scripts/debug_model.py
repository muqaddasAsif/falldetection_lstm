"""
Debug script — shows raw model probabilities on a video.
Run: python scripts/debug_model.py --video path/to/test.mp4
"""

import argparse
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

MODEL_PATH      = "models/fall_detection_lstm.h5"
POSE_MODEL_PATH = "models/pose_landmarker_lite.task"
WINDOW_SIZE     = 30
NUM_LANDMARKS   = 17
# Full body: upper body (0-16) + hips, knees, ankles (23-28)
_LANDMARK_INDICES = list(range(17)) + [23, 24, 25, 26, 27, 28]
NUM_USED_LANDMARKS = len(_LANDMARK_INDICES)  # 23
KEYPOINT_DIM       = NUM_USED_LANDMARKS * 3  # 69


def build_landmarker():
    base = mp_python.BaseOptions(model_asset_path=POSE_MODEL_PATH)
    opts = mp_vision.PoseLandmarkerOptions(
        base_options=base,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3,
    )
    return mp_vision.PoseLandmarker.create_from_options(opts)


def extract_kp(landmarker, frame):
    # Upscale small frames so MediaPipe can detect the pose
    h, w = frame.shape[:2]
    if h < 480:
        scale = 480 / h
        frame = cv2.resize(frame, (int(w * scale), 480))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = landmarker.detect(img)
    if not res.pose_landmarks:
        return None
    kp = np.zeros(KEYPOINT_DIM, dtype=np.float32)
    for out_i, lm_i in enumerate(_LANDMARK_INDICES):
        lm = res.pose_landmarks[0][lm_i]
        kp[out_i*3]   = float(np.clip(lm.x, 0, 1))
        kp[out_i*3+1] = float(np.clip(lm.y, 0, 1))
        kp[out_i*3+2] = float(lm.z)
    return kp


def run(video_path):
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"Model input shape : {model.input_shape}")
    print(f"Model output shape: {model.output_shape}\n")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video: {video_path}")
        return

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap.get(cv2.CAP_PROP_FPS)
    print(f"Video: {total} frames @ {fps:.1f} fps\n")

    landmarker = build_landmarker()
    buf = deque(maxlen=WINDOW_SIZE)
    last_kp = np.zeros(KEYPOINT_DIM, dtype=np.float32)
    frame_idx = 0

    print(f"{'Frame':>6}  {'Pose':>12}  {'P(fall)':>9}  {'P(normal)':>10}  {'Label'}")
    print("-" * 62)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        kp = extract_kp(landmarker, frame)
        if kp is None:
            buf.append(last_kp.copy())
            pose_status = "no_pose"
        else:
            last_kp = kp.copy()
            buf.append(kp)
            pose_status = "detected"

        if len(buf) == WINDOW_SIZE:
            seq = np.array(list(buf), dtype=np.float32)[np.newaxis]
            probs = model.predict(seq, verbose=0)[0]
            p_fall   = float(probs[0])
            p_normal = float(probs[1])
            label = "FALL" if p_fall > p_normal else "NORMAL"
            print(f"{frame_idx:>6}  {pose_status:>12}  {p_fall:>9.3f}  {p_normal:>10.3f}  {label}")
        else:
            print(f"{frame_idx:>6}  {pose_status:>12}  {'—':>9}  {'—':>10}  Initializing ({len(buf)}/{WINDOW_SIZE})")

    cap.release()
    landmarker.close()
    print(f"\nDone. Processed {frame_idx} frames.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to test video")
    args = parser.parse_args()
    run(args.video)
