"""
Training script for the Fall Detection LSTM model.

Usage:
    python scripts/train.py --dataset data/sequences_xyz.npz --output models/fall_detection_lstm.h5
    python scripts/train.py --dataset data/sequences_xyz.npz --output models/fall_detection_lstm.h5 --augment

Dataset format:
    .npz file with keys:
        'X': shape (N, window_size, keypoint_dim), dtype float32
        'y': shape (N,), dtype int, labels 0=fall, 1=normal
"""

import argparse

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential


def build_model(window_size: int, keypoint_dim: int = 51) -> Sequential:
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(window_size, keypoint_dim)),
        Dropout(0.3),
        LSTM(64, return_sequences=False),
        Dropout(0.3),
        Dense(32, activation="relu"),
        Dense(2, activation="softmax"),  # 0=fall, 1=normal
    ])
    return model


def augment_sequence(seq: np.ndarray) -> np.ndarray:
    aug = seq.copy()
    if np.random.rand() < 0.5:
        aug += np.random.normal(0, 0.02, aug.shape).astype(np.float32)
    if np.random.rand() < 0.5:
        aug[:, 0::3] = 1.0 - aug[:, 0::3]  # flip x
    return aug


def train(args: argparse.Namespace) -> None:
    data = np.load(args.dataset)
    X = data["X"]
    y = data["y"]

    print(f"Loaded dataset  : X={X.shape}, y={y.shape}")
    keypoint_dim = X.shape[2]
    print(f"Keypoint dim    : {keypoint_dim}")
    print(f"Fall sequences  : {(y == 0).sum()}")
    print(f"Normal sequences: {(y == 1).sum()}")

    # Balance classes by undersampling the majority class
    fall_idx = np.where(y == 0)[0]
    normal_idx = np.where(y == 1)[0]
    min_count = min(len(fall_idx), len(normal_idx))
    print(f"Balancing to {min_count} sequences per class...")
    fall_idx = np.random.choice(fall_idx, min_count, replace=False)
    normal_idx = np.random.choice(normal_idx, min_count, replace=False)
    balanced_idx = np.concatenate([fall_idx, normal_idx])
    np.random.shuffle(balanced_idx)
    X = X[balanced_idx]
    y = y[balanced_idx]
    print(f"Balanced dataset: X={X.shape}")

    if args.augment:
        print("Applying data augmentation (3x)...")
        X_aug, y_aug = [], []
        for seq, label in zip(X, y):
            X_aug.append(seq)
            y_aug.append(label)
            X_aug.append(augment_sequence(seq))
            y_aug.append(label)
            X_aug.append(augment_sequence(seq))
            y_aug.append(label)
        X = np.array(X_aug, dtype=np.float32)
        y = np.array(y_aug, dtype=np.int32)
        print(f"After augmentation: X={X.shape}")

    y_cat = tf.keras.utils.to_categorical(y, num_classes=2)

    model = build_model(args.window_size, keypoint_dim)
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    early_stop = EarlyStopping(
        monitor="val_accuracy",
        patience=10,
        restore_best_weights=True,
    )

    history = model.fit(
        X, y_cat,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=args.val_split,
        callbacks=[early_stop],
        verbose=1,
    )

    val_acc = history.history.get("val_accuracy", [])
    if val_acc:
        print(f"\nFinal val_accuracy: {val_acc[-1]:.4f}")

    model.save(args.output)
    print(f"Model saved to: {args.output}")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Fall Detection LSTM model.")
    parser.add_argument("--dataset", required=True,
                        help="Path to .npz dataset file")
    parser.add_argument("--output", default="models/fall_detection_lstm.h5",
                        help="Output model path (default: models/fall_detection_lstm.h5)")
    parser.add_argument("--window-size", type=int, default=30, dest="window_size",
                        help="Sequence window size (default: 30)")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Number of training epochs (default: 50)")
    parser.add_argument("--batch-size", type=int, default=32, dest="batch_size",
                        help="Batch size (default: 32)")
    parser.add_argument("--val-split", type=float, default=0.2, dest="val_split",
                        help="Validation split fraction (default: 0.2)")
    parser.add_argument("--augment", action="store_true",
                        help="Apply data augmentation (3x dataset size)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    train(args)
