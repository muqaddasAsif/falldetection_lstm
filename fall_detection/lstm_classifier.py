"""LSTM-based fall detection classifier."""

from __future__ import annotations

import os

import numpy as np

from fall_detection.models import PredictionResult

FALL_CLASS_INDEX   = 0
NORMAL_CLASS_INDEX = 1


class LSTMClassifier:
    """Loads a pre-trained Keras LSTM model and runs inference on keypoint sequences."""

    def __init__(self, model_path: str, threshold: float = 0.7) -> None:
        self.threshold = threshold
        self._model = None
        self.window_size: int = 0
        self.load_model(model_path)

    def load_model(self, path: str) -> None:
        """Load (or reload) the Keras model from *path*.

        Raises:
            FileNotFoundError: if *path* does not exist on disk.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model not found: {path}")

        import tensorflow as tf  # deferred import — optional dependency

        self._model = tf.keras.models.load_model(path)
        # Read both window_size and keypoint_dim directly from the model
        self.window_size: int = int(self._model.input_shape[1])
        self.keypoint_dim: int = int(self._model.input_shape[2])
        self._model_path = path

    def predict(self, sequence: np.ndarray) -> PredictionResult:
        """Run inference on a single keypoint sequence.

        Args:
            sequence: Array of shape ``(window_size, 34)``.

        Returns:
            :class:`PredictionResult` with label, confidence, and raw probabilities.

        Raises:
            ValueError: if *sequence* has the wrong shape or contains non-finite values.
        """
        # --- validation ---
        expected_shape = (self.window_size, self.keypoint_dim)
        if sequence.shape != expected_shape:
            raise ValueError(
                f"Expected sequence shape {expected_shape}, got {sequence.shape}"
            )

        if not np.isfinite(sequence).all():
            raise ValueError("Sequence contains NaN or Inf values.")

        # Work on a copy so the caller's array is never mutated.
        seq_copy = sequence.copy()

        # Add batch dimension: (1, window_size, 34)
        batch = seq_copy[np.newaxis, ...]

        # Forward pass
        raw_output = self._model.predict(batch, verbose=0)  # shape: (1, num_classes)
        probs: np.ndarray = raw_output[0]  # shape: (num_classes,)

        max_prob = float(np.max(probs))
        class_idx = int(np.argmax(probs))

        if max_prob < self.threshold:
            label = "UNCERTAIN"
        elif class_idx == FALL_CLASS_INDEX:
            label = "FALL DETECTED"
        else:
            label = "NORMAL ACTIVITY"

        return PredictionResult(label=label, confidence=max_prob, raw_probs=probs)
