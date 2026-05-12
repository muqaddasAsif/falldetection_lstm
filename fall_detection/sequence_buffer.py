"""Sliding window buffer for keypoint sequences."""

from __future__ import annotations

from collections import deque

import numpy as np


class SequenceBuffer:
    """Maintains a fixed-length sliding window of keypoint vectors."""

    def __init__(self, window_size: int = 30) -> None:
        self._window_size = window_size
        self._deque: deque[np.ndarray] = deque(maxlen=window_size)

    def append(self, keypoints: np.ndarray) -> None:
        """Add a keypoint vector to the buffer.

        Raises:
            ValueError: If keypoints is not a 1-D array.
        """
        if keypoints.ndim != 1:
            raise ValueError(
                f"Expected 1-D keypoints array, got shape {keypoints.shape}"
            )
        self._deque.append(keypoints)

    def is_ready(self) -> bool:
        """Return True only when the buffer holds exactly window_size frames."""
        return len(self._deque) == self._window_size

    def get_sequence(self) -> np.ndarray:
        """Return the buffered sequence as a (window_size, 34) float32 array.

        Row 0 is the oldest frame; row -1 is the most recent.

        Raises:
            RuntimeError: If the buffer is not yet full.
        """
        if not self.is_ready():
            raise RuntimeError(
                f"Buffer is not ready: contains {len(self._deque)}/{self._window_size} frames."
            )
        return np.array(list(self._deque), dtype=np.float32)

    def reset(self) -> None:
        """Clear the buffer so is_ready() returns False."""
        self._deque.clear()
