"""Frame capture module wrapping cv2.VideoCapture."""

from __future__ import annotations

import numpy as np
import cv2


class FrameCapture:
    """Wraps cv2.VideoCapture with resize and a clean interface."""

    def __init__(self, source: int | str = 0, width: int = 640, height: int = 480) -> None:
        self._width = width
        self._height = height
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")

    def read(self) -> tuple[bool, np.ndarray]:
        """Read the next frame, resized to (height, width, 3) uint8.

        Returns:
            (True, frame) on success, or (False, empty_array) on failure.
        """
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, np.empty((0,), dtype=np.uint8)
        resized = cv2.resize(frame, (self._width, self._height))
        return True, resized

    def release(self) -> None:
        """Release the underlying VideoCapture resource."""
        self._cap.release()

    def is_opened(self) -> bool:
        """Return whether the capture is currently open."""
        return self._cap.isOpened()
