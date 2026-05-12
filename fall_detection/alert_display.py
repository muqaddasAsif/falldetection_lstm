"""Alert display module for overlaying fall detection results on video frames."""

from __future__ import annotations

import cv2
import numpy as np

from fall_detection.models import PredictionResult

# Labels that show a plain white message without confidence
_STATUS_LABELS = {"Initializing...", "No person detected"}


class AlertDisplay:
    """Renders classification results onto video frames and manages display."""

    def __init__(
        self,
        fall_color: tuple = (0, 0, 255),
        normal_color: tuple = (0, 255, 0),
    ) -> None:
        self._fall_color = fall_color
        self._normal_color = normal_color
        self._uncertain_color = (0, 255, 255)  # yellow
        self._status_color = (255, 255, 255)   # white

    def _get_color(self, label: str) -> tuple:
        if label == "FALL DETECTED":
            return self._fall_color
        if label == "NORMAL ACTIVITY":
            return self._normal_color
        if label == "UNCERTAIN":
            return self._uncertain_color
        return self._status_color

    def render(self, frame: np.ndarray, result: PredictionResult) -> np.ndarray:
        """Return a copy of *frame* with label and confidence overlaid.

        The original frame is never mutated.
        """
        output = frame.copy()

        label = result.label
        color = self._get_color(label)

        if label in _STATUS_LABELS:
            text = label
        else:
            text = f"{label}  {result.confidence * 100:.1f}%"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8
        thickness = 2
        padding = 8

        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

        x, y = 10, 40
        # Filled rectangle background
        cv2.rectangle(
            output,
            (x - padding, y - text_h - padding),
            (x + text_w + padding, y + baseline + padding),
            (0, 0, 0),
            cv2.FILLED,
        )
        # Label text
        cv2.putText(output, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)

        return output

    def show(self, frame: np.ndarray, window_name: str = "Fall Detection") -> int:
        """Display *frame* in a named window and return the key pressed."""
        cv2.imshow(window_name, frame)
        return cv2.waitKey(1)
