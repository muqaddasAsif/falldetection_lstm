"""Fall detection pipeline orchestrating all components."""

from __future__ import annotations

import logging

import cv2
import numpy as np

from fall_detection.alert_display import AlertDisplay
from fall_detection.frame_capture import FrameCapture
from fall_detection.lstm_classifier import LSTMClassifier
from fall_detection.models import PipelineConfig, PredictionResult
from fall_detection.pose_estimator import PoseEstimator
from fall_detection.sequence_buffer import SequenceBuffer

_QUIT_KEY = ord("q")  # 113


class FallDetectionPipeline:
    """Orchestrates all components in the main fall detection loop."""

    def __init__(self, config: PipelineConfig) -> None:
        self._config = config
        self._capture = FrameCapture(
            source=config.video_source,
            width=config.display_width,
            height=config.display_height,
        )
        self._estimator = PoseEstimator()
        self._buffer = SequenceBuffer(window_size=config.window_size)
        self._classifier = LSTMClassifier(
            model_path=config.model_path,
            threshold=config.confidence_threshold,
        )
        self._display = AlertDisplay()
        self._stop_flag = False
        self._none_count = 0

    def run(self) -> None:
        """Run the main detection loop until stopped or stream ends."""
        try:
            while True:
                ok, frame = self._capture.read()
                if not ok:
                    logging.warning("Frame read failed; ending capture loop.")
                    break

                keypoints = self._estimator.extract_keypoints(frame)

                if keypoints is None:
                    self._buffer.append(np.zeros(34, dtype=np.float32))
                    self._none_count += 1
                else:
                    self._buffer.append(keypoints)
                    self._none_count = 0

                if self._none_count >= self._config.window_size:
                    result = PredictionResult("No person detected", 0.0, np.array([]))
                elif self._buffer.is_ready():
                    result = self._classifier.predict(self._buffer.get_sequence())
                else:
                    result = PredictionResult("Initializing...", 0.0, np.array([]))

                annotated = self._display.render(frame, result)
                key = self._display.show(annotated)

                if key & 0xFF == _QUIT_KEY:
                    break

                if self._stop_flag:
                    break
        finally:
            self._capture.release()
            cv2.destroyAllWindows()

    def stop(self) -> None:
        """Signal the run loop to stop on the next iteration."""
        self._stop_flag = True
