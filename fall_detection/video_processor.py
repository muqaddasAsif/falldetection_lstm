"""Frame-by-frame video processor for GUI integration.

Processes a video file without opening any OpenCV windows.
Yields annotated frames and prediction results for the GUI to display.
"""

from __future__ import annotations

from typing import Generator

import cv2
import numpy as np

from fall_detection.alert_display import AlertDisplay
from fall_detection.frame_capture import FrameCapture
from fall_detection.lstm_classifier import LSTMClassifier
from fall_detection.models import PipelineConfig, PredictionResult
from fall_detection.pose_estimator import PoseEstimator
from fall_detection.sequence_buffer import SequenceBuffer


class VideoProcessor:
    """Processes a video file frame-by-frame and yields annotated frames."""

    def __init__(self, config: PipelineConfig) -> None:
        self._config = config
        self._estimator = PoseEstimator()
        self._classifier = LSTMClassifier(
            model_path=config.model_path,
            threshold=config.confidence_threshold,
        )
        self._display = AlertDisplay()

    def process(
        self,
        video_path: str,
    ) -> Generator[tuple[np.ndarray, PredictionResult], None, None]:
        """Yield (annotated_frame, result) for every frame in the video.

        Args:
            video_path: Path to the .mp4 (or any OpenCV-readable) video file.
        """
        buffer = SequenceBuffer(window_size=self._config.window_size)
        none_count = 0

        cap = FrameCapture(
            source=video_path,
            width=self._config.display_width,
            height=self._config.display_height,
        )

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                keypoints = self._estimator.extract_keypoints(frame)

                if keypoints is None:
                    buffer.append(np.zeros(34, dtype=np.float32))
                    none_count += 1
                else:
                    buffer.append(keypoints)
                    none_count = 0

                if none_count >= self._config.window_size:
                    result = PredictionResult("No person detected", 0.0, np.array([]))
                elif buffer.is_ready():
                    result = self._classifier.predict(buffer.get_sequence())
                else:
                    result = PredictionResult("Initializing...", 0.0, np.array([]))

                annotated = self._display.render(frame, result)
                yield annotated, result
        finally:
            cap.release()

    def get_total_frames(self, video_path: str) -> int:
        """Return the total frame count of a video file."""
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return total

    def get_fps(self, video_path: str) -> float:
        """Return the FPS of a video file."""
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        return fps
