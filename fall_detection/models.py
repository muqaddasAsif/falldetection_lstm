"""Data models for the fall detection pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PredictionResult:
    label: str
    confidence: float
    raw_probs: np.ndarray


@dataclass
class PipelineConfig:
    video_source: int | str = 0
    model_path: str = "models/fall_detection_lstm.h5"
    window_size: int = 30
    confidence_threshold: float = 0.7
    display_width: int = 640
    display_height: int = 480
