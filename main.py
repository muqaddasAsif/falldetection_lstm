"""Entry point for the real-time fall detection system.

Usage:
    python main.py
    python main.py --source 0 --model models/fall_detection_lstm.h5
    python main.py --source test_videos/sample.mp4 --threshold 0.6
"""

import argparse

from fall_detection.models import PipelineConfig
from fall_detection.pipeline import FallDetectionPipeline


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time fall detection using LSTM and MediaPipe Pose."
    )
    parser.add_argument("--source", default=0,
                        help="Webcam index (int) or video file path (default: 0)")
    parser.add_argument("--model", default="models/fall_detection_lstm.h5",
                        dest="model", help="Path to trained LSTM model .h5 file")
    parser.add_argument("--window-size", type=int, default=30, dest="window_size",
                        help="Sliding window size in frames (default: 30)")
    parser.add_argument("--threshold", type=float, default=0.7,
                        help="Confidence threshold for classification (default: 0.7)")
    parser.add_argument("--width", type=int, default=640,
                        help="Display frame width (default: 640)")
    parser.add_argument("--height", type=int, default=480,
                        help="Display frame height (default: 480)")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)

    # Convert source to int if it looks like a webcam index
    source = args.source
    try:
        source = int(source)
    except (ValueError, TypeError):
        pass  # keep as string (file path)

    config = PipelineConfig(
        video_source=source,
        model_path=args.model,
        window_size=args.window_size,
        confidence_threshold=args.threshold,
        display_width=args.width,
        display_height=args.height,
    )

    pipeline = FallDetectionPipeline(config)
    pipeline.run()


if __name__ == "__main__":
    main()
