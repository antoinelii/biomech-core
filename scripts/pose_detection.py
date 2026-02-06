#!/usr/bin/env python3
"""
Example: Detect pose landmarks in a video.

This script demonstrates:
1. Loading a video
2. Running pose detection
3. Visualizing results
4. Saving annotated video

Usage:
    python scripts/test_pose_detection.py data/processed/squats/video.mp4
"""

import sys
from pathlib import Path

from loguru import logger

from biomech.config import get_pose_model_path
from biomech.pose import PoseDetector
from biomech.pose.visualizer import PoseVisualizer


def test_pose_detection(video_path: str | Path, model_variant: str = "full") -> None:
    """
    Run pose detection on a video and create annotated output.

    Args:
        video_path: Path to input video
        model_variant: "lite", "full", or "heavy"
    """
    _video_path: Path = Path(video_path)

    if not _video_path.exists():
        logger.error(f"Video not found: {_video_path}")
        return

    # Get model path
    try:
        model_path = get_pose_model_path(model_variant)
    except FileNotFoundError as e:
        logger.error(str(e))
        return

    logger.info(f"Input video: {_video_path}")
    logger.info(f"Using model: {model_path.name}")

    # Initialize detector
    detector = PoseDetector(model_path=model_path)

    # Process video
    logger.info("Processing video...")
    poses = list(detector.process_video(_video_path))

    if not poses:
        logger.warning("No poses detected in video!")
        return

    logger.info(f"Detected poses in {len(poses)} frames")

    # Analyze first pose
    first_pose = poses[0]
    logger.info("\nFirst pose details:")
    logger.info(f"  Frame: {first_pose.frame_idx}")
    logger.info(f"  Timestamp: {first_pose.timestamp_ms}ms")
    logger.info(f"  Landmarks shape: {first_pose.landmarks.shape}")
    logger.info(
        f"  World landmarks: {'Yes' if first_pose.world_landmarks is not None else 'No'}"
    )

    # Show landmark visibility stats
    visibilities = first_pose.landmarks[:, 3]
    logger.info("\nLandmark visibility statistics:")
    logger.info(f"  Mean: {visibilities.mean():.2f}")
    logger.info(f"  Min: {visibilities.min():.2f}")
    logger.info(f"  Max: {visibilities.max():.2f}")

    # Create annotated video
    output_path = _video_path.parent / f"{_video_path.stem}_annotated.mp4"
    logger.info(f"\nCreating annotated video: {output_path}")

    visualizer = PoseVisualizer()
    visualizer.annotate_video(
        video_path=_video_path,
        output_path=output_path,
        pose_results=poses,
    )

    logger.info("Done!")
    logger.info(f"Output: {output_path}")


def main() -> None:
    """Main entry point."""
    if len(sys.argv) < 2:
        print(
            "Usage: python scripts/test_pose_detection.py <video_path> [model_variant]"
        )
        print("\nExamples:")
        print("  python scripts/test_pose_detection.py data/processed/squats/video.mp4")
        print(
            "  python scripts/test_pose_detection.py data/processed/squats/video.mp4 heavy"
        )
        print("\nModel variants: lite , full (default), heavy")
        sys.exit(1)

    video_path = sys.argv[1]
    model_variant = sys.argv[2] if len(sys.argv) > 2 else "full"

    test_pose_detection(video_path, model_variant)


if __name__ == "__main__":
    main()
