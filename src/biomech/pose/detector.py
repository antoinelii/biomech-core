"""
Pose detection using MediaPipe Pose Landmarker (0.10.32+ API).

This module wraps MediaPipe's task-based API for pose estimation.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from loguru import logger
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


@dataclass
class PoseLandmarks:
    """
    Container for pose landmarks from a single frame.

    Attributes:
        frame_idx: Frame index in video
        timestamp_ms: Timestamp in milliseconds
        landmarks: Array of (x, y, z, visibility) for each landmark, shape (33, 4)
        world_landmarks: 3D coordinates in meters, shape (33, 3), optional
    """

    frame_idx: int
    timestamp_ms: int
    landmarks: np.ndarray  # Shape: (33, 4) - [x, y, z, visibility]
    world_landmarks: np.ndarray | None = None  # Shape: (33, 3) - [x, y, z] in meters


class PoseDetector:
    """
    High-level wrapper for MediaPipe Pose Landmarker.

    Detects human pose (33 landmarks) from images or videos.
    Uses MediaPipe's new task-based API (0.10.x+).

    Example:
        detector = PoseDetector(model_path="models/pose_landmarker_lite.task")

        # Process single image
        landmarks = detector.process_image(image)

        # Process video
        for pose in detector.process_video("squat.mp4"):
            print(f"Frame {pose.frame_idx}: detected {len(pose.landmarks)} landmarks")
    """

    def __init__(
        self,
        model_path: str | Path,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        output_segmentation: bool = False,
    ):
        """
        Initialize pose detector.

        Args:
            model_path: Path to .task model file
                       (pose_landmarker_lite.task, pose_landmarker_full.task,
                        or pose_landmarker_heavy.task)
            min_detection_confidence: Minimum confidence for initial detection
            min_tracking_confidence: Minimum confidence for tracking
            output_segmentation: Whether to output segmentation mask (slower)

        Raises:
            FileNotFoundError: If model file doesn't exist
        """
        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}\n"
                f"Please download from: "
                f"https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            )

        self.model_path = model_path

        # Configure base options
        base_options = python.BaseOptions(model_asset_path=str(model_path))

        # Configure pose landmarker options
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            min_pose_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_segmentation_masks=output_segmentation,
        )

        # Create detector
        self.detector = vision.PoseLandmarker.create_from_options(options)

        logger.info(
            f"PoseDetector initialized with model: {model_path.name}, "
            f"detection_conf={min_detection_confidence}, "
            f"tracking_conf={min_tracking_confidence}"
        )

    def process_image(
        self,
        image: np.ndarray,
        timestamp_ms: int = 0,
    ) -> PoseLandmarks | None:
        """
        Process a single RGB image.

        Args:
            image: RGB image as numpy array (H, W, 3)
            timestamp_ms: Timestamp in milliseconds (for video tracking)

        Returns:
            PoseLandmarks if pose detected, None otherwise
        """
        # Convert numpy array to MediaPipe mp.Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)

        # Detect pose
        result = self.detector.detect_for_video(mp_image, timestamp_ms)

        if not result.pose_landmarks:
            return None

        # Extract first pose (MediaPipe can detect multiple, we use first)
        pose = result.pose_landmarks[0]

        # Convert to numpy array: (33, 4) [x, y, z, visibility]
        landmarks = np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in pose])

        # Extract world landmarks if available
        world_landmarks = None
        if result.pose_world_landmarks:
            world_pose = result.pose_world_landmarks[0]
            world_landmarks = np.array([[lm.x, lm.y, lm.z] for lm in world_pose])

        return PoseLandmarks(
            frame_idx=-1,  # Will be set by process_video
            timestamp_ms=timestamp_ms,
            landmarks=landmarks,
            world_landmarks=world_landmarks,
        )

    def process_video(
        self,
        video_path: str | Path,
        max_frames: int | None = None,
        skip_frames: int = 0,
    ) -> Iterator[PoseLandmarks]:
        """
        Process video and yield pose landmarks for each frame.

        Args:
            video_path: Path to video file
            max_frames: Maximum number of frames to process (None = all)
            skip_frames: Number of frames to skip between detections (0 = process all)

        Yields:
            PoseLandmarks for each successfully processed frame

        Example:
            for pose in detector.process_video("squat.mp4"):
                if pose.frame_idx % 30 == 0:
                    print(f"Processed frame {pose.frame_idx}")
        """
        video_path = Path(video_path)

        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        logger.info(
            f"Processing video: {video_path.name} "
            f"({total_frames} frames @ {fps:.1f} FPS)"
        )

        frame_idx = 0
        processed_count = 0

        try:
            while cap.isOpened():
                ret, frame = cap.read()

                if not ret:
                    break

                if max_frames and processed_count >= max_frames:
                    break

                # Skip frames if requested
                if skip_frames > 0 and frame_idx % (skip_frames + 1) != 0:
                    frame_idx += 1
                    continue

                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Calculate timestamp in milliseconds
                timestamp_ms = int((frame_idx / fps) * 1000)

                # Process frame
                pose = self.process_image(frame_rgb, timestamp_ms)

                if pose:
                    pose.frame_idx = frame_idx
                    yield pose
                    processed_count += 1

                frame_idx += 1

        finally:
            cap.release()
            logger.info(
                f"Processed {processed_count}/{frame_idx} frames successfully "
                f"({processed_count / frame_idx * 100:.1f}% detection rate)"
            )

    def __enter__(self) -> "PoseDetector":
        """Context manager support."""
        return self

    def __exit__(
        self, exc_type: type | None, exc_val: Exception | None, exc_tb: object | None
    ) -> None:
        """Cleanup on exit."""
        if hasattr(self, "detector"):
            self.detector.close()
