"""
Visualization utilities for pose landmarks.

Draw pose skeletons on images/videos for debugging and analysis.
"""

from pathlib import Path

import cv2
import numpy as np
from loguru import logger

from biomech.pose.detector import PoseLandmarks
from biomech.pose.landmarks import POSE_CONNECTIONS, LandmarkType


class PoseVisualizer:
    """
    Draw pose landmarks and connections on images.

    Example:
        visualizer = PoseVisualizer()
        annotated = visualizer.draw_landmarks(image, pose.landmarks)
        cv2.imwrite("annotated.jpg", annotated)
    """

    def __init__(
        self,
        landmark_color: tuple[int, int, int] = (0, 255, 0),  # Green in BGR
        connection_color: tuple[int, int, int] = (255, 0, 0),  # Blue in BGR
        landmark_radius: int = 3,
        connection_thickness: int = 2,
        min_visibility: float = 0.5,
    ):
        """
        Initialize visualizer with drawing parameters.

        Args:
            landmark_color: BGR color for landmark points
            connection_color: BGR color for skeleton connections
            landmark_radius: Radius of landmark circles in pixels
            connection_thickness: Thickness of connection lines in pixels
            min_visibility: Minimum visibility score to draw landmark
        """
        self.landmark_color = landmark_color
        self.connection_color = connection_color
        self.landmark_radius = landmark_radius
        self.connection_thickness = connection_thickness
        self.min_visibility = min_visibility

    def draw_landmarks(
        self,
        image: np.ndarray,
        landmarks: np.ndarray,
        draw_connections: bool = True,
    ) -> np.ndarray:
        """
        Draw pose landmarks on image.

        Args:
            image: BGR image (H, W, 3)
            landmarks: Landmark array (33, 4) [x, y, z, visibility]
            draw_connections: Whether to draw skeleton connections

        Returns:
            Annotated image (copy of input)
        """
        annotated = image.copy()
        h, w = image.shape[:2]

        # Draw connections first (so landmarks appear on top)
        if draw_connections:
            for start_idx, end_idx in POSE_CONNECTIONS:
                start_lm = landmarks[start_idx]
                end_lm = landmarks[end_idx]

                # Check visibility
                if start_lm[3] < self.min_visibility or end_lm[3] < self.min_visibility:
                    continue

                # Convert normalized coordinates to pixels
                start_point = (int(start_lm[0] * w), int(start_lm[1] * h))
                end_point = (int(end_lm[0] * w), int(end_lm[1] * h))

                cv2.line(
                    annotated,
                    start_point,
                    end_point,
                    self.connection_color,
                    self.connection_thickness,
                )

        # Draw landmarks
        for landmark in landmarks:
            x, y, z, visibility = landmark

            if visibility < self.min_visibility:
                continue

            # Convert to pixel coordinates
            center = (int(x * w), int(y * h))

            cv2.circle(
                annotated,
                center,
                self.landmark_radius,
                self.landmark_color,
                -1,  # Filled circle
            )

        return annotated

    def draw_landmark_labels(
        self,
        image: np.ndarray,
        landmarks: np.ndarray,
        landmark_indices: list[LandmarkType] | None = None,
        font_scale: float = 0.4,
        font_color: tuple[int, int, int] = (255, 255, 255),
    ) -> np.ndarray:
        """
        Draw landmark labels on image (for debugging).

        Args:
            image: BGR image
            landmarks: Landmark array (33, 4)
            landmark_indices: Which landmarks to label (None = all)
            font_scale: Text size
            font_color: Text color in BGR

        Returns:
            Annotated image with labels
        """
        annotated = image.copy()
        h, w = image.shape[:2]

        if landmark_indices is None:
            landmark_indices = list(LandmarkType)

        for lm_type in landmark_indices:
            idx = int(lm_type)
            landmark = landmarks[idx]
            x, y, z, visibility = landmark

            if visibility < self.min_visibility:
                continue

            # Position text slightly offset from landmark
            text_pos = (int(x * w) + 5, int(y * h) - 5)

            cv2.putText(
                annotated,
                lm_type.name,
                text_pos,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                font_color,
                1,
                cv2.LINE_AA,
            )

        return annotated

    def annotate_video(
        self,
        video_path: str | Path,
        output_path: str | Path,
        pose_results: list[PoseLandmarks],
        fps: float | None = None,
    ) -> None:
        """
        Create annotated video with pose overlay.

        Args:
            video_path: Input video path
            output_path: Output video path
            pose_results: List of PoseLandmarks objects
            fps: Output FPS (None = same as input)
        """
        video_path = Path(video_path)
        output_path = Path(output_path)

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        # Get video properties
        if fps is None:
            fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Setup video writer
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        logger.info(f"Creating annotated video: {output_path.name}")

        # Create lookup dict for quick pose access
        pose_dict = {pose.frame_idx: pose for pose in pose_results}

        frame_idx = 0

        try:
            while cap.isOpened():
                ret, frame = cap.read()

                if not ret:
                    break

                # Draw pose if available for this frame
                if frame_idx in pose_dict:
                    pose = pose_dict[frame_idx]
                    frame = self.draw_landmarks(frame, pose.landmarks)

                out.write(frame)
                frame_idx += 1

        finally:
            cap.release()
            out.release()
            logger.info(f"Annotated video saved: {output_path}")


def save_annotated_frame(
    image: np.ndarray,
    landmarks: np.ndarray,
    output_path: str | Path,
    visualizer: PoseVisualizer | None = None,
) -> None:
    """
    Convenience function to save a single annotated frame.

    Args:
        image: BGR image
        landmarks: Pose landmarks (33, 4)
        output_path: Where to save
        visualizer: Custom visualizer (None = use default)
    """
    if visualizer is None:
        visualizer = PoseVisualizer()

    annotated = visualizer.draw_landmarks(image, landmarks)
    cv2.imwrite(str(output_path), annotated)
    logger.info(f"Saved annotated frame: {output_path}")
