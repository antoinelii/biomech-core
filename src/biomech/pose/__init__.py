"""
Pose detection module using MediaPipe Pose Landmarker.

This module provides wrappers around MediaPipe's new task-based API (0.10.x+)
for pose estimation from images and videos.

Main components:
- PoseDetector: High-level wrapper for pose detection
- PoseLandmarks: Data structure for detected landmarks
- LandmarkType: Enum of all pose landmarks
"""

from biomech.pose.detector import PoseDetector, PoseLandmarks
from biomech.pose.landmarks import LandmarkType

__all__ = [
    "PoseDetector",
    "PoseLandmarks",
    "LandmarkType",
]
