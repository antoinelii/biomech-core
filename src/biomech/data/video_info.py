"""
Video metadata extraction utilities.

Extract information like resolution, FPS, codec, duration, and orientation
from video files.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass
class VideoInfo:
    """
    Container for video metadata.

    Attributes:
        filepath: Path to video file
        width: Video width in pixels
        height: Video height in pixels
        fps: Frames per second
        frame_count: Total number of frames
        duration: Duration in seconds
        codec: Video codec (e.g., 'h264', 'hevc')
        is_portrait: True if height > width
    """

    filepath: Path
    width: int
    height: int
    fps: float
    frame_count: int
    duration: float
    codec: str
    is_portrait: bool

    @property
    def resolution(self) -> str:
        """Return resolution as string (e.g., '1920x1080')."""
        return f"{self.width}x{self.height}"

    @property
    def aspect_ratio(self) -> float:
        """Return aspect ratio (width/height)."""
        return self.width / self.height

    def __str__(self) -> str:
        """Human-readable representation."""
        orientation = "Portrait" if self.is_portrait else "Landscape"
        return (
            f"VideoInfo(\n"
            f"  file: {self.filepath.name}\n"
            f"  resolution: {self.resolution} ({orientation})\n"
            f"  fps: {self.fps:.2f}\n"
            f"  duration: {self.duration:.2f}s ({self.frame_count} frames)\n"
            f"  codec: {self.codec}\n"
            f")"
        )


def get_video_info(video_path: str | Path) -> VideoInfo | None:
    """
    Extract metadata from a video file.

    Args:
        video_path: Path to the video file

    Returns:
        VideoInfo object with metadata, or None if video cannot be read

    Example:
        >>> info = get_video_info("squat.mov")
        >>> print(f"Resolution: {info.resolution}")
        >>> print(f"FPS: {info.fps}")
        >>> print(f"Portrait: {info.is_portrait}")
    """
    video_path = Path(video_path)

    if not video_path.exists():
        print(f"Error: File not found: {video_path}")
        return None

    # Open video with OpenCV
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Error: Cannot open video: {video_path}")
        return None

    try:
        # Extract properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Calculate duration
        duration = frame_count / fps if fps > 0 else 0

        # Get codec (fourcc code)
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])

        # Determine orientation
        is_portrait = height > width

        return VideoInfo(
            filepath=video_path,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration=duration,
            codec=codec.strip(),
            is_portrait=is_portrait,
        )

    finally:
        cap.release()


def validate_for_mediapipe(info: VideoInfo) -> tuple[bool, list[str]]:
    """
    Check if video meets MediaPipe requirements.

    Args:
        info: VideoInfo object

    Returns:
        Tuple of (is_valid, list_of_warnings)

    Example:
        >>> info = get_video_info("video.mp4")
        >>> valid, warnings = validate_for_mediapipe(info)
        >>> if not valid:
        >>>     print("Warnings:", warnings)
    """
    warnings = []

    # Check resolution
    min_dimension = min(info.width, info.height)
    max_dimension = max(info.width, info.height)

    if min_dimension < 480:
        warnings.append(
            f"Low resolution ({info.resolution}). "
            f"Pose detection may be less accurate. Recommend ≥720p."
        )

    if max_dimension > 1920:
        warnings.append(
            f"High resolution ({info.resolution}). "
            f"Processing will be slower. Consider downscaling to 1080p."
        )

    # Check FPS
    if info.fps < 24:
        warnings.append(
            f"Low FPS ({info.fps:.1f}). "
            f"Motion tracking may be choppy. Recommend ≥30fps."
        )

    if info.fps > 60:
        warnings.append(
            f"High FPS ({info.fps:.1f}). "
            f"Diminishing returns for pose detection. 30-60fps is optimal."
        )

    # Check duration
    if info.duration < 1:
        warnings.append(
            f"Very short video ({info.duration:.1f}s). "
            f"May not have enough frames for analysis."
        )

    is_valid = len(warnings) == 0

    return is_valid, warnings
