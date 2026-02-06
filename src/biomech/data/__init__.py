"""
Data handling utilities for biomech-core.

This module provides tools for:
- Video file validation and metadata extraction
- Format conversion (.MOV → .MP4 H.264)
- Video loading and preprocessing
- Dataset organization
"""

from biomech.data.converter import (
    VideoConverter,
    VideoConverterInitKwargs,
    convert_video,
)
from biomech.data.video_info import VideoInfo, get_video_info

__all__ = [
    "VideoInfo",
    "get_video_info",
    "VideoConverter",
    "convert_video",
    "VideoConverterInitKwargs",
]
