"""
Video format converter (.MOV → .MP4 H.264).

Converts videos to a standardized format while preserving:
- Original resolution (unless too high/low)
- Original FPS (unless too high)
- Orientation (portrait/landscape)
- Aspect ratio
"""

import subprocess
from pathlib import Path
from typing import TypedDict, cast

from biomech.data.video_info import VideoInfo, get_video_info, validate_for_mediapipe


class VideoConverterInitKwargs(TypedDict, total=False):
    max_resolution: int
    max_fps: float
    target_bitrate: str
    preset: str


class VideoConverter:
    """
    Convert videos to MP4 H.264 format optimized for MediaPipe.

    Features:
    - Preserves quality while standardizing format
    - Intelligent resolution/FPS adjustment
    - Maintains orientation and aspect ratio
    - Uses FFmpeg for conversion

    Example:
        >>> converter = VideoConverter()
        >>> converter.convert("squat.mov", "squat.mp4")
    """

    def __init__(
        self,
        **kwargs: VideoConverterInitKwargs,
    ):
        """
        Initialize converter with settings.

        Args:
            max_resolution: Maximum dimension (downscale if larger)
            max_fps: Maximum FPS (downsample if higher)
            target_bitrate: Target bitrate (e.g., "5M", "8M")
            preset: FFmpeg encoding preset (faster = lower quality)
        """
        self.max_resolution: int = cast(int, kwargs.get("max_resolution", 1080))
        self.max_fps: float = cast(float, kwargs.get("max_fps", 30.0))
        self.target_bitrate: str = cast(str, kwargs.get("target_bitrate", "5M"))
        self.preset: str = cast(str, kwargs.get("preset", "medium"))

        # Check if FFmpeg is available
        if not self._check_ffmpeg():
            raise RuntimeError(
                "FFmpeg not found! Please install it:\n"
                "  macOS: brew install ffmpeg\n"
                "  Ubuntu: sudo apt install ffmpeg\n"
                "  Windows: Download from https://ffmpeg.org/"
            )

    def _check_ffmpeg(self) -> bool:
        """Check if FFmpeg is installed."""
        try:
            subprocess.run(
                ["ffmpeg", "-version"],
                capture_output=True,
                check=True,
            )
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            return False

    def _build_ffmpeg_command(
        self,
        input_path: Path,
        output_path: Path,
        info: VideoInfo,
    ) -> list[str]:
        """
        Build FFmpeg command with appropriate filters.

        Args:
            input_path: Source video
            output_path: Destination video
            info: Video metadata

        Returns:
            List of command arguments for subprocess
        """
        cmd = ["ffmpeg", "-i", str(input_path)]

        # Video codec: H.264
        cmd.extend(["-c:v", "libx264"])

        # Encoding preset
        cmd.extend(["-preset", self.preset])

        # Bitrate
        cmd.extend(["-b:v", self.target_bitrate])

        # Build filter chain
        filters = []

        # Resolution adjustment if needed
        max_dim = max(info.width, info.height)
        if max_dim > self.max_resolution:
            # Preserve aspect ratio while limiting max dimension
            if info.width > info.height:
                # Landscape: limit width
                filters.append(f"scale={self.max_resolution}:-2")
            else:
                # Portrait: limit height
                filters.append(f"scale=-2:{self.max_resolution}")

        # FPS adjustment if needed
        if info.fps > self.max_fps:
            filters.append(f"fps={self.max_fps}")

        # Apply filters if any
        if filters:
            cmd.extend(["-vf", ",".join(filters)])

        # Audio codec: AAC (standard)
        cmd.extend(["-c:a", "aac", "-b:a", "128k"])

        # Pixel format (for compatibility)
        cmd.extend(["-pix_fmt", "yuv420p"])

        # Copy metadata (rotation, creation date, etc.)
        cmd.extend(["-map_metadata", "0"])

        # Overwrite output file if exists
        cmd.append("-y")

        # Output file
        cmd.append(str(output_path))

        return cmd

    def convert(
        self,
        input_path: str | Path,
        output_path: str | Path,
        preserve_structure: bool = False,
    ) -> Path | None:
        """
        Convert video to MP4 H.264.

        Args:
            input_path: Source video file
            output_path: Destination MP4 file
            preserve_structure: If True, create parent directories

        Returns:
            Path to converted video, or None if conversion failed

        Example:
            >>> converter = VideoConverter()
            >>> result = converter.convert("raw/squat.mov", "processed/squat.mp4")
            >>> if result:
            >>>     print(f" Converted to {result}")
        """
        input_path = Path(input_path)
        output_path = Path(output_path)

        # Validate input
        if not input_path.exists():
            print(f" Error: Input file not found: {input_path}")
            return None

        # Get video info
        print(f" Analyzing {input_path.name}...")
        info = get_video_info(input_path)

        if info is None:
            print(" Error: Cannot read video metadata")
            return None

        print(info)

        # Validate for MediaPipe
        valid, warnings = validate_for_mediapipe(info)
        if warnings:
            print("\n  Warnings:")
            for warning in warnings:
                print(f"   • {warning}")

        # Create output directory if needed
        if preserve_structure:
            output_path.parent.mkdir(parents=True, exist_ok=True)

        # Build FFmpeg command
        cmd = self._build_ffmpeg_command(input_path, output_path, info)

        print("\n Converting to MP4 H.264...")
        print(f"   Command: {' '.join(cmd[:5])} ... {' '.join(cmd[-3:])}")

        try:
            # Run FFmpeg
            subprocess.run(
                cmd,
                capture_output=True,
                check=True,
            )

            print("  Conversion successful!")
            print(f"   Output: {output_path}")

            # Show output file info
            output_info = get_video_info(output_path)
            if output_info:
                print(f"   New resolution: {output_info.resolution}")
                print(f"   New FPS: {output_info.fps:.2f}")
                print(
                    f"   File size: {output_path.stat().st_size / 1024 / 1024:.1f} MB"
                )

            return output_path

        except subprocess.CalledProcessError as e:
            print("  Conversion failed!")
            print(f"  Error: {e.stderr.decode()}")
            return None


def convert_video(
    input_path: str | Path,
    output_path: str | Path,
    **video_converter_kwargs: VideoConverterInitKwargs,
) -> Path | None:
    """
    Convenience function to convert a single video.

    Args:
        input_path: Source video
        output_path: Destination MP4
        video_converter_kwargs: Additional arguments for VideoConverter

    Returns:
        Path to converted video, or None if failed

    Example:
        >>> convert_video("squat.mov", "squat.mp4")
    """
    converter = VideoConverter(**video_converter_kwargs)
    return converter.convert(input_path, output_path, preserve_structure=True)


def batch_convert(
    input_dir: str | Path,
    output_dir: str | Path,
    pattern: str = "*.mov",
    **video_converter_kwargs: VideoConverterInitKwargs,
) -> list[Path]:
    """
    Convert all videos in a directory.

    Args:
        input_dir: Directory with source videos
        output_dir: Directory for converted videos
        pattern: Glob pattern for input files (default: "*.mov")
        video_converter_kwargs: Additional arguments for VideoConverter

    Returns:
        List of successfully converted video paths

    Example:
        >>> batch_convert("data/raw/squats", "data/processed/squats")
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    # Find all matching files
    input_files = list(input_dir.glob(pattern))

    if not input_files:
        print(f"No files found matching '{pattern}' in {input_dir}")
        return []

    print(f"Found {len(input_files)} files to convert\n")

    converter = VideoConverter(**video_converter_kwargs)
    converted = []

    for i, input_file in enumerate(input_files, 1):
        print(f"\n[{i}/{len(input_files)}] Processing {input_file.name}")
        print("=" * 60)

        # Generate output filename (change extension to .mp4)
        output_file = output_dir / f"{input_file.stem}.mp4"

        result = converter.convert(input_file, output_file, preserve_structure=True)

        if result:
            converted.append(result)

    print("\n\n Batch conversion complete!")
    print(f"   Successfully converted: {len(converted)}/{len(input_files)} files")

    return converted
