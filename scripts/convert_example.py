#!/usr/bin/env python3
"""
Example: Convert videos from .MOV to .MP4 H.264

This script demonstrates:
1. Converting a single video
2. Batch converting all videos in a folder
3. Checking video metadata

Usage:
    # Single file
    python scripts/convert_example.py path/to/video.mov

    # Batch convert all .mov files in a folder
    python scripts/convert_example.py data/raw/uncategorized/
"""

import sys
from pathlib import Path

from biomech.data import (
    VideoConverter,
    VideoConverterInitKwargs,
    convert_video,
    get_video_info,
)


def convert_single_video(
    input_path: str | Path, **video_converter_kwargs: VideoConverterInitKwargs
) -> None:
    """Convert a single video file."""
    input_path = Path(input_path)

    # Determine output path (cross-system compatible)
    # If input is in data/raw/X/, output to data/processed/X/
    parts = list(input_path.parts)
    parts = ["processed" if p == "raw" else p for p in parts]
    output_path = Path(*parts)
    output_path = output_path.with_suffix(".mp4")

    print("  Converting video")
    print(f"   Input:  {input_path}")
    print(f"   Output: {output_path}\n")

    result = convert_video(input_path, output_path, **video_converter_kwargs)

    if result:
        print("\n  Success! Video ready for analysis at:")
        print(f"   {result}")
    else:
        print("\n  Conversion failed")


def batch_convert_folder(
    input_dir: str | Path, **video_converter_kwargs: VideoConverterInitKwargs
) -> None:
    """Convert all .mov files in a directory."""
    input_dir = Path(input_dir)

    # Find all .MOV and .mov files
    mov_files = list(input_dir.glob("*.mov", case_sensitive=False))  # type: ignore[call-arg]

    if not mov_files:
        print(f"     No .mov files found in {input_dir}")
        return

    print(f"  Found {len(mov_files)} .mov files in {input_dir}\n")

    # Determine output directory (cross-system compatible)
    if "raw" in input_dir.parts:
        parts = list(input_dir.parts)
        parts = ["processed" if p == "raw" else p for p in parts]
        output_dir = Path(*parts)
    else:
        output_dir = input_dir / "processed"

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"  Output directory: {output_dir}\n")

    # Convert each file
    converter = VideoConverter(**video_converter_kwargs)
    converted_count = 0

    for i, mov_file in enumerate(mov_files, 1):
        print(f"\n{'=' * 60}")
        print(f"[{i}/{len(mov_files)}] {mov_file.name}")
        print("=" * 60)

        output_file = output_dir / f"{mov_file.stem}.mp4"
        result = converter.convert(mov_file, output_file, preserve_structure=True)

        if result:
            converted_count += 1

    print("\n\n  Batch conversion complete!")
    print(f"   Successfully converted: {converted_count}/{len(mov_files)} files")
    print(f"   Output location: {output_dir}")


def show_video_info(video_path: str | Path) -> None:
    """Display detailed information about a video."""
    print("  Video Information\n")

    info = get_video_info(video_path)

    if info:
        print(info)
    else:
        print(f"  Cannot read video: {video_path}")


def main() -> None:
    """Main entry point."""
    if len(sys.argv) < 2:
        print("Usage:")
        print("  Convert single file:  python scripts/convert_example.py video.mov")
        print(
            "  Convert folder:       python scripts/convert_example.py data/raw/squats/"
        )
        print(
            "  Show info:            python scripts/convert_example.py --info video.mov"
        )
        sys.exit(1)

    input_arg = sys.argv[1]

    # Check if --info flag
    if input_arg == "--info" and len(sys.argv) > 2:
        show_video_info(sys.argv[2])
        return

    input_path = Path(input_arg)

    if not input_path.exists():
        print(f"  Error: Path not found: {input_path}")
        sys.exit(1)

    # Determine if it's a file or directory
    if input_path.is_file():
        convert_single_video(str(input_path))
    elif input_path.is_dir():
        batch_convert_folder(str(input_path))
    else:
        print(f"  Error: Invalid path: {input_path}")
        sys.exit(1)


if __name__ == "__main__":
    main()
