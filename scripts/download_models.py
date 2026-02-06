#!/usr/bin/env python3
"""
Download MediaPipe Pose Landmarker models.

Downloads .task model files from Google's MediaPipe model repository.

Usage:
    python scripts/download_models.py lite
    python scripts/download_models.py full
    python scripts/download_models.py heavy
    python scripts/download_models.py all
"""

import sys
import urllib.request
from pathlib import Path

from loguru import logger

# Model URLs (MediaPipe official repository)
MODEL_URLS = {
    "lite": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    ),
    "full": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
    ),
    "heavy": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
    ),
}

MODEL_SIZES = {
    "lite": "~7 MB",
    "full": "~9 MB",
    "heavy": "~30 MB",
}

MODEL_DESCRIPTIONS = {
    "lite": "Fast, good accuracy, recommended for real-time",
    "full": "Balanced speed and accuracy",
    "heavy": "Best accuracy, recommended for offline analysis",
}


def download_model(variant: str, output_dir: Path) -> None:
    """
    Download a single model file.

    Args:
        variant: "lite", "full", or "heavy"
        output_dir: Directory to save model
    """
    if variant not in MODEL_URLS:
        logger.error(f"Unknown model variant: {variant}")
        logger.info(f"Available variants: {list(MODEL_URLS.keys())}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"pose_landmarker_{variant}.task"

    if output_path.exists():
        logger.info(f"Model already exists: {output_path}")
        logger.info("Delete it first if you want to re-download")
        return

    url = MODEL_URLS[variant]

    logger.info(f"Downloading {variant} model ({MODEL_SIZES[variant]})...")
    logger.info(f"URL: {url}")
    logger.info(f"Destination: {output_path}")

    try:
        # Download with progress
        def report_progress(block_num: int, block_size: int, total_size: int) -> None:
            downloaded = block_num * block_size
            if total_size > 0:
                percent = min(downloaded / total_size * 100, 100)
                mb_downloaded = downloaded / 1024 / 1024
                mb_total = total_size / 1024 / 1024
                print(
                    f"\rProgress: {percent:.1f}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)",
                    end="",
                )

        urllib.request.urlretrieve(url, output_path, reporthook=report_progress)
        print()  # New line after progress

        logger.info(f"Download complete: {output_path}")
        logger.info(f"Model info: {MODEL_DESCRIPTIONS[variant]}")

    except Exception as e:
        logger.error(f"Download failed: {e}")
        if output_path.exists():
            output_path.unlink()


def list_models(models_dir: Path) -> None:
    """Show available models and their status."""
    print("\nMediaPipe Pose Landmarker Models")
    print("=" * 60)

    for variant, _url in MODEL_URLS.items():
        model_path = models_dir / f"pose_landmarker_{variant}.task"
        status = "DOWNLOADED" if model_path.exists() else "NOT DOWNLOADED"

        print(f"\n{variant.upper()}:")
        print(f"  Status: {status}")
        print(f"  Size: {MODEL_SIZES[variant]}")
        print(f"  Description: {MODEL_DESCRIPTIONS[variant]}")
        if model_path.exists():
            print(f"  Path: {model_path}")


def main() -> None:
    """Main entry point."""
    models_dir = Path("models")

    if len(sys.argv) < 2:
        print("Usage: python scripts/download_models.py [lite|full|heavy|all|list]")
        print("\nExamples:")
        print("  python scripts/download_models.py lite    # Download lite model")
        print("  python scripts/download_models.py all     # Download all models")
        print("  python scripts/download_models.py list    # Show status")
        sys.exit(1)

    command = sys.argv[1].lower()

    if command == "list":
        list_models(models_dir)
    elif command == "all":
        for variant in MODEL_URLS:
            download_model(variant, models_dir)
            print()
    elif command in MODEL_URLS:
        download_model(command, models_dir)
    else:
        logger.error(f"Unknown command: {command}")
        logger.info("Use: lite, full, heavy, all, or list")
        sys.exit(1)


if __name__ == "__main__":
    main()
