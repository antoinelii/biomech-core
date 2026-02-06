from pathlib import Path


def setup_data_structure(base_path: Path = Path("../data")) -> None:
    """Create the data directory structure."""

    dirs = [
        base_path / "raw" / "squats",
        base_path / "raw" / "pogo_jumps",
        base_path / "raw" / "lunges",
        base_path / "raw" / "shrimp_squats",
        base_path / "raw" / "uncategorized",
        base_path / "processed" / "squats",
        base_path / "processed" / "pogo_jumps",
        base_path / "processed" / "lunges",
        base_path / "processed" / "shrimp_squats",
        base_path / "processed" / "uncategorized",
        base_path / "samples",
        Path("outputs") / "results",
        Path("outputs") / "plots",
        Path("outputs") / "annotated",
        Path("outputs") / "cache",
    ]

    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)

    print(f"Created {len(dirs)} directories")


if __name__ == "__main__":
    setup_data_structure()
