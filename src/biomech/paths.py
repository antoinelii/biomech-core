from pathlib import Path

SRC_DIR = Path(__file__).parent.parent
PROJECT_ROOT = SRC_DIR.parent
OUTPUT_DIR = PROJECT_ROOT / "output"
LOGS_DIR = OUTPUT_DIR / "logs"

# Data related paths
DATA_DIR = PROJECT_ROOT.parent / "data"  # custom location
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLES_DIR = DATA_DIR / "samples"
EXTERNAL_DATA_DIR = DATA_DIR / "external_data"

# Model related paths
MODELS_DIR = PROJECT_ROOT / "models"
