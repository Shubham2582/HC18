# configs/config.py
from pathlib import Path

# Base project directory
PROJECT_ROOT = Path(__file__).parent.parent.absolute()

# Data directories - adjust these to your actual paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"

# Image directories - update these to match where your files are actually located
TRAINING_IMAGES_DIR = RAW_DATA_DIR / "training/images"
TRAINING_MASKS_DIR = RAW_DATA_DIR / "training/masks"
TESTING_IMAGES_DIR = RAW_DATA_DIR / "testing/images"

# CSV files
TRAINING_CSV = RAW_DATA_DIR / "csv/training_set_pixel_size_and_HC.csv"
TESTING_CSV = RAW_DATA_DIR / "csv/test_set_pixel_size.csv"

# Output directories
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Other directories
PREPROCESSED_DATA_DIR = DATA_DIR / "preprocessed"

# Phase-specific parameters
PHASE_CONFIGS = {
    1: {  # Low resolution
        "resolution": (256, 192),
        "batch_size": 8,
        "grad_accumulation": 1,
        "epochs": 50,
        "features": 32,
        "depth": 5
    },
    2: {  # Medium resolution
        "resolution": (320, 240),
        "batch_size": 6,
        "grad_accumulation": 2,
        "epochs": 30,
        "features": 32,
        "depth": 5
    },
    3: {  # High resolution
        "resolution": (384, 288),
        "batch_size": 4,
        "grad_accumulation": 4,
        "epochs": 20,
        "features": 32,
        "depth": 4
    }
}
# Training parameters
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
MIXED_PRECISION = True