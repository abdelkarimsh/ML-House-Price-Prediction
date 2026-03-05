from pathlib import Path

# Project-wide paths.
RAW_DATA_PATH = Path("data/raw/california_housing.csv")
PROCESSED_DIR = Path("data/processed")
ARTIFACT_DIR = Path("artifacts")
FEATURES_ARTIFACT_PATH = ARTIFACT_DIR / "features.json"

# Dataset schema.
TARGET_COLUMN = "target"

# Reproducibility and split settings.
TEST_SIZE = 0.2
SPLIT_RANDOM_STATE = 42
MODEL_RANDOM_STATE = 42

# Experiment tracking.
EXPERIMENT_NAME = "California_Housing_Project"
