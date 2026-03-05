import logging

import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    PROCESSED_DIR,
    RAW_DATA_PATH,
    SPLIT_RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("preprocess")


def preprocess_data():
    """Split raw dataset into train/test partitions and persist processed CSVs."""
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Raw dataset does not exist at {RAW_DATA_PATH}")

    df = pd.read_csv(RAW_DATA_PATH)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' in raw dataset.")

    X = df.drop(TARGET_COLUMN, axis=1)
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=SPLIT_RANDOM_STATE,
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    X_train.to_csv(PROCESSED_DIR / "X_train.csv", index=False)
    X_test.to_csv(PROCESSED_DIR / "X_test.csv", index=False)
    y_train.to_csv(PROCESSED_DIR / "y_train.csv", index=False)
    y_test.to_csv(PROCESSED_DIR / "y_test.csv", index=False)

    logger.info(
        "Data processed. train_rows=%d test_rows=%d test_size=%.2f random_state=%d",
        len(X_train),
        len(X_test),
        TEST_SIZE,
        SPLIT_RANDOM_STATE,
    )


if __name__ == "__main__":
    preprocess_data()
