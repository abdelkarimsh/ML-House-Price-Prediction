import logging

import pandas as pd
from sklearn.datasets import fetch_california_housing

from config import RAW_DATA_PATH, TARGET_COLUMN

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("data_loader")

def load_and_save_data():
    """Fetch California housing data and persist it as the raw training dataset."""
    data = fetch_california_housing()

    df = pd.DataFrame(data.data, columns=data.feature_names)
    df[TARGET_COLUMN] = data.target

    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_DATA_PATH, index=False)

    logger.info("Raw dataset saved to %s (%d rows, %d cols).", RAW_DATA_PATH, len(df), df.shape[1])
    return df

if __name__ == "__main__":
    load_and_save_data()
