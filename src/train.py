from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import r2_score, root_mean_squared_error

from config import (
    EXPERIMENT_NAME,
    FEATURES_ARTIFACT_PATH,
    MODEL_RANDOM_STATE,
    RAW_DATA_PATH,
    SPLIT_RANDOM_STATE,
    TEST_SIZE,
)
from pipeline import create_pipeline

X_TRAIN_PATH = Path("data/processed/X_train.csv")
Y_TRAIN_PATH = Path("data/processed/y_train.csv")
X_TEST_PATH = Path("data/processed/X_test.csv")
Y_TEST_PATH = Path("data/processed/y_test.csv")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("train")


def _sha256_file(path: Path) -> str:
    """Compute a stable SHA256 digest for dataset version tracking."""
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {path}")

    hasher = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _save_features_artifact(feature_names: list[str], output_path: Path) -> None:
    """Persist ordered feature list used for training/inference schema validation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(feature_names, indent=2), encoding="utf-8")


def train_model() -> None:
    logger.info("Loading processed datasets.")
    required_files = [X_TRAIN_PATH, Y_TRAIN_PATH, X_TEST_PATH, Y_TEST_PATH, RAW_DATA_PATH]
    missing_files = [str(path) for path in required_files if not path.exists()]
    if missing_files:
        raise FileNotFoundError(f"Missing required dataset files: {missing_files}")

    X_train = pd.read_csv(X_TRAIN_PATH)
    y_train = pd.read_csv(Y_TRAIN_PATH).values.flatten()
    X_test = pd.read_csv(X_TEST_PATH)
    y_test = pd.read_csv(Y_TEST_PATH).values.flatten()

    logger.info("Creating training pipeline.")
    pipeline = create_pipeline()

    # Enforce model RNG for reproducibility, even if pipeline defaults change later.
    if hasattr(pipeline, "named_steps") and "model" in pipeline.named_steps:
        estimator = pipeline.named_steps["model"]
        if hasattr(estimator, "set_params"):
            estimator.set_params(random_state=MODEL_RANDOM_STATE)

    feature_columns = list(X_train.columns)
    _save_features_artifact(feature_columns, FEATURES_ARTIFACT_PATH)

    raw_data_sha256 = _sha256_file(RAW_DATA_PATH)

    # Extract model hyperparameters from pipeline so logged values match trained model.
    params = pipeline.get_params()
    n_estimators = params.get("model__n_estimators")
    max_depth = params.get("model__max_depth")
    model_random_state = params.get("model__random_state")

    mlflow.set_experiment(EXPERIMENT_NAME)

    logger.info("Starting MLflow run.")
    with mlflow.start_run():
        model_step = pipeline.named_steps.get("model")
        mlflow.log_params(
            {
                "model_type": model_step.__class__.__name__,
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "model_random_state": model_random_state,
                "split_random_state": SPLIT_RANDOM_STATE,
                "test_size": TEST_SIZE,
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "num_features": len(feature_columns),
                "feature_schema_artifact": str(FEATURES_ARTIFACT_PATH),
            }
        )
        mlflow.set_tag("raw_data_sha256", raw_data_sha256)
        mlflow.set_tag("raw_data_path", str(RAW_DATA_PATH))

        logger.info("Fitting model.")
        pipeline.fit(X_train, y_train)

        logger.info("Evaluating model.")
        predictions = pipeline.predict(X_test)
        rmse = root_mean_squared_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2_score", r2)

        mlflow.log_artifact(str(FEATURES_ARTIFACT_PATH), artifact_path="artifacts")
        mlflow.sklearn.log_model(pipeline, "model")

        logger.info("Training completed | RMSE=%.6f | R2=%.6f", rmse, r2)


if __name__ == "__main__":
    train_model()
