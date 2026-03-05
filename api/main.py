from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import mlflow.pyfunc
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException

# Configure basic structured logging for startup and inference errors.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("house-price-api")

app = FastAPI(title="House Price Prediction API")

# Shared process state, initialized during startup.
model: Any | None = None
required_features: list[str] = []


def _load_feature_list(model_uri: str) -> list[str]:
    """Load required features from FEATURES_PATH or model artifact features.json."""
    explicit_features_path = os.getenv("FEATURES_PATH")

    try:
        if explicit_features_path:
            # Explicit local/absolute path has highest priority.
            features_path = Path(explicit_features_path)
        else:
            # Resolve artifact from MODEL_URI for local or remote MLflow backends.
            artifact_uri = f"{model_uri.rstrip('/')}/features.json"
            from mlflow.artifacts import download_artifacts

            downloaded = download_artifacts(artifact_uri=artifact_uri)
            features_path = Path(downloaded)

        logger.info("Loading feature schema from: %s", features_path)
        raw = json.loads(features_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Failed to load features.json: {exc}") from exc

    if not isinstance(raw, list) or not raw or not all(isinstance(x, str) and x for x in raw):
        raise RuntimeError("Invalid features.json format. Expected non-empty list[str].")

    if len(set(raw)) != len(raw):
        raise RuntimeError("Duplicate feature names detected in features.json.")

    return raw


def _extract_payload_features(payload: dict[str, Any]) -> dict[str, float]:
    """Accept either flat payload or nested {'features': {...}} payload."""
    if "features" in payload:
        if set(payload.keys()) != {"features"}:
            raise HTTPException(
                status_code=422,
                detail="When 'features' is provided, no other top-level keys are allowed.",
            )
        if not isinstance(payload["features"], dict):
            raise HTTPException(status_code=422, detail="'features' must be a JSON object.")
        candidate = payload["features"]
    else:
        candidate = payload

    if not isinstance(candidate, dict):
        raise HTTPException(status_code=422, detail="Request body must be a JSON object.")

    converted: dict[str, float] = {}
    for key, value in candidate.items():
        try:
            converted[key] = float(value)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Feature '{key}' must be numeric.") from exc
    return converted


@app.on_event("startup")
def startup_event() -> None:
    """Load model and feature schema once when the API process starts."""
    global model, required_features

    model_uri = os.getenv("MODEL_URI")
    if not model_uri:
        message = "MODEL_URI environment variable is required but was not set."
        logger.error(message)
        raise RuntimeError(message)

    try:
        logger.info("Loading model from MODEL_URI=%s", model_uri)
        model = mlflow.pyfunc.load_model(model_uri)
        required_features = _load_feature_list(model_uri)
        logger.info("Startup completed. Loaded model with %d required features.", len(required_features))
    except Exception as exc:
        logger.exception("Application startup failed while loading model/features.")
        raise RuntimeError(f"Failed to initialize application: {exc}") from exc


@app.get("/")
def home() -> dict[str, str]:
    return {"message": "API running"}


@app.post("/predict")
def predict(payload: dict[str, Any]) -> dict[str, float]:
    """Validate exact feature set, enforce feature order, and return scalar prediction."""
    if model is None or not required_features:
        raise HTTPException(status_code=503, detail="Model is not initialized.")

    incoming = _extract_payload_features(payload)
    incoming_keys = set(incoming.keys())
    expected_keys = set(required_features)

    missing = [name for name in required_features if name not in incoming_keys]
    extra = sorted(incoming_keys - expected_keys)

    if missing or extra:
        detail: dict[str, Any] = {"error": "Invalid feature payload."}
        if missing:
            detail["missing_features"] = missing
        if extra:
            detail["extra_features"] = extra
        detail["expected_features"] = required_features
        raise HTTPException(status_code=422, detail=detail)

    # Force exact model feature order from schema regardless of request ordering.
    ordered_row = {name: incoming[name] for name in required_features}
    input_df = pd.DataFrame([ordered_row], columns=required_features)

    try:
        pred = model.predict(input_df)
        prediction_value = float(pred[0])
    except Exception as exc:
        logger.exception("Prediction failed.")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    return {"prediction": prediction_value}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
