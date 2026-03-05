# ML House Price Prediction

End-to-end Machine Learning system for predicting California house prices.

This project demonstrates a full ML workflow including:

- Data ingestion and preprocessing
- Model training with scikit-learn
- Experiment tracking with MLflow
- Model artifact management
- FastAPI inference service
- Dockerized deployment

Dataset: **California Housing Dataset**

---

# Architecture

```
Raw Data
   ↓
Preprocessing
   ↓
Training Pipeline
   ↓
MLflow Tracking
   ↓
Model Artifacts (model + features.json)
   ↓
FastAPI Inference API
```

---

# Project Structure

```
ml-house-price/
│
├── api/
│   └── main.py              # FastAPI inference service
│
├── src/
│   ├── data_loader.py       # download and save raw dataset
│   ├── preprocess.py        # data cleaning + train/test split
│   ├── pipeline.py          # scikit-learn model pipeline
│   └── train.py             # training + MLflow logging
│
├── data/
│   ├── raw/
│   └── processed/
│
├── Dockerfile
├── requirements.txt
└── README.md
```

---

# Setup

Create a virtual environment and install dependencies.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

# Training Pipeline

Run the pipeline step by step:

```bash
python src/data_loader.py
python src/preprocess.py
python src/train.py
```

During training the system logs the following to **MLflow**:

- model hyperparameters
- evaluation metrics (RMSE, R²)
- trained model artifact
- `features.json` schema used for inference
- SHA256 hash of the raw dataset (for reproducibility)

---

# Running the Inference API

Before starting the API, configure environment variables.

```bash
set MODEL_URI=<your_mlflow_model_uri_or_local_path>
set FEATURES_PATH=<optional_path_to_features.json>
```

Then start the server:

```bash
python api/main.py
```

The API will start on:

```
http://localhost:8000
```

---

# Prediction Endpoint

### POST `/predict`

The endpoint accepts **two payload formats**.

### 1️⃣ Flat Payload

```json
{
  "MedInc": 8.3252,
  "HouseAge": 41.0,
  "AveRooms": 6.984127,
  "AveBedrms": 1.023810,
  "Population": 322.0,
  "AveOccup": 2.555556,
  "Latitude": 37.88,
  "Longitude": -122.23
}
```

---

### 2️⃣ Nested Payload

```json
{
  "features": {
    "MedInc": 8.3252,
    "HouseAge": 41.0,
    "AveRooms": 6.984127,
    "AveBedrms": 1.023810,
    "Population": 322.0,
    "AveOccup": 2.555556,
    "Latitude": 37.88,
    "Longitude": -122.23
  }
}
```

---

# Response

```json
{
  "prediction": 4.12345
}
```

---

# Input Validation

The API performs strict validation:

- ensures all required features are present
- rejects unknown features
- enforces the correct feature order
- returns clear error messages if validation fails

---

# Docker Deployment

Build the Docker image:

```bash
docker build -t house-price-api .
```

Run the container:

```bash
docker run -p 8000:8000 \
-e MODEL_URI=<model_uri> \
house-price-api
```

---

# Tech Stack

- Python
- scikit-learn
- MLflow
- FastAPI
- Docker
- Pandas
- Uvicorn

---

# Future Improvements

Possible extensions for production use:

- CI/CD pipeline
- Model monitoring
- Batch inference endpoint
- Feature store integration
- Kubernetes deployment

---
