"""
FastAPI serving layer. Loads the trained pipeline once at startup (not per
request — reloading a model from disk on every call is a common, easy
performance mistake), serves predictions, and logs every request and
response to disk.

That logging is not incidental — it's the entire data source the monitoring
system in monitoring/ depends on. A model with no request logging cannot be
monitored after deployment, no matter how good the model itself is.
"""

import csv
import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.features import ALL_FEATURES

MODELS_DIR = Path("models")
LOG_DIR = Path("monitoring_logs")
LOG_DIR.mkdir(exist_ok=True)
PREDICTION_LOG_PATH = LOG_DIR / "predictions_log.csv"

_pipeline = None
_metadata = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline, _metadata
    _pipeline = joblib.load(MODELS_DIR / "churn_model.joblib")
    with open(MODELS_DIR / "model_metadata.json") as f:
        _metadata = json.load(f)
    yield  # app runs here; nothing to clean up on shutdown


app = FastAPI(title="Churn Prediction API", version="1.0", lifespan=lifespan)


class CustomerFeatures(BaseModel):
    tenure_months: float = Field(..., ge=0, le=100)
    contract_type: str = Field(..., pattern="^(month_to_month|one_year|two_year)$")
    monthly_charges: float = Field(..., ge=0)
    total_charges: float = Field(..., ge=0)
    num_support_tickets: int = Field(..., ge=0)
    has_addon: int = Field(..., ge=0, le=1)
    avg_usage_hours: float = Field(..., ge=0)
    payment_delay_days: float = Field(..., ge=0)
    # Metadata, not used by the model — passed through purely so the
    # simulated production traffic in scripts/ can be joined back up with
    # delayed ground-truth labels later. A real deployment would more
    # commonly use an internal customer ID already present in the request.
    customer_id: str | None = None
    day: int | None = None


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: int
    decision_threshold: float
    model_version: str


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _pipeline is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures):
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    row = customer.model_dump()
    X = pd.DataFrame([{k: row[k] for k in ALL_FEATURES}])

    probability = float(_pipeline.predict_proba(X)[0, 1])
    threshold = _metadata["decision_threshold"]
    prediction = int(probability >= threshold)

    _log_prediction(row, probability, prediction)

    return PredictionResponse(
        churn_probability=probability,
        churn_prediction=prediction,
        decision_threshold=threshold,
        model_version=_metadata["model_type"],
    )


def _log_prediction(row: dict, probability: float, prediction: int) -> None:
    log_row = {
        **row,
        "predicted_probability": probability,
        "predicted_label": prediction,
        "logged_at": datetime.now(timezone.utc).isoformat(),
    }
    is_new_file = not PREDICTION_LOG_PATH.exists()
    with open(PREDICTION_LOG_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log_row.keys()))
        if is_new_file:
            writer.writeheader()
        writer.writerow(log_row)
