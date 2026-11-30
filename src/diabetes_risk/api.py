"""Optional FastAPI inference service for a locally trained model."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from diabetes_risk.data import FEATURE_COLUMNS

MODEL_PATH = Path(os.getenv("DIABETES_MODEL_PATH", "models/diabetes_risk_pipeline.joblib"))
DECISION_THRESHOLD = float(os.getenv("DIABETES_DECISION_THRESHOLD", "0.5"))

app = FastAPI(
    title="Diabetes Risk Research API",
    description=(
        "Research-only classification endpoint. Outputs are not a diagnosis "
        "and must not be used as a substitute for clinical assessment."
    ),
    version="0.2.0",
)


class PatientMeasurements(BaseModel):
    """Validated numeric features expected by the research model."""

    model_config = ConfigDict(extra="forbid")

    Pregnancies: Annotated[int, Field(ge=0, le=30)]
    Glucose: Annotated[float, Field(gt=0, le=500)]
    BloodPressure: Annotated[float, Field(gt=0, le=300)]
    SkinThickness: Annotated[float, Field(gt=0, le=150)]
    Insulin: Annotated[float, Field(gt=0, le=3000)]
    BMI: Annotated[float, Field(gt=0, le=100)]
    DiabetesPedigreeFunction: Annotated[float, Field(ge=0, le=10)]
    Age: Annotated[int, Field(ge=18, le=120)]


@lru_cache(maxsize=1)
def load_model():
    """Load the trained pipeline once per process."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Train it before starting inference."
        )
    return joblib.load(MODEL_PATH)


@app.get("/health", tags=["operations"])
def health() -> dict:
    """Return service and model readiness."""
    return {"status": "ok", "model_ready": MODEL_PATH.is_file()}


@app.post("/predict", tags=["inference"])
def predict(measurements: PatientMeasurements) -> dict:
    """Return a model score and research classification."""
    try:
        model = load_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    payload = measurements.model_dump()
    row = pd.DataFrame([{column: payload[column] for column in FEATURE_COLUMNS}])
    score = float(model.predict_proba(row)[0, 1])
    return {
        "estimated_positive_class_probability": round(score, 6),
        "research_classification": int(score >= DECISION_THRESHOLD),
        "decision_threshold": DECISION_THRESHOLD,
        "disclaimer": "Research only; this output is not a medical diagnosis.",
    }
