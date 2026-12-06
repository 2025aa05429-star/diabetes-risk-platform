
import json
from pathlib import Path
from datetime import datetime, timezone
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.modeling.predict import DiabetesPredictor


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SUMMARY_FILE = PROJECT_ROOT / "logs" / "pipeline_summary.json"
HISTORY_FILE = PROJECT_ROOT / "logs" / "pipeline_history.jsonl"
MODEL_FILE = PROJECT_ROOT / "models" / "diabetes_risk_model.joblib"


# --------------------------------------------------
# Application initialization
# --------------------------------------------------

app = FastAPI(
    title="Diabetes Risk Platform API",
    description=(
        "API for diabetes risk model predictions "
        "and DataOps pipeline monitoring."
    ),
    version="1.0.0"
)

predictor = None

try:
    predictor = DiabetesPredictor(MODEL_FILE)
except Exception as exc:
    print(f"Model loading failed: {exc}")


# --------------------------------------------------
# Request schema
# --------------------------------------------------

class PatientData(BaseModel):

    age: float = Field(ge=0, le=120)
    hypertension: int = Field(ge=0, le=1)
    heart_disease: int = Field(ge=0, le=1)
    bmi: float = Field(gt=0, le=150)
    HbA1c_level: float = Field(gt=0, le=20)
    blood_glucose_level: float = Field(gt=0, le=1000)

    gender: Literal["Female", "Male", "Other"]

    smoking_history: Literal[
        "No Info",
        "current",
        "ever",
        "former",
        "never",
        "not current"
    ]


# --------------------------------------------------
# Root endpoint
# --------------------------------------------------

@app.get("/")
def application_info():

    return {
        "application": "Diabetes Risk Platform",
        "description": "ML-based diabetes risk prediction and monitoring",
        "version": app.version,
        "framework": "FastAPI",
        "model": "Random Forest",
        "model_available": predictor is not None,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


# --------------------------------------------------
# Health endpoint
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy" if predictor is not None else "degraded",
        "model_loaded": predictor is not None,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


# --------------------------------------------------
# Pipeline status endpoint
# --------------------------------------------------

@app.get("/pipeline/status")
def pipeline_status():

    if not SUMMARY_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="Pipeline summary not found."
        )

    try:
        with open(SUMMARY_FILE, "r", encoding="utf-8") as file:
            summary = json.load(file)

        return summary

    except (OSError, json.JSONDecodeError):
        raise HTTPException(
            status_code=500,
            detail="Unable to read pipeline summary."
        )


# --------------------------------------------------
# Pipeline history endpoint
# --------------------------------------------------

@app.get("/pipeline/history")
def pipeline_history(limit: int = Query(default=10, ge=1, le=100)):

    if not HISTORY_FILE.exists():
        return {
            "total_records": 0,
            "executions": []
        }

    records = []

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

    except OSError:
        raise HTTPException(
            status_code=500,
            detail="Unable to read pipeline history."
        )

    recent_records = records[-limit:][::-1]

    return {
        "total_records": len(records),
        "returned_records": len(recent_records),
        "executions": recent_records
    }


# --------------------------------------------------
# Prediction endpoint
# --------------------------------------------------

@app.post("/predict")
def predict_diabetes(
    patient: PatientData,
    threshold: float = Query(default=0.30, gt=0, lt=1)
):

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is unavailable."
        )

    try:
        result = predictor.predict(
            patient.model_dump(),
            threshold=threshold
        )

        return result

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(exc)}"
        )
