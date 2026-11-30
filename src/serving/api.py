"""FastAPI inference service backed by the MLflow Model Registry."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Optional

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = (PROJECT_ROOT / "mlflow.db").resolve().as_posix()
DEFAULT_TRACKING_URI = f"sqlite:///{DEFAULT_DB_PATH}"
DEFAULT_MODEL_URI = "models:/MotorFailurePredictor/latest"
DEFAULT_THRESHOLD = 0.5


class SensorReadingRequest(BaseModel):
    """Input telemetry payload for a single motor observation."""

    temperature_c: float = Field(
        ...,
        ge=-50.0,
        le=250.0,
        description="Motor winding/housing temperature in degrees Celsius.",
    )
    vibration_mm_s: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="RMS motor vibration velocity in mm/s.",
    )
    current_a: float = Field(
        ...,
        ge=0.0,
        le=1000.0,
        description="Phase motor current in amperes.",
    )
    threshold: Optional[float] = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="Optional custom probability threshold for failure classification.",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "temperature_c": 74.5,
                    "vibration_mm_s": 3.2,
                    "current_a": 15.8,
                }
            ]
        }
    }


class PredictionResponse(BaseModel):
    """Output prediction payload returned by /predict."""

    model_uri: str
    failure_probability: float
    failure_prediction: int
    alert: bool
    threshold_used: float


def _extract_failure_probability(raw_prediction: Any) -> float:
    """Normalize MLflow pyfunc prediction outputs into a scalar class-1 probability.

    Args:
        raw_prediction: Output returned by pyfunc_model.predict(...).

    Returns:
        Probability of failure in [0.0, 1.0].
    """
    if isinstance(raw_prediction, pd.DataFrame):
        if "1" in raw_prediction.columns:
            val = float(raw_prediction["1"].iloc[0])
        elif 1 in raw_prediction.columns:
            val = float(raw_prediction[1].iloc[0])
        else:
            val = float(raw_prediction.iloc[0, -1])
        return float(np.clip(val, 0.0, 1.0))

    arr = np.asarray(raw_prediction, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        prob = float(arr[0, 1])
    else:
        prob = float(np.ravel(arr)[0])
    return float(np.clip(prob, 0.0, 1.0))


class ModelRegistryManager:
    """Holds the loaded MLflow pyfunc model and configuration metadata."""

    def __init__(self, tracking_uri: str, model_uri: str, default_threshold: float) -> None:
        self.tracking_uri = tracking_uri
        self.model_uri = model_uri
        self.default_threshold = default_threshold
        self.model: Optional[mlflow.pyfunc.PyFuncModel] = None
        self.last_error: Optional[str] = None

    def load(self) -> None:
        """Load the model from the configured MLflow tracking URI and model URI."""
        try:
            mlflow.set_tracking_uri(self.tracking_uri)
            self.model = mlflow.pyfunc.load_model(self.model_uri)
            self.last_error = None
        except Exception as exc:
            self.model = None
            self.last_error = str(exc)
            raise RuntimeError(
                f"Failed to load model from '{self.model_uri}' "
                f"(tracking_uri='{self.tracking_uri}'): {exc}"
            ) from exc


registry_manager = ModelRegistryManager(
    tracking_uri=os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI),
    model_uri=os.getenv("MLFLOW_MODEL_URI", DEFAULT_MODEL_URI),
    default_threshold=float(os.getenv("FAILURE_THRESHOLD", str(DEFAULT_THRESHOLD))),
)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Load the MLflow model once when the FastAPI application starts."""
    registry_manager.load()
    yield


app = FastAPI(
    title="maint-ops Motor Failure Prediction API",
    version="1.0.0",
    description="Serves real-time motor failure probability from the MLflow Model Registry.",
    lifespan=lifespan,
)


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Return service health and model registry status."""
    return {
        "status": "ok" if registry_manager.model is not None else "degraded",
        "model_loaded": registry_manager.model is not None,
        "model_uri": registry_manager.model_uri,
        "tracking_uri": registry_manager.tracking_uri,
        "last_error": registry_manager.last_error,
    }


@app.post("/reload-model")
def reload_model() -> Dict[str, Any]:
    """Reload the latest registered model version from MLflow without restarting uvicorn."""
    try:
        registry_manager.load()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "status": "reloaded",
        "model_uri": registry_manager.model_uri,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_failure(payload: SensorReadingRequest) -> PredictionResponse:
    """Predict motor failure probability from sensor telemetry."""
    if registry_manager.model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model not loaded: {registry_manager.last_error or 'unknown error'}",
        )

    features_df = pd.DataFrame(
        [
            {
                "temperature_c": payload.temperature_c,
                "vibration_mm_s": payload.vibration_mm_s,
                "current_a": payload.current_a,
            }
        ],
        dtype=np.float64,
    )

    try:
        raw_pred = registry_manager.model.predict(features_df)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

    prob = _extract_failure_probability(raw_pred)
    active_threshold = (
        payload.threshold if payload.threshold is not None else registry_manager.default_threshold
    )
    pred_label = int(prob >= active_threshold)

    return PredictionResponse(
        model_uri=registry_manager.model_uri,
        failure_probability=round(prob, 6),
        failure_prediction=pred_label,
        alert=bool(pred_label == 1),
        threshold_used=active_threshold,
    )