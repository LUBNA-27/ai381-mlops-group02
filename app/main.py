"""FastAPI application serving Customer Churn predictions."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, status

from app import __version__
from app.schemas import (
    ChurnPredictionRequest,
    ChurnPredictionResponse,
    HealthResponse,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "production_model.joblib"
DEFAULT_META_PATH = REPO_ROOT / "models" / "prod_meta.json"


class ModelState:
    """In-memory holder for the loaded production model and metadata."""

    model: Optional[Any] = None
    model_version: str = "unloaded"
    model_accuracy: Optional[float] = None


state = ModelState()


def load_production_artifacts() -> None:
    """Load the promoted joblib pipeline and metadata JSON into memory."""
    model_path = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    meta_path = Path(os.getenv("MODEL_META_PATH", str(DEFAULT_META_PATH)))

    if not model_path.exists():
        state.model = None
        state.model_version = "unloaded"
        state.model_accuracy = None
        return

    state.model = joblib.load(model_path)
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        state.model_version = str(meta.get("model_version", "unknown"))
        acc = meta.get("accuracy")
        state.model_accuracy = float(acc) if acc is not None else None
    else:
        state.model_version = "unknown"
        state.model_accuracy = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load production model on startup and release references on shutdown."""
    load_production_artifacts()
    yield
    state.model = None


app = FastAPI(
    title="Customer Churn ML Service",
    description="AI381 Project Part 1 - Production-Grade ML Inference Service (Group 02)",
    version=__version__,
    lifespan=lifespan,
)


@app.get("/", summary="Service metadata")
def root() -> dict[str, Any]:
    """Return high-level service metadata."""
    return {
        "service": "customer-churn-ml-service",
        "version": __version__,
        "model_loaded": state.model is not None,
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse, summary="Health and readiness check")
def health() -> HealthResponse:
    """Verify the service is alive and the production model is loaded."""
    if state.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Production model is not loaded.",
        )

    return HealthResponse(
        status="healthy",
        model_loaded=True,
        model_version=state.model_version,
        model_accuracy=state.model_accuracy,
    )


@app.post(
    "/predict",
    response_model=ChurnPredictionResponse,
    summary="Predict customer churn probability",
)
def predict(payload: ChurnPredictionRequest) -> ChurnPredictionResponse:
    """Run churn inference for a validated customer record."""
    if state.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Production model is not loaded.",
        )

    features = np.array(
        [
            [
                float(payload.tenure_months),
                float(payload.monthly_charges),
                float(payload.total_charges),
                float(payload.support_tickets),
                float(payload.contract_type),
                float(payload.has_autopay),
            ]
        ],
        dtype=float,
    )

    z = (features - state.model["mean"]) / state.model["std"]
    logit = float((z @ state.model["weights"] + state.model["bias"])[0])
    churn_prob = float(1.0 / (1.0 + np.exp(-np.clip(logit, -500.0, 500.0))))
    churn_pred = 1 if churn_prob >= 0.5 else 0

    if churn_prob >= 0.70:
        risk_tier = "high"
    elif churn_prob >= 0.40:
        risk_tier = "medium"
    else:
        risk_tier = "low"

    return ChurnPredictionResponse(
        churn_prediction=1 if churn_pred == 1 else 0,
        churn_label="churn" if churn_pred == 1 else "stay",
        churn_probability=round(churn_prob, 4),
        risk_tier=risk_tier,
        model_version=state.model_version,
    )
