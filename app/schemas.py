"""Pydantic v2 request and response schemas for the Churn Prediction API."""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ChurnPredictionRequest(BaseModel):
    """Validated customer profile payload for churn prediction."""

    tenure_months: int = Field(
        ...,
        ge=0,
        le=120,
        description="Number of months the customer has been subscribed (0-120).",
    )
    monthly_charges: float = Field(
        ...,
        gt=0.0,
        le=500.0,
        description="Recurring monthly charge in USD (>0 to 500).",
    )
    total_charges: float = Field(
        ...,
        ge=0.0,
        le=60000.0,
        description="Cumulative amount billed to date in USD (0-60000).",
    )
    support_tickets: int = Field(
        ...,
        ge=0,
        le=50,
        description="Number of customer support tickets opened (0-50).",
    )
    contract_type: Literal[0, 1, 2] = Field(
        ...,
        description="Contract term: 0 = month-to-month, 1 = one-year, 2 = two-year.",
    )
    has_autopay: Literal[0, 1] = Field(
        ...,
        description="Whether automatic payment is enabled: 0 = no, 1 = yes.",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "tenure_months": 3,
                "monthly_charges": 95.5,
                "total_charges": 286.5,
                "support_tickets": 5,
                "contract_type": 0,
                "has_autopay": 0,
            }
        }
    )


class ChurnPredictionResponse(BaseModel):
    """Structured prediction returned by POST /predict."""

    churn_prediction: Literal[0, 1]
    churn_label: Literal["stay", "churn"]
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    risk_tier: Literal["low", "medium", "high"]
    model_version: str


class HealthResponse(BaseModel):
    """Liveness/readiness probe payload returned by GET /health."""

    status: Literal["healthy", "degraded"]
    model_loaded: bool
    model_version: str
    model_accuracy: Optional[float] = None
