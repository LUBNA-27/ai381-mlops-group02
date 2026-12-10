"""Automated tests for the FastAPI Churn Service and model promotion gate."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from app.main import app
from promote import evaluate_and_promote
from train import train_model


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Provide a FastAPI TestClient that executes the lifespan context."""
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint_returns_200(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["model_version"] != "unloaded"
    assert body["model_accuracy"] is not None
    assert body["model_accuracy"] >= 0.80


def test_predict_valid_high_risk_customer(client: TestClient) -> None:
    payload = {
        "tenure_months": 2,
        "monthly_charges": 115.0,
        "total_charges": 230.0,
        "support_tickets": 6,
        "contract_type": 0,
        "has_autopay": 0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["churn_prediction"] in (0, 1)
    assert body["churn_label"] in ("stay", "churn")
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_tier"] in ("low", "medium", "high")
    assert body["churn_prediction"] == 1
    assert body["churn_label"] == "churn"


def test_predict_valid_low_risk_customer_lower_probability(client: TestClient) -> None:
    high_risk = {
        "tenure_months": 2,
        "monthly_charges": 115.0,
        "total_charges": 230.0,
        "support_tickets": 6,
        "contract_type": 0,
        "has_autopay": 0,
    }
    low_risk = {
        "tenure_months": 60,
        "monthly_charges": 35.0,
        "total_charges": 2100.0,
        "support_tickets": 0,
        "contract_type": 2,
        "has_autopay": 1,
    }
    high_resp = client.post("/predict", json=high_risk)
    low_resp = client.post("/predict", json=low_risk)
    assert high_resp.status_code == 200
    assert low_resp.status_code == 200
    assert low_resp.json()["churn_probability"] < high_resp.json()["churn_probability"]
    assert low_resp.json()["churn_prediction"] == 0
    assert low_resp.json()["churn_label"] == "stay"


@pytest.mark.parametrize(
    "bad_payload",
    [
        # Missing required fields
        {"tenure_months": 12},
        # Negative tenure violates ge=0
        {
            "tenure_months": -5,
            "monthly_charges": 50.0,
            "total_charges": 200.0,
            "support_tickets": 1,
            "contract_type": 0,
            "has_autopay": 1,
        },
        # Invalid contract_type (only 0, 1, 2 allowed)
        {
            "tenure_months": 12,
            "monthly_charges": 50.0,
            "total_charges": 600.0,
            "support_tickets": 1,
            "contract_type": 5,
            "has_autopay": 1,
        },
        # Zero monthly_charges violates gt=0
        {
            "tenure_months": 12,
            "monthly_charges": 0.0,
            "total_charges": 0.0,
            "support_tickets": 1,
            "contract_type": 1,
            "has_autopay": 1,
        },
        # Wrong data type
        {
            "tenure_months": "twelve",
            "monthly_charges": 50.0,
            "total_charges": 600.0,
            "support_tickets": 1,
            "contract_type": 1,
            "has_autopay": 1,
        },
    ],
)
def test_predict_invalid_input_returns_422(client: TestClient, bad_payload: dict) -> None:
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_promotion_gate_promotes_and_rejects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = (tmp_path / "mlflow.db").resolve().as_posix()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{db_path}")

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    cand_model = models_dir / "candidate_model.joblib"
    cand_meta = models_dir / "candidate_meta.json"
    prod_model = models_dir / "production_model.joblib"
    prod_meta = models_dir / "prod_meta.json"

    # Train a solid baseline model -> initial promotion succeeds
    train_model(
        n_samples=600,
        epochs=300,
        learning_rate=0.15,
        output_dir=str(models_dir),
    )
    first_result = evaluate_and_promote(
        candidate_model_path=cand_model,
        candidate_meta_path=cand_meta,
        prod_model_path=prod_model,
        prod_meta_path=prod_meta,
        min_accuracy=0.80,
    )
    assert first_result["promoted"] is True
    assert prod_model.exists()
    assert prod_meta.exists()

    # Weak candidate below min_accuracy threshold -> rejected
    cand_meta.write_text(json.dumps({"accuracy": 0.62, "model_version": "weak"}), encoding="utf-8")
    low_acc_result = evaluate_and_promote(
        candidate_model_path=cand_model,
        candidate_meta_path=cand_meta,
        prod_model_path=prod_model,
        prod_meta_path=prod_meta,
        min_accuracy=0.80,
    )
    assert low_acc_result["promoted"] is False

    # Equal accuracy candidate (no improvement) -> rejected
    current_acc = json.loads(prod_meta.read_text(encoding="utf-8"))["accuracy"]
    cand_meta.write_text(
        json.dumps({"accuracy": current_acc, "model_version": "tie"}), encoding="utf-8"
    )
    tie_result = evaluate_and_promote(
        candidate_model_path=cand_model,
        candidate_meta_path=cand_meta,
        prod_model_path=prod_model,
        prod_meta_path=prod_meta,
        min_accuracy=0.80,
    )
    assert tie_result["promoted"] is False

    # Strictly better candidate -> promoted
    better_acc = round(min(0.9999, current_acc + 0.02), 4)
    joblib.dump(joblib.load(cand_model), cand_model)
    cand_meta.write_text(
        json.dumps({"accuracy": better_acc, "model_version": "better"}), encoding="utf-8"
    )
    better_result = evaluate_and_promote(
        candidate_model_path=cand_model,
        candidate_meta_path=cand_meta,
        prod_model_path=prod_model,
        prod_meta_path=prod_meta,
        min_accuracy=0.80,
    )
    assert better_result["promoted"] is True
    assert json.loads(prod_meta.read_text(encoding="utf-8"))["accuracy"] == better_acc
