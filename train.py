"""Training script for the Customer Churn Classifier with MLflow tracking."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple

import joblib
import mlflow
import numpy as np

FEATURE_NAMES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_tickets",
    "contract_type",
    "has_autopay",
]


def generate_churn_dataset(
    n_samples: int = 2500, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a reproducible, realistic synthetic customer churn dataset."""
    rng = np.random.default_rng(seed)

    tenure_months = rng.integers(1, 73, size=n_samples)
    contract_type = rng.choice([0, 1, 2], size=n_samples, p=[0.50, 0.28, 0.22])
    has_autopay = rng.choice([0, 1], size=n_samples, p=[0.42, 0.58])
    monthly_charges = np.round(rng.uniform(20.0, 130.0, size=n_samples), 2)
    total_charges = np.round(
        np.maximum(
            0.0,
            tenure_months * monthly_charges + rng.normal(0.0, 40.0, size=n_samples),
        ),
        2,
    )
    support_tickets = rng.poisson(lam=1.8, size=n_samples)
    support_tickets = np.clip(support_tickets, 0, 12)

    # Underlying logistic churn signal:
    # Higher charges, more support tickets, month-to-month contract (0),
    # low tenure, and no autopay increase churn probability.
    logit = (
        -0.45
        - 0.055 * tenure_months
        + 0.032 * (monthly_charges - 60.0)
        + 0.72 * support_tickets
        - 1.35 * contract_type
        - 0.85 * has_autopay
        + rng.normal(0.0, 0.45, size=n_samples)
    )
    probs = 1.0 / (1.0 + np.exp(-logit))
    y = (probs >= 0.50).astype(int)

    X = np.column_stack(
        [
            tenure_months,
            monthly_charges,
            total_charges,
            support_tickets,
            contract_type,
            has_autopay,
        ]
    ).astype(float)
    return X, y


def stratified_train_test_split(
    X: np.ndarray, y: np.ndarray, test_size: float = 0.2, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split arrays into stratified train and test sets using a deterministic RNG."""
    rng = np.random.default_rng(seed)
    train_idx = []
    test_idx = []
    for cls in (0, 1):
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)
        n_test = max(1, int(round(len(cls_idx) * test_size)))
        test_idx.append(cls_idx[:n_test])
        train_idx.append(cls_idx[n_test:])

    train_indices = np.concatenate(train_idx)
    test_indices = np.concatenate(test_idx)
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


def fit_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 400,
    learning_rate: float = 0.15,
    l2_reg: float = 0.01,
) -> dict:
    """Fit feature standardization and L2-regularized logistic regression via batch GD."""
    mean = X_train.mean(axis=0)
    std = np.where(X_train.std(axis=0) > 1e-8, X_train.std(axis=0), 1.0)
    X_scaled = (X_train - mean) / std

    n_samples, n_features = X_scaled.shape
    weights = np.zeros(n_features, dtype=float)
    bias = 0.0

    for _ in range(epochs):
        logits = np.clip(X_scaled @ weights + bias, -500.0, 500.0)
        preds = 1.0 / (1.0 + np.exp(-logits))
        errors = preds - y_train

        grad_w = (X_scaled.T @ errors) / n_samples + l2_reg * weights
        grad_b = float(np.mean(errors))

        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b

    return {
        "model_type": "LogisticRegressionL2",
        "features": FEATURE_NAMES,
        "mean": mean,
        "std": std,
        "weights": weights,
        "bias": float(bias),
    }


def predict_proba_artifact(artifact: dict, X: np.ndarray) -> np.ndarray:
    """Return positive-class probabilities for an input feature matrix."""
    X_scaled = (X - artifact["mean"]) / artifact["std"]
    logits = np.clip(X_scaled @ artifact["weights"] + artifact["bias"], -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-logits))


def compute_classification_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """Compute accuracy, precision, recall, F1, and rank-based ROC AUC."""
    y_pred = (y_prob >= threshold).astype(int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    accuracy = float(np.mean(y_true == y_pred))
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    pos_probs = y_prob[y_true == 1]
    neg_probs = y_prob[y_true == 0]
    if len(pos_probs) > 0 and len(neg_probs) > 0:
        diff = pos_probs[:, None] - neg_probs[None, :]
        roc_auc = float(np.mean((diff > 0) + 0.5 * (diff == 0)))
    else:
        roc_auc = 0.5

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
    }


def train_model(
    n_samples: int = 2500,
    seed: int = 42,
    epochs: int = 400,
    learning_rate: float = 0.15,
    l2_reg: float = 0.01,
    test_size: float = 0.2,
    experiment_name: str = "customer-churn-classifier",
    output_dir: str = "models",
) -> dict:
    """Train candidate churn model, log to MLflow, and export candidate artifacts."""
    X, y = generate_churn_dataset(n_samples=n_samples, seed=seed)
    X_train, X_test, y_train, y_test = stratified_train_test_split(
        X, y, test_size=test_size, seed=seed
    )

    default_db_path = Path("mlflow.db").resolve().as_posix()
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{default_db_path}")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    candidate_model_path = out_path / "candidate_model.joblib"
    candidate_meta_path = out_path / "candidate_meta.json"

    with mlflow.start_run(run_name=f"logreg-ep{epochs}-lr{learning_rate}") as run:
        artifact = fit_logistic_regression(
            X_train=X_train,
            y_train=y_train,
            epochs=epochs,
            learning_rate=learning_rate,
            l2_reg=l2_reg,
        )
        y_prob = predict_proba_artifact(artifact, X_test)
        metrics = compute_classification_metrics(y_test, y_prob)

        params = {
            "n_samples": n_samples,
            "seed": seed,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "l2_reg": l2_reg,
            "test_size": test_size,
        }

        metadata = {
            "run_id": run.info.run_id,
            "experiment_name": experiment_name,
            "model_type": "LogisticRegressionL2",
            "model_version": f"lr-{run.info.run_id[:8]}",
            **metrics,
            "features": FEATURE_NAMES,
            "params": params,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        }

        joblib.dump(artifact, candidate_model_path)
        candidate_meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(candidate_model_path))
        mlflow.log_artifact(str(candidate_meta_path))

    print(
        f"Training complete | run_id={metadata['run_id']} | "
        f"accuracy={metadata['accuracy']:.4f} | f1={metadata['f1_score']:.4f} | "
        f"roc_auc={metadata['roc_auc']:.4f}"
    )
    print(f"Saved candidate model: {candidate_model_path}")
    print(f"Saved candidate metadata: {candidate_meta_path}")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Customer Churn ML candidate.")
    parser.add_argument("--n-samples", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=0.15)
    parser.add_argument("--l2-reg", type=float, default=0.01)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--experiment-name", type=str, default="customer-churn-classifier")
    parser.add_argument("--output-dir", type=str, default="models")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_model(
        n_samples=args.n_samples,
        seed=args.seed,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        l2_reg=args.l2_reg,
        test_size=args.test_size,
        experiment_name=args.experiment_name,
        output_dir=args.output_dir,
    )
