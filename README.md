# Customer Churn ML Service — AI381 Project Part 1 (Group 02)

[![CI/CD — Test, Security Scan & GHCR Push](https://github.com/LUBNA-27/ai381-mlops-group02/actions/workflows/ci.yml/badge.svg)](https://github.com/LUBNA-27/ai381-mlops-group02/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![Docker & GHCR](https://img.shields.io/badge/Container-GHCR-2496ED?logo=docker&logoColor=white)
![Kubernetes Minikube](https://img.shields.io/badge/Kubernetes-Minikube-326CE5?logo=kubernetes&logoColor=white)

Production-grade machine learning inference service built for **AI381: MLOps** (**Group 02**: **Lubna**, **Rawan**, and **Jana**). The service predicts customer subscription churn (`0 = stay`, `1 = churn`) using a standardized **L2-Regularized Logistic Regression (`LogisticRegressionL2`)** model tracked in **MLflow**, protected by an automated **promotion gate**, verified with **pytest**, packaged into a hardened multi-stage **Docker** image scanned by **Trivy** and published to **GHCR**, and deployed to **Minikube** with two self-healing replicas behind a `ClusterIP` Service.

---

## Architecture Lifecycle

```mermaid
flowchart LR
    Train["1. Training<br/>train.py + MLflow (sqlite:///mlflow.db)"] -->|candidate_model.joblib| Gate["2. Promotion Gate<br/>promote.py (acc >= 0.80 & beats prod)"]
    Gate -->|Promoted| Prod["models/production_model.joblib<br/>+ models/prod_meta.json"]
    Gate -->|Rejected| Hold["Production Model Unchanged"]
    Prod -->|Lifespan Load| API["3. FastAPI Service<br/>app/main.py (/health, /predict)"]
    API -->|Verified by| Tests["4. Automated Tests<br/>pytest -v (9 tests)"]
    Tests -->|CI Pass on main| Docker["5. Docker & GHCR<br/>python:3.11-slim + Trivy -> ghcr.io"]
    Docker -->|Image Pull| K8s["6. Kubernetes (Minikube)<br/>Deployment ml-service (2 Replicas)<br/>+ ClusterIP Service (80 -> 8000)"]
```

---

## Group 02 Team Ownership

| Member | Role | GitHub | Owned Files & Responsibilities |
| :--- | :--- | :--- | :--- |
| **Lubna (Student 1)** | ML Pipeline, Tracking, Gate & API | `@LUBNA-27` | `requirements.txt`, `.gitignore`, `train.py`, `promote.py`, `app/__init__.py`, `app/schemas.py`, `app/main.py`, `tests/test_api.py`, `pytest.ini`, `models/production_model.joblib`, `models/prod_meta.json` |
| **Rawan (Student 2)** | Containerization & CI/CD Security | `@hsusql` | `Dockerfile`, `.dockerignore`, `.github/workflows/ci.yml` |
| **Jana (Student 3)** | Kubernetes GitOps & Documentation | `@jana-ashour` | `k8s/deployment.yaml`, `k8s/service.yaml`, `README.md`, `RUNBOOK.md`, `COST.md`, `PROJECT_REPORT.md` |

---

## Dataset, Model & Production Metrics

- **Dataset:** Deterministic synthetic Customer Churn dataset generated in `train.py` (`2,500` records, `seed=42`, stratified **80% train / 20% test** split).
- **Input Features (6):** `tenure_months` (`int`, `0–120`), `monthly_charges` (`float`, `>0–500`), `total_charges` (`float`, `0–60000`), `support_tickets` (`int`, `0–50`), `contract_type` (`0|1|2`), `has_autopay` (`0|1`).
- **Target:** Binary churn (`0 = "stay"`, `1 = "churn"`), returned alongside `churn_probability` and `risk_tier` (`low`, `medium`, `high`).
- **Model (`LogisticRegressionL2`):** Z-score standardization + L2-regularized logistic regression (`epochs=400`, `learning_rate=0.15`, `l2_reg=0.01`) logged to **MLflow** (`sqlite:///mlflow.db`).
- **Promoted Production Metrics (`lr-dfc733c8`):**
  - **Accuracy:** `0.9420` (94.20%)
  - **Precision:** `0.9275` | **Recall:** `0.7273` | **F1 Score:** `0.8153` | **ROC AUC:** `0.9872`

---

## One-Command Local Run & Test

Train the model with MLflow tracking, run the promotion gate, execute the `pytest` suite, and launch the FastAPI server locally:

**Linux / macOS (Bash):**
```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && python train.py && python promote.py && python -m pytest -v && uvicorn app.main:app --host 0.0.0.0 --port 8000
```

**Windows (PowerShell):**
```powershell
python -m venv .venv; .\.venv\Scripts\python.exe -m pip install -r requirements.txt; .\.venv\Scripts\python.exe train.py; .\.venv\Scripts\python.exe promote.py; .\.venv\Scripts\python.exe -m pytest -v; .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

---

## API Endpoint Examples

### 1. Health & Readiness (`GET /health`)
```bash
curl -s http://127.0.0.1:8000/health
```
Example `200 OK` response:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_version": "lr-dfc733c8",
  "model_accuracy": 0.942
}
```

### 2. Valid Churn Prediction (`POST /predict`)
```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure_months": 2,
    "monthly_charges": 115.0,
    "total_charges": 230.0,
    "support_tickets": 6,
    "contract_type": 0,
    "has_autopay": 0
  }'
```
Example `200 OK` response:
```json
{
  "churn_prediction": 1,
  "churn_label": "churn",
  "churn_probability": 0.9985,
  "risk_tier": "high",
  "model_version": "lr-dfc733c8"
}
```

### 3. Invalid Payload Validation (`422 Unprocessable Entity`)
```bash
curl -i -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"tenure_months": -5, "contract_type": 9}'
```

---

## Project Structure

```text
.
├── .github/workflows/ci.yml      # GitHub Actions CI: train, promote, pytest, Trivy scan & GHCR push
├── app/
│   ├── __init__.py               # Package version metadata
│   ├── main.py                   # FastAPI service (/health, /predict, lifespan loader)
│   └── schemas.py                # Pydantic v2 input/output schemas
├── k8s/
│   ├── deployment.yaml           # Minikube Deployment (ml-service, replicas: 2, probes, resources)
│   └── service.yaml              # ClusterIP Service (ml-service, port 80 -> 8000)
├── models/
│   ├── production_model.joblib   # Promoted production model artifact
│   └── prod_meta.json            # Promoted model metrics & version metadata
├── tests/
│   └── test_api.py               # Automated API (/health, /predict, 422) & promotion gate tests
├── train.py                      # Reproducible churn dataset + training + MLflow tracking
├── promote.py                    # Accuracy threshold & comparison promotion gate
├── pytest.ini                    # Pytest pythonpath and test discovery configuration
├── Dockerfile                    # Multi-stage python:3.11-slim image, non-root user, HEALTHCHECK
├── .dockerignore                 # Excludes dev, test, K8s, and training-only artifacts
├── requirements.txt              # Runtime, MLflow, and pytest dependencies
├── PROJECT_REPORT.md             # Study guide, practical walkthrough & 3-student video outlines
├── RUNBOOK.md                    # Minikube deployment, self-healing check, and rollback guide
└── COST.md                       # Monthly cloud vs. Minikube cost comparison & optimizations
```

---

## Documentation Guides

- **Study & Video Guide (EN + AR):** See [PROJECT_REPORT.md](./PROJECT_REPORT.md).
- **Deployment, Self-Healing & Rollback:** See [RUNBOOK.md](./RUNBOOK.md).
- **Cloud Cost Estimate & Optimization:** See [COST.md](./COST.md).
