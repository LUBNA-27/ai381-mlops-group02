# AI381 Project Part 1: Study & Video Guide — Customer Churn ML Service (Group 02)

This guide explains the exact code, dataset, model, metrics, and practical commands in **`LUBNA-27/ai381-mlops-group02`** so **Lubna**, **Rawan**, and **Jana** can run every step live and present confidently in their 6–8 minute solo videos.

---

## 1. Team Ownership (Group 02)

| Member | Role | GitHub Account | Owned Files & Responsibilities |
| :--- | :--- | :--- | :--- |
| **Lubna (Student 1)** | ML Training, Promotion Gate, FastAPI & Tests | `@LUBNA-27` | `train.py`, `promote.py`, `app/__init__.py`, `app/schemas.py`, `app/main.py`, `tests/test_api.py`, `pytest.ini`, `requirements.txt`, `.gitignore`, `models/production_model.joblib`, `models/prod_meta.json` |
| **Rawan (Student 2)** | Containerization & CI/CD Security | `@hsusql` | `Dockerfile`, `.dockerignore`, `.github/workflows/ci.yml` |
| **Jana (Student 3)** | Kubernetes (Minikube) & Documentation | `@jana-ashour` | `k8s/deployment.yaml`, `k8s/service.yaml`, `README.md`, `RUNBOOK.md`, `COST.md`, `PROJECT_REPORT.md` |

---

## 2. Exact Dataset, Features, Model & Metrics (From Code)

### Dataset (`train.py` -> `generate_churn_dataset`)
- **Type:** Deterministic synthetic **Customer Churn** dataset (`n_samples=2500`, `seed=42`).
- **Split:** Stratified **80% train (`2,000` rows) / 20% test (`500` rows)** via `stratified_train_test_split`.
- **Signal:** Higher `monthly_charges`, more `support_tickets`, month-to-month contracts (`0`), shorter `tenure_months`, and no auto-pay (`0`) increase churn probability via a logistic signal with Gaussian noise ($\sigma = 0.45$).

### Input Features (6 Features — `FEATURE_NAMES` & `ChurnPredictionRequest`)
| Feature | Type | Validation Bounds (`app/schemas.py`) | Description |
| :--- | :--- | :--- | :--- |
| `tenure_months` | `int` | `0 <= x <= 120` | Months subscribed |
| `monthly_charges` | `float` | `0.0 < x <= 500.0` | Recurring monthly bill (USD) |
| `total_charges` | `float` | `0.0 <= x <= 60000.0` | Total cumulative billed amount (USD) |
| `support_tickets` | `int` | `0 <= x <= 50` | Number of opened support tickets |
| `contract_type` | `Literal[0, 1, 2]` | `0`, `1`, or `2` | `0` = month-to-month, `1` = one-year, `2` = two-year |
| `has_autopay` | `Literal[0, 1]` | `0` or `1` | `0` = manual payment, `1` = auto-pay enabled |

### Target Variable & API Outputs (`ChurnPredictionResponse`)
- **Training Target (`y`):** `0` (`"stay"`) or `1` (`"churn"`), assigned at `probs >= 0.50`.
- **API Output Fields:** `churn_prediction` (`0` or `1`), `churn_label` (`"stay"` or `"churn"`), `churn_probability` (`0.0`–`1.0`), `risk_tier` (`"high"` if $\ge 0.70$, `"medium"` if $\ge 0.40$, else `"low"`), and `model_version` (`"lr-dfc733c8"`).

### ML Model, MLflow Tracking & Promotion Gate
- **Algorithm (`LogisticRegressionL2`):** Z-score standardization (`mean`, `std` fit on training split) + **L2-Regularized Logistic Regression** trained via vectorized batch gradient descent in NumPy (`epochs=400`, `learning_rate=0.15`, `l2_reg=0.01`, `seed=42`), saved as a `joblib` dictionary.
- **MLflow Tracking (`train.py`):** Logs hyperparameters, metrics, and candidate artifacts under experiment `"customer-churn-classifier"` in `sqlite:///mlflow.db`.
- **Promotion Gate (`promote.py`):**
  1. **Gate 1 (Quality Floor):** `candidate_accuracy >= 0.80`.
  2. **Gate 2 (No Regression):** If `models/prod_meta.json` exists, `candidate_accuracy` must strictly beat `previous_accuracy`.
  - Only when both pass does it atomically copy `candidate_model.joblib` -> `models/production_model.joblib` and write `models/prod_meta.json`.

### Verified Production Metrics (`models/prod_meta.json`, Version `lr-dfc733c8`)
| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Accuracy** | **`0.9420`** (94.20%) | Primary promotion gate metric |
| **Precision** | **`0.9275`** | Logged to MLflow & metadata |
| **Recall** | **`0.7273`** | Logged to MLflow & metadata |
| **F1 Score** | **`0.8153`** | Logged to MLflow & metadata |
| **ROC AUC** | **`0.9872`** | Rank-based AUC logged to MLflow & metadata |

---

## 3. Practical Walkthrough

### A. Training & Promotion / Rejection Gate
```bash
# 1. Train candidate model and log run to MLflow (sqlite:///mlflow.db)
python train.py

# 2. Evaluate candidate against models/prod_meta.json (prints REJECTED if equal/worse, leaving prod intact)
python promote.py

# 3. Demo clean initial promotion in a temporary directory
python train.py --output-dir /tmp/demo_models
python promote.py \
  --candidate-model /tmp/demo_models/candidate_model.joblib \
  --candidate-meta /tmp/demo_models/candidate_meta.json \
  --prod-model /tmp/demo_models/production_model.joblib \
  --prod-meta /tmp/demo_models/prod_meta.json
```

### B. Automated Tests (`pytest`)
```bash
python -m pytest -v
# Expected: 9 passed (health 200, high-risk predict, low-risk < high-risk, 5x 422 validation errors, promotion gate)
```

### C. FastAPI Server & Live Endpoints
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Test in another terminal (or open Swagger UI at `http://127.0.0.1:8000/docs`):
```bash
# Health check (200 OK)
curl -s http://127.0.0.1:8000/health

# Valid prediction (200 OK)
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"tenure_months": 2, "monthly_charges": 115.0, "total_charges": 230.0, "support_tickets": 6, "contract_type": 0, "has_autopay": 0}'

# Invalid input (422 Unprocessable Entity)
curl -i -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"tenure_months": -5, "contract_type": 9}'
```

### D. Docker Container Build & Run (`Dockerfile`)
```bash
# Build locally
docker build -t ai381-mlops-group02:local .

# Or pull the CI-published public GHCR image
docker pull ghcr.io/lubna-27/ai381-mlops-group02:latest

# Run container on port 8000 and inspect HEALTHCHECK status
docker run -d --name ml-api -p 8000:8000 ai381-mlops-group02:local
docker ps
curl -s http://127.0.0.1:8000/health
docker rm -f ml-api
```

### E. Minikube Deployment, Self-Healing & Rollback (`k8s/`)
```bash
minikube start --cpus=2 --memory=4096
minikube image build -t ghcr.io/lubna-27/ai381-mlops-group02:latest .

kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl rollout status deployment/ml-service --timeout=120s
kubectl get pods -l app=ml-service

# Forward ClusterIP Service (port 80 -> 8000) to localhost:8080
kubectl port-forward service/ml-service 8080:80
# In a second terminal:
curl -s http://127.0.0.1:8080/health

# Self-healing test (from inside the cluster; port-forward pins ONE pod, so it is not a valid test):
# Terminal 1: call the Service every 0.5 s and print the HTTP status
kubectl run curl-probe --rm -it --restart=Never --image=curlimages/curl -- \
  sh -c 'while true; do curl -s -o /dev/null -w "%{http_code}\n" http://ml-service/health; sleep 0.5; done'
# Terminal 2: delete one pod; terminal 1 should keep printing 200
POD=$(kubectl get pods -l app=ml-service -o jsonpath='{.items[0].metadata.name}')
kubectl delete pod "$POD" --wait=false
kubectl get pods -l app=ml-service -w

# Rollback test: undo needs a previous revision, so first roll out a bad one
kubectl set image deployment/ml-service ml-service=ghcr.io/lubna-27/ai381-mlops-group02:does-not-exist
kubectl get pods -l app=ml-service   # new pod ImagePullBackOff; old 2 pods keep serving (maxUnavailable: 0)
kubectl rollout history deployment/ml-service
kubectl rollout undo deployment/ml-service
kubectl rollout status deployment/ml-service --timeout=120s
```

---

## 4. Solo 6–8 Minute Video Guide (Per Student)

*(Record alone, face visible, own voice, screen sharing real files/GitHub/terminal — no slides.)*

### Lubna (Student 1 — ML Training, MLflow, Promotion Gate, FastAPI & Tests)
- **Start (~30s):** Show JUST LMS profile (name & student ID); say your name, student ID, and **Group 02**.
- **Part 1 (~3m):** Show your commit `0b09b10` on GitHub `main`. Walk through `train.py` (2,500-row synthetic churn dataset, `LogisticRegressionL2`, MLflow logging), `promote.py` (`min_accuracy=0.80` + comparison against `models/prod_meta.json`), `app/schemas.py`, `app/main.py`, and `tests/test_api.py`. Run live: `python train.py`, `python promote.py`, `python -m pytest -v` (`9 passed`), and `uvicorn app.main:app` with `/health`, valid `/predict`, and invalid `422`. **Design choice:** Explain why `candidate_model.joblib` is separated from `production_model.joblib` behind `promote.py`'s atomic gate and strict Pydantic input bounds.
- **Part 2 (~2m):** Open `README.md` on GitHub and point to Steps 1–4 on the Mermaid diagram. Summarize Rawan's (`Dockerfile` + CI/Trivy/GHCR) and Jana's (`k8s/` 2-replica Deployment + `ClusterIP` Service + docs) components in one sentence each. Trace one `POST /predict` request from `ml-service` through Pydantic validation and model weights to `ChurnPredictionResponse`.
- **Part 3 (~2m — from your real experience):** Explain (1) why Group 02 chose Customer Churn + pure-NumPy `LogisticRegressionL2`, (2) the trade-off of a compact linear model + synthetic dataset vs. heavier tree/external data, (3) a real issue solved (Windows Application Control blocking `scikit-learn` `.pyd` DLLs, MLflow 3.x requiring `sqlite:///mlflow.db`, or `pytest.ini` fixing CI `ModuleNotFoundError`), and (4) what you learned.

### Rawan (Student 2 — Docker & GitHub Actions CI + Trivy + GHCR)
- **Start (~30s):** Show JUST LMS profile (name & student ID); say your name, student ID, and **Group 02**.
- **Part 1 (~3m):** Show your GitHub commits/PR (`@hsusql`) on `LUBNA-27/ai381-mlops-group02`. Walk through `.dockerignore`, multi-stage `Dockerfile` (`python:3.11-slim`, runtime-only `/opt/venv`, stripping `setuptools`/`wheel`/`pip`, UID `10001`, `HEALTHCHECK`), and `.github/workflows/ci.yml` (`test` job on Python 3.11 + `docker-build-push` job with `aquasecurity/trivy-action@v0.36.0` failing on `CRITICAL,HIGH` -> GHCR push). Show the green GitHub Actions run (`#4`) and the Public GHCR package (`ghcr.io/lubna-27/ai381-mlops-group02:latest`), plus `docker build`/`docker run` locally if Docker is installed. **Design choice:** Explain why multi-stage separation + stripping packaging tools keeps the image small and clears Trivy CVEs.
- **Part 2 (~2m):** Point to Step 5 (`Docker & GHCR`) on the `README.md` Mermaid diagram. Summarize Lubna's (`train.py`/MLflow, `promote.py`, FastAPI, `pytest`) and Jana's (`k8s/` manifests + docs) parts in one sentence each. Trace a merge to `main` through `test`, image build, Trivy scan, and GHCR tag publishing (`latest`, `sha-...`).
- **Part 3 (~2m — from your real experience):** Explain (1) why the group enforced Trivy `exit-code: "1"` on `HIGH,CRITICAL`, (2) the trade-off of baking `production_model.joblib` into the image vs. runtime download, (3) a real issue solved (e.g., Trivy action version tag `v0.36.0` and removing `setuptools`/`wheel` to eliminate 5 HIGH CVEs), and (4) what you learned.

### Jana (Student 3 — Kubernetes Minikube, Runbook, Cost & Report)
- **Start (~30s):** Show JUST LMS profile (name & student ID); say your name, student ID, and **Group 02**.
- **Part 1 (~3m):** Show your GitHub commits/PR (`@jana-ashour`) on `LUBNA-27/ai381-mlops-group02`. Walk through `k8s/deployment.yaml` (`ml-service`, `replicas: 2`, `RollingUpdate` `maxUnavailable: 0`, `250m`/`256Mi` requests, `500m`/`512Mi` limits, `startupProbe`/`readinessProbe` on `/health:8000` + TCP `livenessProbe` on port `8000`, `readOnlyRootFilesystem: true` + `/tmp` `emptyDir`), `k8s/service.yaml` (`ClusterIP` `80 -> 8000`), `README.md`, `RUNBOOK.md`, and `COST.md`. Demonstrate live on Minikube: `kubectl apply -f k8s/`, `kubectl get pods`, `kubectl port-forward service/ml-service 8080:80`, `/health` & `/predict`, `kubectl delete pod` recovery while an in-cluster `curl-probe` loop keeps returning `200`, then a deliberately bad image tag (`kubectl set image ... :does-not-exist`) followed by `kubectl rollout undo deployment/ml-service`. **Design choice:** Explain why `replicas: 2` + `maxUnavailable: 0` keep serving during a pod deletion or a bad rollout, and why readiness checks the model (`/health` returns `503` until it is loaded) while liveness only checks the process (TCP), so a missing model makes a pod NotReady instead of crash-looping.
- **Part 2 (~2m):** Point to Step 6 (`Kubernetes (Minikube)`) on the `README.md` Mermaid diagram. Summarize Lubna's (`train.py`/MLflow, `promote.py`, FastAPI, `pytest`) and Rawan's (`Dockerfile`, CI/Trivy, GHCR) parts in one sentence each. Trace a pod deletion or bad rollout through Kubernetes Service endpoint updates, ReplicaSet recreation, and `kubectl rollout undo` (and why `maxUnavailable: 0` keeps the old pods serving while the bad revision is stuck).
- **Part 3 (~2m — from your real experience):** Explain (1) why Group 02 chose `ClusterIP` + `port-forward` and `250m`/`256Mi` requests for Minikube, (2) a trade-off: `readOnlyRootFilesystem: true` (requiring `/tmp` `emptyDir`), Minikube vs. managed cloud AKS/EKS/Cloud Run, or the `:latest` image tag (simple for Minikube, but every revision points at the same tag, so a real rollback should pin the CI `sha-<commit>` tag), (3) a real deployment issue fixed (e.g., `IfNotPresent` image loading in Minikube or probe timing), and (4) what you learned.
