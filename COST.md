# Monthly Cloud Cost Estimate & Optimization Guide

This document compares the estimated monthly infrastructure cost for running our **2-replica Customer Churn ML inference service** (`ml-service`: `250m` CPU / `256Mi` RAM requested per replica, `500m` / `512Mi` limits) across **Local Minikube** and managed offerings on **AWS**, **GCP**, and **Azure**.

---

## 1. Workload Assumptions

- **Always-on Compute:** `2` replicas × (`0.25 vCPU`, `0.25 GiB RAM`) = `0.50 vCPU`, `0.50 GiB RAM` total requested (`730 hours/month`).
- **Model & Container Footprint:** Compact L2 Logistic Regression joblib artifact (`<1 KB`) packaged in a slim `python:3.11-slim` multi-stage image (~160–220 MB compressed).
- **Inference Volume:** ~500K–1M HTTP `POST /predict` calls/month (~1–2 GB outbound JSON traffic, within standard cloud egress free tiers).
- **CI/CD:** GitHub Actions on a public repository (`LUBNA-27/ai381-mlops-group02`) with public `ghcr.io` container hosting.

---

## 2. Monthly Cloud Cost Comparison Table (USD / Month)

| Platform / Deployment Mode | Control Plane / Platform Fee | Compute (2 Replicas) | Registry & CI/CD | Ingress / Load Balancer & Logs | Estimated Monthly Total |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Local Minikube (University Eval)** | \$0.00 (local host VM) | \$0.00 (local CPU/RAM) | \$0.00 (`ghcr.io` + Actions public repo) | \$0.00 (`ClusterIP` + `port-forward`) | **\$0.00 / mo** |
| **AWS ECS (Fargate)** | \$0.00 (no cluster fee) | ~\$18.02 (2 tasks × 0.25 vCPU / 0.5 GB Fargate Linux/x86, US-East: \$0.000011244 per vCPU-s, \$0.000001235 per GB-s) | \$0.00 (public GHCR) or ~\$1.00 (ECR) | ~\$18.00–\$22.00 (ALB) + ~\$3.00 (CloudWatch) | **~\$39.02 – \$44.02 / mo** |
| **AWS EKS (Managed Kubernetes)** | \$73.00 (\$0.10/hr cluster fee) | ~\$30.37–\$60.74 (1–2× `t3.medium` 2 vCPU / 4 GB nodes across AZs) | \$0.00 (public GHCR) or ~\$1.00 (ECR) | ~\$18.00–\$22.00 (ALB) + ~\$5.00 (CloudWatch) | **~\$126.37 – \$161.74 / mo** |
| **GCP Cloud Run (Serverless)** | \$0.00 (managed) | ~\$5.00–\$14.00 (request-based billing w/ scale-to-zero, or ~\$24 for 2 always-warm min instances) | \$0.00 (public GHCR) or ~\$0.50 (Artifact Registry) | \$0.00 (built-in HTTPS endpoint) + ~\$2.00 (Cloud Logging) | **~\$7.00 – \$26.50 / mo** |
| **GCP GKE (Autopilot / Standard)** | \$0.00 (GKE Free Tier 1 zonal/Autopilot cluster credit) or \$74.40 (additional clusters) | ~\$22.00–\$32.00 (Autopilot pod requests: 2 × 0.25 vCPU / 0.5 GiB or `e2-small`/`e2-medium` node) | \$0.00 (public GHCR) or ~\$0.50 (Artifact Registry) | ~\$18.00 (Cloud Load Balancing) + ~\$3.00 (Cloud Logging) | **~\$43.00 – \$53.50 / mo** |
| **Azure Container Apps** | \$0.00 (Consumption plan; includes 180K vCPU-s & 360K GiB-s free) | ~\$4.00–\$16.00 (2 replicas × 0.25 vCPU / 0.5 GiB, lower if scale-to-zero enabled) | \$0.00 (public GHCR) or \$5.00 (ACR Basic) | \$0.00 (built-in Envoy HTTPS ingress) + ~\$2.00 (Log Analytics) | **~\$6.00 – \$23.00 / mo** |
| **Azure AKS (Free Tier)** | \$0.00 (AKS Free Tier control plane) | ~\$30.37 (1× `Standard_B2s` 2 vCPU / 4 GB node) | \$0.00 (public GHCR) or \$5.00 (ACR Basic) | ~\$18.25 (Azure Standard Load Balancer) + ~\$5.00 (Monitor) | **~\$53.62 – \$58.62 / mo** |

> *Estimates reflect standard US East public list pricing (~730 hrs/month) and are intended for architectural sizing rather than binding provider quotes.*

---

## 3. Actionable Cost-Optimization Strategies

1. **Avoid EKS Cluster Overhead for Single-Service Workloads:**
   Running a single 2-replica inference service on **AWS ECS Fargate**, **GCP Cloud Run**, or **Azure Container Apps** eliminates the **\$73/month EKS control plane fee** and unused node capacity—cutting cloud spend by **65%–85%**.
2. **Right-Size Pod Requests (`250m` CPU / `256Mi` RAM):**
   The model artifact itself is under 1 KB, but the running service (Python + FastAPI + Uvicorn + NumPy) measured **~79 MB RSS** after 200 `/predict` calls — comfortably inside the `256Mi` request, leaving ~3× headroom. Tight resource requests allow higher pod density (bin packing) on shared cluster nodes in AKS/EKS/GKE.
3. **Slim Multi-Stage Container (`python:3.11-slim`):**
   Excluding `mlflow`, `pytest`, and `.git` from the final runtime layer keeps the image small, lowering container registry storage, cross-AZ image pull egress, and cold-start scaling time.
4. **Public GitHub Repo + `ghcr.io`:**
   Using GitHub Actions and `ghcr.io` on a public repo avoids dedicated private registry fees (ACR Basic / ECR) and paid CI runner minutes (**\$5–\$15/month saved**).
5. **Use Spot / Preemptible Nodes or Scale-to-Zero for Non-Production:**
   Because `ml-service` is stateless and runs `replicas: 2` behind `/health` readiness probes, Spot/Preemptible nodes cut Kubernetes compute costs by **60%–70%**, while scaling dev/staging environments to `0` replicas overnight saves **~65%** of compute hours.
6. **CPU-Only General Compute vs. Managed ML Endpoints:**
   Serving lightweight tabular models in FastAPI avoids dedicated ML endpoint markups (e.g., SageMaker `ml.m5.large` real-time endpoints at ~\$83+/month per instance).
