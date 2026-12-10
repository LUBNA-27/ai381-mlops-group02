# Operations Runbook — `ml-service` on Minikube

Step-by-step operational procedures for deploying, verifying, testing pod self-healing, and rolling back `ml-service` on **Minikube** using the GitOps manifests in `k8s/`.

---

## 1. Minikube Startup & Deployment

### Step 1.1: Start Minikube
```bash
minikube start --cpus=2 --memory=4096
kubectl config current-context
```

### Step 1.2: Load the Container Image into Minikube
- **Option A — Build locally directly into Minikube (offline-safe):**
  ```bash
  minikube image build -t ghcr.io/lubna-27/ai381-mlops-group02:latest .
  ```
- **Option B — Pull the CI-built public GHCR image:**
  Ensure the `ghcr.io/lubna-27/ai381-mlops-group02` package visibility is **Public** on GitHub, then pull or set `imagePullPolicy: Always` if refreshing tags:
  ```bash
  minikube image pull ghcr.io/lubna-27/ai381-mlops-group02:latest
  ```

### Step 1.3: Apply Kubernetes Manifests
```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

### Step 1.4: Verify Deployment Rollout & Both Replicas
```bash
kubectl rollout status deployment/ml-service --timeout=120s
kubectl get deployments,pods,svc -l app=ml-service -o wide
```
Confirm `READY 2/2` on `deployment/ml-service` and `1/1 Running` on both pods.

---

## 2. Verify `/health` and `/predict`

Because `k8s/service.yaml` exposes `ml-service` as a `ClusterIP` Service on port `80` -> `8000`, forward local port `8080` to the Kubernetes Service:

```bash
kubectl port-forward service/ml-service 8080:80
```

In a second terminal, verify all endpoints:

```bash
# 1. Health check (200 OK)
curl -s http://127.0.0.1:8080/health

# 2. Valid prediction (200 OK)
curl -s -X POST http://127.0.0.1:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure_months": 2,
    "monthly_charges": 115.0,
    "total_charges": 230.0,
    "support_tickets": 6,
    "contract_type": 0,
    "has_autopay": 0
  }'

# 3. Invalid payload validation (422 Unprocessable Entity)
curl -i -s -X POST http://127.0.0.1:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"tenure_months": -5, "contract_type": 9}'
```

---

## 3. Test Pod Self-Healing (`kubectl delete pod`)

With `replicas: 2` and `readinessProbe` + `livenessProbe` configured in `k8s/deployment.yaml`, deleting one pod triggers automatic ReplicaSet recovery while the surviving replica continues answering requests.

1. Identify a running pod:
   ```bash
   POD_NAME=$(kubectl get pods -l app=ml-service -o jsonpath='{.items[0].metadata.name}')
   echo "Deleting pod: $POD_NAME"
   ```
2. Delete the pod and immediately query `/health` (with `kubectl port-forward` active):
   ```bash
   kubectl delete pod "$POD_NAME" --wait=false
   curl -s http://127.0.0.1:8080/health
   ```
3. Watch Kubernetes create and ready the replacement pod:
   ```bash
   kubectl get pods -l app=ml-service -w
   ```
   Wait until two pods show `1/1 Running`, then press `Ctrl+C`.

---

## 4. Roll Back a Bad Deployment (`kubectl rollout undo`)

If a new image tag introduces a regression or fails readiness probes:

1. Check rollout revision history:
   ```bash
   kubectl rollout history deployment/ml-service
   ```
2. Roll back to the previous healthy revision:
   ```bash
   kubectl rollout undo deployment/ml-service
   ```
   *(Or target an explicit revision: `kubectl rollout undo deployment/ml-service --to-revision=1`)*
3. Confirm the rollback completed and `/health` passes:
   ```bash
   kubectl rollout status deployment/ml-service --timeout=120s
   kubectl get pods -l app=ml-service
   curl -s http://127.0.0.1:8080/health
   ```

---

## 5. Quick Diagnostics

| Symptom | Command | Likely Fix |
| :--- | :--- | :--- |
| `ErrImageNeverPull` / `ImagePullBackOff` | `kubectl describe pod -l app=ml-service` | Build/pull `ghcr.io/lubna-27/ai381-mlops-group02:latest` into Minikube or set GHCR package to Public. |
| `503` on `/health` (`readinessProbe` failed) | `kubectl logs -l app=ml-service --tail=50` | Verify `models/production_model.joblib` and `models/prod_meta.json` are present inside `/app/models`. |
| `CrashLoopBackOff` on startup | `kubectl logs -l app=ml-service --previous` | Confirm `/tmp` `emptyDir` mount exists for `readOnlyRootFilesystem: true` and UID `10001` permissions. |
