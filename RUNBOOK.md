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

With `replicas: 2`, a `readinessProbe` on `/health` (model loaded?) and a TCP `livenessProbe` on port `8000` (process alive?) configured in `k8s/deployment.yaml`, deleting one pod triggers automatic ReplicaSet recovery while the surviving replica continues answering requests.

> **Do not use `kubectl port-forward` for this test.** `port-forward service/ml-service` does not load-balance: it picks **one** pod behind the Service and tunnels to it. If that is the pod you delete, the tunnel drops (`lost connection to pod`) and `/health` fails even though the Service itself is fine. Test from **inside** the cluster instead, so requests go through the Service's endpoints like real traffic.

1. In **terminal 1**, start a client pod that calls the Service every 0.5 s and prints the HTTP status:
   ```bash
   kubectl run curl-probe --rm -it --restart=Never --image=curlimages/curl -- \
     sh -c 'while true; do date +%T | tr "\n" " "; curl -s -o /dev/null -w "%{http_code}\n" http://ml-service/health; sleep 0.5; done'
   ```
   You should see a steady stream of `200`.
2. In **terminal 2**, delete one pod:
   ```bash
   POD_NAME=$(kubectl get pods -l app=ml-service -o jsonpath='{.items[0].metadata.name}')
   echo "Deleting pod: $POD_NAME"
   kubectl delete pod "$POD_NAME" --wait=false
   ```
3. Watch Kubernetes create and ready the replacement pod:
   ```bash
   kubectl get pods -l app=ml-service -w
   ```
   Wait until two pods show `1/1 Running`, then press `Ctrl+C`. Terminal 1 should have kept printing `200` the whole time. Stop it with `Ctrl+C` (the pod is removed automatically because of `--rm`).

---

## 4. Roll Back a Bad Deployment (`kubectl rollout undo`)

`kubectl rollout undo` needs a **previous revision** to return to. Right after the first `kubectl apply` there is only revision 1, so `undo` has nothing to roll back to. For the demo, first create a deliberately bad revision 2, show that the old pods keep serving, then undo it.

1. Check the starting history (one revision):
   ```bash
   kubectl rollout history deployment/ml-service
   ```
2. Roll out a bad image tag that does not exist (revision 2):
   ```bash
   kubectl set image deployment/ml-service ml-service=ghcr.io/lubna-27/ai381-mlops-group02:does-not-exist
   kubectl annotate deployment/ml-service kubernetes.io/change-cause="bad release: missing image tag" --overwrite
   kubectl get pods -l app=ml-service
   ```
   The new pod goes to `ErrImagePull` / `ImagePullBackOff`. Because `maxUnavailable: 0`, Kubernetes does **not** remove the two old pods, so the Service keeps answering `200` (check with the `curl-probe` loop from section 3). After `progressDeadlineSeconds: 120`, `kubectl rollout status` reports the rollout as failed.
3. Roll back to the previous healthy revision:
   ```bash
   kubectl rollout undo deployment/ml-service
   ```
   *(Or target an explicit revision: `kubectl rollout undo deployment/ml-service --to-revision=1`)*
4. Confirm the rollback completed and `/health` passes:
   ```bash
   kubectl rollout status deployment/ml-service --timeout=120s
   kubectl rollout history deployment/ml-service
   kubectl get pods -l app=ml-service
   ```

---

## 5. Quick Diagnostics

| Symptom | Command | Likely Fix |
| :--- | :--- | :--- |
| `ErrImageNeverPull` / `ImagePullBackOff` | `kubectl describe pod -l app=ml-service` | Build/pull `ghcr.io/lubna-27/ai381-mlops-group02:latest` into Minikube or set GHCR package to Public. |
| Pod `0/1 Running` (NotReady); app returns `503` on `/health` because the model is not loaded | `kubectl describe pod -l app=ml-service` and `kubectl logs -l app=ml-service --tail=50` | The pod stays out of the Service (readiness) but is **not** restarted (liveness is a TCP check). Verify `models/production_model.joblib` and `models/prod_meta.json` are present inside `/app/models`. |
| `CrashLoopBackOff` on startup | `kubectl logs -l app=ml-service --previous` | Confirm `/tmp` `emptyDir` mount exists for `readOnlyRootFilesystem: true` and UID `10001` permissions. |
