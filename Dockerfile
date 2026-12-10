# syntax=docker/dockerfile:1

# ==============================================================================
# Stage 1: Builder — install runtime dependencies into an isolated virtualenv
# ==============================================================================
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .

# Install only runtime serving packages (exclude mlflow/pytest/httpx and strip
# build-time setuptools/wheel/pip to minimize image size and Trivy CVEs).
RUN grep -E "^(fastapi|uvicorn|pydantic|joblib|numpy)" requirements.txt > runtime-requirements.txt \
    && pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r runtime-requirements.txt \
    && rm -rf /opt/venv/lib/python3.11/site-packages/setuptools* \
              /opt/venv/lib/python3.11/site-packages/wheel* \
              /opt/venv/lib/python3.11/site-packages/pip* \
              /opt/venv/lib/python3.11/site-packages/_distutils_hack*

# ==============================================================================
# Stage 2: Runtime — minimal non-root production image
# ==============================================================================
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    MODEL_PATH="/app/models/production_model.joblib" \
    MODEL_META_PATH="/app/models/prod_meta.json"

WORKDIR /app

# Apply OS security patches and remove apt cache + base-image build tools
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/* \
              /usr/local/lib/python3.11/site-packages/setuptools* \
              /usr/local/lib/python3.11/site-packages/wheel* \
              /usr/local/lib/python3.11/site-packages/pip* \
              /usr/local/lib/python3.11/site-packages/_distutils_hack*

# Create non-root user and group (UID/GID 10001)
RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --shell /sbin/nologin --no-create-home appuser

# Copy pre-built virtualenv, application code, and promoted production model
COPY --from=builder /opt/venv /opt/venv
COPY --chown=10001:10001 app/ ./app/
COPY --chown=10001:10001 models/production_model.joblib ./models/production_model.joblib
COPY --chown=10001:10001 models/prod_meta.json ./models/prod_meta.json

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
