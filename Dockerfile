# Serving image: FastAPI + the artifacts trained locally (run `make train` before building).
FROM python:3.11.15-slim

# OMP_NUM_THREADS=1: one BLAS/OpenMP thread per request; concurrent requests otherwise
# oversubscribe the CPU (hgb latency under concurrent load was the measured case).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    OMP_NUM_THREADS=1 \
    CHURN_ARTIFACT_DIR=/app/artifacts \
    CHURN_DB_PATH=/app/logs/predictions.db

WORKDIR /app

# Runtime dependencies only; torch from the CPU wheel index (no CUDA libraries). The
# constraints pin every indirect dependency too, and replace the older setuptools that the
# CPU index ships; pip itself is upgraded because the base image's pip has known advisories.
COPY requirements.txt constraints.txt ./
RUN pip install --upgrade pip==26.2.2 \
    && pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt -c constraints.txt

RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app/logs \
    && chown app /app/logs

COPY src/ src/
COPY api/ api/
COPY artifacts/ artifacts/

USER app
EXPOSE 8000

# /health returns 503 when artifacts are missing or corrupt; urlopen raises on 503, so the check fails.
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
