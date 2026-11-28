# Unified Multi-Stage Production Dockerfile (Frontend Build + FastAPI Static Serving)
# Ideal for single-container cloud deployment (Render, Railway, Hugging Face Spaces).

# Stage 1: Build React + TypeScript + Three.js production bundle
FROM node:20-alpine AS frontend-builder

WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

COPY frontend/index.html frontend/tsconfig.json frontend/vite.config.ts ./
COPY frontend/public ./public
COPY frontend/src ./src
RUN npm run build

# Stage 2: Production Python FastAPI runtime serving API + static frontend
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    HOST=0.0.0.0

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-prod.txt ./requirements-prod.txt
RUN pip install --upgrade pip && pip install -r requirements-prod.txt

COPY app ./app
COPY src ./src
COPY configs ./configs
COPY scripts/download_models.py ./scripts/download_models.py
COPY reports/evaluation ./reports/evaluation
COPY reports/final ./reports/final
COPY models/.gitkeep ./models/.gitkeep
COPY models/checksums.json ./models/checksums.json
COPY models/custom_cnn_history.json ./models/custom_cnn_history.json
COPY models/resnet18_history.json ./models/resnet18_history.json
COPY models/sample_prediction.json ./models/sample_prediction.json
COPY --from=frontend-builder /frontend/dist ./frontend/dist

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://127.0.0.1:${PORT}/health || exit 1

CMD ["sh", "-c", "if [ \"$AUTO_DOWNLOAD_MODELS\" = \"true\" ]; then python scripts/download_models.py --allow-missing; fi && exec uvicorn app.main:app --host ${HOST} --port ${PORT}"]
