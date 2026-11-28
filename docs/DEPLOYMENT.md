# Deployment & Operations Guide

This guide covers local production serving, Docker & Docker Compose deployment, model checkpoint hosting, and cloud deployment on Render, Railway, or Hugging Face Spaces.

---

## 1. Model Checkpoint Management

Large binary checkpoints (`models/*.pt`) are excluded from ordinary Git history via `.gitignore` (note `models/resnet18_best.pt` is `122.86 MiB` / `128.8 MB`, exceeding GitHub's 100 MB file limit because it includes training optimizer state).

### Inference-Only Weight Export (Recommended for Cloud Hosting)
To generate slimmed inference-only checkpoints (identical `model_state_dict` verified by SHA-256) without modifying the original training checkpoints:
```bash
python scripts/export_inference_weights.py
```
Outputs:
- `models/inference/resnet18_best.pt`: **42.73 MiB** (down from 122.86 MiB; fits under 100 MB)
- `models/inference/custom_cnn_best.pt`: **0.37 MiB** (down from 1.11 MiB)

### Checksum Verification & Automated Download
Verify local checkpoints against `models/checksums.json`:
```bash
python scripts/download_models.py --verify-only
```
Download missing checkpoints automatically when `HF_MODEL_REPO_ID` or per-file `*_URL` environment variables (see `.env.example`) are configured:
```bash
python scripts/download_models.py
```

### Graceful Missing-Model Behavior
If checkpoints are missing at startup:
- `GET /health` returns HTTP `200` with `"status": "degraded"` and `"models": {"resnet18": false, "custom_cnn": false}`.
- `POST /predict` and `POST /explain` return HTTP `503 Service Unavailable` with clear guidance instead of crashing the server.

---

## 2. Docker & Docker Compose (Multi-Service Local Production)

### Architecture
- **`backend`** (`Dockerfile.backend`): Python 3.11-slim + CPU-only PyTorch + FastAPI + Uvicorn on port `8000`.
- **`frontend`** (`frontend/Dockerfile`): Multi-stage Node 20-alpine build -> Nginx 1.27-alpine static server on port `80` (mapped to `3000` on host), proxying `/api`, `/health`, `/classes`, `/model-metrics`, `/predict`, `/explain`, and `/samples` to `backend:8000`.

### Running with Docker Compose
1. Copy `.env.example` to `.env` if you want custom overrides.
2. Ensure `models/*.pt` exist locally (or set `AUTO_DOWNLOAD_MODELS=true` + URLs in `.env`).
3. Start the stack:
   ```bash
   docker compose up --build
   ```
4. Open `http://localhost:3000` (Frontend) or `http://localhost:8000/docs` (Backend Swagger).

---

## 3. Single-Container Production Build

The root `Dockerfile` builds the React bundle in Stage 1 (Node 20) and copies `frontend/dist` into the Python 3.11-slim FastAPI runtime in Stage 2 so FastAPI serves both the SPA (`/`) and API endpoints on a single port (`PORT=8000`).

```bash
docker build -t satellite-land-use-classifier .
docker run -p 8000:8000 -v $(pwd)/models:/app/models satellite-land-use-classifier
```

---

## 4. Cloud Deployment Options

### Option A: Render (Blueprint `render.yaml`)
1. Upload your slim inference checkpoints (`models/inference/resnet18_best.pt` `42.73 MiB`, `models/inference/custom_cnn_best.pt` `0.37 MiB`) plus optional OOD files (`models/suitability_prototypes.pt`, `models/ood_mahalanobis_resnet18.pt`, `models/ood_mahalanobis_custom_cnn.pt`) to `https://huggingface.co/Shubhmishra99/satellite-land-use-models` keeping exact filenames.
2. Push this repository to GitHub.
3. In Render Dashboard -> **New +** -> **Blueprint**, connect the GitHub repository (`render.yaml` is auto-detected), or configure the Web Service **Environment** variables manually:
   - `AUTO_DOWNLOAD_MODELS=true`
   - `HF_MODEL_REPO_ID=Shubhmishra99/satellite-land-use-models`
   - `MODELS_DIR=/app/models`
   - `HF_TOKEN=<your_token>` *(only needed if the Hugging Face repository is private)*
4. Redeploy / Clear Build Cache & Deploy. Verify `https://<your-service>.onrender.com/health` returns `"status": "healthy"` with both models `true`.
*Note on Render Free vs Starter*: ResNet-18 + PyTorch CPU + ImageNet suitability backbone requires ~600–850 MB RAM at peak; Render's **Starter** (512 MB) may OOM under concurrent load, so **Standard (2 GB RAM)** or **Hugging Face Spaces (16 GB RAM Free)** is recommended.

### Option B: Hugging Face Spaces (Docker SDK — 16 GB RAM Free Tier)
1. Create a new Space at `https://huggingface.co/new-space` selecting **Docker** SDK.
2. Add a Space `README.md` YAML header (`app_port: 8000`, `sdk: docker`).
3. Push the repo (using the root `Dockerfile`) and set `HF_MODEL_REPO_ID` + `AUTO_DOWNLOAD_MODELS=true` in Space Variables (or upload checkpoints into a persistent HF model repo).
4. HF Spaces provides 2 vCPU and 16 GB RAM on the free tier, comfortably accommodating PyTorch, ResNet-18, Custom CNN, and Grad-CAM.

### Option C: Railway (`railway.toml`)
1. Connect your GitHub repository in Railway (`railway.toml` configures Dockerfile build + `/health` check).
2. Configure `PORT=8000`, `AUTO_DOWNLOAD_MODELS=true`, and `HF_MODEL_REPO_ID` (or `*_URL` env vars).

---

## 5. Post-Deployment Verification Checklist
Run against your public URL `<BASE_URL>`:
- `GET <BASE_URL>/` returns HTTP 200 HTML.
- `GET <BASE_URL>/health` returns `"status": "healthy"` and `"resnet18": true, "custom_cnn": true`.
- `GET <BASE_URL>/classes` returns 10 EuroSAT classes.
- `GET <BASE_URL>/model-metrics` returns test comparison JSON.
- `POST <BASE_URL>/predict` returns `accepted` on EuroSAT imagery and `potentially_unsupported` on OOD imagery.
- `POST <BASE_URL>/explain` returns valid PNG base64 Grad-CAM heatmaps & overlays.
