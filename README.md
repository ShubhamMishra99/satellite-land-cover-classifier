# Satellite Land-Use Classifier (Earth Observer)

Deployed Link-- https://satellite-land-cover-classifier-0sed.onrender.com

An end-to-end, containerized deep learning web application for Sentinel-2 satellite land-use / land-cover (LULC) classification on **EuroSAT RGB**, featuring **Custom CNN** vs **ResNet-18 Transfer Learning**, **Grad-CAM visual explainability**, **calibrated Out-of-Distribution (OOD) detection**, a **FastAPI** backend, and a **React + TypeScript + Three.js** frontend.

---

## 1. Project Overview

**Satellite Land-Use Classifier** classifies `64 x 64` optical satellite imagery into 10 land-use categories while guarding against unsupported out-of-domain inputs and visualizing spatial feature attributions via Grad-CAM.

---

## 2. Problem Statement

Automated LULC mapping from satellite tiles faces three practical challenges:
1. Training lightweight CNNs from scratch underperforms deep pretrained backbones on fine-grained terrain textures.
2. Closed-set Softmax classifiers silently assign high confidence to unrelated images (dogs, portraits, food, documents, noise).
3. Black-box predictions lack spatial interpretability for human analysts.

---

## 3. Project Objectives

- Benchmark a scratch-trained **Custom CNN** baseline against staged fine-tuned **ResNet-18** transfer learning on an untouched test split.
- Provide **Grad-CAM** heatmaps and overlays for both architectures via `POST /explain`.
- Implement and compare **MSP**, **Energy**, and **Mahalanobis** OOD detection (alongside structural & domain-prototype checks) with strict zero-leakage calibration.
- Package the full-stack application with **Docker**, **Docker Compose**, **GitHub Actions CI/CD**, and cloud deployment blueprints.

---

## 4. Dataset Description

- **Dataset**: EuroSAT RGB (Sentinel-2 optical satellite imagery).
- **Size**: `27,000` RGB images (`64 x 64` pixels, 3 channels).
- **Normalization Statistics**: EuroSAT empirical mean `[0.3444, 0.3803, 0.4078]`, std `[0.2026, 0.1368, 0.1156]`.

---

## 5. Supported Categories

1. `AnnualCrop` (3,000)
2. `Forest` (3,000)
3. `HerbaceousVegetation` (3,000)
4. `Highway` (2,500)
5. `Industrial` (2,500)
6. `Pasture` (2,000)
7. `PermanentCrop` (2,500)
8. `Residential` (3,000)
9. `River` (2,500)
10. `SeaLake` (3,000)

---

## 6. Dataset Split

Deterministic stratified split (`seed = 42`, manifest in `data/processed/splits.json`):
- **Training**: `18,900` images (70%)
- **Validation**: `4,050` images (15%) — also partitioned 50/50 (`2,025` / `2,025`) for OOD calibration & OOD validation
- **Testing**: `4,050` images (15%) — strictly held out for final accuracy and final OOD evaluation

---

## 7. Architecture Diagram

```text
React 18 + TS + Three.js UI  ──HTTP/REST──▶  FastAPI Backend (/predict, /explain, /health, /classes, /model-metrics, /samples)
                                                    │
                    ┌───────────────────────────────┼───────────────────────────────┐
                    ▼                               ▼                               ▼
       OOD & Suitability Guard          PyTorch Inference Engine         GradCAMExplainer Engine
   (Sanity + Prototypes + Mahalanobis)   (CustomCNN / ResNet18Transfer)   (Target Layer Gradients)
```

See [docs/architecture.md](docs/architecture.md) for the full system diagram.

---

## 8. Custom CNN Explanation

Defined in `src/models/custom_cnn.py`:
- **3 Convolutional Blocks** (`3 -> 32 -> 64 -> 128` channels): `Conv2d(3x3) -> BatchNorm2d -> ReLU -> MaxPool2d(2)`.
- **Head**: `AdaptiveAvgPool2d((1, 1)) -> Flatten -> Dropout(0.3) -> Linear(128, 10)`.
- **Parameters**: `94,762` (trained from scratch).

---

## 9. ResNet-18 Explanation

Defined in `src/models/resnet18.py`:
- **Backbone**: ImageNet-1K pretrained `ResNet-18` (`11,181,642` parameters) with replaced `fc(512 -> 10)` classification head.
- **Staged Fine-Tuning**: Phase 1 trains `fc` only; Phase 2 unfreezes `layer3`, `layer4`, and `fc` with differential learning rates.

---

## 10. Training Methodology

- **Custom CNN**: 30 epochs max, `AdamW(lr=1e-3, wd=1e-4)`, `ReduceLROnPlateau` monitoring validation Macro F1, early stopping patience 6.
- **ResNet-18**: Phase 1 (`10` epochs, `lr=1e-3`), Phase 2 (`15` epochs, `backbone_lr=5e-5`, `head_lr=2e-4`, `CosineAnnealingLR`).
- **Augmentations (`src/preprocessing/transforms.py`)**: Random horizontal/vertical flips, discrete 90-degree rotations, mild color jitter; validation/test/inference use deterministic `Resize(64,64) -> ToTensor -> Normalize`.

---

## 11. Evaluation Results

Reproduced on the untouched **4,050-image test set** (`reports/final/model_comparison.json`):

| Metric | Custom CNN | ResNet-18 | Delta |
|---|---:|---:|---:|
| **Accuracy** | **75.31%** | **94.99%** | +19.68% |
| **Macro Precision** | 0.7481 | 0.9484 | +0.2003 |
| **Macro Recall** | 0.7485 | 0.9472 | +0.1987 |
| **Macro F1-Score (Primary)** | **0.7406** | **0.9477** | +0.2071 |
| **Weighted F1-Score** | 0.7503 | 0.9497 | +0.1994 |
| **Parameters** | 94,762 | 11,181,642 | +11,086,880 |
| **Batch CPU Latency / Image** | 0.73 ms | 1.25 ms | +0.51 ms |
| **End-to-End API CPU Latency / Image** | 11.40 ms | 16.95 ms | +5.55 ms |

*Note: GPU latency was not benchmarked as this host runs CPU-only PyTorch.*

---

## 12. Confusion Matrices

Generated high-resolution confusion matrices and per-class breakdowns are stored in `reports/final/`:
- `reports/final/custom_cnn_confusion_matrix.png` & `.csv`
- `reports/final/resnet18_confusion_matrix.png` & `.csv`
- `reports/final/per_class_f1_comparison.png` & `per_class_metrics.csv`
- `reports/final/evaluation_report.md`

---

## 13. Grad-CAM Explanation

Implemented in `src/explainability/gradcam.py`:
- **Custom CNN target layer**: `features[-1].block[2]` (`16 x 16` spatial feature map).
- **ResNet-18 target layer**: `backbone.layer4[-1]` (`2 x 2` spatial feature map).
- Computes target-class gradients via activation hooks, global-average-pools weights, applies ReLU, normalizes to `[0, 1]`, bilinearly resizes to original image size, applies `COLORMAP_JET`, and blends onto the RGB input.
- See [docs/GRADCAM_METHODOLOGY.md](docs/GRADCAM_METHODOLOGY.md) and `reports/final/gradcam_evaluation.md`.

---

## 14. OOD Detection Methodology

Implemented in `src/inference/ood.py` & `src/inference/suitability.py` with thresholds calibrated strictly on validation/calibration splits (`configs/ood_config.yaml`):
- **Comparison on Untouched Test Split (4,050 ID vs 420 OOD)**:
  - **Custom CNN**: MSP AUROC `0.6804`, Energy AUROC `0.5535`, Mahalanobis AUROC **`0.9971`** (FPR@95 `1.19%`), Hybrid Gate (`mahalanobis` + `suitability`): ID FRR `4.00%`, OOD FAR **`0.00%`**.
  - **ResNet-18**: MSP AUROC `0.8697`, Energy AUROC `0.9323`, Mahalanobis AUROC **`0.9831`** (FPR@95 `8.33%`), Hybrid Gate (`mahalanobis` + `suitability`): ID FRR `4.20%`, OOD FAR **`1.19%`**.
- **Prediction Statuses**: `accepted`, `uncertain`, `potentially_unsupported`.
- See [docs/OOD_METHODOLOGY.md](docs/OOD_METHODOLOGY.md) and `reports/final/ood_evaluation_report.md`.

---

## 15. Frontend Architecture

Built with React 18, TypeScript, Vite, Lucide icons, and Three.js (`frontend/src/`):
- `Hero.tsx` + `Earth3D.tsx`: Procedural 2048x1024 offline 3D Earth with orbital satellite beacon and WebGL fallback.
- `ClassifierWorkspace.tsx`: Model switcher, drag-and-drop & sample tile loader, 3-state OOD/confidence dashboard, Top-3 & 10-class probability drawers.
- `GradCAMPanel.tsx`: 3-panel Original / Heatmap / Overlay viewer with target-class selector, opacity slider, and model switching.
- `ModelInsights.tsx` & `ClassesGrid.tsx`: Live `/model-metrics` sync and 10-class spectral guide.

---

## 16. Backend Architecture

Built with FastAPI & Pydantic (`app/`):
- `app/main.py`: Lifespan startup, configurable CORS, structured logging, `/api` prefix mounting, static SPA serving.
- `app/services/model_service.py`: Lazy cached model loading, OOD scoring, Grad-CAM execution, graceful missing-model handling.
- `app/routes/health.py` & `app/routes/predict.py`: Input validation (extension, empty check, 10 MB limit) and clean HTTP 400/503 responses.

---

## 17. API Documentation

Interactive Swagger docs are served at `/docs` and ReDoc at `/redoc`:
- `GET /health` — Service readiness (`healthy` or `degraded`), loaded models, device, version.
- `GET /classes` — 10 EuroSAT classes with colors and descriptions.
- `GET /model-metrics` — Evaluation comparison JSON and per-class CSV data.
- `GET /samples` & `GET /samples/{class_name}/{filename}` — Curated EuroSAT sample tiles.
- `POST /predict` — Multipart form (`file`, `model`, optional `confidence_threshold`); returns `status`, `is_confident`, `is_supported`, `ood_score`, `ood_threshold`, `detection_method`, `threshold_used`, `predicted_class`, `confidence`, `top3`, `all_probabilities`, `uncertainty_reason`.
- `POST /explain` — Multipart form (`file`, `model`, optional `target_class`, optional `alpha`); returns PNG base64 `original_image_base64`, `heatmap_base64`, `overlay_base64`, `target_layer`, `heatmap_stats`, `disclaimer`.

---

## 18. Installation Instructions

```bash
git clone https://github.com/ShubhamMishra99/satellite-land-cover-classifier.git
cd satellite-land-cover-classifier
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python scripts/check_env.py
```

Frontend dependencies:
```bash
cd frontend
npm ci
cd ..
```

---

## 19. Model Checkpoint Download Instructions

Large `.pt` binaries are excluded from Git (`models/*.pt` in `.gitignore`).
1. Verify existing local checkpoints:
   ```bash
   python scripts/download_models.py --verify-only
   ```
2. Export slimmed inference-only checkpoints (reduces `resnet18_best.pt` from `122.86 MiB` to `42.73 MiB`):
   ```bash
   python scripts/export_inference_weights.py
   ```
3. To download hosted checkpoints in fresh environments, copy `.env.example` to `.env`, set `HF_MODEL_REPO_ID` or per-file `*_URL` variables, and run:
   ```bash
   python scripts/download_models.py
   ```

---

## 20. Local Execution Instructions

### Unified Single-Server Mode
```bash
cd frontend && npm run build && cd ..
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` (API docs at `http://127.0.0.1:8000/docs`).

### Development Mode (Hot Reload)
- Terminal 1: `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload`
- Terminal 2: `cd frontend && npm run dev` (open `http://localhost:5173`).

---

## 21. Docker Setup

Multi-container stack (`Dockerfile.backend`, `frontend/Dockerfile`, `docker-compose.yml`):
```bash
docker compose up --build
```
- Frontend (Nginx): `http://localhost:3000`
- Backend API (FastAPI): `http://localhost:8000`

Single-container unified build (`Dockerfile`):
```bash
docker build -t satellite-classifier .
docker run -p 8000:8000 -v $(pwd)/models:/app/models satellite-classifier
```

---

## 22. Cloud Deployment

Deployment manifests are provided for:
- **Render**: `render.yaml`
- **Railway**: `railway.toml`
- **Hugging Face Spaces / Generic Docker**: root `Dockerfile`

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for complete setup, RAM sizing recommendations, and verification steps.

---

## 23. Testing Instructions

```bash
# Backend unit, API, and integration tests
pytest tests/ -v

# Frontend tests, typecheck, and production build
cd frontend
npm test
npx tsc --noEmit
npm run build
```

See [docs/TESTING.md](docs/TESTING.md) for test coverage details.

---

## 24. Known Limitations

1. **Closed-Set EuroSAT Scope**: Optimized for European `64x64` Sentinel-2 RGB patches; non-EuroSAT satellite resolutions or heavy cloud cover may degrade accuracy.
2. **Imperfect OOD Boundary**: OOD photos sharing dominant textures with water or vegetation (e.g., CIFAR-10 ships on water, airplanes on blue sky, deer in grass) accounted for `5/420` (`1.19%`) false acceptances on ResNet-18's hybrid OOD gate.
3. **ResNet-18 Grad-CAM Resolution**: Stride-32 downsampling produces a `2 x 2` feature grid at `layer4[-1]` on `64 x 64` inputs before upsampling.
4. **Local Docker Engine & External Cloud Auth**: On this workstation, Docker Desktop daemon was stopped and external GitHub/HF/Render credentials were not logged in, so cloud deployment and live container image builds require user authentication/daemon startup.

---

## 25. Future Improvements

- Multi-spectral Sentinel-2 (13-band) support beyond RGB channels.
- Higher-resolution Grad-CAM++ / Score-CAM or multi-layer fusion (`layer3` + `layer4`) for sharper spatial localization.
- Batch GeoTIFF tile grid mapping with interactive spatial heatmaps.
- Public hosting via Hugging Face Spaces (16 GB RAM free tier) once model artifacts are uploaded to a Hugging Face model repository.
