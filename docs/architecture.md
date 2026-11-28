# System Architecture & Technical Specifications

## 1. High-Level System Architecture

```text
+-----------------------------------------------------------------------------------+
|                                 USER INTERFACE                                    |
|        React 18 + TypeScript + Vite + Three.js 3D Earth + Grad-CAM Panel          |
+------------------------------------+----------------------------------------------+
                                     |
                        REST API (HTTP/JSON + Multipart)
                                     |
+------------------------------------v----------------------------------------------+
|                              FASTAPI BACKEND                                      |
|                                                                                   |
|  +-----------+  +-----------+  +---------------+  +------------+  +------------+  |
|  | /health   |  | /predict  |  | /explain      |  | /classes   |  | /samples   |  |
|  | /model-   |  | (OOD+Cls) |  | (Grad-CAM)    |  | (10 LULC)  |  | (Demo)     |  |
|  |  metrics  |  +-----------+  +---------------+  +------------+  +------------+  |
|  +-----------+        |                |                                          |
|                       +-------+--------+                                          |
|                               |                                                   |
|               +---------------v---------------+                                   |
|               |     Pydantic Validation Layer |                                   |
|               | (MIME, Ext, Size<=10MB, Shape)|                                   |
|               +---------------+---------------+                                   |
|                               |                                                   |
|               +---------------v---------------+                                   |
|               |      ModelService Singleton   |                                   |
|               |  (Cached Models & OOD States) |                                   |
|               +---------------+---------------+                                   |
+-------------------------------+---------------------------------------------------+
                                |
+-------------------------------v---------------------------------------------------+
|                            MACHINE LEARNING LAYER                                 |
|                                                                                   |
|  +-------------------------+  +----------------------+  +----------------------+  |
|  |   Model Zoo (PyTorch)   |  |  OOD Guard Pipeline  |  |  Explainability      |  |
|  | - CustomCNN (94.8K)     |  | - Structural Sanity  |  | - GradCAMExplainer   |  |
|  | - ResNet18Transfer      |  | - ImageNet Proto     |  | - JET Heatmap &      |  |
|  |   (11.18M, Staged FT)   |  | - Mahalanobis Dist   |  |   RGB Overlay PNGs   |  |
|  +-------------------------+  | - MSP Confidence     |  +----------------------+  |
|                               +----------------------+                            |
|  +------------------------------------------------------------------------------+ |
|  | Deterministic Preprocessing (Resize 64x64 -> ToTensor -> EuroSAT Normalize)  | |
|  +------------------------------------------------------------------------------+ |
+-------------------------------+---------------------------------------------------+
                                |
+-------------------------------v---------------------------------------------------+
|                              DATA & STORAGE LAYER                                 |
|  - EuroSAT RGB (27,000 Sentinel-2 64x64 tiles, 10 classes, seed=42 70/15/15)      |
|  - Calibrated Config: configs/ood_config.yaml + models/checksums.json             |
|  - Checkpoints (excluded from Git): models/*_best.pt, ood_mahalanobis_*.pt        |
+-----------------------------------------------------------------------------------+
```

---

## 2. Core Machine Learning Design

### 2.1 EuroSAT RGB Dataset
- **27,000** geo-referenced `64 x 64` RGB satellite patches from ESA Sentinel-2 across 10 land-use/land-cover classes.
- **Stratified Split (`seed = 42`)**: Train `18,900` (70%), Validation `4,050` (15%), Test `4,050` (15%).

### 2.2 Baseline Model: Custom CNN (`src/models/custom_cnn.py`)
- Three `ConvBlock` stages (`3 -> 32 -> 64 -> 128`), each using `Conv2d(3x3, padding=1, bias=False) -> BatchNorm2d -> ReLU -> MaxPool2d(2)`.
- `AdaptiveAvgPool2d((1, 1)) -> Flatten -> Dropout(0.3) -> Linear(128, 10)`.
- **Total Parameters**: `94,762` (trained from scratch).

### 2.3 Transfer Learning: ResNet-18 (`src/models/resnet18.py`)
- ImageNet-1K pretrained `ResNet-18` (`11,181,642` parameters) with replaced `fc(512 -> 10)` head.
- **Phase 1**: Freeze `conv1`, `bn1`, `layer1`–`layer4`; train `fc` (`lr=1e-3`).
- **Phase 2**: Unfreeze `layer3`, `layer4`, `fc` (`backbone_lr=5e-5`, `head_lr=2e-4`, `CosineAnnealingLR`).

---

## 3. Explainability & OOD Reliability Layers
- **Grad-CAM (`src/explainability/gradcam.py`)**: Uses activation/gradient hooks on `features[-1].block[2]` (`16x16` for Custom CNN) and `backbone.layer4[-1]` (`2x2` for ResNet-18), normalizing CAMs to `[0, 1]` and resizing bilinearly to original dimensions.
- **OOD Detection (`src/inference/ood.py`, `src/inference/suitability.py`)**: Combines low-level structural sanity, ImageNet prototype cosine distance, penultimate-feature Mahalanobis distance (`ood_mahalanobis_*.pt`), and model-specific MSP thresholds (`0.60` / `0.40`) into 3 API statuses: `accepted`, `uncertain`, `potentially_unsupported`.
