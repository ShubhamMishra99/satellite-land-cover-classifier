# Model Card — Satellite Land-Use Classifier (EuroSAT RGB)

## Model Details
- **Project**: Satellite Land-Use Classifier (Earth Observer)
- **Models**:
  1. **Custom CNN Baseline (`CustomCNN`)**: 3-block convolutional network (`32 -> 64 -> 128` channels) with BatchNorm, ReLU, MaxPool2d, Global Average Pooling, Dropout (`0.3`), and 10-class linear head (**94,762** parameters, trained from scratch).
  2. **ResNet-18 Transfer Learning (`ResNet18Transfer`)**: ImageNet-1K pretrained ResNet-18 (`11,181,642` parameters) with 10-class linear head; staged fine-tuning (Phase 1: head only; Phase 2: `layer3`, `layer4`, `fc`).
- **Input Specification**: `64 x 64` RGB satellite imagery normalized with empirical EuroSAT RGB statistics (`mean = [0.3444, 0.3803, 0.4078]`, `std = [0.2026, 0.1368, 0.1156]`).
- **Output Classes (10)**: `AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Highway`, `Industrial`, `Pasture`, `PermanentCrop`, `Residential`, `River`, `SeaLake`.

## Dataset & Split
- **Dataset**: EuroSAT RGB (27,000 Sentinel-2 optical satellite tiles covering 13 European countries).
- **Stratified Split (Seed 42)**:
  - Training: `18,900` (70%)
  - Validation: `4,050` (15%)
  - Held-Out Test: `4,050` (15%, untouched during training, early stopping, and OOD threshold calibration)

## Quantitative Evaluation (Held-Out Test Set, N = 4,050)

| Metric | Custom CNN | ResNet-18 |
|---|---:|---:|
| Accuracy | **75.31%** | **94.99%** |
| Macro Precision | 0.7481 | 0.9484 |
| Macro Recall | 0.7485 | 0.9472 |
| Macro F1-Score | **0.7406** | **0.9477** |
| Weighted F1-Score | 0.7503 | 0.9497 |
| Parameters | 94,762 | 11,181,642 |
| Batch CPU Latency / Image | 0.73 ms | 1.25 ms |
| End-to-End API CPU Latency / Image | 11.40 ms | 16.95 ms |
| Full Checkpoint Size | 1.11 MiB | 122.86 MiB |
| Slim Inference Weights Size | 0.37 MiB | 42.73 MiB |

## Explainability & Reliability
- **Grad-CAM**: Visualizes spatial regions contributing positively to a target class logit (`features[-1].block[2]` at `16x16` for Custom CNN; `backbone.layer4[-1]` at `2x2` for ResNet-18).
- **Out-of-Distribution (OOD) Guard**: Hybrid pipeline combining structural sanity checks, ImageNet prototype cosine distance (`suitability_prototypes.pt`), penultimate-feature Mahalanobis distance (`ood_mahalanobis_*.pt`), and calibrated MSP thresholds (`0.60` ResNet-18, `0.40` Custom CNN).

## Intended Use & Limitations
- **Intended Use**: Academic demonstration, remote-sensing education, and Sentinel-2 RGB land-cover classification research.
- **Limitations**:
  1. Closed-set classifier trained exclusively on European Sentinel-2 `64x64` RGB tiles; non-European biomes, different sensor GSDs, clouds, or oblique drone photos may suffer domain shift.
  2. ResNet-18 `layer4` reduces `64x64` inputs to a `2x2` activation map, limiting Grad-CAM spatial granularity.
  3. OOD detection reduces but does not eliminate false acceptance when OOD photos mimic satellite textures (e.g., open sky/water in airplane/ship photos).
