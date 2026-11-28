# Grad-CAM Explainability Evaluation Report

## 1. Architecture & Target Layer Selection

| Model | Target Layer | Feature Map Size (64x64 input) | Upsampling Method |
|---|---|---|---|
| **Custom CNN** | `features[-1].block[2]` (ConvBlock 3 ReLU before MaxPool2d) | `16 x 16` | Bilinear interpolation to original size |
| **ResNet-18** | `backbone.layer4[-1]` (Final Residual Block) | `2 x 2` | Bilinear interpolation to original size |

## 2. Per-Class Verification Summary (10 EuroSAT Sample Tiles)

| True Class | Model | Predicted Class | Confidence | Feature Map | Raw CAM Max | Norm Std | Non-Zero (>0.05) | Latency (ms) | Prediction Invariant |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| AnnualCrop | `custom_cnn` | AnnualCrop | 0.6729 | `16x16` | 0.0177 | 0.2316 | 99.19% | 15.98 | PASS |
| AnnualCrop | `resnet18` | AnnualCrop | 0.9473 | `2x2` | 1.9551 | 0.3762 | 89.26% | 21.32 | PASS |
| Forest | `custom_cnn` | Forest | 0.6398 | `16x16` | 0.0166 | 0.2033 | 99.80% | 4.01 | PASS |
| Forest | `resnet18` | Forest | 0.9996 | `2x2` | 2.6656 | 0.3309 | 91.75% | 24.41 | PASS |
| HerbaceousVegetation | `custom_cnn` | AnnualCrop | 0.5493 | `16x16` | 0.0280 | 0.3117 | 82.69% | 3.58 | PASS |
| HerbaceousVegetation | `resnet18` | HerbaceousVegetation | 0.9998 | `2x2` | 2.8700 | 0.2891 | 83.47% | 18.51 | PASS |
| Highway | `custom_cnn` | Highway | 0.4185 | `16x16` | 0.0193 | 0.2628 | 63.50% | 4.17 | PASS |
| Highway | `resnet18` | Highway | 0.9968 | `2x2` | 2.7912 | 0.3072 | 85.55% | 17.41 | PASS |
| Industrial | `custom_cnn` | Industrial | 0.9601 | `16x16` | 0.0480 | 0.2568 | 73.49% | 3.46 | PASS |
| Industrial | `resnet18` | Industrial | 1.0000 | `2x2` | 2.5168 | 0.3017 | 90.87% | 18.10 | PASS |
| Pasture | `custom_cnn` | Pasture | 0.4413 | `16x16` | 0.0179 | 0.2651 | 87.67% | 4.10 | PASS |
| Pasture | `resnet18` | Pasture | 0.9631 | `2x2` | 1.9529 | 0.2905 | 90.87% | 22.42 | PASS |
| PermanentCrop | `custom_cnn` | PermanentCrop | 0.7347 | `16x16` | 0.0220 | 0.1663 | 98.95% | 4.34 | PASS |
| PermanentCrop | `resnet18` | PermanentCrop | 0.9884 | `2x2` | 1.9294 | 0.3473 | 90.11% | 16.97 | PASS |
| Residential | `custom_cnn` | Residential | 0.9548 | `16x16` | 0.0329 | 0.2458 | 88.60% | 3.57 | PASS |
| Residential | `resnet18` | Residential | 1.0000 | `2x2` | 4.0947 | 0.3591 | 89.67% | 16.61 | PASS |
| River | `custom_cnn` | Highway | 0.2989 | `16x16` | 0.0116 | 0.2461 | 72.90% | 3.43 | PASS |
| River | `resnet18` | River | 0.9638 | `2x2` | 2.2584 | 0.3004 | 92.11% | 18.61 | PASS |
| SeaLake | `custom_cnn` | SeaLake | 0.9353 | `16x16` | 0.0294 | 0.2634 | 99.27% | 3.96 | PASS |
| SeaLake | `resnet18` | SeaLake | 0.9986 | `2x2` | 2.0899 | 0.2998 | 88.72% | 16.61 | PASS |

## 3. Verification Checks

- **All heatmaps non-blank & finite**: PASS (20/20 runs produced positive activation gradients).
- **Prediction invariance (model weights & `/predict` outputs untouched)**: PASS.
- **Average Grad-CAM CPU latency**: Custom CNN = `5.06 ms`, ResNet-18 = `19.10 ms`.
- **Visual comparison figure**: `reports/final/gradcam_comparison_grid.png`.

## 4. Scientific Limitations & Responsible Interpretation

1. **Not Proof of Model Correctness**: Grad-CAM highlights image regions with positive gradient contribution toward the selected logit. Even a misclassified tile or an out-of-distribution image will produce a highlighted heatmap.
2. **Spatial Resolution Trade-off on 64x64 Tiles**: ResNet-18's standard stride-32 downsampling reduces a `64 x 64` input to a `2 x 2` activation map at `layer4[-1]`, yielding coarse quadrant-level localization after bilinear upsampling, whereas Custom CNN's `16 x 16` pre-pool activation map resolves finer linear features such as highways and rivers.
3. **Post-Hoc Local Gradient Approximation**: Channel-wise global-average-pooled gradients summarize sensitivity at a single layer and do not capture non-linear multi-layer interactions or negative evidence suppressed by ReLU.
