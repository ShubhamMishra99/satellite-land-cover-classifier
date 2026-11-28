# Out-of-Distribution (OOD) Detection Methodology

## 1. Motivation
Standard closed-set Softmax classifiers project every input onto the 10 training classes, often assigning high Softmax probability to unrelated photographs (dogs, human portraits, indoor rooms, food, documents) or synthetic noise. Maximum Softmax Probability (MSP) alone fails reliably on OOD inputs.

## 2. Leakage-Free Experimental Design
All datasets were strictly separated by role:
- **Fitting Split (`EuroSAT train`, N = 18,900)**: Used exclusively to fit class-conditional Mahalanobis centroids $\hat{\mu}_c$, tied regularized covariance precision $\hat{\Sigma}^{-1}$, and ImageNet domain prototypes.
- **OOD Calibration Split (`2,025 ID` + `210 OOD`)**: First stratified half of `EuroSAT val` (seed 42) + 200 disjoint CIFAR-10 test images + 10 synthetic OOD images (documents, geometric shapes, noise, solids). Used to select Mahalanobis normalization (`raw` vs `L2`) and calibrate operating thresholds.
- **OOD Validation Split (`2,025 ID` + `210 OOD`)**: Second stratified half of `EuroSAT val` + 200 disjoint CIFAR-10 images + 10 distinct synthetic OOD images. Used to verify threshold generalization before touching the test set.
- **Final Untouched Test Split (`4,050 ID` + `420 OOD`)**: Original held-out `EuroSAT test` split + 400 disjoint CIFAR-10 test images + 6 repository OOD fixtures (`dog_golden_retriever.jpg`, `human_portrait.jpg`, `indoor_living_room.jpg`, `food_pasta_plate.jpg`, `blank_white.jpg`, `random_uniform_noise.jpg`) + 14 unseen synthetic OOD images.

## 3. Compared Methods (`src/inference/ood.py`)
1. **MSP (Baseline)**: $\max_c \text{softmax}(f(x))_c$ (ResNet-18 $\tau=0.60$, Custom CNN $\tau=0.40$).
2. **Energy-Based Score (Liu et al., 2020)**: $S_{\text{energy}}(x) = T \log \sum_c \exp(f_c(x)/T)$ with $T=1.0$.
3. **Mahalanobis Feature Distance (Lee et al., 2018)**: $S_{\text{mahal}}(x) = -\sqrt{\min_c (h(x) - \hat{\mu}_c)^T \hat{\Sigma}^{-1} (h(x) - \hat{\mu}_c)}$ in penultimate feature space ($D=128$ raw for Custom CNN; $D=512$ L2-normalized for ResNet-18, selected on calibration).
4. **Suitability Pre-Filter (`src/inference/suitability.py`)**: Stage 1 structural sanity (pixel variance, Shannon entropy, Laplacian high-frequency bound) + Stage 2 cosine distance to ImageNet ResNet-18 EuroSAT prototypes.

## 4. Untouched Test Set Results (4,050 ID vs 420 OOD)

| Model | Method | Calib. Threshold | Test AUROC | AUPR-In | AUPR-Out | FPR@95TPR | ID FRR | OOD FAR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `custom_cnn` | `msp` | 0.4000 | 0.6804 | 0.9458 | 0.1985 | 0.8095 | 10.52% | 70.48% |
| `custom_cnn` | `energy` | 2.5079 | 0.5535 | 0.9241 | 0.0987 | 0.9952 | 0.74% | 100.00% |
| `custom_cnn` | `mahalanobis` | -17.3000 | **0.9971** | 0.9997 | 0.9744 | **0.0119** | 2.91% | 1.67% |
| `custom_cnn` | `suitability_prototype` | 0.6109 | **0.9983** | 0.9998 | 0.9743 | **0.0071** | 1.28% | 1.67% |
| `resnet18` | `msp` | 0.6000 | 0.8697 | 0.9829 | 0.3839 | 0.6452 | 3.36% | 73.33% |
| `resnet18` | `energy` | 3.7428 | 0.9323 | 0.9916 | 0.6327 | 0.3333 | 4.64% | 35.00% |
| `resnet18` | `mahalanobis` | -28.5212 | **0.9831** | 0.9977 | 0.9079 | **0.0833** | 2.96% | 14.29% |
| `resnet18` | `suitability_prototype` | 0.6109 | **0.9983** | 0.9998 | 0.9743 | **0.0071** | 1.28% | 1.67% |

### Hybrid Production Gate (`hybrid_mahalanobis_suitability`)
Combining the Suitability Pre-Filter with penultimate-feature Mahalanobis gating (`configs/ood_config.yaml`):
- **Custom CNN**: EuroSAT FRR = **4.00%**, OOD FAR = **0.00%** (0/420 false acceptances), Balanced Accuracy = **98.00%**.
- **ResNet-18**: EuroSAT FRR = **4.20%**, OOD FAR = **1.19%** (5/420 false acceptances), Balanced Accuracy = **97.30%**.

## 5. Key Findings & Failure Analysis
- **Why Energy failed on Custom CNN**: Custom CNN is a 94K-parameter network trained from scratch without logit regularization; certain OOD textures trigger large positive logit norms, lowering AUROC to `0.5535` (worse than MSP `0.6804`). On ResNet-18, Energy improved AUROC from `0.8697` (MSP) to `0.9323`.
- **Why Mahalanobis excelled**: Measuring distance to class-conditional Gaussian feature clusters in penultimate space directly captures off-manifold inputs (`0.9971` AUROC on Custom CNN, `0.9831` on ResNet-18).
- **Remaining Failure Cases**: Under ResNet-18's hybrid gate, 5 out of 420 OOD test images (`cifar_056_deer.jpg`, `cifar_144_airplane.jpg`, `cifar_216_ship.jpg`, `cifar_261_airplane.jpg`, `cifar_314_airplane.jpg`) were falsely accepted because uniform blue sky/water and green grass textures overlap visually with `SeaLake` and `Pasture`.
