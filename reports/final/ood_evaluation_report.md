# Out-of-Distribution (OOD) Detection Evaluation Report

## 1. Leakage-Free Experimental Protocol

Strict zero-leakage OOD partitioning: EuroSAT train (18,900) used exclusively for fitting Mahalanobis statistics & suitability prototypes; EuroSAT val (4,050) stratified 50/50 into calibration (2,025) and validation (2,025); EuroSAT test (4,050) kept untouched for final evaluation. OOD images use strictly disjoint CIFAR-10 test indices + distinct synthetic documents/geometric/noise/solid images + repo fixtures reserved for final test only.

| Partition | In-Distribution (EuroSAT RGB) | Out-of-Distribution (OOD) | Role |
|---|---:|---:|---|
| **Fit / Reference** | 18,900 (`train`) | 0 | Fit Mahalanobis centroids/covariance & ImageNet prototypes |
| **OOD Calibration** | 2,025 (`val` half 1) | 210 (200 CIFAR-10 + 10 synthetic) | Tune OOD thresholds & choose Mahalanobis normalization |
| **OOD Validation** | 2,025 (`val` half 2) | 210 (200 CIFAR-10 + 10 synthetic) | Validate threshold generalization before testing |
| **Final OOD Test** | 4,050 (`test` untouched) | 420 (400 CIFAR-10 + 6 repo fixtures + 14 synthetic) | Single untouched final benchmark |

## 2. Method Comparison on Final Untouched Test Set (4,050 ID vs 420 OOD)

| Model | Method | Threshold | Val AUROC | Test AUROC | AUPR-In | AUPR-Out | FPR@95TPR | Det. Acc | Bal. Acc | ID FRR | OOD FAR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `custom_cnn` | `msp` | 0.4000 | 0.6451 | **0.6804** | 0.9458 | 0.1985 | 0.8095 | 0.8385 | 0.5950 | 10.52% | 70.48% |
| `custom_cnn` | `energy` | 2.5079 | 0.5334 | **0.5535** | 0.9241 | 0.0987 | 0.9952 | 0.8993 | 0.4963 | 0.74% | 100.00% |
| `custom_cnn` | `mahalanobis` | -17.3000 | 0.9982 | **0.9971** | 0.9997 | 0.9744 | 0.0119 | 0.9720 | 0.9771 | 2.91% | 1.67% |
| `custom_cnn` | `suitability_prototype` | 0.6109 | 0.9980 | **0.9983** | 0.9998 | 0.9743 | 0.0071 | 0.9868 | 0.9852 | 1.28% | 1.67% |
| `resnet18` | `msp` | 0.6000 | 0.8775 | **0.8697** | 0.9829 | 0.3839 | 0.6452 | 0.9007 | 0.6165 | 3.36% | 73.33% |
| `resnet18` | `energy` | 3.7428 | 0.9308 | **0.9323** | 0.9916 | 0.6327 | 0.3333 | 0.9251 | 0.8018 | 4.64% | 35.00% |
| `resnet18` | `mahalanobis` | -28.5212 | 0.9832 | **0.9831** | 0.9977 | 0.9079 | 0.0833 | 0.9597 | 0.9138 | 2.96% | 14.29% |
| `resnet18` | `suitability_prototype` | 0.6109 | 0.9980 | **0.9983** | 0.9998 | 0.9743 | 0.0071 | 0.9868 | 0.9852 | 1.28% | 1.67% |

## 3. Hybrid Gate Evaluation (Suitability Pre-Filter + Best Validated Model-Native Score)

| Model | Native Method | Native Thresh | Suitability Dist Thresh | EuroSAT FRR | OOD FAR | Balanced Acc | Det. Acc |
|---|---|---:|---:|---:|---:|---:|---:|
| `custom_cnn` | `mahalanobis` | -17.3000 | 0.3891 | 4.00% | 0.00% | 0.9800 | 0.9638 |
| `resnet18` | `mahalanobis` | -28.5212 | 0.3891 | 4.20% | 1.19% | 0.9730 | 0.9609 |

## 4. Scientific Honesty: Failure Cases & Limitations

No OOD detector achieves 0% error across arbitrary natural imagery. Below are concrete test OOD images still falsely accepted under the hybrid gate:

### `custom_cnn` False-Accepted OOD Test Samples (0 / 420)
- None (0 false acceptances on test OOD set).

### `resnet18` False-Accepted OOD Test Samples (5 / 420)
- `data\ood_generated\test\cifar_056_deer.jpg` (`natural_deer`) — native=-27.1423, suitability=0.6212
- `data\ood_generated\test\cifar_144_airplane.jpg` (`natural_airplane`) — native=-27.3098, suitability=0.6624
- `data\ood_generated\test\cifar_216_ship.jpg` (`natural_ship`) — native=-28.0010, suitability=0.6733
- `data\ood_generated\test\cifar_261_airplane.jpg` (`natural_airplane`) — native=-26.3820, suitability=0.6619
- `data\ood_generated\test\cifar_314_airplane.jpg` (`natural_airplane`) — native=-28.3527, suitability=0.6180

- **ROC Comparison Figure**: `reports/final/ood_roc_comparison.png`
- **Calibrated Config**: `C:/Users/DELL/OneDrive/Desktop/College/OJT/configs/ood_config.yaml`