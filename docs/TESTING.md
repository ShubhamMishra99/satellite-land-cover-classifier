# Testing Guide & Verification Summary

## 1. Test Suites

### Backend Unit, API & Integration Tests (`pytest`)
Run the complete Python test suite:
```bash
pytest tests/ -v
```
Coverage includes:
- **Unit tests (`tests/unit/`)**:
  - `test_setup.py`: canonical classes, image dimensions, YAML configs.
  - `test_dataset.py` & `test_dataloader.py`: EuroSAT validation, leakage-free stratified splits, deterministic val/test loaders.
  - `test_transforms.py`: train augmentations & deterministic eval/inference transforms.
  - `test_custom_cnn.py` & `test_resnet18.py`: architecture shapes, parameter counts, Phase 1/Phase 2 freezing logic.
  - `test_training_metrics.py` & `test_evaluation.py`: Macro F1, confusion matrices, zero-division safety, weight immutability.
  - `test_predict_image.py`: image validation, RGBA/grayscale conversion, synthetic checkpoint roundtrips.
  - `test_gradcam.py`: target layer resolution, spatial dimensions, non-blank heatmaps, frozen-backbone Grad-CAM, prediction & weight invariance.
  - `test_ood.py`: MSP & Energy monotonicity, Mahalanobis fit/score/save/load, leakage-free calibration, AUROC/AUPR/FPR@95TPR.
  - `test_uncertainty.py`: threshold boundary behavior (`accepted` / `uncertain` / `potentially_unsupported`), OOD fixtures.
  - `test_model_management.py`: SHA-256 verification, `--allow-missing`, graceful degraded `/health` & HTTP 503 `/predict`.
- **API tests (`tests/api/test_endpoints.py`)**:
  - `/health`, `/classes`, `/samples`, `/predict` (ResNet-18, Custom CNN, empty/corrupt/invalid model), `/explain` (both models, target class override, validation), and OOD fixture rejection.
- **Integration tests (`tests/integration/test_end_to_end.py`)**:
  - Full `/health` -> `/classes` -> `/model-metrics` -> `/predict` -> `/explain` -> `/predict` invariance workflow, plus blank/noise OOD rejection.

*CI Compatibility*: `tests/conftest.py` automatically creates lightweight synthetic checkpoints in a temporary directory if `models/*.pt` are absent, allowing full CI execution without downloading the 27,000-image dataset or 128 MB checkpoints.

### Frontend Tests & Build (`Vitest` + `tsc` + `Vite`)
```bash
cd frontend
npm test
npx tsc --noEmit
npm run build
```
`frontend/src/__tests__/ClassifierWorkspace.test.tsx` tests image upload, client-side size validation, model tab switching, `accepted` / `uncertain` / `potentially_unsupported` OOD UI states, and Grad-CAM explanation rendering.

### Model Checksum & Production Endpoint Verification
```bash
python scripts/download_models.py --verify-only
python scripts/evaluate_models.py --output-dir reports/final
python scripts/evaluate_gradcam.py
```
