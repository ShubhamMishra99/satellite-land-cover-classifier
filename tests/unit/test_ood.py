"""Unit tests for OOD scoring (MSP, Energy, Mahalanobis), calibration, and metrics."""

import numpy as np
import pytest
import torch

from src.inference.ood import (
    MahalanobisOODDetector,
    calibrate_optimal_balanced_threshold,
    calibrate_threshold_for_target_frr,
    compute_energy_score,
    compute_msp_score,
    compute_ood_metrics,
    extract_features_and_logits,
)
from src.models.custom_cnn import CustomCNN
from src.models.resnet18 import ResNet18Transfer


def test_msp_and_energy_scoring_monotonicity():
    """Verify MSP and Energy assign higher ID scores to sharp confident logits vs flat logits."""
    confident_logits = torch.tensor([[8.0, 0.1, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    flat_logits = torch.zeros((1, 10))

    msp_id = compute_msp_score(confident_logits)[0]
    msp_ood = compute_msp_score(flat_logits)[0]
    assert msp_id > 0.9
    assert msp_ood == pytest.approx(0.1, abs=1e-4)
    assert msp_id > msp_ood

    eng_id = compute_energy_score(confident_logits, temperature=1.0)[0]
    eng_ood = compute_energy_score(flat_logits, temperature=1.0)[0]
    assert eng_id > eng_ood


def test_mahalanobis_fit_score_save_load(tmp_path):
    """Verify MahalanobisOODDetector separates in-distribution clusters from far OOD points."""
    rng = np.random.default_rng(42)
    num_classes = 4
    dim = 16
    feats = []
    labels = []
    for c in range(num_classes):
        center = np.zeros(dim)
        center[c * 4] = 5.0
        samples = rng.normal(loc=center, scale=0.3, size=(40, dim))
        feats.append(samples)
        labels.extend([c] * 40)

    X = np.vstack(feats)
    y = np.array(labels)

    det = MahalanobisOODDetector().fit(X, y, num_classes=num_classes, normalize_features=False)
    assert det.is_fitted

    id_query = np.zeros((5, dim))
    id_query[:, 0] = 5.0
    ood_query = np.full((5, dim), -8.0)

    id_scores = det.score(id_query)
    ood_scores = det.score(ood_query)
    assert np.all(id_scores > ood_scores)

    # Save & reload roundtrip
    ckpt = tmp_path / "mahal.pt"
    det.save(ckpt)
    loaded = MahalanobisOODDetector.load(ckpt)
    assert np.allclose(loaded.score(id_query), id_scores)
    assert np.allclose(loaded.score(ood_query), ood_scores)


def test_ood_metrics_and_calibration_without_leakage():
    """Verify AUROC, AUPR-In, AUPR-Out, FPR@95TPR, FRR, FAR, and calibration helpers."""
    rng = np.random.default_rng(7)
    id_scores = rng.normal(loc=2.0, scale=0.4, size=200)
    ood_scores = rng.normal(loc=-1.0, scale=0.5, size=100)

    th_5 = calibrate_threshold_for_target_frr(id_scores, target_frr=0.05)
    th_bal = calibrate_optimal_balanced_threshold(id_scores, ood_scores, max_id_frr=0.06)

    metrics = compute_ood_metrics(id_scores, ood_scores, threshold=th_bal)
    assert metrics["auroc"] > 0.98
    assert metrics["aupr_in"] > 0.98
    assert metrics["aupr_out"] > 0.98
    assert metrics["fpr_at_95_tpr"] < 0.05
    assert metrics["frr_id"] <= 0.07
    assert metrics["far_ood"] < 0.05
    assert th_5 < 2.0


@pytest.mark.parametrize("model_cls", [CustomCNN, lambda: ResNet18Transfer(num_classes=10, pretrained=False)])
def test_extract_features_and_logits_shapes(model_cls):
    """Verify penultimate feature dimensions and logit shapes for both architectures."""
    model = model_cls()
    model.eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.inference_mode():
        feats, logits = extract_features_and_logits(model, x)
        direct_logits = model(x)
    assert logits.shape == (2, 10)
    assert torch.allclose(logits, direct_logits, atol=1e-5)
    expected_dim = 128 if isinstance(model, CustomCNN) else 512
    assert feats.shape == (2, expected_dim)
