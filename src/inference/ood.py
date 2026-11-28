"""Out-of-Distribution (OOD) detection methods, calibration, and evaluation metrics.

Implements and compares three OOD detection paradigms for Custom CNN and ResNet-18:
1. Maximum Softmax Probability (MSP) - Hendrycks & Gimpel (2017) baseline.
2. Energy-based OOD Scoring - Liu et al. (2020), using negative free energy
   S_energy(x) = T * logsumexp(logits / T) so higher values indicate in-distribution.
3. Mahalanobis Feature Distance - Lee et al. (2018), fitting class centroids and
   tied regularized precision matrix on penultimate embeddings from the training split.

All scoring functions expose a unified convention where higher score = more
in-distribution (ID), alongside raw distance / energy values for transparency.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn as nn

from src.constants import EUROSAT_CLASSES, MODELS_DIR, NUM_CLASSES

logger = logging.getLogger(__name__)


def extract_features_and_logits(
    model: nn.Module,
    tensor: torch.Tensor,
    model_name: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract penultimate feature embeddings and raw logits in one forward pass.

    Supports CustomCNN (128-d pooled features) and ResNet18Transfer (512-d avgpool features).
    """
    unwrapped = model.module if hasattr(model, "module") else model

    # CustomCNN path
    if hasattr(unwrapped, "features") and hasattr(unwrapped, "global_pool") and hasattr(unwrapped, "classifier"):
        x = unwrapped.features(tensor)
        pooled = unwrapped.global_pool(x)
        feats = torch.flatten(pooled, 1)
        logits = unwrapped.classifier(pooled)
        return feats, logits

    # ResNet18Transfer path
    if hasattr(unwrapped, "backbone"):
        bb = unwrapped.backbone
        if all(hasattr(bb, attr) for attr in ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool", "fc")):
            x = bb.conv1(tensor)
            x = bb.bn1(x)
            x = bb.relu(x)
            x = bb.maxpool(x)
            x = bb.layer1(x)
            x = bb.layer2(x)
            x = bb.layer3(x)
            x = bb.layer4(x)
            x = bb.avgpool(x)
            feats = torch.flatten(x, 1)
            logits = bb.fc(feats)
            return feats, logits

    # Fallback: use logits directly as features if custom mock model
    logits = unwrapped(tensor)
    return logits, logits


def compute_msp_score(logits: torch.Tensor) -> np.ndarray:
    """Compute Maximum Softmax Probability (higher = more in-distribution)."""
    probs = torch.softmax(logits, dim=1)
    msp, _ = torch.max(probs, dim=1)
    return msp.detach().cpu().numpy().astype(np.float64)


def compute_energy_score(logits: torch.Tensor, temperature: float = 1.0) -> np.ndarray:
    """Compute negative free energy score T * logsumexp(logits / T).

    Higher values indicate higher data density (more in-distribution).
    """
    if temperature <= 0:
        raise ValueError(f"Temperature must be positive, got {temperature}")
    scaled = logits / float(temperature)
    neg_energy = float(temperature) * torch.logsumexp(scaled, dim=1)
    return neg_energy.detach().cpu().numpy().astype(np.float64)


@dataclass
class MahalanobisState:
    """Fitted class means and tied precision matrix for Mahalanobis OOD scoring."""

    class_means: np.ndarray       # shape [C, D]
    precision: np.ndarray         # shape [D, D]
    normalize_features: bool
    feature_dim: int
    num_classes: int
    reg_eps: float
    model_name: str


class MahalanobisOODDetector:
    """Class-conditional Mahalanobis distance OOD scorer in penultimate feature space."""

    def __init__(self, state: Optional[MahalanobisState] = None):
        self.state = state

    @property
    def is_fitted(self) -> bool:
        return self.state is not None

    @staticmethod
    def _prepare_features(features: np.ndarray, normalize_features: bool) -> np.ndarray:
        arr = np.asarray(features, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if normalize_features:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr / np.maximum(norms, 1e-8)
        return arr

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        num_classes: int = NUM_CLASSES,
        normalize_features: bool = False,
        reg_alpha: float = 1e-3,
        model_name: str = "unknown",
    ) -> "MahalanobisOODDetector":
        """Fit class centroids and regularized tied covariance inverse on training features."""
        feats = self._prepare_features(features, normalize_features)
        y = np.asarray(labels, dtype=np.int64).ravel()
        if len(feats) != len(y):
            raise ValueError(f"Feature count ({len(feats)}) != label count ({len(y)}).")

        dim = feats.shape[1]
        class_means = np.zeros((num_classes, dim), dtype=np.float64)
        centered_parts = []

        for c in range(num_classes):
            mask = y == c
            if not np.any(mask):
                raise ValueError(f"Class {c} has 0 samples in training features.")
            c_feats = feats[mask]
            mu_c = np.mean(c_feats, axis=0)
            class_means[c] = mu_c
            centered_parts.append(c_feats - mu_c)

        centered = np.vstack(centered_parts)
        cov = (centered.T @ centered) / max(len(centered), 1)
        avg_var = float(np.trace(cov) / max(dim, 1))
        reg_eps = max(reg_alpha * avg_var, 1e-6)
        cov_reg = cov + reg_eps * np.eye(dim, dtype=np.float64)
        precision = np.linalg.pinv(cov_reg, hermitian=True)

        self.state = MahalanobisState(
            class_means=class_means,
            precision=precision,
            normalize_features=normalize_features,
            feature_dim=dim,
            num_classes=num_classes,
            reg_eps=reg_eps,
            model_name=model_name,
        )
        return self

    def compute_distances(self, features: Union[np.ndarray, torch.Tensor]) -> Tuple[np.ndarray, np.ndarray]:
        """Compute minimum Mahalanobis distance and nearest class index for each sample.

        Returns:
            Tuple of (min_distances [B], nearest_class_indices [B]).
        """
        if self.state is None:
            raise RuntimeError("MahalanobisOODDetector must be fitted or loaded before scoring.")

        if isinstance(features, torch.Tensor):
            feats_np = features.detach().cpu().numpy()
        else:
            feats_np = features

        x = self._prepare_features(feats_np, self.state.normalize_features)  # [B, D]
        dists_sq = []
        for c in range(self.state.num_classes):
            diff = x - self.state.class_means[c]  # [B, D]
            # (diff @ P) * diff summed over D
            d2 = np.sum((diff @ self.state.precision) * diff, axis=1)
            dists_sq.append(np.maximum(d2, 0.0))

        dists_sq_mat = np.stack(dists_sq, axis=1)  # [B, C]
        nearest_cls = np.argmin(dists_sq_mat, axis=1)
        min_dist = np.sqrt(dists_sq_mat[np.arange(len(x)), nearest_cls])
        return min_dist.astype(np.float64), nearest_cls

    def score(self, features: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        """Return negative Mahalanobis distance (-D_M) so higher = more in-distribution."""
        min_dist, _ = self.compute_distances(features)
        return -min_dist

    def save(self, filepath: Union[str, Path]) -> Path:
        """Save fitted Mahalanobis state to disk."""
        if self.state is None:
            raise RuntimeError("Cannot save unfitted MahalanobisOODDetector.")
        out = Path(filepath)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "class_means": torch.from_numpy(self.state.class_means),
                "precision": torch.from_numpy(self.state.precision),
                "normalize_features": self.state.normalize_features,
                "feature_dim": self.state.feature_dim,
                "num_classes": self.state.num_classes,
                "reg_eps": self.state.reg_eps,
                "model_name": self.state.model_name,
            },
            out,
        )
        return out

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "MahalanobisOODDetector":
        """Load fitted Mahalanobis state from disk."""
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Mahalanobis OOD state not found at: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        state = MahalanobisState(
            class_means=payload["class_means"].numpy().astype(np.float64),
            precision=payload["precision"].numpy().astype(np.float64),
            normalize_features=bool(payload.get("normalize_features", False)),
            feature_dim=int(payload["feature_dim"]),
            num_classes=int(payload["num_classes"]),
            reg_eps=float(payload["reg_eps"]),
            model_name=str(payload.get("model_name", "unknown")),
        )
        return cls(state=state)


def compute_ood_metrics(
    id_scores: Sequence[float],
    ood_scores: Sequence[float],
    threshold: Optional[float] = None,
) -> Dict[str, float]:
    """Compute standard OOD detection benchmark metrics.

    Convention: higher score = more likely In-Distribution (ID).

    Args:
        id_scores: Scores on in-distribution samples (label = 1).
        ood_scores: Scores on out-of-distribution samples (label = 0).
        threshold: Optional operating threshold where score >= threshold is accepted as ID.
                   If omitted, uses threshold achieving 95% TPR on ID samples.

    Returns:
        Dictionary with auroc, aupr_in, aupr_out, fpr_at_95_tpr, threshold_95tpr,
        and at the operating threshold: threshold, detection_accuracy, balanced_accuracy,
        frr_id (false rejection rate on ID), far_ood (false acceptance rate on OOD).
    """
    id_arr = np.asarray(id_scores, dtype=np.float64).ravel()
    ood_arr = np.asarray(ood_scores, dtype=np.float64).ravel()

    if len(id_arr) == 0 or len(ood_arr) == 0:
        raise ValueError("Both id_scores and ood_scores must be non-empty.")

    y_true = np.concatenate([np.ones(len(id_arr), dtype=np.int64), np.zeros(len(ood_arr), dtype=np.int64)])
    scores = np.concatenate([id_arr, ood_arr])

    auroc = float(roc_auc_score(y_true, scores))
    aupr_in = float(average_precision_score(y_true, scores))
    aupr_out = float(average_precision_score(1 - y_true, -scores))

    # Threshold yielding 95% True Positive Rate on ID (5th percentile of ID scores)
    tau_95 = float(np.quantile(id_arr, 0.05))
    fpr_at_95_tpr = float(np.mean(ood_arr >= tau_95))

    op_thresh = tau_95 if threshold is None else float(threshold)
    id_accepted = id_arr >= op_thresh
    ood_rejected = ood_arr < op_thresh

    tpr_id = float(np.mean(id_accepted))
    tnr_ood = float(np.mean(ood_rejected))
    frr_id = float(1.0 - tpr_id)
    far_ood = float(1.0 - tnr_ood)
    det_acc = float((np.sum(id_accepted) + np.sum(ood_rejected)) / (len(id_arr) + len(ood_arr)))
    bal_acc = float(0.5 * (tpr_id + tnr_ood))

    return {
        "auroc": round(auroc, 4),
        "aupr_in": round(aupr_in, 4),
        "aupr_out": round(aupr_out, 4),
        "fpr_at_95_tpr": round(fpr_at_95_tpr, 4),
        "threshold_95tpr": round(tau_95, 4),
        "threshold": round(op_thresh, 4),
        "detection_accuracy": round(det_acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "frr_id": round(frr_id, 4),
        "far_ood": round(far_ood, 4),
    }


def calibrate_threshold_for_target_frr(
    calib_id_scores: Sequence[float],
    target_frr: float = 0.05,
) -> float:
    """Calibrate an OOD acceptance threshold strictly on calibration ID data."""
    if not (0.0 < target_frr < 1.0):
        raise ValueError(f"target_frr must be in (0, 1), got {target_frr}")
    arr = np.asarray(calib_id_scores, dtype=np.float64).ravel()
    return float(np.quantile(arr, target_frr))


def calibrate_optimal_balanced_threshold(
    calib_id_scores: Sequence[float],
    calib_ood_scores: Sequence[float],
    max_id_frr: float = 0.08,
) -> float:
    """Select threshold on calibration split maximizing balanced accuracy subject to FRR <= max_id_frr."""
    id_arr = np.asarray(calib_id_scores, dtype=np.float64).ravel()
    ood_arr = np.asarray(calib_ood_scores, dtype=np.float64).ravel()

    candidates = np.unique(np.quantile(id_arr, np.linspace(0.005, max_id_frr, 80)))
    best_thresh = float(candidates[0])
    best_score = -1.0

    for th in candidates:
        tpr = float(np.mean(id_arr >= th))
        tnr = float(np.mean(ood_arr < th))
        bal_acc = 0.5 * (tpr + tnr)
        if bal_acc > best_score:
            best_score = bal_acc
            best_thresh = float(th)

    return best_thresh
