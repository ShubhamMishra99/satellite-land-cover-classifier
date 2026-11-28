"""Shared pytest fixtures enabling full API & unit tests in CI without large model downloads."""

import os
from pathlib import Path
import pytest
import torch

from src.constants import MODELS_DIR
from src.models.custom_cnn import CustomCNN
from src.models.resnet18 import ResNet18Transfer
from src.training.checkpoint import save_checkpoint


@pytest.fixture(scope="session", autouse=True)
def ensure_ci_mock_checkpoints_if_missing(tmp_path_factory):
    """Create lightweight synthetic checkpoints when trained .pt weights are absent (e.g., CI)."""
    resnet_ckpt = MODELS_DIR / "resnet18_best.pt"
    cnn_ckpt = MODELS_DIR / "custom_cnn_best.pt"

    if resnet_ckpt.exists() and cnn_ckpt.exists():
        yield
        return

    ci_models_dir = tmp_path_factory.mktemp("ci_models")
    torch.manual_seed(42)

    cnn = CustomCNN(num_classes=10)
    save_checkpoint(
        model=cnn,
        epoch=1,
        best_val_macro_f1=0.74,
        config={"model": {"name": "custom_cnn", "num_classes": 10}},
        filepath=ci_models_dir / "custom_cnn_best.pt",
    )

    resnet = ResNet18Transfer(num_classes=10, pretrained=False)
    save_checkpoint(
        model=resnet,
        epoch=1,
        best_val_macro_f1=0.94,
        config={"model": {"name": "resnet18", "num_classes": 10, "pretrained": False}},
        filepath=ci_models_dir / "resnet18_best.pt",
    )

    os.environ["MODELS_DIR"] = str(ci_models_dir)
    from app.services.model_service import ModelService
    ModelService.reset_instance()
    try:
        yield
    finally:
        os.environ.pop("MODELS_DIR", None)
        ModelService.reset_instance()
