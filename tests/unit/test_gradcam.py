"""Unit tests for Grad-CAM visual explainability across Custom CNN and ResNet-18."""

import base64
import io
import numpy as np
from PIL import Image
import pytest
import torch

from src.constants import EUROSAT_CLASSES, MODELS_DIR, RAW_DATA_DIR
from src.explainability.gradcam import (
    GradCAMExplainer,
    generate_gradcam_explanation,
    resolve_target_layer,
)
from src.inference.predictor import load_and_preprocess_image, load_trained_model, predict_single_tensor
from src.models.custom_cnn import CustomCNN
from src.models.resnet18 import ResNet18Transfer


def _make_textured_rgb_image(width: int = 96, height: int = 80) -> Image.Image:
    """Create a synthetic non-uniform RGB image with distinct spatial regions."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[: height // 2, : width // 2] = [30, 140, 50]
    arr[: height // 2, width // 2 :] = [180, 120, 60]
    arr[height // 2 :, : width // 2] = [40, 80, 190]
    arr[height // 2 :, width // 2 :] = [210, 210, 210]
    return Image.fromarray(arr, mode="RGB")


def test_resolve_target_layers_both_architectures():
    """Verify target convolutional layers resolve cleanly for CustomCNN and ResNet18Transfer."""
    cnn = CustomCNN(num_classes=10)
    cnn_layer, cnn_name = resolve_target_layer(cnn, "custom_cnn")
    assert cnn_layer is cnn.features[-1].block[2]
    assert "features" in cnn_name

    resnet = ResNet18Transfer(num_classes=10, pretrained=False)
    res_layer, res_name = resolve_target_layer(resnet, "resnet18")
    assert res_layer is resnet.backbone.layer4[-1]
    assert "layer4" in res_name


@pytest.mark.parametrize("model_name", ["custom_cnn", "resnet18"])
def test_gradcam_synthetic_models_valid_output_and_prediction_invariance(model_name: str):
    """Verify Grad-CAM generates valid heatmaps/overlays and leaves predictions & weights unchanged."""
    if model_name == "custom_cnn":
        model = CustomCNN(num_classes=10)
    else:
        model = ResNet18Transfer(num_classes=10, pretrained=False)
    model.eval()

    pil_img = _make_textured_rgb_image(width=96, height=80)
    tensor, orig_size = load_and_preprocess_image(pil_img)
    assert orig_size == (96, 80)

    # Prediction before Grad-CAM
    pred_before = predict_single_tensor(tensor, model=model, device=torch.device("cpu"))
    params_before = [p.detach().clone() for p in model.parameters()]

    # Run Grad-CAM
    result = generate_gradcam_explanation(
        image_input=pil_img,
        model=model,
        model_name=model_name,
        device=torch.device("cpu"),
    )

    # Validate output shapes and ranges
    assert result.original_size == (96, 80)
    assert result.heatmap_normalized.shape == (80, 96)
    assert result.original_rgb.shape == (80, 96, 3)
    assert result.heatmap_rgb.shape == (80, 96, 3)
    assert result.overlay_rgb.shape == (80, 96, 3)
    assert float(result.heatmap_normalized.min()) >= 0.0
    assert float(result.heatmap_normalized.max()) <= 1.0
    assert np.isfinite(result.heatmap_normalized).all()
    assert not np.allclose(result.overlay_rgb, result.original_rgb)

    # Validate quadrant attribution, unrounded probabilities, and top1-top2 margin
    assert len(result.region_attribution) == 4
    assert {r["region"] for r in result.region_attribution} == {
        "top_left",
        "top_right",
        "bottom_left",
        "bottom_right",
    }
    assert {r["label"] for r in result.region_attribution} == {
        "Top Left",
        "Top Right",
        "Bottom Left",
        "Bottom Right",
    }
    assert {r["rank"] for r in result.region_attribution} == {1, 2, 3, 4}
    total_rel = sum(r["relative_percentage"] for r in result.region_attribution)
    assert total_rel == pytest.approx(100.0, abs=0.2) or total_rel == 0.0
    assert len(result.all_probabilities) == len(EUROSAT_CLASSES)
    assert sum(result.all_probabilities.values()) == pytest.approx(1.0, abs=1e-4)
    sorted_probs = sorted(result.all_probabilities.values(), reverse=True)
    assert result.top1_top2_margin == pytest.approx(sorted_probs[0] - sorted_probs[1], abs=1e-6)

    # Prediction after Grad-CAM must be identical and weights unchanged
    pred_after = predict_single_tensor(tensor, model=model, device=torch.device("cpu"))
    assert pred_before["predicted_class"] == pred_after["predicted_class"]
    assert pred_before["all_probabilities"] == pred_after["all_probabilities"]
    for p0, p1 in zip(params_before, model.parameters()):
        assert torch.equal(p0, p1)
        assert p1.grad is None


def test_gradcam_frozen_backbone_and_target_class_override():
    """Verify Grad-CAM works even when all model parameters are frozen and supports target_class."""
    model = ResNet18Transfer(num_classes=10, pretrained=False)
    for param in model.parameters():
        param.requires_grad = False
    model.eval()

    pil_img = _make_textured_rgb_image(width=64, height=64)
    result = generate_gradcam_explanation(
        image_input=pil_img,
        model=model,
        model_name="resnet18",
        target_class="SeaLake",
        device=torch.device("cpu"),
    )
    assert result.target_class == "SeaLake"
    assert result.target_index == EUROSAT_CLASSES.index("SeaLake")

    encoded = result.to_base64_dict()
    for key in ("original_image_base64", "heatmap_base64", "overlay_base64"):
        assert encoded[key].startswith("data:image/png;base64,")
        raw = base64.b64decode(encoded[key].split(",", 1)[1])
        decoded = Image.open(io.BytesIO(raw))
        assert decoded.size == (64, 64)


def test_gradcam_invalid_target_class_raises():
    """Verify invalid target_class raises ValueError."""
    model = CustomCNN(num_classes=10)
    pil_img = _make_textured_rgb_image()
    with pytest.raises(ValueError, match="Unknown target_class"):
        generate_gradcam_explanation(pil_img, model=model, target_class="InvalidLandClass")


@pytest.mark.parametrize("model_name", ["custom_cnn", "resnet18"])
def test_gradcam_trained_checkpoints_on_real_eurosat_tile(model_name: str):
    """Verify trained checkpoints produce non-blank Grad-CAM heatmaps on real EuroSAT tiles."""
    ckpt_name = "custom_cnn_best.pt" if model_name == "custom_cnn" else "resnet18_best.pt"
    ckpt_path = MODELS_DIR / ckpt_name
    sample_path = RAW_DATA_DIR / "EuroSAT_RGB" / "Highway" / "Highway_1.jpg"
    if not ckpt_path.exists() or not sample_path.exists():
        pytest.skip("Trained checkpoint or EuroSAT dataset not available.")

    model = load_trained_model(model_name, checkpoint_path=ckpt_path, device=torch.device("cpu"))
    res = generate_gradcam_explanation(sample_path, model=model, model_name=model_name)

    assert res.predicted_class in EUROSAT_CLASSES
    assert res.heatmap_normalized.shape == (64, 64)
    assert res.heatmap_stats["raw_max"] > 0.0
    assert res.heatmap_stats["normalized_std"] > 0.0
    assert res.heatmap_stats["nonzero_fraction"] > 0.05
