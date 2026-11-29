"""Grad-CAM (Gradient-weighted Class Activation Mapping) explainability module.

Supports CustomCNN and ResNet18Transfer architectures for EuroSAT RGB imagery.
Generates normalized class-activation heatmaps and RGB overlay visualizations
resized to the original input image dimensions.

Limitations:
    Grad-CAM highlights spatial regions in the input image that positively
    influence the target class logit at the chosen convolutional layer.
    It is a local gradient-based attribution heuristic—not proof of causal
    reasoning, semantic correctness, or domain validity (out-of-distribution
    images can still produce visually localized heatmaps). Additionally,
    ResNet-18 downsamples 64x64 inputs by 32x, yielding a 2x2 spatial grid at
    layer4 before bilinear upsampling.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import logging
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from src.constants import CLASS_COLORS, EUROSAT_CLASSES
from src.inference.predictor import load_and_preprocess_image

logger = logging.getLogger(__name__)

GRADCAM_DISCLAIMER = (
    "Highlighted regions indicate image areas that contributed positively to the model's "
    "prediction for the target class. Grad-CAM is a visual attribution aid—not proof of "
    "model correctness or domain suitability."
)


@dataclass
class GradCAMResult:
    """Structured output of a Grad-CAM explanation run."""

    predicted_class: str
    predicted_index: int
    confidence: float
    confidence_percentage: str
    target_class: str
    target_index: int
    is_predicted_class: bool
    target_layer_name: str
    original_size: Tuple[int, int]
    raw_cam: np.ndarray
    heatmap_normalized: np.ndarray
    original_rgb: np.ndarray
    heatmap_rgb: np.ndarray
    overlay_rgb: np.ndarray
    heatmap_stats: Dict[str, float]
    region_attribution: List[Dict[str, Any]]
    all_probabilities: Dict[str, float]
    top1_top2_margin: float
    explanation_time_ms: float

    def to_base64_dict(self) -> Dict[str, str]:
        """Encode original, heatmap, and overlay images as PNG base64 data URIs."""
        return {
            "original_image_base64": rgb_array_to_png_data_uri(self.original_rgb),
            "heatmap_base64": rgb_array_to_png_data_uri(self.heatmap_rgb),
            "overlay_base64": rgb_array_to_png_data_uri(self.overlay_rgb),
        }


def rgb_array_to_png_data_uri(rgb: np.ndarray) -> str:
    """Convert an uint8 RGB numpy array [H, W, 3] to a PNG data URI."""
    pil_img = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def resolve_target_layer(
    model: nn.Module,
    model_name: Optional[str] = None,
) -> Tuple[nn.Module, str]:
    """Identify the appropriate final convolutional target layer for Grad-CAM.

    Args:
        model: Loaded PyTorch classification model.
        model_name: Optional model identifier hint ('custom_cnn' or 'resnet18').

    Returns:
        Tuple of (target nn.Module, human-readable layer descriptor).

    Raises:
        ValueError: If no convolutional layer can be found in the model.
    """
    unwrapped = model.module if hasattr(model, "module") else model

    # 1. CustomCNN: target final ConvBlock's ReLU activation before MaxPool2d
    #    producing a 16x16 spatial map for 64x64 inputs.
    if hasattr(unwrapped, "features") and isinstance(unwrapped.features, nn.Sequential):
        last_block = unwrapped.features[-1]
        if hasattr(last_block, "block") and isinstance(last_block.block, nn.Sequential):
            # block: [Conv2d, BatchNorm2d, ReLU, MaxPool2d]
            if len(last_block.block) >= 3:
                return last_block.block[2], "features[-1].block[2] (ConvBlock 3 ReLU)"
            return last_block.block[0], "features[-1].block[0]"
        return last_block, "features[-1]"

    # 2. ResNet18Transfer: target final residual block (layer4[-1])
    if hasattr(unwrapped, "backbone") and hasattr(unwrapped.backbone, "layer4"):
        layer4 = unwrapped.backbone.layer4
        return layer4[-1], "backbone.layer4[-1] (Final Residual Block)"

    # 3. Direct torchvision ResNet
    if hasattr(unwrapped, "layer4"):
        return unwrapped.layer4[-1], "layer4[-1]"

    # 4. Generic fallback: last Conv2d layer
    last_conv_name: Optional[str] = None
    last_conv_mod: Optional[nn.Module] = None
    for name, module in unwrapped.named_modules():
        if isinstance(module, nn.Conv2d):
            last_conv_name = name
            last_conv_mod = module

    if last_conv_mod is not None and last_conv_name is not None:
        return last_conv_mod, last_conv_name

    raise ValueError(
        f"Unable to locate a convolutional target layer for Grad-CAM on model '{model_name or unwrapped.__class__.__name__}'."
    )


def compute_quadrant_attribution(heatmap_norm: np.ndarray) -> List[Dict[str, Any]]:
    """Compute positive Grad-CAM attribution across the 4 image quadrants.

    Note: Grad-CAM applies ReLU to weighted feature maps before normalization,
    so values represent positive attribution only (negative evidence is zeroed).
    """
    h, w = heatmap_norm.shape[:2]
    mid_h = max(1, h // 2)
    mid_w = max(1, w // 2)

    quadrants = [
        ("top_left", "Top Left", heatmap_norm[:mid_h, :mid_w]),
        ("top_right", "Top Right", heatmap_norm[:mid_h, mid_w:]),
        ("bottom_left", "Bottom Left", heatmap_norm[mid_h:, :mid_w]),
        ("bottom_right", "Bottom Right", heatmap_norm[mid_h:, mid_w:]),
    ]

    means = [float(np.mean(q_arr)) if q_arr.size > 0 else 0.0 for _, _, q_arr in quadrants]
    total_mean = sum(means)

    items: List[Dict[str, Any]] = []
    for (key, label, _), mean_val in zip(quadrants, means):
        rel_pct = (mean_val / total_mean * 100.0) if total_mean > 1e-8 else 0.0
        items.append({
            "region": key,
            "label": label,
            "mean_activation": round(mean_val, 4),
            "relative_percentage": round(rel_pct, 2),
        })

    # Rank descending by mean_activation (1 = strongest)
    sorted_indices = sorted(range(len(items)), key=lambda i: items[i]["mean_activation"], reverse=True)
    for rank, idx in enumerate(sorted_indices, start=1):
        items[idx]["rank"] = rank

    return items


def apply_colormap_and_overlay(
    original_rgb: np.ndarray,
    heatmap_norm: np.ndarray,
    alpha: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray]:
    """Colorize a normalized [0, 1] heatmap and blend it onto an RGB image.

    Args:
        original_rgb: Original image uint8 array of shape [H, W, 3] in RGB order.
        heatmap_norm: Float32 array of shape [H, W] normalized to [0.0, 1.0].
        alpha: Blend weight for heatmap in [0.0, 1.0] (default: 0.45).

    Returns:
        Tuple of (heatmap_rgb [H, W, 3] uint8, overlay_rgb [H, W, 3] uint8).
    """
    h, w = original_rgb.shape[:2]
    if heatmap_norm.shape[:2] != (h, w):
        heatmap_resized = cv2.resize(
            heatmap_norm.astype(np.float32),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )
    else:
        heatmap_resized = heatmap_norm.astype(np.float32)

    heatmap_resized = np.clip(heatmap_resized, 0.0, 1.0)
    heatmap_uint8 = np.uint8(np.round(heatmap_resized * 255.0))

    # OpenCV applyColorMap returns BGR; convert to RGB
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    orig_float = original_rgb.astype(np.float32)
    heat_float = heatmap_rgb.astype(np.float32)
    overlay_float = (1.0 - alpha) * orig_float + alpha * heat_float
    overlay_rgb = np.clip(np.round(overlay_float), 0, 255).astype(np.uint8)

    return heatmap_rgb, overlay_rgb


class GradCAMExplainer:
    """Gradient-weighted Class Activation Mapping (Grad-CAM) engine."""

    def __init__(
        self,
        model: nn.Module,
        model_name: Optional[str] = None,
        target_layer: Optional[nn.Module] = None,
        target_layer_name: Optional[str] = None,
        classes: Sequence[str] = EUROSAT_CLASSES,
    ):
        self.model = model
        self.model_name = model_name or model.__class__.__name__
        self.classes = tuple(classes)

        if target_layer is not None:
            self.target_layer = target_layer
            self.target_layer_name = target_layer_name or target_layer.__class__.__name__
        else:
            self.target_layer, self.target_layer_name = resolve_target_layer(
                model, model_name=self.model_name
            )

    def explain_tensor(
        self,
        tensor: torch.Tensor,
        original_rgb: np.ndarray,
        target_class: Optional[Union[str, int]] = None,
        alpha: float = 0.45,
        device: Optional[torch.device] = None,
    ) -> GradCAMResult:
        """Compute Grad-CAM heatmap and overlay for a preprocessed tensor.

        Args:
            tensor: Preprocessed input tensor of shape [1, 3, H, W] or [3, H, W].
            original_rgb: Unnormalized RGB uint8 array [orig_H, orig_W, 3] for overlay.
            target_class: Optional class name or index to explain; defaults to predicted class.
            alpha: Heatmap overlay opacity in [0.0, 1.0].
            device: Optional compute device override.

        Returns:
            GradCAMResult containing heatmap, overlay, probabilities, and diagnostics.
        """
        start_time = time.perf_counter()

        if device is not None:
            target_device = device
        else:
            try:
                target_device = next(self.model.parameters()).device
            except StopIteration:
                target_device = torch.device("cpu")

        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)

        # Clone and enable grad on input so autograd tracks activations even if parameters are frozen
        input_tensor = tensor.detach().clone().to(target_device).requires_grad_(True)

        self.model.eval()
        activations_store: list[torch.Tensor] = []
        gradients_store: list[torch.Tensor] = []

        def forward_hook(_module: nn.Module, _inp: Any, output: torch.Tensor) -> None:
            activations_store.append(output)
            if output.requires_grad:
                output.register_hook(lambda grad: gradients_store.append(grad))

        hook_handle = self.target_layer.register_forward_hook(forward_hook)

        try:
            with torch.enable_grad():
                logits = self.model(input_tensor)
                probs = torch.softmax(logits, dim=1)[0]
                pred_idx = int(torch.argmax(probs).item())
                confidence = float(probs[pred_idx].item())
                top2_vals, _ = torch.topk(probs, k=min(2, len(self.classes)))
                top1_top2_margin = (
                    float((top2_vals[0] - top2_vals[1]).item()) if len(top2_vals) >= 2 else confidence
                )
                all_probabilities = {
                    self.classes[i]: float(probs[i].item()) for i in range(len(self.classes))
                }

                # Resolve target class index
                if target_class is None:
                    target_idx = pred_idx
                elif isinstance(target_class, int):
                    if not (0 <= target_class < len(self.classes)):
                        raise ValueError(
                            f"Target class index {target_class} out of range [0, {len(self.classes) - 1}]."
                        )
                    target_idx = target_class
                elif isinstance(target_class, str):
                    cleaned = target_class.strip()
                    if cleaned.isdigit():
                        target_idx = int(cleaned)
                        if not (0 <= target_idx < len(self.classes)):
                            raise ValueError(f"Target class index {target_idx} out of range.")
                    elif cleaned in self.classes:
                        target_idx = self.classes.index(cleaned)
                    else:
                        raise ValueError(
                            f"Unknown target_class '{target_class}'. Valid classes: {list(self.classes)}"
                        )
                else:
                    raise ValueError(f"Unsupported target_class type: {type(target_class)}")

                self.model.zero_grad(set_to_none=True)
                target_score = logits[0, target_idx]
                target_score.backward()

            if not activations_store or not gradients_store:
                raise RuntimeError(
                    f"Grad-CAM hooks failed to capture activations/gradients for layer '{self.target_layer_name}'."
                )

            activations = activations_store[0][0].detach()  # [C, h, w]
            gradients = gradients_store[0][0].detach()    # [C, h, w]

            # Channel-wise global average pooling of gradients
            weights = gradients.mean(dim=(1, 2), keepdim=True)  # [C, 1, 1]
            weighted_acts = (weights * activations).sum(dim=0)  # [h, w]
            cam = torch.relu(weighted_acts).cpu().numpy().astype(np.float32)

        finally:
            hook_handle.remove()
            self.model.zero_grad(set_to_none=True)

        # Normalize heatmap to [0.0, 1.0]
        cam_min = float(np.min(cam))
        cam_max = float(np.max(cam))
        denom = cam_max - cam_min
        if denom > 1e-8:
            heatmap_small = (cam - cam_min) / denom
        elif cam_max > 1e-8:
            heatmap_small = cam / cam_max
        else:
            heatmap_small = np.zeros_like(cam, dtype=np.float32)

        orig_h, orig_w = original_rgb.shape[:2]
        heatmap_resized = cv2.resize(
            heatmap_small,
            (orig_w, orig_h),
            interpolation=cv2.INTER_LINEAR,
        )
        heatmap_resized = np.clip(heatmap_resized, 0.0, 1.0).astype(np.float32)

        heatmap_rgb, overlay_rgb = apply_colormap_and_overlay(
            original_rgb=original_rgb,
            heatmap_norm=heatmap_resized,
            alpha=alpha,
        )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        stats = {
            "raw_min": round(cam_min, 6),
            "raw_max": round(cam_max, 6),
            "raw_mean": round(float(np.mean(cam)), 6),
            "normalized_mean": round(float(np.mean(heatmap_resized)), 4),
            "normalized_std": round(float(np.std(heatmap_resized)), 4),
            "nonzero_fraction": round(float(np.mean(heatmap_resized > 0.05)), 4),
            "feature_map_height": int(cam.shape[0]),
            "feature_map_width": int(cam.shape[1]),
        }

        region_attribution = compute_quadrant_attribution(heatmap_resized)

        return GradCAMResult(
            predicted_class=self.classes[pred_idx],
            predicted_index=pred_idx,
            confidence=round(confidence, 4),
            confidence_percentage=f"{confidence * 100:.2f}%",
            target_class=self.classes[target_idx],
            target_index=target_idx,
            is_predicted_class=(target_idx == pred_idx),
            target_layer_name=self.target_layer_name,
            original_size=(orig_w, orig_h),
            raw_cam=cam,
            heatmap_normalized=heatmap_resized,
            original_rgb=original_rgb,
            heatmap_rgb=heatmap_rgb,
            overlay_rgb=overlay_rgb,
            heatmap_stats=stats,
            region_attribution=region_attribution,
            all_probabilities=all_probabilities,
            top1_top2_margin=round(top1_top2_margin, 6),
            explanation_time_ms=round(elapsed_ms, 2),
        )


def generate_gradcam_explanation(
    image_input: Union[str, bytes, Image.Image, Any],
    model: nn.Module,
    model_name: Optional[str] = None,
    target_class: Optional[Union[str, int]] = None,
    alpha: float = 0.45,
    device: Optional[torch.device] = None,
) -> GradCAMResult:
    """High-level wrapper to generate Grad-CAM explanation from path, bytes, or PIL Image."""
    if isinstance(image_input, bytes):
        pil_img = Image.open(io.BytesIO(image_input))
        pil_img.load()
    elif isinstance(image_input, Image.Image):
        pil_img = image_input
    else:
        pil_img = Image.open(image_input)
        pil_img.load()

    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")

    original_rgb = np.array(pil_img, dtype=np.uint8)
    tensor, _ = load_and_preprocess_image(pil_img)

    explainer = GradCAMExplainer(model=model, model_name=model_name)
    return explainer.explain_tensor(
        tensor=tensor,
        original_rgb=original_rgb,
        target_class=target_class,
        alpha=alpha,
        device=device,
    )
