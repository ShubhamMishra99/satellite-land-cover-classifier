"""Visual explainability and Grad-CAM generation for EuroSAT classifiers."""

from src.explainability.gradcam import (
    GRADCAM_DISCLAIMER,
    GradCAMExplainer,
    GradCAMResult,
    apply_colormap_and_overlay,
    generate_gradcam_explanation,
    resolve_target_layer,
    rgb_array_to_png_data_uri,
)

__all__ = [
    "GRADCAM_DISCLAIMER",
    "GradCAMExplainer",
    "GradCAMResult",
    "apply_colormap_and_overlay",
    "generate_gradcam_explanation",
    "resolve_target_layer",
    "rgb_array_to_png_data_uri",
]
