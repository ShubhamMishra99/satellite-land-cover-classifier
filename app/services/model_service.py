"""Model execution service and singleton manager for inference."""

import io
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from src.config import load_yaml
from src.constants import (
    CLASS_COLORS,
    CONFIGS_DIR,
    DEFAULT_CONFIDENCE_THRESHOLD,
    EUROSAT_CLASSES,
    MODEL_CONFIDENCE_THRESHOLDS,
    MODELS_DIR,
    NUM_CLASSES,
    RAW_DATA_DIR,
    SUITABILITY_DISTANCE_THRESHOLD,
)
from src.inference.ood import (
    MahalanobisOODDetector,
    compute_energy_score,
    extract_features_and_logits,
)
from src.inference.predictor import (
    load_and_preprocess_image,
    load_trained_model,
    predict_single_tensor,
)
from src.inference.suitability import ImageSuitabilityDetector
from src.explainability.gradcam import (
    GRADCAM_DISCLAIMER,
    generate_gradcam_explanation,
)

logger = logging.getLogger(__name__)

CLASS_DESCRIPTIONS: Dict[str, str] = {
    "AnnualCrop": "Regular agricultural fields with rotating annual crops (cereals, grains, vegetables).",
    "Forest": "Dense woodland, coniferous and broadleaf canopies with high biomass density.",
    "HerbaceousVegetation": "Natural unmanaged meadows, grasslands, steppes, and wild foliage.",
    "Highway": "Paved asphalt motorways, arterial transit routes, and road infrastructures.",
    "Industrial": "Commercial complexes, manufacturing facilities, warehouses, and storage depots.",
    "Pasture": "Managed grazing pastures, enclosed agricultural grasslands, and livestock ranges.",
    "PermanentCrop": "Perennial agroforestry, fruit orchards, vineyards, and olive groves.",
    "Residential": "High- and low-density urban housing, suburban subdivisions, and residential blocks.",
    "River": "Inland natural waterways, active river channels, and riparian streams.",
    "SeaLake": "Open water bodies, deep marine coasts, estuaries, reservoirs, and natural lakes.",
}


class ModelService:
    """Singleton service for cached PyTorch model execution and sample management."""

    _instance: Optional["ModelService"] = None

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._models: Dict[str, nn.Module] = {}
        env_models_dir = os.getenv("MODELS_DIR", "").strip()
        self.models_dir = Path(env_models_dir) if env_models_dir else MODELS_DIR
        self._checkpoints: Dict[str, Path] = {
            "resnet18": self.models_dir / "resnet18_best.pt",
            "custom_cnn": self.models_dir / "custom_cnn_best.pt",
        }
        self._mahalanobis_detectors: Dict[str, Optional[MahalanobisOODDetector]] = {}
        self._ood_config: Dict[str, Any] = self._load_ood_config()

        prefilter_dist = (
            self._ood_config.get("suitability_prefilter", {}).get("distance_threshold")
            or SUITABILITY_DISTANCE_THRESHOLD
        )
        proto_path = self.models_dir / "suitability_prototypes.pt"
        self.suitability_detector = ImageSuitabilityDetector(
            prototypes_path=proto_path,
            distance_threshold=float(prefilter_dist),
            device=self.device,
        )
        logger.info(f"Initialized ModelService on device: {self.device} (models_dir={self.models_dir})")

    @staticmethod
    def _load_ood_config() -> Dict[str, Any]:
        cfg_path = CONFIGS_DIR / "ood_config.yaml"
        if cfg_path.exists():
            try:
                return load_yaml(cfg_path)
            except Exception as exc:
                logger.warning(f"Failed to load {cfg_path}: {exc}")
        return {}

    def _get_mahalanobis_detector(self, norm_name: str) -> Optional[MahalanobisOODDetector]:
        if norm_name in self._mahalanobis_detectors:
            return self._mahalanobis_detectors[norm_name]
        ckpt_path = self.models_dir / f"ood_mahalanobis_{norm_name}.pt"
        if ckpt_path.exists():
            try:
                det = MahalanobisOODDetector.load(ckpt_path)
                self._mahalanobis_detectors[norm_name] = det
                logger.info(f"Loaded Mahalanobis OOD detector for '{norm_name}' from {ckpt_path}")
                return det
            except Exception as exc:
                logger.warning(f"Failed to load Mahalanobis detector '{ckpt_path}': {exc}")
        self._mahalanobis_detectors[norm_name] = None
        return None

    @classmethod
    def get_instance(cls) -> "ModelService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset singleton instance (primarily for testing dynamic checkpoint dirs)."""
        cls._instance = None

    def is_model_available(self, model_name: str) -> bool:
        norm_name = "resnet18" if "resnet" in model_name.lower() else "custom_cnn"
        ckpt_path = self._checkpoints.get(norm_name)
        return ckpt_path is not None and ckpt_path.exists()

    def is_model_loaded(self, model_name: str) -> bool:
        """Return True if the model is already loaded in memory."""
        norm_name = "resnet18" if "resnet" in model_name.lower() else "custom_cnn"
        return norm_name in self._models

    def ensure_model_loaded(self, model_name: str) -> bool:
        """Ensure the requested model is loaded in memory; return False if missing or invalid."""
        norm_name = "resnet18" if "resnet" in model_name.lower() else "custom_cnn"
        if norm_name in self._models:
            return True
        if not self.is_model_available(norm_name):
            return False
        try:
            self.get_model(norm_name)
            return True
        except Exception as exc:
            logger.error(f"Failed to load model '{norm_name}': {exc}")
            return False

    def preload_required_models(self) -> Dict[str, bool]:
        """Preload both required models and optional OOD detectors into memory at startup."""
        status: Dict[str, bool] = {}
        for name in ("resnet18", "custom_cnn"):
            status[name] = self.ensure_model_loaded(name)
            self._get_mahalanobis_detector(name)
        return status

    def get_model(self, model_name: str = "resnet18") -> nn.Module:
        norm_name = "resnet18" if "resnet" in model_name.lower() else "custom_cnn"

        if norm_name not in self._models:
            ckpt_path = self._checkpoints[norm_name]
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Model checkpoint for '{norm_name}' not found at: {ckpt_path}")

            logger.info(f"Loading '{norm_name}' into memory on {self.device}...")
            model = load_trained_model(
                model_name=norm_name,
                checkpoint_path=ckpt_path,
                device=self.device,
            )
            model.eval()
            self._models[norm_name] = model

        return self._models[norm_name]

    def get_default_threshold(self, model_name: str) -> float:
        """Return the validated uncertainty threshold for the specified model."""
        norm_name = "resnet18" if "resnet" in model_name.lower() else "custom_cnn"
        return MODEL_CONFIDENCE_THRESHOLDS.get(norm_name, DEFAULT_CONFIDENCE_THRESHOLD)

    def predict(
        self,
        image_bytes: bytes,
        model_name: str = "resnet18",
        confidence_threshold: Optional[float] = None,
        check_suitability: bool = True,
    ) -> Dict[str, Any]:
        """Process image bytes and execute inference with uncertainty and suitability awareness."""
        norm_name = "resnet18" if "resnet" in model_name.lower() else "custom_cnn"
        display_name = "ResNet-18 Transfer Learning" if norm_name == "resnet18" else "Custom CNN Baseline"

        # Determine effective confidence threshold
        operating_threshold = (
            float(confidence_threshold)
            if confidence_threshold is not None
            else self.get_default_threshold(norm_name)
        )

        # Validate and open image
        try:
            pil_img = Image.open(io.BytesIO(image_bytes))
            pil_img.load()
        except Exception as exc:
            raise ValueError(f"Invalid or corrupted image format: {exc}") from exc

        original_size = (pil_img.width, pil_img.height)

        # Stage 0: Pre-inference Image Suitability & Out-of-Distribution Pre-Filter
        suitability_res = None
        if check_suitability:
            suitability_res = self.suitability_detector.evaluate(pil_img)

        # Preprocess image deterministically using standard EuroSAT transform
        tensor, _ = load_and_preprocess_image(pil_img)

        # Get loaded model
        model = self.get_model(norm_name)

        # Timed forward pass (also extracting penultimate features for Mahalanobis OOD)
        start_time = time.perf_counter()
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        model.eval()
        tensor_dev = tensor.to(self.device, non_blocking=True)
        with torch.inference_mode():
            feats, logits = extract_features_and_logits(model, tensor_dev, model_name=norm_name)
            probs = torch.softmax(logits, dim=1)[0]

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        pred_idx = int(torch.argmax(probs).item())
        confidence = float(probs[pred_idx].item())
        k = min(3, len(EUROSAT_CLASSES))
        top_k_probs, top_k_indices = torch.topk(probs, k=k)
        top3_list = [
            {
                "rank": rank,
                "class": EUROSAT_CLASSES[idx],
                "probability": round(float(p), 4),
                "percentage": f"{p * 100:.2f}%",
            }
            for rank, (p, idx) in enumerate(zip(top_k_probs.tolist(), top_k_indices.tolist()), start=1)
        ]
        all_probabilities = {
            EUROSAT_CLASSES[i]: round(float(probs[i].item()), 6) for i in range(len(EUROSAT_CLASSES))
        }

        # Stage 2: Calibrated OOD scoring (Mahalanobis + Suitability Pre-Filter)
        mahal_detector = self._get_mahalanobis_detector(norm_name)
        model_ood_cfg = self._ood_config.get("models", {}).get(norm_name, {})
        mahal_thresh = model_ood_cfg.get("native_thresholds", {}).get("mahalanobis")

        mahal_score: Optional[float] = None
        if mahal_detector is not None and mahal_thresh is not None:
            mahal_score = float(mahal_detector.score(feats)[0])

        suitability_failed = suitability_res is not None and not suitability_res.is_suitable
        mahal_failed = (
            mahal_score is not None
            and mahal_thresh is not None
            and mahal_score < float(mahal_thresh)
        )

        if suitability_failed:
            is_supported = False
            ood_score = (
                -1.0
                if suitability_res.stage_failed == "structural_sanity"
                else round(1.0 - float(suitability_res.min_distance), 4)
            )
            ood_threshold = round(1.0 - float(suitability_res.threshold), 4)
            detection_method = f"suitability_{suitability_res.stage_failed}"
            uncertainty_reason = (
                "This image may not belong to the supported satellite land-cover categories. "
                + (suitability_res.message or "")
            )
        elif mahal_failed:
            is_supported = False
            ood_score = round(float(mahal_score), 4)
            ood_threshold = round(float(mahal_thresh), 4)
            detection_method = "hybrid_mahalanobis_suitability"
            uncertainty_reason = (
                f"This image may not belong to the supported satellite land-cover categories. "
                f"Feature-space Mahalanobis score ({ood_score:.2f}) fell below the calibrated "
                f"EuroSAT threshold ({ood_threshold:.2f})."
            )
        else:
            is_supported = True
            if mahal_score is not None and mahal_thresh is not None:
                ood_score = round(float(mahal_score), 4)
                ood_threshold = round(float(mahal_thresh), 4)
                detection_method = "hybrid_mahalanobis_suitability"
            elif suitability_res is not None and suitability_res.nearest_class is not None:
                ood_score = round(1.0 - float(suitability_res.min_distance), 4)
                ood_threshold = round(1.0 - float(suitability_res.threshold), 4)
                detection_method = "suitability_prototype"
            else:
                ood_score = round(confidence, 4)
                ood_threshold = operating_threshold
                detection_method = "msp"
            uncertainty_reason = None

        predicted_class = EUROSAT_CLASSES[pred_idx]

        if not is_supported:
            status = "potentially_unsupported"
            is_confident = False
            class_color = "#F43F5E"
        elif confidence < operating_threshold:
            status = "uncertain"
            is_confident = False
            class_color = "#F59E0B"
            uncertainty_reason = (
                f"The model is not sufficiently confident about this image. "
                f"Prediction confidence ({confidence * 100:.2f}%) is below the threshold "
                f"({operating_threshold * 100:.2f}%)."
            )
        else:
            status = "accepted"
            is_confident = True
            class_color = CLASS_COLORS.get(predicted_class, "#38BDF8")

        return {
            "status": status,
            "is_confident": is_confident,
            "is_supported": is_supported,
            "is_suitable": is_supported,
            "ood_score": ood_score,
            "ood_threshold": ood_threshold,
            "detection_method": detection_method,
            "threshold_used": operating_threshold,
            "uncertainty_reason": uncertainty_reason,
            "predicted_class": predicted_class,
            "predicted_index": pred_idx,
            "confidence": round(confidence, 4),
            "confidence_percentage": f"{confidence * 100:.2f}%",
            "top3": top3_list,
            "all_probabilities": all_probabilities,
            "model_name": norm_name,
            "model_display_name": display_name,
            "original_size": original_size,
            "inference_time_ms": round(elapsed_ms, 2),
            "class_color": class_color,
            "suitability_stage_failed": suitability_res.stage_failed if suitability_res else None,
            "suitability_distance": suitability_res.min_distance if suitability_res else None,
            "suitability_threshold": suitability_res.threshold if suitability_res else None,
            "suitability_title": suitability_res.title if (suitability_res and not suitability_res.is_suitable) else None,
        }

    def explain(
        self,
        image_bytes: bytes,
        model_name: str = "resnet18",
        target_class: Optional[str] = None,
        alpha: float = 0.45,
    ) -> Dict[str, Any]:
        """Generate Grad-CAM visual explanation for an uploaded image."""
        norm_name = "resnet18" if "resnet" in model_name.lower() else "custom_cnn"
        display_name = "ResNet-18 Transfer Learning" if norm_name == "resnet18" else "Custom CNN Baseline"

        try:
            pil_img = Image.open(io.BytesIO(image_bytes))
            pil_img.load()
        except Exception as exc:
            raise ValueError(f"Invalid or corrupted image format: {exc}") from exc

        model = self.get_model(norm_name)
        gradcam_res = generate_gradcam_explanation(
            image_input=pil_img,
            model=model,
            model_name=norm_name,
            target_class=target_class,
            alpha=alpha,
            device=self.device,
        )
        encoded = gradcam_res.to_base64_dict()

        return {
            "predicted_class": gradcam_res.predicted_class,
            "predicted_index": gradcam_res.predicted_index,
            "confidence": gradcam_res.confidence,
            "confidence_percentage": gradcam_res.confidence_percentage,
            "target_class": gradcam_res.target_class,
            "target_index": gradcam_res.target_index,
            "is_predicted_class": gradcam_res.is_predicted_class,
            "target_layer": gradcam_res.target_layer_name,
            "model_name": norm_name,
            "model_display_name": display_name,
            "original_size": gradcam_res.original_size,
            "original_image_base64": encoded["original_image_base64"],
            "heatmap_base64": encoded["heatmap_base64"],
            "overlay_base64": encoded["overlay_base64"],
            "heatmap_stats": gradcam_res.heatmap_stats,
            "region_attribution": gradcam_res.region_attribution,
            "all_probabilities": gradcam_res.all_probabilities,
            "top1_top2_margin": gradcam_res.top1_top2_margin,
            "explanation_time_ms": gradcam_res.explanation_time_ms,
            "class_color": CLASS_COLORS.get(gradcam_res.target_class, "#38BDF8"),
            "disclaimer": GRADCAM_DISCLAIMER,
        }

    def get_classes_metadata(self) -> List[Dict[str, Any]]:
        """Return rich metadata for all 10 canonical EuroSAT classes."""
        return [
            {
                "index": idx,
                "name": cls_name,
                "color": CLASS_COLORS.get(cls_name, "#38BDF8"),
                "description": CLASS_DESCRIPTIONS.get(cls_name, ""),
            }
            for idx, cls_name in enumerate(EUROSAT_CLASSES)
        ]

    def get_sample_images(self) -> List[Dict[str, Any]]:
        """Return curated sample satellite tiles available locally for quick testing."""
        samples = []
        raw_dir = RAW_DATA_DIR / "EuroSAT_RGB"

        if raw_dir.exists():
            for cls_name in EUROSAT_CLASSES:
                cls_dir = raw_dir / cls_name
                if cls_dir.exists():
                    # Pick sample 1 or first available image
                    sample_file = cls_dir / f"{cls_name}_1.jpg"
                    if not sample_file.exists():
                        jpgs = list(cls_dir.glob("*.jpg"))
                        sample_file = jpgs[0] if jpgs else None

                    if sample_file and sample_file.exists():
                        samples.append({
                            "id": f"sample_{cls_name.lower()}",
                            "class_name": cls_name,
                            "filename": sample_file.name,
                            "display_name": f"{cls_name} Tile",
                            "color": CLASS_COLORS.get(cls_name, "#38BDF8"),
                            "url": f"/api/samples/{cls_name}/{sample_file.name}",
                        })
        return samples

    def get_sample_image_path(self, class_name: str, filename: str) -> Optional[Path]:
        """Resolve full filesystem path for a sample tile securely."""
        if class_name not in EUROSAT_CLASSES:
            return None
        safe_filename = Path(filename).name
        target = RAW_DATA_DIR / "EuroSAT_RGB" / class_name / safe_filename
        if target.exists() and target.is_file():
            return target
        return None
