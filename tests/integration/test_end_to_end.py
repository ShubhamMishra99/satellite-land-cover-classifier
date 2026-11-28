"""End-to-end integration tests covering backend API, OOD detection, and Grad-CAM."""

import io
from pathlib import Path
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from app.main import app
from src.constants import EUROSAT_CLASSES, MODELS_DIR, RAW_DATA_DIR


@pytest.fixture
def client():
    return TestClient(app)


def test_full_api_workflow_predict_and_explain_invariance(client: TestClient):
    """Verify /health -> /classes -> /model-metrics -> /predict -> /explain -> /predict invariance."""
    health = client.get("/health").json()
    assert health["num_classes"] == 10
    assert health["models"]["resnet18"] is True
    assert health["models"]["custom_cnn"] is True

    classes_res = client.get("/classes").json()
    assert classes_res["total_classes"] == 10

    metrics_res = client.get("/model-metrics")
    assert metrics_res.status_code == 200
    assert "comparison" in metrics_res.json()

    sample_path = RAW_DATA_DIR / "EuroSAT_RGB" / "SeaLake" / "SeaLake_1.jpg"
    if sample_path.exists():
        img_bytes = sample_path.read_bytes()
    else:
        arr = np.random.default_rng(1).integers(20, 200, (64, 64, 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="JPEG")
        img_bytes = buf.getvalue()

    for model_name in ("resnet18", "custom_cnn"):
        pred_1 = client.post(
            "/predict",
            files={"file": ("tile.jpg", img_bytes, "image/jpeg")},
            data={"model": model_name},
        )
        assert pred_1.status_code == 200
        p1 = pred_1.json()
        assert p1["predicted_class"] in EUROSAT_CLASSES
        assert p1["status"] in ("accepted", "uncertain", "potentially_unsupported")

        explain = client.post(
            "/explain",
            files={"file": ("tile.jpg", img_bytes, "image/jpeg")},
            data={"model": model_name},
        )
        assert explain.status_code == 200
        exp = explain.json()
        assert exp["predicted_class"] == p1["predicted_class"]
        assert exp["heatmap_stats"]["raw_max"] >= 0.0

        # Prediction after Grad-CAM must match prediction before Grad-CAM identically
        pred_2 = client.post(
            "/predict",
            files={"file": ("tile.jpg", img_bytes, "image/jpeg")},
            data={"model": model_name},
        )
        assert pred_2.status_code == 200
        p2 = pred_2.json()
        assert p2["predicted_class"] == p1["predicted_class"]
        assert p2["all_probabilities"] == p1["all_probabilities"]
        assert p2["ood_score"] == p1["ood_score"]


def test_ood_blank_and_noise_rejected_as_potentially_unsupported(client: TestClient):
    """Verify blank and high-frequency random noise images fail structural OOD stage."""
    # Blank white image
    buf_blank = io.BytesIO()
    Image.new("RGB", (64, 64), (255, 255, 255)).save(buf_blank, format="JPEG")
    resp_blank = client.post(
        "/predict",
        files={"file": ("blank.jpg", buf_blank.getvalue(), "image/jpeg")},
        data={"model": "resnet18"},
    )
    assert resp_blank.status_code == 200
    rb = resp_blank.json()
    assert rb["status"] == "potentially_unsupported"
    assert rb["is_supported"] is False
    assert rb["is_confident"] is False

    # Uniform noise image
    rng = np.random.default_rng(123)
    noise = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    buf_noise = io.BytesIO()
    Image.fromarray(noise, mode="RGB").save(buf_noise, format="JPEG")
    resp_noise = client.post(
        "/predict",
        files={"file": ("noise.jpg", buf_noise.getvalue(), "image/jpeg")},
        data={"model": "custom_cnn"},
    )
    assert resp_noise.status_code == 200
    rn = resp_noise.json()
    assert rn["status"] == "potentially_unsupported"
    assert rn["is_supported"] is False
    assert rn["is_confident"] is False
