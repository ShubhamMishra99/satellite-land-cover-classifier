"""Unit tests for checkpoint management, checksum verification, and graceful missing models."""

import json
from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from app.main import app
from app.services.model_service import ModelService
from scripts.download_models import (
    compute_sha256,
    ensure_models,
    verify_file_integrity,
)


def test_verify_file_integrity_and_sha256(tmp_path: Path):
    """Verify file size and SHA-256 integrity checks catch missing, empty, or corrupted files."""
    sample = tmp_path / "weights.pt"
    sample.write_bytes(b"fake-checkpoint-payload-12345")
    digest = compute_sha256(sample)

    ok, msg = verify_file_integrity(sample, expected_size=len(b"fake-checkpoint-payload-12345"), expected_sha256=digest)
    assert ok is True
    assert msg == "ok"

    ok_bad_sha, msg_bad_sha = verify_file_integrity(sample, expected_sha256="0" * 64)
    assert ok_bad_sha is False
    assert "sha256 mismatch" in msg_bad_sha

    ok_bad_size, msg_bad_size = verify_file_integrity(sample, expected_size=999)
    assert ok_bad_size is False
    assert "size mismatch" in msg_bad_size

    empty = tmp_path / "empty.pt"
    empty.write_bytes(b"")
    ok_empty, msg_empty = verify_file_integrity(empty)
    assert ok_empty is False
    assert "empty" in msg_empty

    ok_missing, msg_missing = verify_file_integrity(tmp_path / "does_not_exist.pt")
    assert ok_missing is False
    assert msg_missing == "missing"


def test_ensure_models_missing_returns_nonzero_unless_allowed(tmp_path: Path):
    """Verify ensure_models reports missing checkpoints clearly and honors --allow-missing."""
    manifest = {
        "files": {
            "resnet18_best.pt": {"size_bytes": 100, "sha256": "a" * 64, "required": True},
        }
    }
    (tmp_path / "checksums.json").write_text(json.dumps(manifest), encoding="utf-8")

    rc_strict = ensure_models(models_dir=tmp_path, verify_only=True, allow_missing=False)
    assert rc_strict == 1

    rc_allowed = ensure_models(models_dir=tmp_path, verify_only=True, allow_missing=True)
    assert rc_allowed == 0


def test_api_graceful_degraded_behavior_when_checkpoints_missing(tmp_path: Path, monkeypatch):
    """Verify FastAPI /health reports degraded and /predict returns 503 if checkpoints are absent."""
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    ModelService.reset_instance()
    try:
        client = TestClient(app)
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        h = health_resp.json()
        assert h["status"] == "degraded"
        assert h["models"]["resnet18"] is False
        assert h["models"]["custom_cnn"] is False

        import io
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (50, 120, 50)).save(buf, format="JPEG")
        pred_resp = client.post(
            "/predict",
            files={"file": ("tile.jpg", buf.getvalue(), "image/jpeg")},
            data={"model": "resnet18"},
        )
        assert pred_resp.status_code == 503
        assert "unavailable" in pred_resp.json()["detail"].lower()
    finally:
        monkeypatch.delenv("MODELS_DIR", raising=False)
        ModelService.reset_instance()
