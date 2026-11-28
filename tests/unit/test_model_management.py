"""Unit tests for checkpoint management, Hugging Face Hub downloads, and graceful missing models."""

import json
from pathlib import Path
import shutil
from fastapi.testclient import TestClient
import pytest

from app.main import app
from app.services.model_service import ModelService
from src.constants import MODELS_DIR
from scripts.download_models import (
    compute_sha256,
    download_file,
    ensure_models,
    load_checksums_manifest,
    normalize_hf_repo_id,
    resolve_download_url,
    should_auto_download,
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


def test_checksums_manifest_accepts_both_full_and_slim_checkpoints():
    """Verify models/checksums.json accepts both slim inference weights and full training checkpoints."""
    manifest = load_checksums_manifest(MODELS_DIR / "checksums.json")
    files_spec = manifest["files"]

    for fname in ("resnet18_best.pt", "custom_cnn_best.pt"):
        meta = files_spec[fname]
        assert meta["required"] is True
        assert "accepted_variants" in meta and len(meta["accepted_variants"]) == 2

        full_path = MODELS_DIR / fname
        slim_path = MODELS_DIR / "inference" / fname
        if full_path.exists():
            ok, msg = verify_file_integrity(full_path, accepted_variants=meta["accepted_variants"])
            assert ok is True, f"{fname} full failed: {msg}"
        if slim_path.exists():
            ok, msg = verify_file_integrity(slim_path, accepted_variants=meta["accepted_variants"])
            assert ok is True, f"{fname} slim failed: {msg}"


def test_hf_repo_normalization_and_url_resolution(monkeypatch):
    """Verify Hugging Face repo ID normalization and URL resolution."""
    assert normalize_hf_repo_id("https://huggingface.co/Shubhmishra99/satellite-land-use-models/") == (
        "Shubhmishra99/satellite-land-use-models"
    )
    assert normalize_hf_repo_id("Shubhmishra99/satellite-land-use-models") == (
        "Shubhmishra99/satellite-land-use-models"
    )

    monkeypatch.setenv("HF_MODEL_REPO_ID", "https://huggingface.co/Shubhmishra99/satellite-land-use-models")
    monkeypatch.delenv("RESNET18_CHECKPOINT_URL", raising=False)
    url = resolve_download_url("resnet18_best.pt")
    assert url == "https://huggingface.co/Shubhmishra99/satellite-land-use-models/resolve/main/resnet18_best.pt"

    monkeypatch.delenv("AUTO_DOWNLOAD_MODELS", raising=False)
    assert should_auto_download() is True
    monkeypatch.setenv("AUTO_DOWNLOAD_MODELS", "false")
    assert should_auto_download() is False


def test_ensure_models_skips_existing_valid_files_and_downloads_missing(tmp_path: Path, monkeypatch):
    """Verify ensure_models skips existing valid files and downloads+verifies missing ones."""
    valid_bytes = b"valid-resnet-weights"
    missing_bytes = b"valid-cnn-weights"

    (tmp_path / "resnet18_best.pt").write_bytes(valid_bytes)
    manifest = {
        "files": {
            "resnet18_best.pt": {
                "size_bytes": len(valid_bytes),
                "sha256": compute_sha256(tmp_path / "resnet18_best.pt"),
                "required": True,
            },
            "custom_cnn_best.pt": {
                "size_bytes": len(missing_bytes),
                "sha256": compute_sha256_bytes(missing_bytes),
                "required": True,
            },
        }
    }
    (tmp_path / "checksums.json").write_text(json.dumps(manifest), encoding="utf-8")

    downloaded_urls = []

    class FakeResponse:
        def __init__(self, payload: bytes, content_type: str = "application/octet-stream"):
            self._payload = payload
            self.headers = {"Content-Type": content_type}

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=1024):
            yield self._payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_get(url, stream=True, timeout=120, headers=None, allow_redirects=True):
        downloaded_urls.append((url, headers))
        return FakeResponse(missing_bytes)

    monkeypatch.setenv("HF_MODEL_REPO_ID", "Shubhmishra99/satellite-land-use-models")
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_token")
    monkeypatch.setattr("scripts.download_models.requests.get", fake_get)

    rc = ensure_models(models_dir=tmp_path, verify_only=False, allow_missing=False)
    assert rc == 0
    assert len(downloaded_urls) == 1
    assert downloaded_urls[0][0].endswith("/custom_cnn_best.pt")
    assert downloaded_urls[0][1]["Authorization"] == "Bearer hf_test_secret_token"
    assert (tmp_path / "custom_cnn_best.pt").read_bytes() == missing_bytes


def compute_sha256_bytes(payload: bytes) -> str:
    import hashlib
    return hashlib.sha256(payload).hexdigest()


def test_download_file_rejects_html_error_page(tmp_path: Path, monkeypatch):
    """Verify download_file rejects unexpected HTML payloads."""
    class HtmlResp:
        headers = {"Content-Type": "text/html; charset=utf-8"}

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=1024):
            yield b"<html>Not Found</html>"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("scripts.download_models.requests.get", lambda *a, **k: HtmlResp())
    dest = tmp_path / "bad.pt"
    with pytest.raises(ValueError, match="HTML"):
        download_file("https://huggingface.co/Shubhmishra99/satellite-land-use-models/resolve/main/bad.pt", dest, max_retries=1)
    assert not dest.exists()


def test_ensure_models_missing_returns_nonzero_unless_allowed(tmp_path: Path, monkeypatch):
    """Verify ensure_models reports missing checkpoints clearly and honors --allow-missing."""
    monkeypatch.delenv("HF_MODEL_REPO_ID", raising=False)
    monkeypatch.delenv("RESNET18_CHECKPOINT_URL", raising=False)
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


def test_api_graceful_degraded_behavior_when_checkpoints_missing_or_partial(tmp_path: Path, monkeypatch):
    """Verify /health reports degraded unless BOTH required models load, and /predict returns 503 if missing."""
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

        # Even if only custom_cnn is present, /health must still report degraded until resnet18 is loaded too
        slim_cnn = MODELS_DIR / "inference" / "custom_cnn_best.pt"
        if slim_cnn.exists():
            shutil.copy(slim_cnn, tmp_path / "custom_cnn_best.pt")
            ModelService.reset_instance()
            h_partial = client.get("/health").json()
            assert h_partial["models"]["custom_cnn"] is True
            assert h_partial["models"]["resnet18"] is False
            assert h_partial["status"] == "degraded"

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
