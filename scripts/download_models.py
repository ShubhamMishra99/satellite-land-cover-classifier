"""Model checkpoint verification and download utility.

Supports:
1. Verifying local model checkpoints against `models/checksums.json` (size + SHA-256).
2. Downloading missing checkpoints from configured direct URLs or Hugging Face Hub.
3. Graceful reporting and exact manual setup instructions when external URLs are not set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, Optional
import requests

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.constants import MODELS_DIR

CHECKSUMS_FILE = MODELS_DIR / "checksums.json"

ENV_URL_MAP = {
    "resnet18_best.pt": "RESNET18_CHECKPOINT_URL",
    "custom_cnn_best.pt": "CUSTOM_CNN_CHECKPOINT_URL",
    "suitability_prototypes.pt": "SUITABILITY_PROTOTYPES_URL",
    "ood_mahalanobis_resnet18.pt": "OOD_MAHALANOBIS_RESNET18_URL",
    "ood_mahalanobis_custom_cnn.pt": "OOD_MAHALANOBIS_CUSTOM_CNN_URL",
}


def compute_sha256(filepath: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def load_checksums_manifest(manifest_path: Path = CHECKSUMS_FILE) -> Dict[str, Any]:
    """Load expected model checkpoint sizes and SHA-256 digests."""
    if not manifest_path.exists():
        return {"files": {}}
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_checksums_manifest(models_dir: Path = MODELS_DIR, manifest_path: Path = CHECKSUMS_FILE) -> Dict[str, Any]:
    """Scan local .pt artifacts in models_dir and write checksums.json."""
    files_meta: Dict[str, Any] = {}
    for pt_file in sorted(models_dir.glob("*.pt")):
        if pt_file.name == "resnet18_phase1_best.pt":
            continue  # Intermediate Phase 1 checkpoint not needed for serving
        files_meta[pt_file.name] = {
            "size_bytes": pt_file.stat().st_size,
            "sha256": compute_sha256(pt_file),
            "required": pt_file.name in ("resnet18_best.pt", "custom_cnn_best.pt"),
        }

    manifest = {
        "schema_version": 1,
        "notes": (
            "Checksums for trained model checkpoints and OOD artifacts. "
            "Large .pt binaries are excluded from Git history."
        ),
        "files": files_meta,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def verify_file_integrity(
    filepath: Path,
    expected_size: Optional[int] = None,
    expected_sha256: Optional[str] = None,
) -> tuple[bool, str]:
    """Validate existence, non-empty size, optional byte count, and SHA-256."""
    if not filepath.exists() or not filepath.is_file():
        return False, "missing"

    actual_size = filepath.stat().st_size
    if actual_size == 0:
        return False, "empty (0 bytes)"

    if expected_size is not None and actual_size != expected_size:
        return False, f"size mismatch (expected {expected_size} B, got {actual_size} B)"

    if expected_sha256:
        actual_sha = compute_sha256(filepath)
        if actual_sha.lower() != expected_sha256.lower():
            return False, f"sha256 mismatch (expected {expected_sha256[:12]}..., got {actual_sha[:12]}...)"

    return True, "ok"


def resolve_download_url(filename: str, base_url: Optional[str] = None) -> Optional[str]:
    """Resolve download URL from per-file env var, base_url, or HF_MODEL_REPO_ID."""
    env_var = ENV_URL_MAP.get(filename)
    if env_var:
        direct = os.getenv(env_var, "").strip()
        if direct:
            return direct

    if base_url:
        return f"{base_url.rstrip('/')}/{filename}"

    hf_repo = os.getenv("HF_MODEL_REPO_ID", "").strip()
    if hf_repo:
        return f"https://huggingface.co/{hf_repo}/resolve/main/{filename}"

    return None


def download_file(url: str, dest: Path, timeout: int = 120) -> None:
    """Stream download a file atomically via a temporary .part file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")

    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with open(tmp_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    tmp_path.replace(dest)


def ensure_models(
    models_dir: Path = MODELS_DIR,
    base_url: Optional[str] = None,
    verify_only: bool = False,
    allow_missing: bool = False,
) -> int:
    """Verify and optionally download model checkpoints."""
    manifest = load_checksums_manifest(models_dir / "checksums.json")
    files_spec = manifest.get("files", {})

    if not files_spec:
        # Fallback list if checksums.json has not been generated yet
        files_spec = {
            "resnet18_best.pt": {"required": True},
            "custom_cnn_best.pt": {"required": True},
            "suitability_prototypes.pt": {"required": False},
        }

    missing_or_invalid: list[str] = []

    for fname, meta in files_spec.items():
        target = models_dir / fname
        ok, reason = verify_file_integrity(
            target,
            expected_size=meta.get("size_bytes"),
            expected_sha256=meta.get("sha256"),
        )
        if ok:
            print(f"[OK] {fname} ({target.stat().st_size / (1024 * 1024):.2f} MB)")
            continue

        print(f"[WARN] {fname}: {reason}")
        if verify_only:
            missing_or_invalid.append(fname)
            continue

        url = resolve_download_url(fname, base_url=base_url)
        if not url:
            print(f"  -> No download URL configured for {fname}.")
            missing_or_invalid.append(fname)
            continue

        try:
            print(f"  -> Downloading {fname} from {url} ...")
            download_file(url, target)
            ok_after, reason_after = verify_file_integrity(
                target,
                expected_size=meta.get("size_bytes"),
                expected_sha256=meta.get("sha256"),
            )
            if not ok_after:
                print(f"  -> [ERROR] Integrity check failed after download: {reason_after}")
                target.unlink(missing_ok=True)
                missing_or_invalid.append(fname)
            else:
                print(f"  -> [VERIFIED] {fname} downloaded and verified.")
        except Exception as exc:
            print(f"  -> [ERROR] Failed to download {fname}: {exc}")
            missing_or_invalid.append(fname)

    if missing_or_invalid:
        print("\nMissing or unverified model artifacts:", ", ".join(missing_or_invalid))
        print(
            "Manual Setup Instructions:\n"
            "  1. Train locally (`python scripts/train_custom_cnn.py` and `python scripts/train_resnet18.py`), OR\n"
            "  2. Mount your `models/` folder containing the `.pt` files into `/app/models`, OR\n"
            "  3. Set `HF_MODEL_REPO_ID` or per-file `*_URL` environment variables (see `.env.example`)."
        )
        return 0 if allow_missing else 1

    print("\nAll model checkpoints verified successfully.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify or download Satellite Land-Use Classifier checkpoints.")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR, help="Directory containing model checkpoints")
    parser.add_argument("--base-url", type=str, default=None, help="Base URL hosting checkpoint files")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing local checkpoints")
    parser.add_argument("--allow-missing", action="store_true", help="Exit 0 even if models are missing (for degraded startup)")
    parser.add_argument("--write-checksums", action="store_true", help="Regenerate models/checksums.json from local files")

    args = parser.parse_args()

    if args.write_checksums:
        manifest = generate_checksums_manifest(args.models_dir, args.models_dir / "checksums.json")
        print(f"Wrote checksums manifest with {len(manifest['files'])} files -> {args.models_dir / 'checksums.json'}")
        return 0

    return ensure_models(
        models_dir=args.models_dir,
        base_url=args.base_url,
        verify_only=args.verify_only,
        allow_missing=args.allow_missing,
    )


if __name__ == "__main__":
    raise SystemExit(main())
