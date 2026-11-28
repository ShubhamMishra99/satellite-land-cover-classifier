"""Model checkpoint verification and Hugging Face Hub download utility.

Supports:
1. Verifying local model checkpoints against `models/checksums.json` (size + SHA-256).
2. Downloading missing checkpoints from Hugging Face Hub (`HF_MODEL_REPO_ID`, with optional
   `HF_TOKEN` for private repositories) or direct per-file URL environment variables.
3. Skipping downloads when valid local checkpoints already exist.
4. Retrying transient network errors and rejecting corrupt or HTML error payloads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse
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


def get_configured_models_dir() -> Path:
    """Resolve models directory from MODELS_DIR env var or default project path."""
    env_dir = os.getenv("MODELS_DIR", "").strip()
    return Path(env_dir) if env_dir else MODELS_DIR


def normalize_hf_repo_id(raw_repo: str) -> str:
    """Normalize a Hugging Face repo ID or URL into 'owner/repo'."""
    cleaned = raw_repo.strip()
    for prefix in ("https://huggingface.co/", "http://huggingface.co/"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):]
    cleaned = cleaned.strip("/")
    parts = [p for p in cleaned.split("/") if p]
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}"
    return cleaned


def should_auto_download() -> bool:
    """Determine if startup auto-download should run from environment flags."""
    flag = os.getenv("AUTO_DOWNLOAD_MODELS", "").strip().lower()
    if flag in ("1", "true", "yes", "on"):
        return True
    if flag in ("0", "false", "no", "off"):
        return False

    # If AUTO_DOWNLOAD_MODELS is unset, auto-enable when HF repo or direct URLs are set
    if os.getenv("HF_MODEL_REPO_ID", "").strip():
        return True
    return any(os.getenv(env_key, "").strip() for env_key in ENV_URL_MAP.values())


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
    """Scan local .pt artifacts in models_dir (and models_dir/inference) and write checksums.json."""
    files_meta: Dict[str, Any] = {}
    inference_dir = models_dir / "inference"

    for pt_file in sorted(models_dir.glob("*.pt")):
        if pt_file.name == "resnet18_phase1_best.pt":
            continue  # Intermediate Phase 1 checkpoint not needed for serving

        full_entry = {
            "variant": "full_training",
            "size_bytes": pt_file.stat().st_size,
            "sha256": compute_sha256(pt_file),
        }
        slim_path = inference_dir / pt_file.name
        if slim_path.exists():
            slim_entry = {
                "variant": "inference_slim",
                "size_bytes": slim_path.stat().st_size,
                "sha256": compute_sha256(slim_path),
            }
            files_meta[pt_file.name] = {
                "required": pt_file.name in ("resnet18_best.pt", "custom_cnn_best.pt"),
                "size_bytes": slim_entry["size_bytes"],
                "sha256": slim_entry["sha256"],
                "accepted_variants": [slim_entry, full_entry],
            }
        else:
            files_meta[pt_file.name] = {
                "required": pt_file.name in ("resnet18_best.pt", "custom_cnn_best.pt"),
                "size_bytes": full_entry["size_bytes"],
                "sha256": full_entry["sha256"],
            }

    manifest = {
        "schema_version": 1,
        "notes": (
            "Checksums for trained model checkpoints and OOD artifacts. "
            "Accepts both slim inference-only exports (models/inference/*) and full training checkpoints (models/*). "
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
    accepted_variants: Optional[List[Dict[str, Any]]] = None,
) -> tuple[bool, str]:
    """Validate existence, non-empty size, byte count, and SHA-256 against expected variants."""
    if not filepath.exists() or not filepath.is_file():
        return False, "missing"

    actual_size = filepath.stat().st_size
    if actual_size == 0:
        return False, "empty (0 bytes)"

    if accepted_variants:
        actual_sha: Optional[str] = None
        reasons: List[str] = []
        for variant in accepted_variants:
            v_size = variant.get("size_bytes")
            v_sha = variant.get("sha256")
            if v_size is not None and actual_size != int(v_size):
                reasons.append(f"{variant.get('variant', 'variant')}: size {actual_size} != {v_size}")
                continue
            if v_sha:
                if actual_sha is None:
                    actual_sha = compute_sha256(filepath)
                if actual_sha.lower() != str(v_sha).lower():
                    reasons.append(f"{variant.get('variant', 'variant')}: sha256 mismatch")
                    continue
            return True, "ok"
        return False, "; ".join(reasons) if reasons else "no accepted variant matched"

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

    hf_repo_raw = os.getenv("HF_MODEL_REPO_ID", "").strip()
    if hf_repo_raw:
        hf_repo = normalize_hf_repo_id(hf_repo_raw)
        revision = os.getenv("HF_MODEL_REVISION", "main").strip() or "main"
        return f"https://huggingface.co/{hf_repo}/resolve/{revision}/{filename}"

    return None


def download_file(url: str, dest: Path, timeout: int = 120, max_retries: int = 3) -> None:
    """Stream download a file atomically via a temporary .part file with retries."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")

    headers: Dict[str, str] = {"User-Agent": "satellite-land-use-classifier/0.2.0"}
    parsed = urlparse(url)
    hf_token = os.getenv("HF_TOKEN", "").strip()
    if hf_token and parsed.netloc.endswith(("huggingface.co", "hf.co")):
        headers["Authorization"] = f"Bearer {hf_token}"

    last_exc: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout, headers=headers, allow_redirects=True) as resp:
                resp.raise_for_status()
                content_type = resp.headers.get("Content-Type", "").lower()
                if "text/html" in content_type:
                    raise ValueError(
                        f"Received unexpected HTML response instead of binary checkpoint from {url}"
                    )
                with open(tmp_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)

            tmp_path.replace(dest)
            return
        except Exception as exc:
            last_exc = exc
            tmp_path.unlink(missing_ok=True)
            # Do not retry 401/403/404 client errors
            if isinstance(exc, requests.HTTPError) and exc.response is not None:
                if exc.response.status_code in (401, 403, 404):
                    raise
            if attempt < max_retries:
                backoff = 2 ** (attempt - 1)
                print(f"  -> Retry {attempt}/{max_retries - 1} in {backoff}s after error: {exc}")
                time.sleep(backoff)

    if last_exc is not None:
        raise last_exc


def ensure_models(
    models_dir: Optional[Path] = None,
    base_url: Optional[str] = None,
    verify_only: bool = False,
    allow_missing: bool = False,
) -> int:
    """Verify and optionally download model checkpoints."""
    target_dir = Path(models_dir) if models_dir is not None else get_configured_models_dir()
    manifest_path = target_dir / "checksums.json"
    if not manifest_path.exists() and CHECKSUMS_FILE.exists():
        manifest_path = CHECKSUMS_FILE

    manifest = load_checksums_manifest(manifest_path)
    files_spec = manifest.get("files", {})

    if not files_spec:
        files_spec = {
            "resnet18_best.pt": {"required": True},
            "custom_cnn_best.pt": {"required": True},
            "suitability_prototypes.pt": {"required": False},
        }

    missing_required: list[str] = []
    missing_optional: list[str] = []

    for fname, meta in files_spec.items():
        is_required = bool(meta.get("required", fname in ("resnet18_best.pt", "custom_cnn_best.pt")))
        target = target_dir / fname
        ok, reason = verify_file_integrity(
            target,
            expected_size=meta.get("size_bytes"),
            expected_sha256=meta.get("sha256"),
            accepted_variants=meta.get("accepted_variants"),
        )
        if ok:
            print(f"[OK] {fname} ({target.stat().st_size / (1024 * 1024):.2f} MB)")
            continue

        print(f"[WARN] {fname}: {reason}")
        if verify_only:
            (missing_required if is_required else missing_optional).append(fname)
            continue

        url = resolve_download_url(fname, base_url=base_url)
        if not url:
            print(f"  -> No download URL configured for {fname}.")
            (missing_required if is_required else missing_optional).append(fname)
            continue

        try:
            print(f"  -> Downloading {fname} from {url} ...")
            download_file(url, target)
            ok_after, reason_after = verify_file_integrity(
                target,
                expected_size=meta.get("size_bytes"),
                expected_sha256=meta.get("sha256"),
                accepted_variants=meta.get("accepted_variants"),
            )
            if not ok_after:
                print(f"  -> [ERROR] Integrity check failed after download: {reason_after}")
                target.unlink(missing_ok=True)
                (missing_required if is_required else missing_optional).append(fname)
            else:
                print(f"  -> [VERIFIED] {fname} downloaded and verified ({target.stat().st_size / (1024 * 1024):.2f} MB).")
        except Exception as exc:
            print(f"  -> [ERROR] Failed to download {fname}: {exc}")
            (missing_required if is_required else missing_optional).append(fname)

    if missing_optional:
        print(f"[INFO] Optional OOD artifacts unavailable ({', '.join(missing_optional)}); continuing with fallback OOD mode.")

    if missing_required:
        print("\nMissing or unverified required model checkpoints:", ", ".join(missing_required))
        print(
            "Setup Instructions:\n"
            "  1. Upload resnet18_best.pt & custom_cnn_best.pt to your Hugging Face model repo, AND\n"
            "  2. Set `HF_MODEL_REPO_ID=Shubhmishra99/satellite-land-use-models` (plus `HF_TOKEN` if private) "
            "or direct `RESNET18_CHECKPOINT_URL` / `CUSTOM_CNN_CHECKPOINT_URL` env vars."
        )
        return 0 if allow_missing else 1

    print("\nAll required model checkpoints verified successfully.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify or download Satellite Land-Use Classifier checkpoints.")
    parser.add_argument("--models-dir", type=Path, default=None, help="Directory containing model checkpoints")
    parser.add_argument("--base-url", type=str, default=None, help="Base URL hosting checkpoint files")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing local checkpoints")
    parser.add_argument("--allow-missing", action="store_true", help="Exit 0 even if models are missing (for degraded startup)")
    parser.add_argument("--auto", action="store_true", help="Only download when AUTO_DOWNLOAD_MODELS=true or repo/URL env vars are configured")
    parser.add_argument("--write-checksums", action="store_true", help="Regenerate models/checksums.json from local files")

    args = parser.parse_args()
    target_dir = args.models_dir if args.models_dir is not None else get_configured_models_dir()

    if args.write_checksums:
        manifest = generate_checksums_manifest(target_dir, target_dir / "checksums.json")
        print(f"Wrote checksums manifest with {len(manifest['files'])} files -> {target_dir / 'checksums.json'}")
        return 0

    if args.auto and not should_auto_download():
        print("[INFO] Auto-download disabled and no remote checkpoint env vars set; verifying local checkpoints.")
        return ensure_models(
            models_dir=target_dir,
            base_url=args.base_url,
            verify_only=True,
            allow_missing=args.allow_missing,
        )

    return ensure_models(
        models_dir=target_dir,
        base_url=args.base_url,
        verify_only=args.verify_only,
        allow_missing=args.allow_missing,
    )


if __name__ == "__main__":
    raise SystemExit(main())
