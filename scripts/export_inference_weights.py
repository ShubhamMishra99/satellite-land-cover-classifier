"""Export slimmed inference-only checkpoints (stripping optimizer/scheduler state).

Never modifies original training checkpoints (`models/*_best.pt`).
Writes slimmed copies to `models/inference/` and verifies exact parameter
SHA-256 parity so ResNet-18 shrinks from ~128.8 MB to ~44.8 MB (under GitHub's 100 MB limit).
"""

import hashlib
from pathlib import Path
import sys
import torch

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.constants import MODELS_DIR


def _state_dict_hash(sd: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        v = sd[k]
        if isinstance(v, torch.Tensor):
            h.update(k.encode("utf-8"))
            h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()


def export_slim_checkpoint(src_path: Path, dst_path: Path) -> None:
    ckpt = torch.load(src_path, map_location="cpu", weights_only=False)
    slim = {
        "model_state_dict": ckpt["model_state_dict"],
        "model_architecture": ckpt.get("model_architecture"),
        "epoch": ckpt.get("epoch"),
        "best_val_macro_f1": ckpt.get("best_val_macro_f1"),
        "config": ckpt.get("config"),
        "timestamp": ckpt.get("timestamp"),
        "extra_metadata": ckpt.get("extra_metadata", {}),
    }
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim, dst_path)

    reloaded = torch.load(dst_path, map_location="cpu", weights_only=False)
    assert _state_dict_hash(ckpt["model_state_dict"]) == _state_dict_hash(reloaded["model_state_dict"])
    src_mb = src_path.stat().st_size / (1024 * 1024)
    dst_mb = dst_path.stat().st_size / (1024 * 1024)
    print(f"Exported {src_path.name} ({src_mb:.2f} MB) -> {dst_path} ({dst_mb:.2f} MB) [SHA-256 verified]")


def main() -> int:
    out_dir = MODELS_DIR / "inference"
    for name in ("custom_cnn_best.pt", "resnet18_best.pt"):
        src = MODELS_DIR / name
        if src.exists():
            export_slim_checkpoint(src, out_dir / name)
        else:
            print(f"[SKIP] {src} not found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
