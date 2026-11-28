"""Prepare strictly leakage-free ID and OOD datasets for calibration, validation, and final test.

Splits:
- In-Distribution (EuroSAT RGB):
  * Fit/Reference: EuroSAT train (18,900 images) - used ONLY for fitting Mahalanobis & prototypes
  * Calibration:   First 2,025 stratified EuroSAT val images (seed 42)
  * Validation:    Second 2,025 stratified EuroSAT val images (seed 42)
  * Final Test:    Original untouched 4,050 EuroSAT test images

- Out-of-Distribution (OOD):
  * Calibration:   200 unseen CIFAR-10 images (indices 0..199) + 10 synthetic (docs/geom/noise/solid)
  * Validation:    200 unseen CIFAR-10 images (indices 200..399) + 10 synthetic (docs/geom/noise/solid)
  * Final Test:    400 unseen CIFAR-10 images (indices 400..799) + 6 repo fixtures
                   (dog, human portrait, indoor room, food, blank white, uniform noise)
                   + 14 unseen synthetic (docs/geom/noise/solid)
"""

import json
import math
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
from PIL import Image, ImageDraw
from sklearn.model_selection import StratifiedShuffleSplit
from torchvision.datasets import CIFAR10

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.constants import PROCESSED_DATA_DIR


def _save_document_image(path: Path, seed: int, variant: int) -> None:
    rng = np.random.default_rng(seed)
    bg = int(rng.integers(235, 256))
    im = Image.new("RGB", (256, 256), (bg, bg, bg))
    draw = ImageDraw.Draw(im)
    texts = [
        [
            "INVOICE #2026-0419",
            "Date: 2026-11-28",
            "Item: Sensor Module",
            "Qty: 4   Total: $420.00",
            "Status: APPROVED",
        ],
        [
            "def compute_ood(logits):",
            "    e = torch.logsumexp(logits, 1)",
            "    return e.detach().numpy()",
            "# OOD calibration module",
            "assert score.shape[0] > 0",
        ],
        [
            "ACADEMIC TRANSCRIPT",
            "CS-401 Deep Learning  A",
            "CS-412 Computer Vision A+",
            "MA-305 Linear Algebra  A",
            "GPA: 3.92 / 4.00",
        ],
        [
            "QUARTERLY FINANCIAL REPORT",
            "Revenue:   $1,240,500",
            "Expenses:    $810,200",
            "Net Margin:     34.7%",
            "Audit Complete: YES",
        ],
    ]
    lines = texts[variant % len(texts)]
    y = 20
    for line in lines:
        draw.text((16, y), line, fill=(15, 15, 25))
        y += 32
    # Add table/border lines
    draw.rectangle([10, 10, 245, 245], outline=(40, 40, 40), width=2)
    draw.line([(10, 50), (245, 50)], fill=(100, 100, 100), width=1)
    im.save(path, format="JPEG", quality=92)


def _save_geometric_image(path: Path, seed: int, variant: int) -> None:
    rng = np.random.default_rng(seed)
    im = Image.new("RGB", (256, 256), (242, 244, 248))
    draw = ImageDraw.Draw(im)
    mode = variant % 4
    if mode == 0:
        for _ in range(5):
            x0, y0 = int(rng.integers(10, 140)), int(rng.integers(10, 140))
            w, h = int(rng.integers(30, 100)), int(rng.integers(30, 100))
            col = tuple(int(c) for c in rng.integers(30, 230, size=3))
            draw.rectangle([x0, y0, x0 + w, y0 + h], fill=col, outline=(0, 0, 0), width=2)
    elif mode == 1:
        for r in range(110, 15, -20):
            col = tuple(int(c) for c in rng.integers(40, 220, size=3))
            draw.ellipse([128 - r, 128 - r, 128 + r, 128 + r], fill=col, outline=(20, 20, 20), width=2)
    elif mode == 2:
        step = 16 + (variant % 3) * 8
        arr = np.zeros((128, 128, 3), dtype=np.uint8)
        for i in range(128):
            for j in range(128):
                if ((i // step) + (j // step)) % 2 == 0:
                    arr[i, j] = [250, 250, 250]
                else:
                    arr[i, j] = [20, 20, 30]
        im = Image.fromarray(arr, mode="RGB")
    else:
        for _ in range(4):
            pts = [(int(rng.integers(10, 245)), int(rng.integers(10, 245))) for _ in range(3)]
            col = tuple(int(c) for c in rng.integers(20, 235, size=3))
            draw.polygon(pts, fill=col, outline=(0, 0, 0))
    im.save(path, format="JPEG", quality=92)


def _save_noise_image(path: Path, seed: int, variant: int) -> None:
    rng = np.random.default_rng(seed)
    mode = variant % 3
    if mode == 0:
        arr = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    elif mode == 1:
        mean = int(rng.integers(90, 165))
        std = float(rng.uniform(25, 55))
        arr = rng.normal(mean, std, size=(128, 128, 3)).clip(0, 255).astype(np.uint8)
    else:
        # High-frequency sinusoidal interference + noise
        x = np.linspace(0, 12 * math.pi, 128)
        xx, yy = np.meshgrid(x, x)
        base = 128 + 60 * np.sin(xx + variant) * np.cos(yy * 1.3)
        noise = rng.normal(0, 25, size=(128, 128))
        ch0 = np.clip(base + noise, 0, 255)
        ch1 = np.clip(128 + 50 * np.cos(xx * 0.7 - yy) + noise, 0, 255)
        ch2 = np.clip(128 + 50 * np.sin(yy * 1.1) + noise, 0, 255)
        arr = np.stack([ch0, ch1, ch2], axis=-1).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG", quality=92)


def _save_solid_or_gradient(path: Path, variant: int) -> None:
    colors = [(0, 0, 0), (128, 128, 128), (220, 30, 30), (30, 60, 220)]
    if variant % 2 == 0:
        col = colors[(variant // 2) % len(colors)]
        im = Image.new("RGB", (128, 128), col)
    else:
        arr = np.zeros((128, 128, 3), dtype=np.uint8)
        for i in range(128):
            arr[i, :, 0] = int(255 * (i / 127.0))
            arr[:, i, 1] = int(255 * (1.0 - i / 127.0))
            arr[i, :, 2] = int(127 + 127 * math.sin(i / 8.0 + variant))
        im = Image.fromarray(arr, mode="RGB")
    im.save(path, format="JPEG", quality=92)


def build_ood_benchmark() -> Dict:
    with open(PROCESSED_DATA_DIR / "splits.json", "r", encoding="utf-8") as f:
        splits = json.load(f)

    val_items = splits["val"]
    val_labels = np.array([it["label"] for it in val_items])

    # Stratified 50/50 split of EuroSAT val (4,050) -> calib (2,025) & val (2,025)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    calib_idx, val_eval_idx = next(sss.split(val_items, val_labels))

    id_calib = [val_items[i] for i in calib_idx]
    id_val = [val_items[i] for i in val_eval_idx]
    id_test = splits["test"]  # Untouched 4,050 test samples

    out_img_root = Path("data/ood_generated")
    out_img_root.mkdir(parents=True, exist_ok=True)

    # Load CIFAR-10 test set (already downloaded to data/ood_raw)
    cifar_ds = CIFAR10(root="data/ood_raw", train=False, download=False)
    cifar_classes = cifar_ds.classes

    # Use deterministic permutation of CIFAR-10 test indices with seed 42
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(cifar_ds))

    split_specs = [
        ("calibration", perm[0:200], 2, 3, 3, 2, False),
        ("validation", perm[200:400], 2, 3, 3, 2, False),
        ("test", perm[400:800], 4, 4, 4, 2, True),
    ]

    ood_splits: Dict[str, List[Dict]] = {}
    seed_counter = 1000

    for split_name, cifar_indices, n_doc, n_geom, n_noise, n_solid, include_fixtures in split_specs:
        split_dir = out_img_root / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        entries: List[Dict] = []

        # 1. Natural photos from CIFAR-10 (dogs, cats, birds, deer, frogs, horses, vehicles)
        for k, idx in enumerate(cifar_indices):
            img, lbl_idx = cifar_ds[int(idx)]
            cls_name = cifar_classes[lbl_idx]
            cat = "dog" if cls_name == "dog" else f"natural_{cls_name}"
            p = split_dir / f"cifar_{k:03d}_{cls_name}.jpg"
            img.save(p, format="JPEG", quality=95)
            entries.append({"path": p.as_posix(), "category": cat, "source": "cifar10_test"})

        # 2. Documents
        for d in range(n_doc):
            seed_counter += 1
            p = split_dir / f"document_{d:02d}.jpg"
            _save_document_image(p, seed=seed_counter, variant=seed_counter)
            entries.append({"path": p.as_posix(), "category": "document", "source": "synthetic_doc"})

        # 3. Geometric
        for g in range(n_geom):
            seed_counter += 1
            p = split_dir / f"geometric_{g:02d}.jpg"
            _save_geometric_image(p, seed=seed_counter, variant=seed_counter)
            entries.append({"path": p.as_posix(), "category": "geometric", "source": "synthetic_geom"})

        # 4. Random / structured noise
        for n in range(n_noise):
            seed_counter += 1
            p = split_dir / f"noise_{n:02d}.jpg"
            _save_noise_image(p, seed=seed_counter, variant=seed_counter)
            entries.append({"path": p.as_posix(), "category": "noise", "source": "synthetic_noise"})

        # 5. Solid / Gradient
        for s in range(n_solid):
            seed_counter += 1
            p = split_dir / f"solid_grad_{s:02d}.jpg"
            _save_solid_or_gradient(p, variant=seed_counter)
            entries.append({"path": p.as_posix(), "category": "solid_gradient", "source": "synthetic_solid"})

        # 6. Repo OOD fixtures (strictly reserved for final test split only!)
        if include_fixtures:
            fixture_map = {
                "dog_golden_retriever.jpg": "dog_photo",
                "human_portrait.jpg": "human_portrait",
                "indoor_living_room.jpg": "indoor_room",
                "food_pasta_plate.jpg": "food_photo",
                "blank_white.jpg": "solid_gradient",
                "random_uniform_noise.jpg": "noise",
            }
            for fname, cat in fixture_map.items():
                fp = Path("tests/fixtures/ood") / fname
                if fp.exists():
                    entries.append({"path": fp.as_posix(), "category": cat, "source": "repo_fixture"})

        ood_splits[split_name] = entries

    manifest = {
        "strategy": (
            "Strict zero-leakage OOD partitioning: EuroSAT train (18,900) used exclusively for fitting "
            "Mahalanobis statistics & suitability prototypes; EuroSAT val (4,050) stratified 50/50 into "
            "calibration (2,025) and validation (2,025); EuroSAT test (4,050) kept untouched for final "
            "evaluation. OOD images use strictly disjoint CIFAR-10 test indices + distinct synthetic "
            "documents/geometric/noise/solid images + repo fixtures reserved for final test only."
        ),
        "seed": 42,
        "id_splits": {
            "calibration": id_calib,
            "validation": id_val,
            "test_count": len(id_test),
        },
        "ood_splits": ood_splits,
    }

    manifest_path = PROCESSED_DATA_DIR / "ood_splits.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"Saved OOD splits manifest -> {manifest_path}\n"
        f"  Calibration : {len(id_calib)} ID + {len(ood_splits['calibration'])} OOD\n"
        f"  Validation  : {len(id_val)} ID + {len(ood_splits['validation'])} OOD\n"
        f"  Final Test  : {len(id_test)} ID + {len(ood_splits['test'])} OOD"
    )
    return manifest


if __name__ == "__main__":
    build_ood_benchmark()
