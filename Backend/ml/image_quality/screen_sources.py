"""
Step 1: build a de-duplicated inventory of candidate source images and screen their quality.

* Sources: SkinDisNet 'Preprocessed' images + the eczema project's processed split images
  (the local copy holds two partly-overlapping halves). 'Augmented' images are NOT used:
  they are variants of the same originals and would leak across splits.
* Each source gets a group id (e.g. EC_177); duplicates (same bytes or same id) are merged.
* Images that belong to the eczema model's TEST split are flagged so they can never be
  used to train or tune the quality model.
* Objective measurements at the quality model's 224x224 input size:
  - sharpness: variance of the Laplacian of the grey image
  - brightness: mean luminance; contrast: luminance standard deviation
  - dark/bright clipping: fraction of pixels <= 15 or >= 245
  These are used only to SCREEN sources; they are not served to users.

Output: Model/quality_dataset/source_inventory.csv
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from common import (
    ECZEMA_SPLITS,
    ECZEMA_TEST_SPLIT,
    QUALITY_DATA_DIR,
    SKINDISNET_PREPROCESSED,
    image_group_id,
    sha256_bytes,
)
from app.services.quality_service.preprocessing import decode_rgb, resize_for_quality_model


def laplacian_variance(grey: np.ndarray) -> float:
    lap = (-4 * grey[1:-1, 1:-1] + grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2] + grey[1:-1, 2:])
    return float(lap.var())


def measure(img: Image.Image) -> dict:
    small = resize_for_quality_model(img)
    arr = np.asarray(small, dtype=np.float32)
    grey = arr @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return {
        "sharpness": round(laplacian_variance(grey), 2),
        "brightness": round(float(grey.mean()), 2),
        "contrast": round(float(grey.std()), 2),
        "dark_clip": round(float((grey <= 15).mean()), 4),
        "bright_clip": round(float((grey >= 245).mean()), 4),
    }


def main() -> None:
    QUALITY_DATA_DIR.mkdir(parents=True, exist_ok=True)
    test_groups = {image_group_id(p.name) for p in ECZEMA_TEST_SPLIT.rglob("*.jpg")}

    candidates = sorted(SKINDISNET_PREPROCESSED.rglob("*.jpg")) + sorted(ECZEMA_SPLITS.rglob("*.jpg"))
    by_group: dict[str, dict] = {}
    seen_hashes: set[str] = set()
    for path in candidates:
        data = path.read_bytes()
        digest = sha256_bytes(data)
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        group = image_group_id(path.name)
        if group in by_group:  # same image id, different bytes/copy: keep the first
            by_group[group]["duplicate_copies"] += 1
            continue
        img = decode_rgb(data)
        row = {
            "group_id": group,
            "diagnosis_code": group.split("_")[0],
            "path": str(path.relative_to(SKINDISNET_PREPROCESSED.parents[3])),
            "sha256": digest,
            "width": img.width,
            "height": img.height,
            "in_eczema_test_split": group in test_groups,
            "duplicate_copies": 0,
        }
        row.update(measure(img))
        by_group[group] = row

    rows = sorted(by_group.values(), key=lambda r: r["group_id"])
    out = QUALITY_DATA_DIR / "source_inventory.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    def pct(key, q):
        return round(float(np.percentile([r[key] for r in rows], q)), 3)

    print(f"unique source images: {len(rows)}  (eczema-test-split images: {sum(r['in_eczema_test_split'] for r in rows)})")
    for key in ("sharpness", "brightness", "contrast", "dark_clip", "bright_clip"):
        print(f"  {key:12s} p1={pct(key,1)} p5={pct(key,5)} p25={pct(key,25)} p50={pct(key,50)} p95={pct(key,95)} p99={pct(key,99)}")
    print("written", out)


if __name__ == "__main__":
    main()
