"""Shared paths and helpers for the image-quality dataset, training and evaluation scripts."""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_DIR = BACKEND_DIR.parent
MODEL_DIR = PROJECT_DIR / "Model"
SKINDISNET_PREPROCESSED = MODEL_DIR / "dataset" / "raw" / "skindisnet" / "Preprocessed"
ECZEMA_SPLITS = MODEL_DIR / "dataset" / "processed"
ECZEMA_TEST_SPLIT = ECZEMA_SPLITS / "test"

QUALITY_DATA_DIR = MODEL_DIR / "quality_dataset"  # git-ignored
REPORT_DIR = Path(__file__).resolve().parent / "reports"  # small JSON/Markdown summaries
QUALITY_MODEL_PATH = BACKEND_DIR / "models" / "image_quality_cnn.keras"  # git-ignored

# Make `app.*` importable so training uses the exact backend preprocessing.
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Quality classes. Index order is the model's output order.
CLASSES = [
    "acceptable",
    "blurry",
    "underexposed",
    "overexposed",
    "poor_lighting",
    "low_resolution",
    "obstructed",
]
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}

_ID_RE = re.compile(r"^([A-Z]+) \((\d+)\)")


def image_group_id(filename: str) -> str:
    """Stable source-image identity, e.g. 'EC (177)(1).jpg' -> 'EC_177'."""
    m = _ID_RE.match(filename)
    if not m:
        raise ValueError(f"Unrecognised SkinDisNet filename: {filename}")
    return f"{m.group(1)}_{int(m.group(2))}"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
