"""
Step 5: write Backend/models/image_quality_manifest.json (tracked) for the trained model.

The backend verifies the model file against this SHA-256 before loading and reads the
class order and decision threshold (chosen on the validation split) from here.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from common import CLASSES, QUALITY_DATA_DIR, QUALITY_MODEL_PATH, REPORT_DIR
from app.services.model_service.model_gate import sha256_file


def main() -> None:
    training = json.loads((REPORT_DIR / "training_report.json").read_text(encoding="utf-8"))
    evaluation = json.loads((REPORT_DIR / "evaluation_report.json").read_text(encoding="utf-8"))
    dataset = json.loads((QUALITY_DATA_DIR / "dataset_summary.json").read_text(encoding="utf-8"))
    manifest = {
        "manifest_version": 1,
        "model_name": "sydera_image_quality_cnn",
        "model_version": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "model_file": QUALITY_MODEL_PATH.name,
        "model_sha256": sha256_file(QUALITY_MODEL_PATH),
        "status": "experimental",
        "purpose": "Image-quality gate before eczema assessment. Not an eczema model. Not clinically validated.",
        "classes": CLASSES,
        "input": {"shape": [224, 224, 3], "pixel_range": "0-255 (scaling to 0-1 inside the model)",
                  "preprocessing": "app/services/quality_service/preprocessing.py (EXIF transpose, RGB, Lanczos resize of the whole image to 224x224)"},
        "decision_threshold": training["decision_threshold"]["threshold"],
        "decision_rule": "ACCEPTABLE iff P(acceptable) >= decision_threshold; otherwise REJECTED with the most probable poor-quality class as the reason",
        "threshold_selection": training["decision_threshold"],
        "rule_based_checks": {"min_side_px": "IMAGE_QUALITY_MIN_SIDE_PX (default 224) -> REJECTED low_resolution before the CNN"},
        "training_data": {
            "source": "SkinDisNet (Mendeley Data, DOI 10.17632/yj3md44hxg.2), local partial copy",
            "licence": "CC BY-NC 4.0 (non-commercial use, attribution required)",
            "labels": "synthetic degradations of screened source images; 26 natural images reviewed by one non-expert",
            "acceptable_sources": dataset["acceptable_sources_used"],
            "sources_per_split": dataset["sources_per_split"],
            "eczema_test_split_images_used_for_training": 0,
        },
        "synthetic_test_metrics": {
            "multiclass_accuracy": evaluation["test_multiclass"]["accuracy"],
            "multiclass_macro_f1": evaluation["test_multiclass"]["macro_f1"],
            "binary": {k: evaluation["test_binary"][k] for k in (
                "accuracy", "poor_quality_precision", "poor_quality_recall", "poor_quality_f1", "acceptable_retention")},
            "note": "Synthetic degradations only. Real-world performance is unknown.",
        },
        "natural_image_check": {
            "n": evaluation["natural"]["n"],
            "correct_accept_reject_decisions": evaluation["natural"]["correct_decisions"],
            "naturally_blurry_rejected": sum(
                1 for r in evaluation["natural"]["per_image"]
                if r["reviewed_label"] == "blurry" and r["decision"] == "REJECTED"),
            "naturally_blurry_total": sum(1 for r in evaluation["natural"]["per_image"] if r["reviewed_label"] == "blurry"),
            "note": "Tiny set labelled by one non-expert reviewer. Real blur was often missed or given the wrong reason.",
        },
        "framework": {"tensorflow": training["tensorflow"], "keras": training["keras"]},
        "parameters": training["parameters"],
        "reports": "Backend/ml/image_quality/reports/",
    }
    out = QUALITY_MODEL_PATH.parent / "image_quality_manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("written", out)


if __name__ == "__main__":
    main()
