"""
Step 4: evaluate the trained quality CNN on the independent TEST split and the small
NATURAL (non-synthetic) set, using the exact backend preprocessing.

Reports (Backend/ml/image_quality/reports/):
  evaluation_report.json  - all numbers
  evaluation_report.md    - human-readable tables

Sections
  A. Synthetic test split, 7-class (argmax): accuracy, per-class precision/recall/F1, confusion matrix
  B. Synthetic test split, ACCEPTABLE vs REJECTED at the validation-chosen threshold
     (poor quality = positive class), plus whether the rejection reason matches
  C. Per degradation sub-type: rejection rate and reason accuracy
  D. Subset derived from the eczema model's test-split images
  E. Strength sweeps (blur sigma, exposure, resolution, obstruction coverage) on test sources
  F. NATURAL images (single non-expert visual review; tiny; NOT a real-world validation)
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageFilter

from common import CLASSES, QUALITY_DATA_DIR, QUALITY_MODEL_PATH, REPORT_DIR
from degradations import finger_obstruction, to_arr
from app.services.quality_service.preprocessing import prepare_batch

import keras  # noqa: E402

ACC = CLASSES.index("acceptable")


def predict_files(model, paths, batch=64):
    out = []
    for i in range(0, len(paths), batch):
        arrs = np.concatenate([prepare_batch(open(p, "rb").read()) for p in paths[i : i + batch]])
        out.append(model.predict(arrs, verbose=0))
    return np.concatenate(out)


def predict_arrays(model, arrays, batch=64):
    import io
    out = []
    for i in range(0, len(arrays), batch):
        chunk = []
        for a in arrays[i : i + batch]:
            buf = io.BytesIO()
            Image.fromarray(a).save(buf, format="JPEG", quality=95)
            chunk.append(prepare_batch(buf.getvalue()))
        out.append(model.predict(np.concatenate(chunk), verbose=0))
    return np.concatenate(out)


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 4), round(r, 4), round(f, 4)


def decide(probs, threshold):
    """Returns (rejected bool array, reason index array)."""
    rejected = probs[:, ACC] < threshold
    masked = probs.copy()
    masked[:, ACC] = -1
    return rejected, masked.argmax(axis=1)


def multiclass_section(y, probs):
    pred = probs.argmax(axis=1)
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    per_class = {}
    for i, c in enumerate(CLASSES):
        p, r, f = prf(cm[i, i], cm[:, i].sum() - cm[i, i], cm[i, :].sum() - cm[i, i])
        per_class[c] = {"precision": p, "recall": r, "f1": f, "support": int(cm[i, :].sum())}
    return {
        "accuracy": round(float((pred == y).mean()), 4),
        "macro_f1": round(float(np.mean([v["f1"] for v in per_class.values()])), 4),
        "per_class": per_class,
        "confusion_matrix": {"rows_true_cols_pred": CLASSES, "matrix": cm.tolist()},
    }


def binary_section(y, probs, threshold):
    rejected, reason = decide(probs, threshold)
    poor = y != ACC
    tp = int((rejected & poor).sum()); fp = int((rejected & ~poor).sum())
    fn = int((~rejected & poor).sum()); tn = int((~rejected & ~poor).sum())
    p, r, f = prf(tp, fp, fn)
    reason_ok = int(((reason == y) & rejected & poor).sum())
    return {
        "threshold": threshold,
        "accuracy": round((tp + tn) / len(y), 4),
        "poor_quality_precision": p, "poor_quality_recall": r, "poor_quality_f1": f,
        "acceptable_retention": round(tn / max(tn + fp, 1), 4),
        "confusion_matrix": {"labels": ["acceptable", "rejected"],
                             "true_acceptable": [tn, fp], "true_poor_quality": [fn, tp]},
        "correct_reason_among_rejected_poor": round(reason_ok / max(tp, 1), 4),
    }


def per_subtype(rows, y, probs, threshold):
    rejected, reason = decide(probs, threshold)
    groups = defaultdict(list)
    for i, m in enumerate(rows):
        groups[(m["label"], m["subtype"])].append(i)
    out = {}
    for (label, sub), idx in sorted(groups.items()):
        idx = np.array(idx)
        if label == "acceptable":
            out[f"{label}/{sub}"] = {"n": len(idx), "accepted_rate": round(float((~rejected[idx]).mean()), 4)}
        else:
            out[f"{label}/{sub}"] = {
                "n": len(idx),
                "rejected_rate": round(float(rejected[idx].mean()), 4),
                "correct_reason_rate": round(float((rejected[idx] & (reason[idx] == y[idx])).mean()), 4),
            }
    return out


def sweeps(model, rows, threshold, n_sources=80):
    originals = [m for m in rows if m["label"] == "acceptable" and m["subtype"] == "original"][:n_sources]
    srcs = [np.asarray(Image.open(QUALITY_DATA_DIR / m["path"]).convert("RGB")) for m in originals]
    rng = np.random.default_rng(0)
    results = {}

    def run(name, levels, fn):
        res = {}
        for lv in levels:
            arrs = [fn(a, lv) for a in srcs]
            probs = predict_arrays(model, arrs)
            rejected, reason = decide(probs, threshold)
            top = Counter(CLASSES[r] for r, rj in zip(reason, rejected) if rj).most_common(1)
            res[str(lv)] = {"rejected_rate": round(float(rejected.mean()), 3), "top_reason": top[0][0] if top else None}
        results[name] = res

    run("gaussian_blur_sigma_px_at_224", [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.5],
        lambda a, s: a if s == 0 else to_arr(Image.fromarray(a).filter(ImageFilter.GaussianBlur(s))))
    run("exposure_gain", [1.0, 0.7, 0.5, 0.35, 0.25, 0.15],
        lambda a, g: np.clip(a.astype(np.float32) * g, 0, 255).astype(np.uint8))
    run("overexposure_gain", [1.0, 1.3, 1.6, 2.0, 2.5, 3.0],
        lambda a, g: np.clip(a.astype(np.float32) * g, 0, 255).astype(np.uint8))
    run("effective_resolution_px", [224, 160, 112, 80, 64, 48, 32],
        lambda a, px: a if px == 224 else to_arr(Image.fromarray(a).resize((px, px), Image.Resampling.BOX).resize((224, 224), Image.Resampling.NEAREST)))
    run("finger_obstruction", ["random"], lambda a, _: finger_obstruction(a, rng)[0])
    return {"n_sources": len(srcs), "note": "rejection rate per strength level; level 0/1.0/224 is the unmodified image", "results": results}


def to_markdown(report) -> str:
    L = []
    t = report["test_multiclass"]
    L += ["# Image-quality CNN — evaluation report", "",
          "**Status: EXPERIMENTAL.** All test numbers below are on SYNTHETIC degradations of SkinDisNet images "
          "(CC BY-NC 4.0). They are not real-world or clinical performance.", ""]
    L += [f"## A. Synthetic test split — 7-class (n={sum(v['support'] for v in t['per_class'].values())})", "",
          f"Accuracy **{t['accuracy']}**, macro-F1 **{t['macro_f1']}**", "",
          "| class | precision | recall | F1 | support |", "|---|---|---|---|---|"]
    for c, v in t["per_class"].items():
        L.append(f"| {c} | {v['precision']} | {v['recall']} | {v['f1']} | {v['support']} |")
    L += ["", "Confusion matrix (rows = true, columns = predicted):", "",
          "| true \\ pred | " + " | ".join(CLASSES) + " |", "|---" * (len(CLASSES) + 1) + "|"]
    for c, row in zip(CLASSES, t["confusion_matrix"]["matrix"]):
        L.append(f"| {c} | " + " | ".join(str(v) for v in row) + " |")
    b = report["test_binary"]
    cm = b["confusion_matrix"]
    L += ["", f"## B. Synthetic test split — ACCEPTABLE vs REJECTED (threshold {b['threshold']} on P(acceptable), chosen on validation)", "",
          f"Accuracy **{b['accuracy']}** · poor-quality precision **{b['poor_quality_precision']}** · recall **{b['poor_quality_recall']}** · "
          f"F1 **{b['poor_quality_f1']}** · acceptable retention **{b['acceptable_retention']}** · correct reason among rejected poor images **{b['correct_reason_among_rejected_poor']}**", "",
          "| true \\ decision | ACCEPTABLE | REJECTED |", "|---|---|---|",
          f"| acceptable | {cm['true_acceptable'][0]} | {cm['true_acceptable'][1]} |",
          f"| poor quality | {cm['true_poor_quality'][0]} | {cm['true_poor_quality'][1]} |", "",
          "## C. Per degradation sub-type (synthetic test split)", "", "| class/sub-type | n | rejected (or accepted) | correct reason |", "|---|---|---|---|"]
    for k, v in report["test_per_subtype"].items():
        if "accepted_rate" in v:
            L.append(f"| {k} | {v['n']} | accepted {v['accepted_rate']} | — |")
        else:
            L.append(f"| {k} | {v['n']} | rejected {v['rejected_rate']} | {v['correct_reason_rate']} |")
    e = report["eczema_test_derived_subset"]
    L += ["", f"## D. Subset from eczema-model test-split images (n={e['n']})", "",
          f"Binary accuracy {e['binary']['accuracy']}, poor-quality recall {e['binary']['poor_quality_recall']}, acceptable retention {e['binary']['acceptable_retention']}", "",
          "## E. Strength sweeps (rejection rate by degradation strength)", ""]
    for name, res in report["sweeps"]["results"].items():
        L.append(f"- **{name}**: " + ", ".join(f"{lv} → {v['rejected_rate']}" + (f" ({v['top_reason']})" if v['top_reason'] else "") for lv, v in res.items()))
    n = report["natural"]
    L += ["", f"## F. Natural (non-synthetic) images — n={n['n']}", "",
          "Single non-expert visual review of borderline SkinDisNet photos. Too small and too subjective to estimate real-world performance.", "",
          f"Correct accept/reject decisions: {n['correct_decisions']}/{n['n']}", "", "| image | reviewed label | decision | reason | P(acceptable) |", "|---|---|---|---|---|"]
    for r in n["per_image"]:
        L.append(f"| {r['image']} | {r['reviewed_label']} | {r['decision']} | {r['reason'] or '—'} | {r['p_acceptable']} |")
    L += ["", "## Limitations", ""] + [f"- {x}" for x in report["limitations"]]
    return "\n".join(L) + "\n"


def main() -> None:
    training = json.loads((REPORT_DIR / "training_report.json").read_text(encoding="utf-8"))
    threshold = training["decision_threshold"]["threshold"]
    model = keras.saving.load_model(str(QUALITY_MODEL_PATH))
    manifest = list(csv.DictReader(open(QUALITY_DATA_DIR / "manifest.csv", encoding="utf-8")))
    test = [m for m in manifest if m["split"] == "test"]
    natural = [m for m in manifest if m["split"] == "natural"]
    inventory = {r["group_id"]: r for r in csv.DictReader(open(QUALITY_DATA_DIR / "source_inventory.csv", encoding="utf-8"))}

    y = np.array([CLASSES.index(m["label"]) for m in test])
    probs = predict_files(model, [QUALITY_DATA_DIR / m["path"] for m in test])

    ecz_idx = np.array([i for i, m in enumerate(test) if inventory[m["source_group"]]["in_eczema_test_split"] == "True"])
    yn = np.array([CLASSES.index(m["label"]) for m in natural])
    pn = predict_files(model, [QUALITY_DATA_DIR / m["path"] for m in natural])
    rej_n, reason_n = decide(pn, threshold)
    per_image = []
    for m, rj, rs, p in zip(natural, rej_n, reason_n, pn):
        per_image.append({"image": m["source_group"], "reviewed_label": m["label"],
                          "decision": "REJECTED" if rj else "ACCEPTABLE",
                          "reason": CLASSES[rs] if rj else None, "p_acceptable": round(float(p[ACC]), 3)})
    correct_n = int(sum((r["decision"] == "ACCEPTABLE") == (r["reviewed_label"] == "acceptable") for r in per_image))

    report = {
        "status": "experimental",
        "threshold_source": training["decision_threshold"],
        "test_multiclass": multiclass_section(y, probs),
        "test_binary": binary_section(y, probs, threshold),
        "test_per_subtype": per_subtype(test, y, probs, threshold),
        "eczema_test_derived_subset": {"n": int(len(ecz_idx)), "binary": binary_section(y[ecz_idx], probs[ecz_idx], threshold)},
        "sweeps": sweeps(model, test, threshold),
        "natural": {"n": len(natural), "correct_decisions": correct_n, "per_image": per_image,
                    "multiclass_accuracy": round(float((pn.argmax(1) == yn).mean()), 4)},
        "limitations": [
            "Poor-quality test images are synthetic degradations; real-world performance on blurry or badly lit phone photos is unknown.",
            "No labelled real-world poor-quality skin photographs were available; the 26 'natural' images were labelled by one non-expert reviewer.",
            "Source images come from one dataset (SkinDisNet, clinic smartphone photos from Bangladesh); other devices, skin tones and settings are under-represented.",
            "Patient identifiers were unavailable; near-duplicate clustering only approximates patient-level separation.",
            "Probabilities are uncalibrated model outputs, not quality scores.",
            "Not clinically validated. For experimental use only.",
        ],
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (REPORT_DIR / "evaluation_report.md").write_text(to_markdown(report), encoding="utf-8")
    print(to_markdown(report))


if __name__ == "__main__":
    main()
