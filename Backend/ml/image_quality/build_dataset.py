"""
Step 2: build the synthetic image-quality dataset with leakage-safe, grouped splits.

Source selection (from source_inventory.csv):
* EXCLUDED: images with a removed/white background (>20% pixels >= 245) -- a dataset
  preprocessing artefact that is neither normal skin photography nor overexposure.
* EXCLUDED from training: 32 borderline images (very low sharpness or very dark). They were
  reviewed visually; the clearly labelled ones form a small "natural" evaluation set.
* Remaining images are the "acceptable" sources.

Splits:
* Near-duplicate shots (consecutive ids of the same diagnosis that look alike) are clustered
  so a patient's near-identical photos stay in one split.
* Any cluster containing an image from the eczema model's TEST split goes to the quality TEST
  split, so the eczema test set is never used to train or tune the quality model.
* Other clusters: train 75% / validation 15% / test 10% (stratified by diagnosis code, seeded).
* An original and ALL of its degraded variants always share the source's split.

Samples per source:
* acceptable: the original (resized) + 2 mild, quality-preserving variations.
* train/validation: one variant per poor-quality class (sub-type rotated across sources).
* test: one variant per poor-quality SUB-TYPE, for per-category evaluation.

Output: Model/quality_dataset/images/<split>/<label>/*.jpg and manifest.csv (git-ignored).
"""
from __future__ import annotations

import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from common import CLASSES, MODEL_DIR, QUALITY_DATA_DIR, image_group_id
from degradations import DEGRADATIONS, degrade, mild_variation, to_arr, SIZE
from app.services.quality_service.preprocessing import decode_rgb, resize_for_quality_model

SEED = 20261202
WHITE_BACKGROUND_CLIP = 0.20
BORDERLINE_SHARPNESS = 30.0
BORDERLINE_BRIGHTNESS = 45.0

# Single, non-expert visual review of the 32 borderline sources (enlarged thumbnails).
# Uncertain images are listed as None and are not used anywhere.
NATURAL_REVIEW = {
    "EC_174": "blurry", "SD_23": "blurry", "EC_451": "blurry", "EC_452": "blurry", "EC_454": "blurry",
    "TC_212": "blurry", "AD_34": "blurry",
    "CD_354": "underexposed", "CD_355": "underexposed", "CD_356": "underexposed",
    "SC_91": "acceptable", "SC_271": "acceptable", "SC_272": "acceptable", "CD_299": "acceptable",
    "CD_343": "acceptable", "TC_200": "acceptable", "CD_425": "acceptable", "CD_300": "acceptable",
    "CD_313": "acceptable", "TC_211": "acceptable", "SD_15": "acceptable", "TC_26": "acceptable",
    "AD_35": "acceptable", "CD_167": "acceptable", "CD_365": "acceptable", "EC_171": "acceptable",
    "TC_187": None, "TC_61": None, "TC_204": None, "TC_243": None, "EC_32": None, "TC_216": None,
}


def dhash(img224: Image.Image) -> int:
    g = np.asarray(img224.convert("L").resize((9, 8), Image.Resampling.BOX), dtype=np.float32)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def cluster_near_duplicates(rows, images224):
    parent = {r["group_id"]: r["group_id"] for r in rows}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    hashes = {r["group_id"]: dhash(images224[r["group_id"]]) for r in rows}
    by_code = defaultdict(list)
    for r in rows:
        code, num = r["group_id"].split("_")
        by_code[code].append((int(num), r["group_id"]))
    links = 0
    for items in by_code.values():
        items.sort()
        for i, (n1, g1) in enumerate(items):
            for n2, g2 in items[i + 1 : i + 4]:
                if n2 - n1 <= 3 and bin(hashes[g1] ^ hashes[g2]).count("1") <= 18:
                    parent[find(g1)] = find(g2)
                    links += 1
    return {g: find(g) for g in parent}, links


def main() -> None:
    rng = np.random.default_rng(SEED)
    inventory = list(csv.DictReader(open(QUALITY_DATA_DIR / "source_inventory.csv", encoding="utf-8")))
    for r in inventory:
        for k in ("sharpness", "brightness", "bright_clip"):
            r[k] = float(r[k])
        r["in_eczema_test_split"] = r["in_eczema_test_split"] == "True"

    white = [r for r in inventory if r["bright_clip"] > WHITE_BACKGROUND_CLIP]
    border = [r for r in inventory if r["bright_clip"] <= WHITE_BACKGROUND_CLIP
              and (r["sharpness"] < BORDERLINE_SHARPNESS or r["brightness"] < BORDERLINE_BRIGHTNESS)]
    assert {r["group_id"] for r in border} == set(NATURAL_REVIEW), "borderline set changed; re-review required"
    border_ids = {r["group_id"] for r in border}
    sources = [r for r in inventory if r["bright_clip"] <= WHITE_BACKGROUND_CLIP and r["group_id"] not in border_ids]

    images512, images224 = {}, {}
    for r in sources:
        img = decode_rgb((MODEL_DIR / r["path"]).read_bytes())
        images512[r["group_id"]] = to_arr(img)
        images224[r["group_id"]] = resize_for_quality_model(img)

    clusters, links = cluster_near_duplicates(sources, images224)
    members = defaultdict(list)
    for r in sources:
        members[clusters[r["group_id"]]].append(r)

    split_of_cluster = {}
    remaining_by_code = defaultdict(list)
    for cid, rows in members.items():
        if any(r["in_eczema_test_split"] for r in rows):
            split_of_cluster[cid] = "test"
        else:
            remaining_by_code[rows[0]["diagnosis_code"]].append(cid)
    for code in sorted(remaining_by_code):
        cids = sorted(remaining_by_code[code])
        rng.shuffle(cids)
        n = len(cids)
        n_val, n_test = round(n * 0.15), round(n * 0.10)
        for i, cid in enumerate(cids):
            split_of_cluster[cid] = "val" if i < n_val else "test" if i < n_val + n_test else "train"

    out_root = QUALITY_DATA_DIR / "images"
    if out_root.exists():
        shutil.rmtree(out_root)
    manifest = []

    def save(arr, split, label, name, group, cluster, params, origin="synthetic"):
        path = out_root / split / label / f"{name}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(path, format="JPEG", quality=95)
        manifest.append({
            "path": str(path.relative_to(QUALITY_DATA_DIR)).replace("\\", "/"), "split": split, "label": label,
            "subtype": params.get("subtype", "original"), "source_group": group, "cluster": cluster,
            "origin": origin, "params": json.dumps(params),
        })

    poor_classes = [c for c in CLASSES if c != "acceptable"]
    for idx, r in enumerate(sorted(sources, key=lambda r: r["group_id"])):
        g = r["group_id"]
        cluster = clusters[g]
        split = split_of_cluster[cluster]
        src224, src512 = to_arr(images224[g]), images512[g]
        srng = np.random.default_rng([SEED, idx])
        save(src224, split, "acceptable", f"{g}__acceptable_0", g, cluster, {"subtype": "original"})
        for k in (1, 2):
            img, params = mild_variation(src224, srng)
            save(img, split, "acceptable", f"{g}__acceptable_{k}", g, cluster, params)
        for label in poor_classes:
            if split == "test":
                for si in range(len(DEGRADATIONS[label])):
                    img, params = degrade(label, src224, src512, srng, subtype_index=si)
                    save(img, split, label, f"{g}__{label}_{si}", g, cluster, params)
            else:
                img, params = degrade(label, src224, src512, srng, subtype_index=idx)
                save(img, split, label, f"{g}__{label}", g, cluster, params)

    # Natural (non-synthetic) evaluation images: visually reviewed borderline sources.
    for r in border:
        label = NATURAL_REVIEW[r["group_id"]]
        if label is None:
            continue
        img = resize_for_quality_model(decode_rgb((MODEL_DIR / r["path"]).read_bytes()))
        save(to_arr(img), "natural", label, f"{r['group_id']}__natural", r["group_id"], r["group_id"],
             {"subtype": "natural_review"}, origin="natural")

    with open(QUALITY_DATA_DIR / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(manifest[0].keys()))
        writer.writeheader()
        writer.writerows(manifest)

    # Leakage checks
    split_by_group = defaultdict(set)
    for m in manifest:
        split_by_group[m["source_group"]].add(m["split"])
    assert all(len(s) == 1 for s in split_by_group.values()), "a source appears in more than one split"
    test_groups = {r["group_id"] for r in inventory if r["in_eczema_test_split"]}
    assert not any(m["source_group"] in test_groups and m["split"] in ("train", "val") for m in manifest), \
        "eczema test images leaked into quality train/val"

    summary = {
        "seed": SEED,
        "inventory_unique_sources": len(inventory),
        "excluded_white_background": len(white),
        "excluded_borderline_reviewed": len(border),
        "acceptable_sources_used": len(sources),
        "near_duplicate_links": links,
        "clusters": len(members),
        "sources_per_split": {s: len({m["source_group"] for m in manifest if m["split"] == s}) for s in ("train", "val", "test", "natural")},
        "samples_per_split_and_label": {
            s: {c: sum(1 for m in manifest if m["split"] == s and m["label"] == c) for c in CLASSES}
            for s in ("train", "val", "test", "natural")
        },
        "eczema_test_sources_in_quality_test": len({m["source_group"] for m in manifest if m["source_group"] in test_groups}),
    }
    (QUALITY_DATA_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
