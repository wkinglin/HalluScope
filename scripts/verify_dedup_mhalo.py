"""
Additional check: ensure our SFT training set does not overlap with the
public MHALO test set (2,000 samples across 4 subsets).

This protects the claim in Section 5.3 that "we ensure no sample overlap
between our training data and the MHALO test set."

Output: scripts/dedup_report_mhalo.json
"""

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TRAIN_JSON = REPO / "data/train/sft/train.json"
TRAIN_IMG_ROOT = REPO / "data/train/sft"
MHALO_ROOT = REPO / "benchmark/mhalo_data"
MHALO_IMG_ROOT = REPO / "benchmark/mhalo_images"
REPORT_PATH = REPO / "scripts/dedup_report_mhalo.json"

SUBSETS = {
    "mhal": "processed_mhal_dataset.json",
    "geo_170k": "processed_geo_170k.json",
    "mathv_360k": "processed_mathv_360k.json",
    "rlhfv": "processed_rlhfv_dataset.json",
}


def md5_file(p: Path) -> str | None:
    try:
        h = hashlib.md5()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except FileNotFoundError:
        return None


def normalize_text(s: str) -> str:
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"<image>", " ", s)
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_train_question(input_field: str) -> str:
    m = re.search(
        r"Here is the prompt given to the model:\s*\n(.*?)\n\s*Here is the model",
        input_field,
        re.DOTALL,
    )
    return m.group(1).strip() if m else input_field.strip()


def load_train():
    data = json.load(open(TRAIN_JSON))
    rows = []
    for s in data:
        img_rel = s["images"][0]
        img_path = TRAIN_IMG_ROOT / img_rel
        q = parse_train_question(s["input"])
        rows.append(
            {
                "img_rel": img_rel,
                "img_path": img_path,
                "q_norm": normalize_text(q),
            }
        )
    return rows


def load_mhalo_subset(subset: str):
    path = MHALO_ROOT / SUBSETS[subset]
    data = json.load(open(path))
    rows = []
    for s in data:
        img_field = s.get("image_path") or s.get("image") or ""
        if subset in ("mhal", "rlhfv"):
            img_path = MHALO_IMG_ROOT / subset / img_field
        else:
            img_path = MHALO_IMG_ROOT / subset / img_field
        q = s.get("prompt") or s.get("question") or ""
        rows.append({"img_path": img_path, "img_field": img_field, "q_norm": normalize_text(q)})
    return rows


def hash_rows(rows, side):
    missing = 0
    for r in rows:
        h = md5_file(r["img_path"])
        if h is None:
            missing += 1
        r["img_md5"] = h
    print(f"[hash] {side}: missing={missing}/{len(rows)}")
    return missing


def main():
    train = load_train()
    print(f"[load] train rows: {len(train)}")
    hash_rows(train, "train")

    train_img_set = {r["img_md5"] for r in train if r["img_md5"]}
    train_iq = {(r["img_md5"], r["q_norm"]) for r in train if r["img_md5"]}

    per_subset = {}
    overall = {"L1": 0, "L2": 0, "size": 0, "missing": 0}
    for subset in SUBSETS:
        rows = load_mhalo_subset(subset)
        missing = hash_rows(rows, f"mhalo:{subset}")
        unique_imgs = {r["img_md5"] for r in rows if r["img_md5"]}
        iq = {(r["img_md5"], r["q_norm"]) for r in rows if r["img_md5"]}
        l1 = len(unique_imgs & train_img_set)
        l2 = len(iq & train_iq)
        per_subset[subset] = {
            "size": len(rows),
            "missing_images": missing,
            "unique_images": len(unique_imgs),
            "L1_image_overlap": l1,
            "L2_image_question_overlap": l2,
        }
        overall["size"] += len(rows)
        overall["missing"] += missing
        overall["L1"] += l1
        overall["L2"] += l2

    report = {
        "train_size": len(train),
        "mhalo_per_subset": per_subset,
        "mhalo_total": {
            "size": overall["size"],
            "missing_images": overall["missing"],
            "L1_image_overlap": overall["L1"],
            "L2_image_question_overlap": overall["L2"],
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("\n" + json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n[report] -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
