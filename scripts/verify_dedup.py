"""
Verify dedup between training set (29,747) and classification benchmark (733).

Three layers:
  L1 — image-byte MD5 overlap
  L2 — (image_md5, normalized_question) overlap
  L3 — (image_md5, normalized_question, normalized_answer) overlap

Additional:
  Near-duplicate question check via character 5-gram Jaccard >= 0.8 for samples
  that share the same image.

Outputs:
  - Console table
  - JSON report at scripts/dedup_report.json
"""

import hashlib
import json
import os
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TRAIN_JSON = REPO / "data/train/sft/train.json"
TRAIN_IMG_ROOT = REPO / "data/train/sft"
BENCH_JSON = REPO / "benchmark/classification/all_test_eval.json"
BENCH_IMG_ROOT = REPO / "benchmark/classification"
REPORT_PATH = REPO / "scripts/dedup_report.json"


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


def parse_train_response(input_field: str) -> str:
    m = re.search(r"Here is the model's response:\s*\n(.*)", input_field, re.DOTALL)
    return m.group(1).strip() if m else ""


def char_ngrams(s: str, n: int = 5) -> set:
    s = normalize_text(s)
    if len(s) < n:
        return {s}
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def load_train():
    print(f"[load] train: {TRAIN_JSON}")
    data = json.load(open(TRAIN_JSON))
    rows = []
    for s in data:
        img_rel = s["images"][0]
        img_path = TRAIN_IMG_ROOT / img_rel
        q = parse_train_question(s["input"])
        a = parse_train_response(s["input"])
        rows.append(
            {
                "img_rel": img_rel,
                "img_path": img_path,
                "question": q,
                "response": a,
                "q_norm": normalize_text(q),
                "a_norm": normalize_text(a),
            }
        )
    return rows


def load_bench():
    print(f"[load] bench: {BENCH_JSON}")
    data = json.load(open(BENCH_JSON))
    rows = []
    for s in data:
        img_rel = eval(s["image_paths"])[0] if isinstance(s["image_paths"], str) else s["image_paths"][0]
        img_path = BENCH_IMG_ROOT / img_rel
        q = s["question"]
        a = s.get("test_answer", "") or s.get("original_answer", "")
        rows.append(
            {
                "id": s["id"],
                "img_rel": img_rel,
                "img_path": img_path,
                "question": q,
                "response": a,
                "q_norm": normalize_text(q),
                "a_norm": normalize_text(a),
            }
        )
    return rows


def hash_images(rows, side: str):
    print(f"[hash] computing MD5 for {len(rows)} {side} images")
    missing = 0
    for i, r in enumerate(rows):
        if i % 5000 == 0 and i:
            print(f"  {side}: {i}/{len(rows)}")
        h = md5_file(r["img_path"])
        if h is None:
            missing += 1
        r["img_md5"] = h
    print(f"[hash] {side}: missing files = {missing}/{len(rows)}")
    return missing


def main():
    train = load_train()
    bench = load_bench()

    train_missing = hash_images(train, "train")
    bench_missing = hash_images(bench, "bench")

    # L1: image hash overlap
    train_img_set = {r["img_md5"] for r in train if r["img_md5"]}
    bench_img_set = {r["img_md5"] for r in bench if r["img_md5"]}
    l1_overlap = train_img_set & bench_img_set
    print(f"\n[L1] image-MD5 overlap: {len(l1_overlap)} / {len(bench_img_set)} bench images")

    # Build train index by image hash for fast lookup
    train_by_img = defaultdict(list)
    for r in train:
        if r["img_md5"]:
            train_by_img[r["img_md5"]].append(r)

    # L2: (image_md5, q_norm) overlap
    train_iq = {(r["img_md5"], r["q_norm"]) for r in train if r["img_md5"]}
    bench_iq = {(r["img_md5"], r["q_norm"]) for r in bench if r["img_md5"]}
    l2_overlap = train_iq & bench_iq
    print(f"[L2] (image, question) overlap: {len(l2_overlap)} / {len(bench_iq)} bench keys")

    # L3: (image_md5, q_norm, a_norm) overlap
    train_iqa = {(r["img_md5"], r["q_norm"], r["a_norm"]) for r in train if r["img_md5"]}
    bench_iqa = {(r["img_md5"], r["q_norm"], r["a_norm"]) for r in bench if r["img_md5"]}
    l3_overlap = train_iqa & bench_iqa
    print(f"[L3] (image, question, answer) overlap: {len(l3_overlap)} / {len(bench_iqa)} bench keys")

    # Near-duplicate check: for each bench sample whose image is also in train,
    # find max Jaccard(question) against train samples sharing that image.
    print("\n[near-dup] computing character 5-gram Jaccard for shared-image bench samples")
    near_dup_hits = []
    bench_shared_img = [r for r in bench if r["img_md5"] in train_by_img]
    print(f"  bench samples whose image appears in train: {len(bench_shared_img)} / {len(bench)}")

    for b in bench_shared_img:
        b_ngrams = char_ngrams(b["question"])
        best = 0.0
        best_t = None
        for t in train_by_img[b["img_md5"]]:
            j = jaccard(b_ngrams, char_ngrams(t["question"]))
            if j > best:
                best = j
                best_t = t
        if best >= 0.8:
            near_dup_hits.append(
                {
                    "bench_id": b["id"],
                    "bench_img": b["img_rel"],
                    "bench_q": b["question"][:200],
                    "train_q": best_t["question"][:200],
                    "jaccard": round(best, 3),
                }
            )

    print(f"[near-dup] bench samples with q-Jaccard >= 0.8 vs same-image train: {len(near_dup_hits)}")

    # Per-source breakdown of shared-image bench samples (helps reviewers)
    per_source = defaultdict(int)
    for b in bench_shared_img:
        src = b["img_rel"].split("/")[1] if "/" in b["img_rel"] else "unknown"
        per_source[src] += 1

    report = {
        "train_size": len(train),
        "bench_size": len(bench),
        "train_missing_images": train_missing,
        "bench_missing_images": bench_missing,
        "unique_train_images": len(train_img_set),
        "unique_bench_images": len(bench_img_set),
        "L1_image_md5_overlap": len(l1_overlap),
        "L2_image_question_overlap": len(l2_overlap),
        "L3_image_question_answer_overlap": len(l3_overlap),
        "bench_with_shared_image_count": len(bench_shared_img),
        "bench_shared_image_per_source": dict(per_source),
        "near_duplicate_question_count_jaccard_0.8": len(near_dup_hits),
        "near_duplicate_examples": near_dup_hits[:10],
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n[report] written -> {REPORT_PATH}")
    print(json.dumps({k: v for k, v in report.items() if k != "near_duplicate_examples"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
