"""
Evaluate HalluScope-8B hallucination classification on HalLoc caption test set.

Maps HalluScope 12-type taxonomy → HalLoc 3 categories (object/attribute/relationship).
Computes detection coverage and classification accuracy.

Usage:
    python -m halluscope.eval.run_halloc_eval \
        --halloc_data /path/to/halloc/dataset/halloc_caption.json \
        --image_dir /path/to/halloc/images \
        --vllm_url http://localhost:8001/v1 \
        --output_dir results/halloc_caption_eval
"""

import argparse
import base64
import io
import json
import os
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image
from tqdm import tqdm

# ============================================================================
# Type mapping: HalluScope 12 → HalLoc 3
# ============================================================================

HALLUSCOPE_TO_HALLOC = {
    "Object": "object",
    "OCR": "object",
    "Color_Attribute": "attribute",
    "Shape_Attribute": "attribute",
    "Numerical_Attribute": "attribute",
    "Spatial_Attribute": "attribute",
    "Spatial_Relation": "relationship",
    "Numerical_Relation": "relationship",
    # reasoning types → discard
    "Logical_Error": None,
    "Calculation_Error": None,
    "Knowledge_Error": None,
    "Query_Misunderstanding": None,
}

HALLOC_CATEGORIES = ["object", "attribute", "relationship"]


# ============================================================================
# Step 1: Convert HalLoc caption test → eval format
# ============================================================================

def find_image_path(image_id: str, image_dir: str) -> Optional[str]:
    for subdir in ["VG_100K", "VG_100K_2"]:
        p = os.path.join(image_dir, subdir, f"{image_id}.jpg")
        if os.path.exists(p):
            return p
    return None


def extract_gold_spans(annotations: dict, hallucinated_text: str) -> List[dict]:
    """Extract gold spans from HalLoc annotations (object/attribute/relationship only)."""
    gold = []

    for entry in annotations.get("object", []):
        obj = entry.get("obj", {})
        ci = obj.get("char_index", "")
        if ":" not in ci:
            continue
        s, e = ci.split(":")
        s, e = int(s), int(e)
        gold.append({
            "category": "object",
            "char_start": s,
            "char_end": e,
            "text": hallucinated_text[s:e],
        })

    for entry in annotations.get("attribute", []):
        attr = entry.get("attribute", entry.get("attr", {}))
        ci = attr.get("char_index", "")
        if ":" not in ci:
            continue
        s, e = ci.split(":")
        s, e = int(s), int(e)
        gold.append({
            "category": "attribute",
            "char_start": s,
            "char_end": e,
            "text": hallucinated_text[s:e],
        })

    for entry in annotations.get("relationship", []):
        # prefer predicate > object > subject
        for key in ["predicate", "object", "subject"]:
            part = entry.get(key, {})
            ci = part.get("char_index", "")
            if ":" in ci:
                s, e = ci.split(":")
                s, e = int(s), int(e)
                gold.append({
                    "category": "relationship",
                    "char_start": s,
                    "char_end": e,
                    "text": hallucinated_text[s:e],
                })
                break

    return gold


def convert_halloc_data(halloc_path: str, image_dir: str, output_path: str) -> List[dict]:
    """Convert HalLoc caption test split to eval format."""
    raw = json.load(open(halloc_path))
    test_samples = [s for s in raw if s["split"] == "test"]
    print(f"HalLoc caption test: {len(test_samples)} samples")

    converted = []
    skipped_no_image = 0
    skipped_no_gold = 0

    for s in test_samples:
        img_path = find_image_path(str(s["image_id"]), image_dir)
        if img_path is None:
            skipped_no_image += 1
            continue

        gold_spans = extract_gold_spans(s["annotations"], s["hallucinated_text"])
        # filter out scene (already excluded) and ensure we have gold
        gold_spans = [g for g in gold_spans if g["category"] in HALLOC_CATEGORIES]
        if not gold_spans:
            skipped_no_gold += 1
            continue

        prompt = s["prompt"].replace("<image>", "").strip()

        converted.append({
            "id": s["id"],
            "question": prompt,
            "test_answer": s["hallucinated_text"],
            "image_path": img_path,
            "gold_spans": gold_spans,
        })

    print(f"Converted: {len(converted)} samples "
          f"(skipped: {skipped_no_image} no image, {skipped_no_gold} no gold spans)")

    # stats
    cat_counts = Counter(g["category"] for s in converted for g in s["gold_spans"])
    total_spans = sum(cat_counts.values())
    print(f"Gold spans: {total_spans} total — {dict(cat_counts)}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(converted, f, ensure_ascii=False, indent=2)
    print(f"Saved to {output_path}")

    return converted


# ============================================================================
# Step 2: Run HalluScope-8B inference via vLLM
# ============================================================================

SYSTEM_PROMPT = """You are a precise hallucination detector and classifier for multimodal large language models.

Your task is to analyze images and model responses to identify hallucinations. You must tag each hallucination with its specific type.

Hallucination Types (use exactly these type names in tags):

Perception-based Hallucinations (can be directly verified from the image):
   - Object: Incorrect identification of objects in visual content.
   - OCR: Failure in text recognition processes within images.
   - Numerical_Attribute: Misinterpretation of numerical values in visual elements.
   - Color_Attribute: Errors in identifying the color.
   - Shape_Attribute: Misrecognition of object shapes.
   - Spatial_Attribute: Errors in recognizing the position, orientation, or distance of the object.

Reasoning-based Hallucinations (require inference beyond direct perception):
   - Logical_Error: Errors in reasoning, such as incorrect causal relationships or conflicts in inference steps.
   - Calculation_Error: Errors in mathematical operations (e.g., addition, subtraction, equation solving).
   - Knowledge_Error: Applies incorrect domain knowledge or makes unrealistic inferences (e.g., violating common sense or physical laws).
   - Query_Misunderstanding: Provides incorrect or irrelevant answers due to misunderstanding the query.
   - Numerical_Relation: Misinterpreting the numerical relationship between objects (e.g., misreading proportions or quantities).
   - Spatial_Relation: Misunderstanding the spatial, orientation, or distance relationships between objects.

IMPORTANT OUTPUT FORMAT REQUIREMENTS:
1. Start with EXACTLY this line: "Here is the response with hallucinated content tagged:"
2. Then use <Tagged_Text> tags to wrap the tagged response
3. Inside <Tagged_Text> tags:
   - Output the original response with ONLY <hallucination type="TYPE"> tags added
   - DO NOT modify or change any words in the original response
   - ONLY add <hallucination type="TYPE"> tags around hallucinated content
   - Each tag must include the type attribute specifying the hallucination category
   - If there are no hallucinations, output the original text exactly as is
4. End with </Tagged_Text>
5. DO NOT add any other text, analysis, or explanation
6. ANY OTHER FORMAT WILL BE REJECTED

Remember:
- Tag each hallucination separately and specifically with its type
- Keep the content of the original text strictly unchanged!!!!
- Use exactly the type names listed above (with underscores)
- Perception-based types (Object, OCR, Numerical_Attribute, Color_Attribute, Shape_Attribute, Spatial_Attribute): Use when the error can be directly verified from the image
- Reasoning-based types (Numerical_Relation, Spatial_Relation, Logical_Error, Calculation_Error, Knowledge_Error, Query_Misunderstanding): Use when the error involves comparison, reasoning, or inference beyond direct observation"""


def build_messages(question: str, answer: str) -> List[Dict]:
    user_content = (
        f"<image> \n\n"
        f"Here is the prompt given to the model:\n{question}\n\n"
        f"Here is the model's response:\n{answer}\n\n"
        f'Please analyze the image and add <hallucination type="TYPE"> tags to any '
        f"hallucinated content in the model's response, where TYPE is one of: "
        f"Object, OCR, Numerical_Attribute, Color_Attribute, Shape_Attribute, "
        f"Spatial_Attribute, Logical_Error, Calculation_Error, Knowledge_Error, "
        f"Query_Misunderstanding, Numerical_Relation, Spatial_Relation. "
        f"Remember to tag each hallucinated content separately with its specific type!"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": user_content},
        ]},
    ]


def extract_tags_xml(text: str) -> List[Dict[str, str]]:
    tagged_match = re.search(r'<Tagged_Text>(.*?)</Tagged_Text>', text, re.DOTALL)
    if tagged_match:
        text = tagged_match.group(1).strip()
    pattern = r'<hallucination\s+type="([^"]+)">([^<]*)</hallucination>'
    matches = re.findall(pattern, text)
    return [{'type': t, 'content': c.strip()} for t, c in matches]


class VLLMEngine:
    def __init__(self, vllm_url: str, max_workers: int = 8, max_tokens: int = 4096):
        for key in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY',
                     'all_proxy', 'ALL_PROXY']:
            os.environ.pop(key, None)
        os.environ['NO_PROXY'] = '*'
        os.environ['no_proxy'] = '*'

        from openai import OpenAI
        self.client = OpenAI(base_url=vllm_url, api_key="dummy", timeout=120.0)
        self.max_workers = max_workers
        self.max_tokens = max_tokens
        models = self.client.models.list()
        self.model_name = models.data[0].id if models.data else ""
        print(f"VLLMEngine connected: {vllm_url}, model={self.model_name}")

    def _image_to_data_url(self, image: Image.Image) -> str:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        return f"data:image/png;base64,{b64}"

    def _infer_single(self, messages: List[Dict], image: Image.Image,
                      max_retries: int = 3) -> str:
        data_url = self._image_to_data_url(image)
        oai_msgs = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if isinstance(content, str):
                oai_msgs.append({"role": role, "content": content})
            elif isinstance(content, list):
                parts = []
                for item in content:
                    if item.get("type") == "text":
                        parts.append({"type": "text", "text": item["text"]})
                    elif item.get("type") == "image":
                        parts.append({
                            "type": "image_url",
                            "image_url": {"url": data_url}
                        })
                oai_msgs.append({"role": role, "content": parts})

        for attempt in range(max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=oai_msgs,
                    max_tokens=self.max_tokens,
                    temperature=0.0,
                )
                return (resp.choices[0].message.content or "").strip()
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(2 * (attempt + 1))
                else:
                    print(f"vLLM inference failed: {e}")
                    return ""

    def infer_batch(self, messages_list: List[List[Dict]],
                    images: List[Image.Image],
                    desc: str = "Inferring") -> List[str]:
        n = min(len(messages_list), len(images))
        if n == 0:
            return []
        results = [""] * n
        with ThreadPoolExecutor(max_workers=min(self.max_workers, n)) as executor:
            futures = {}
            for i in range(n):
                f = executor.submit(self._infer_single, messages_list[i], images[i])
                futures[f] = i
            for f in tqdm(as_completed(futures), total=n, desc=desc):
                idx = futures[f]
                try:
                    results[idx] = f.result()
                except Exception as e:
                    print(f"Error at index {idx}: {e}")
        return results


def run_inference(data: List[dict], vllm_url: str, output_path: str,
                  max_workers: int = 8, batch_size: int = 100) -> List[dict]:
    """Run HalluScope-8B on each sample, save predictions."""
    engine = VLLMEngine(vllm_url, max_workers=max_workers)

    pred_path = os.path.join(output_path, "predictions.jsonl")
    os.makedirs(output_path, exist_ok=True)

    # resume from existing predictions
    done_ids = set()
    results = []
    if os.path.exists(pred_path):
        with open(pred_path) as f:
            for line in f:
                r = json.loads(line)
                done_ids.add(r["id"])
                results.append(r)
        print(f"Resuming: {len(done_ids)} already done")

    todo = [s for s in data if s["id"] not in done_ids]
    print(f"To infer: {len(todo)} samples")

    for batch_start in range(0, len(todo), batch_size):
        batch = todo[batch_start:batch_start + batch_size]
        msgs_list = []
        images = []
        for s in batch:
            msgs_list.append(build_messages(s["question"], s["test_answer"]))
            images.append(Image.open(s["image_path"]).convert("RGB"))

        outputs = engine.infer_batch(
            msgs_list, images,
            desc=f"Batch {batch_start // batch_size + 1}"
        )

        with open(pred_path, "a", encoding="utf-8") as f:
            for s, raw_output in zip(batch, outputs):
                tags = extract_tags_xml(raw_output)
                # locate each pred span in test_answer
                pred_spans = []
                for tag in tags:
                    mapped = HALLUSCOPE_TO_HALLOC.get(tag["type"])
                    if mapped is None:
                        continue
                    idx = s["test_answer"].find(tag["content"])
                    if idx == -1:
                        continue
                    pred_spans.append({
                        "category": mapped,
                        "original_type": tag["type"],
                        "char_start": idx,
                        "char_end": idx + len(tag["content"]),
                        "text": tag["content"],
                    })

                record = {
                    "id": s["id"],
                    "raw_output": raw_output,
                    "pred_spans": pred_spans,
                    "gold_spans": s["gold_spans"],
                }
                results.append(record)
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Inference done: {len(results)} total predictions")
    return results


# ============================================================================
# Step 3: Compute classification accuracy
# ============================================================================

def compute_accuracy(results: List[dict], output_path: str):
    """Compute detection coverage and classification accuracy."""

    # per-category counters
    stats = {cat: {"gold": 0, "det_hit": 0, "cls_hit": 0} for cat in HALLOC_CATEGORIES}
    confusion = defaultdict(lambda: defaultdict(int))  # confusion[gold_cat][pred_cat] += 1
    miss_count = defaultdict(int)  # gold_cat → missed count

    total_pred_spans = 0
    total_reasoning_discarded = 0

    for r in results:
        gold_spans = r["gold_spans"]
        pred_spans = r["pred_spans"]
        total_pred_spans += len(pred_spans)

        for g in gold_spans:
            g_cat = g["category"]
            if g_cat not in HALLOC_CATEGORIES:
                continue
            stats[g_cat]["gold"] += 1

            gs, ge = g["char_start"], g["char_end"]

            # find pred spans that cover this gold span
            matched_preds = []
            for p in pred_spans:
                ps, pe = p["char_start"], p["char_end"]
                if ps <= gs and pe >= ge:
                    matched_preds.append(p)

            if not matched_preds:
                miss_count[g_cat] += 1
                continue

            stats[g_cat]["det_hit"] += 1
            # use the first covering pred for classification
            pred_cat = matched_preds[0]["category"]
            confusion[g_cat][pred_cat] += 1

            if pred_cat == g_cat:
                stats[g_cat]["cls_hit"] += 1

    # compute metrics
    total_gold = sum(s["gold"] for s in stats.values())
    total_det = sum(s["det_hit"] for s in stats.values())
    total_cls = sum(s["cls_hit"] for s in stats.values())

    print("\n" + "=" * 70)
    print("HalLoc Classification Evaluation Results")
    print("=" * 70)

    # per-category table
    print(f"\n{'Category':<15} {'Gold':>6} {'Det Hit':>8} {'Cls Hit':>8} "
          f"{'Det Cov':>8} {'Cond Acc':>8} {'E2E Acc':>8}")
    print("-" * 70)
    for cat in HALLOC_CATEGORIES:
        s = stats[cat]
        det_cov = s["det_hit"] / s["gold"] * 100 if s["gold"] else 0
        cond_acc = s["cls_hit"] / s["det_hit"] * 100 if s["det_hit"] else 0
        e2e_acc = s["cls_hit"] / s["gold"] * 100 if s["gold"] else 0
        print(f"{cat:<15} {s['gold']:>6} {s['det_hit']:>8} {s['cls_hit']:>8} "
              f"{det_cov:>7.1f}% {cond_acc:>7.1f}% {e2e_acc:>7.1f}%")

    det_cov_all = total_det / total_gold * 100 if total_gold else 0
    cond_acc_all = total_cls / total_det * 100 if total_det else 0
    e2e_acc_all = total_cls / total_gold * 100 if total_gold else 0
    print("-" * 70)
    print(f"{'Total':<15} {total_gold:>6} {total_det:>8} {total_cls:>8} "
          f"{det_cov_all:>7.1f}% {cond_acc_all:>7.1f}% {e2e_acc_all:>7.1f}%")

    # confusion matrix
    print(f"\nConfusion Matrix (rows=gold, cols=pred):")
    header = f"{'':>15}" + "".join(f"{c:>15}" for c in HALLOC_CATEGORIES) + f"{'miss':>15}"
    print(header)
    for g_cat in HALLOC_CATEGORIES:
        row = f"{g_cat:>15}"
        for p_cat in HALLOC_CATEGORIES:
            row += f"{confusion[g_cat][p_cat]:>15}"
        row += f"{miss_count[g_cat]:>15}"
        print(row)

    # save metrics
    metrics = {
        "total_samples": len(results),
        "total_gold_spans": total_gold,
        "total_pred_spans": total_pred_spans,
        "total_detection_hits": total_det,
        "total_classification_hits": total_cls,
        "detection_coverage": round(det_cov_all, 2),
        "conditional_accuracy": round(cond_acc_all, 2),
        "e2e_accuracy": round(e2e_acc_all, 2),
        "per_category": {},
        "confusion_matrix": {},
    }
    for cat in HALLOC_CATEGORIES:
        s = stats[cat]
        metrics["per_category"][cat] = {
            "gold": s["gold"],
            "det_hit": s["det_hit"],
            "cls_hit": s["cls_hit"],
            "detection_coverage": round(s["det_hit"] / s["gold"] * 100, 2) if s["gold"] else 0,
            "conditional_accuracy": round(s["cls_hit"] / s["det_hit"] * 100, 2) if s["det_hit"] else 0,
            "e2e_accuracy": round(s["cls_hit"] / s["gold"] * 100, 2) if s["gold"] else 0,
        }
        metrics["confusion_matrix"][cat] = {
            p: confusion[cat][p] for p in HALLOC_CATEGORIES
        }
        metrics["confusion_matrix"][cat]["miss"] = miss_count[cat]

    metrics_path = os.path.join(output_path, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"\nMetrics saved to {metrics_path}")

    return metrics


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="HalLoc classification evaluation")
    parser.add_argument("--halloc_data", type=str,
                        default="/path/to/halloc/dataset/halloc_caption.json")
    parser.add_argument("--image_dir", type=str,
                        default="")
    parser.add_argument("--vllm_url", type=str, default="http://localhost:8001/v1")
    parser.add_argument("--output_dir", type=str, default="results/halloc_caption_eval")
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--eval_only", action="store_true",
                        help="Skip inference, only compute metrics from existing predictions")
    args = parser.parse_args()

    eval_data_path = os.path.join(args.output_dir, "caption_test.json")

    if not args.eval_only:
        # Step 1: Convert data
        print("=" * 70)
        print("Step 1: Converting HalLoc caption test data")
        print("=" * 70)
        data = convert_halloc_data(args.halloc_data, args.image_dir, eval_data_path)

        # Step 2: Run inference
        print("\n" + "=" * 70)
        print("Step 2: Running HalluScope-8B inference")
        print("=" * 70)
        results = run_inference(data, args.vllm_url, args.output_dir,
                                max_workers=args.max_workers,
                                batch_size=args.batch_size)
    else:
        # Load existing predictions
        pred_path = os.path.join(args.output_dir, "predictions.jsonl")
        results = []
        with open(pred_path) as f:
            for line in f:
                results.append(json.loads(line))
        print(f"Loaded {len(results)} predictions from {pred_path}")

    # Step 3: Compute accuracy
    print("\n" + "=" * 70)
    print("Step 3: Computing classification accuracy")
    print("=" * 70)
    compute_accuracy(results, args.output_dir)


if __name__ == "__main__":
    main()
