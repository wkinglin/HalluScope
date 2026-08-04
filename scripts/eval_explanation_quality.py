"""
LLM-as-Judge evaluation for HalluScope explanation (suggestion) quality.

Evaluates on three dimensions (1-5):
  1. Causal Accuracy
  2. Correction Usefulness
  3. Visual Grounding

Judge models: GPT-5.5, Claude-Sonnet-4.6, Gemini-3-Pro

Usage:
    python scripts/eval_explanation_quality.py [--workers 8]
"""

import argparse
import base64
import json
import os
import re
import sys
import time
import random
import logging
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from halluscope.utils.clients.chat_api import ChatAPIClient
from halluscope.utils.clients.anthropic_api import AnthropicAPIClient
from halluscope.utils.clients.response_api import GeminiAPIClient

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("/pfs/jinweilin/workspace/HalluScope/results/mitigation")
OUTPUT_DIR = Path("/pfs/jinweilin/workspace/HalluScope/results/explanation_eval")
BENCH_DIR = Path("/pfs/jinweilin/workspace/HalluScope/benchmark/classification")

JUDGE_PROMPT = """You are an expert evaluator for hallucination diagnosis quality in multimodal AI systems.

You are given:
1. A QUESTION asked about an image
2. The GROUND TRUTH answer
3. The MODEL'S RESPONSE (which may contain hallucinations)
4. A DIAGNOSIS that identified hallucinated spans and tagged them with types
5. An EXPLANATION (suggestion) provided by the diagnosis system

Evaluate the EXPLANATION quality on three dimensions (1-5 scale):

### Causal Accuracy (1-5)
Does the explanation correctly identify WHY the flagged content is a hallucination?
- 5: Precisely identifies the root cause of every hallucination
- 4: Correctly identifies the cause for most hallucinations
- 3: Partially correct, misses or misattributes some causes
- 2: Mostly incorrect or superficial
- 1: Completely wrong or irrelevant

### Correction Usefulness (1-5)
Does the explanation provide actionable correction guidance?
- 5: Specific, correct corrections for all flagged issues
- 4: Useful corrections for most issues
- 3: Some useful guidance but incomplete
- 2: Vague or mostly unhelpful
- 1: No correction guidance or completely wrong

### Visual Grounding (1-5)
Is the explanation grounded in image evidence?
- 5: Clearly references specific visual evidence
- 4: Mostly grounded with minor gaps
- 3: Mix of visual and text-only reasoning
- 2: Mostly text-based with little image reference
- 1: No visual grounding at all

## Input

**Question:** {question}

**Ground Truth Answer:** {ground_truth}

**Model's Response:** {model_response}

**Diagnosed Response (with hallucination tags):**
{diagnosed_response}

**Explanation/Suggestion:**
{suggestion}

## Output Format

Respond in ONLY this JSON format, nothing else:
{{"causal_accuracy": <int 1-5>, "correction_usefulness": <int 1-5>, "visual_grounding": <int 1-5>, "reasoning": "<brief justification in 1-2 sentences>"}}"
"""


def parse_json_response(text: str) -> dict | None:
    text = text.strip()
    json_match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
    if not json_match:
        return None
    try:
        result = json.loads(json_match.group())
        for key in ["causal_accuracy", "correction_usefulness", "visual_grounding"]:
            if key not in result or not isinstance(result[key], int) or not 1 <= result[key] <= 5:
                return None
        return result
    except (json.JSONDecodeError, KeyError, TypeError):
        return None


def encode_image_base64(image_path: str, max_size: int = 768) -> str | None:
    if not os.path.exists(image_path):
        return None
    from PIL import Image
    import io
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    if max(w, h) > max_size:
        ratio = max_size / max(w, h)
        img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def get_mime_type(image_path: str) -> str:
    return "image/jpeg"


def build_prompt(sample: dict) -> str:
    return JUDGE_PROMPT.format(
        question=sample["question"],
        ground_truth=sample.get("original_answer", "") or sample.get("test_answer", ""),
        model_response=sample.get("initial_response", "") or sample.get("model_response", ""),
        diagnosed_response=sample.get("diagnosed_response", ""),
        suggestion=sample.get("suggestion", ""),
    )


def judge_gpt(sample: dict, client: ChatAPIClient) -> dict:
    prompt = build_prompt(sample)
    image_path = sample["image_paths"][0]
    img_b64 = encode_image_base64(image_path)
    if img_b64 is None:
        return {"error": f"image not found: {image_path}", "id": sample["id"]}

    mime = get_mime_type(image_path)
    messages = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{img_b64}"}},
        {"type": "text", "text": prompt},
    ]}]

    for attempt in range(3):
        try:
            resp = client.chat(messages, max_tokens=512)
            result = parse_json_response(resp)
            if result:
                result["id"] = sample["id"]
                return result
        except Exception as e:
            if attempt < 2:
                time.sleep(2 * (attempt + 1) + random.uniform(0, 1))
            else:
                return {"error": str(e), "id": sample["id"]}
    return {"error": "parse failed after 3 attempts (gpt)", "id": sample["id"]}


def judge_claude(sample: dict, client: AnthropicAPIClient) -> dict:
    prompt = build_prompt(sample)
    image_path = sample["image_paths"][0]
    img_b64 = encode_image_base64(image_path)
    if img_b64 is None:
        return {"error": f"image not found: {image_path}", "id": sample["id"]}

    mime = get_mime_type(image_path)
    messages = [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": mime, "data": img_b64}},
        {"type": "text", "text": prompt},
    ]}]

    for attempt in range(3):
        try:
            resp = client.chat_text(messages, max_tokens=512)
            result = parse_json_response(resp)
            if result:
                result["id"] = sample["id"]
                return result
        except Exception as e:
            if attempt < 2:
                time.sleep(2 * (attempt + 1) + random.uniform(0, 1))
            else:
                return {"error": str(e), "id": sample["id"]}
    return {"error": "parse failed after 3 attempts (claude)", "id": sample["id"]}


def judge_gemini(sample: dict, client: GeminiAPIClient) -> dict:
    prompt = build_prompt(sample)
    image_path = sample["image_paths"][0]
    img_b64 = encode_image_base64(image_path)
    if img_b64 is None:
        return {"error": f"image not found: {image_path}", "id": sample["id"]}

    mime = get_mime_type(image_path)
    messages = [{"role": "user", "content": [
        {"type": "image", "mime_type": mime, "data": img_b64},
        {"type": "text", "text": prompt},
    ]}]

    # Gemini client uses its own message format — build raw contents
    contents = [{
        "role": "user",
        "parts": [
            {"inlineData": {"mimeType": mime, "data": img_b64}},
            {"text": prompt},
        ],
    }]

    for attempt in range(3):
        try:
            # Use raw requests since GeminiAPIClient.chat() only supports text
            import requests as req
            url = f"{client.base_url}/v1/responses"
            headers = {"Content-Type": "application/json", "Authorization": f"Bearer {client.api_key}"}
            body = {
                "model": client.model,
                "contents": contents,
                "stream": False,
                "generation_config": {"thinkingConfig": {"thinkingLevel": "HIGH"}},
            }
            r = req.post(url, headers=headers, json=body, timeout=120)
            r.raise_for_status()
            resp_text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
            result = parse_json_response(resp_text)
            if result:
                result["id"] = sample["id"]
                return result
        except Exception as e:
            if attempt < 2:
                time.sleep(2 * (attempt + 1) + random.uniform(0, 1))
            else:
                return {"error": str(e), "id": sample["id"]}
    return {"error": "parse failed after 3 attempts", "id": sample["id"]}


# ── Orchestration ─────────────────────────────────────────────


def run_single_judge(judge_name, samples, max_workers=8):
    if judge_name == "GPT-5.5":
        client = ChatAPIClient(model="GPT-5.5", default_max_tokens=512)
        fn = lambda s: judge_gpt(s, client)
    elif judge_name == "Claude-Sonnet-4.6":
        client = AnthropicAPIClient(model="Claude-Sonnet-4.6", default_max_tokens=512)
        fn = lambda s: judge_claude(s, client)
    elif judge_name == "Gemini-3-Pro":
        client = GeminiAPIClient(model="Gemini 3-Pro-Preview")
        fn = lambda s: judge_gemini(s, client)
    else:
        raise ValueError(f"Unknown judge: {judge_name}")

    results = []
    errors = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fn, s): i for i, s in enumerate(samples)}
        for i, future in enumerate(as_completed(futures)):
            try:
                r = future.result()
                results.append(r)
                if "error" in r:
                    errors += 1
                if (i + 1) % 20 == 0 or (i + 1) == len(samples):
                    ok = [x for x in results if "error" not in x]
                    if ok:
                        ca = sum(x["causal_accuracy"] for x in ok) / len(ok)
                        cu = sum(x["correction_usefulness"] for x in ok) / len(ok)
                        vg = sum(x["visual_grounding"] for x in ok) / len(ok)
                        print(f"  [{judge_name}] {i+1}/{len(samples)} | CA={ca:.2f} CU={cu:.2f} VG={vg:.2f} | err={errors}")
            except Exception as e:
                idx = futures[future]
                results.append({"error": str(e), "id": samples[idx]["id"]})
                errors += 1
    return results


def compute_summary(results, judge_name):
    valid = [r for r in results if "error" not in r]
    summary = {"judge": judge_name, "total": len(results), "valid": len(valid), "errors": len(results) - len(valid)}
    if valid:
        for dim in ["causal_accuracy", "correction_usefulness", "visual_grounding"]:
            scores = [r[dim] for r in valid]
            summary[f"avg_{dim}"] = round(sum(scores) / len(scores), 3)
            summary[f"dist_{dim}"] = {str(i): scores.count(i) for i in range(1, 6)}
        summary["avg_overall"] = round(
            (summary["avg_causal_accuracy"] + summary["avg_correction_usefulness"] + summary["avg_visual_grounding"]) / 3, 3)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3_8b", choices=["qwen3_8b", "llava_7b"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    # Load HalluScope round-1 diagnosed data
    diagnosed_path = RESULTS_DIR / args.model / "halluscope" / "round_1" / "diagnosed.json"
    data = json.load(open(diagnosed_path))
    samples = [s for s in data if s.get("suggestion", "").strip() and s.get("has_hallucinations")]
    print(f"Loaded {len(data)} total, {len(samples)} with non-empty suggestions")

    # Fix image paths: map from old MH paths to benchmark/classification/images/
    bench = json.load(open(BENCH_DIR / "all_test_eval.json"))
    bench_by_ha = {}
    for b in bench:
        ha = b.get("hallucinated_answer", "").strip()[:200]
        if ha:
            img_paths = b["image_paths"] if isinstance(b["image_paths"], list) else eval(b["image_paths"])
            bench_by_ha[ha] = str(BENCH_DIR / img_paths[0])

    fixed = 0
    for s in samples:
        if not os.path.exists(s["image_paths"][0]):
            ha = s.get("hallucinated_answer", "").strip()[:200]
            if ha in bench_by_ha:
                s["image_paths"] = [bench_by_ha[ha]]
                fixed += 1
    print(f"Fixed {fixed} image paths, {sum(1 for s in samples if os.path.exists(s['image_paths'][0]))} images exist")

    judges = ["GPT-5.5", "Claude-Sonnet-4.6", "Gemini-3-Pro"]
    all_summaries = []

    for judge_name in judges:
        print(f"\n{'='*60}")
        print(f"Running judge: {judge_name}")
        print(f"{'='*60}")
        results = run_single_judge(judge_name, samples, max_workers=args.workers)
        summary = compute_summary(results, judge_name)
        all_summaries.append(summary)

        # Save per-judge results
        out_dir = OUTPUT_DIR / args.model
        out_dir.mkdir(parents=True, exist_ok=True)
        judge_slug = judge_name.lower().replace("-", "_").replace(".", "")
        json.dump(results, open(out_dir / f"{judge_slug}_judgments.json", "w"), indent=2, ensure_ascii=False)
        json.dump(summary, open(out_dir / f"{judge_slug}_summary.json", "w"), indent=2, ensure_ascii=False)

        if "avg_overall" in summary:
            print(f"\n  {judge_name}: CA={summary['avg_causal_accuracy']:.3f}  CU={summary['avg_correction_usefulness']:.3f}  VG={summary['avg_visual_grounding']:.3f}  Avg={summary['avg_overall']:.3f}  (n={summary['valid']})")

    # Combined table
    print(f"\n{'='*60}")
    print(f"Combined Results — {args.model} HalluScope Round 1")
    print(f"{'='*60}")
    print(f"{'Judge':<22} {'CA':>6} {'CU':>6} {'VG':>6} {'Avg':>6} {'N':>5}")
    print("-" * 55)
    for s in all_summaries:
        if "avg_overall" in s:
            print(f"{s['judge']:<22} {s['avg_causal_accuracy']:>6.3f} {s['avg_correction_usefulness']:>6.3f} {s['avg_visual_grounding']:>6.3f} {s['avg_overall']:>6.3f} {s['valid']:>5}")

    # Save combined
    combined_path = OUTPUT_DIR / args.model / "combined_summary.json"
    json.dump(all_summaries, open(combined_path, "w"), indent=2, ensure_ascii=False)
    print(f"\nSaved to {OUTPUT_DIR / args.model}/")


if __name__ == "__main__":
    main()
