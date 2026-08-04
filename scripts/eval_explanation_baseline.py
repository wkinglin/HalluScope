"""
Generate baseline explanations for hallucination diagnosis comparison.

For each sample, ask baseline models to identify hallucinations and explain them,
then evaluate with the same LLM-as-Judge pipeline.

Baselines:
  - Gemini-3-Pro (zero-shot)
  - GPT-5.5 (zero-shot)

Usage:
    python scripts/eval_explanation_baseline.py [--workers 8]
"""

import argparse
import base64
import io
import json
import os
import re
import sys
import time
import random
import logging
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from halluscope.utils.clients.chat_api import ChatAPIClient
from halluscope.utils.clients.anthropic_api import AnthropicAPIClient
from halluscope.utils.clients.response_api import GeminiAPIClient

logging.basicConfig(level=logging.WARNING)

RESULTS_DIR = Path("/pfs/jinweilin/workspace/HalluScope/results/mitigation")
OUTPUT_DIR = Path("/pfs/jinweilin/workspace/HalluScope/results/explanation_eval")
BENCH_DIR = Path("/pfs/jinweilin/workspace/HalluScope/benchmark/classification")

# ── Prompt for baseline zero-shot diagnosis ───────────────────

BASELINE_PROMPT = """You are a hallucination diagnosis expert for multimodal AI.

Given an image, a question about it, and a model's response that may contain errors, do the following:
1. Look at the image carefully and identify all hallucinated (incorrect) parts in the model's response
2. For each hallucination, explain WHY it is wrong based on what you observe in the image
3. Provide a correction suggestion

Question: {question}

Model's Response:
{model_response}

Respond in this exact JSON format:
{{"diagnosed_response": "<model response with <hallucination> tags around incorrect parts>", "suggestion": "<explanation of what is wrong and what the correct information is, referencing the image>"}}"""

# ── Same judge prompt as main eval ────────────────────────────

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


# ── Utilities ─────────────────────────────────────────────────

def encode_image(image_path, max_size=768):
    if not os.path.exists(image_path):
        return None
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    if max(w, h) > max_size:
        ratio = max_size / max(w, h)
        img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def parse_json(text):
    text = text.strip()
    for m in re.finditer(r'\{[^{}]*\}', text, re.DOTALL):
        try:
            return json.loads(m.group())
        except (json.JSONDecodeError, ValueError):
            continue
    # brace matching for nested
    i = text.find('{')
    if i >= 0:
        depth = 0
        for j in range(i, len(text)):
            if text[j] == '{': depth += 1
            elif text[j] == '}':
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[i:j+1])
                    except:
                        break
    return None


# ── Step 1: Generate baseline explanations ────────────────────

def generate_gemini_explanation(sample, client):
    prompt = BASELINE_PROMPT.format(
        question=sample["question"],
        model_response=sample.get("initial_response", "") or sample.get("model_response", ""),
    )
    img_b64 = encode_image(sample["image_paths"][0])
    if not img_b64:
        return {"error": "image not found", "id": sample["id"]}

    import requests as req
    contents = [{"role": "user", "parts": [
        {"inlineData": {"mimeType": "image/jpeg", "data": img_b64}},
        {"text": prompt},
    ]}]
    body = {
        "model": client.model,
        "contents": contents,
        "stream": False,
        "generation_config": {"thinkingConfig": {"thinkingLevel": "HIGH"}},
    }
    for attempt in range(3):
        try:
            r = req.post(f"{client.base_url}/v1/responses",
                         headers={"Content-Type": "application/json",
                                  "Authorization": f"Bearer {client.api_key}"},
                         json=body, timeout=120)
            r.raise_for_status()
            text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
            parsed = parse_json(text)
            if parsed and "suggestion" in parsed:
                return {"id": sample["id"], "diagnosed_response": parsed.get("diagnosed_response", ""),
                        "suggestion": parsed["suggestion"]}
            return {"id": sample["id"], "diagnosed_response": "", "suggestion": text[:500]}
        except Exception as e:
            if attempt < 2:
                time.sleep(2 * (attempt + 1) + random.uniform(0, 1))
            else:
                return {"error": str(e), "id": sample["id"]}
    return {"error": "failed", "id": sample["id"]}


def generate_gpt_explanation(sample, client):
    prompt = BASELINE_PROMPT.format(
        question=sample["question"],
        model_response=sample.get("initial_response", "") or sample.get("model_response", ""),
    )
    img_b64 = encode_image(sample["image_paths"][0])
    if not img_b64:
        return {"error": "image not found", "id": sample["id"]}

    messages = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
        {"type": "text", "text": prompt},
    ]}]
    for attempt in range(2):
        try:
            resp = client.chat(messages, max_tokens=1024)
            parsed = parse_json(resp)
            if parsed and "suggestion" in parsed:
                return {"id": sample["id"], "diagnosed_response": parsed.get("diagnosed_response", ""),
                        "suggestion": parsed["suggestion"]}
            return {"id": sample["id"], "diagnosed_response": "", "suggestion": resp[:500]}
        except Exception as e:
            if attempt < 1:
                time.sleep(2 + random.uniform(0, 1))
            else:
                return {"error": str(e), "id": sample["id"]}
    return {"error": "failed", "id": sample["id"]}


# ── Step 2: Judge explanations (same as main eval) ───────────

def judge_with_claude(sample, explanation, client):
    prompt = JUDGE_PROMPT.format(
        question=sample["question"],
        ground_truth=sample.get("original_answer", "") or sample.get("test_answer", ""),
        model_response=sample.get("initial_response", "") or sample.get("model_response", ""),
        diagnosed_response=explanation.get("diagnosed_response", ""),
        suggestion=explanation.get("suggestion", ""),
    )
    img_b64 = encode_image(sample["image_paths"][0])
    if not img_b64:
        return {"error": "image not found", "id": sample["id"]}

    messages = [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img_b64}},
        {"type": "text", "text": prompt},
    ]}]
    for attempt in range(3):
        try:
            resp = client.chat_text(messages, max_tokens=512)
            result = parse_json(resp)
            if result and all(k in result for k in ["causal_accuracy", "correction_usefulness", "visual_grounding"]):
                for k in ["causal_accuracy", "correction_usefulness", "visual_grounding"]:
                    if not isinstance(result[k], int) or not 1 <= result[k] <= 5:
                        break
                else:
                    result["id"] = sample["id"]
                    return result
        except Exception as e:
            if attempt < 2:
                time.sleep(2 * (attempt + 1) + random.uniform(0, 1))
            else:
                return {"error": str(e), "id": sample["id"]}
    return {"error": "parse failed", "id": sample["id"]}


# ── Orchestration ─────────────────────────────────────────────

def compute_summary(results, name):
    valid = [r for r in results if "error" not in r]
    s = {"method": name, "total": len(results), "valid": len(valid), "errors": len(results) - len(valid)}
    if valid:
        for dim in ["causal_accuracy", "correction_usefulness", "visual_grounding"]:
            scores = [r[dim] for r in valid]
            s[f"avg_{dim}"] = round(sum(scores) / len(scores), 3)
        s["avg_overall"] = round((s["avg_causal_accuracy"] + s["avg_correction_usefulness"] + s["avg_visual_grounding"]) / 3, 3)
    return s


def load_samples(model="qwen3_8b"):
    diagnosed_path = RESULTS_DIR / model / "halluscope" / "round_1" / "diagnosed.json"
    data = json.load(open(diagnosed_path))
    samples = [s for s in data if s.get("suggestion", "").strip() and s.get("has_hallucinations")]

    # Fix image paths
    bench = json.load(open(BENCH_DIR / "all_test_eval.json"))
    bench_by_ha = {}
    for b in bench:
        ha = b.get("hallucinated_answer", "").strip()[:200]
        if ha:
            img_paths = b["image_paths"] if isinstance(b["image_paths"], list) else eval(b["image_paths"])
            bench_by_ha[ha] = str(BENCH_DIR / img_paths[0])
    for s in samples:
        if not os.path.exists(s["image_paths"][0]):
            ha = s.get("hallucinated_answer", "").strip()[:200]
            if ha in bench_by_ha:
                s["image_paths"] = [bench_by_ha[ha]]
    return samples


def run_baseline(baseline_name, samples, max_workers=8):
    """Generate explanations from baseline, then judge with Claude."""
    print(f"\n{'='*60}")
    print(f"Baseline: {baseline_name}")
    print(f"{'='*60}")

    # Step 1: Generate explanations
    print(f"  Generating explanations with {baseline_name}...")
    if baseline_name == "Gemini-3-Pro":
        gen_client = GeminiAPIClient(model="Gemini 3-Pro-Preview")
        gen_fn = lambda s: generate_gemini_explanation(s, gen_client)
    elif baseline_name == "GPT-5.5":
        gen_client = ChatAPIClient(model="GPT-5.5", default_max_tokens=1024, max_retries=3)
        gen_fn = lambda s: generate_gpt_explanation(s, gen_client)
    else:
        raise ValueError(f"Unknown baseline: {baseline_name}")

    explanations = {}
    gen_errors = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(gen_fn, s): s["id"] for s in samples}
        for i, f in enumerate(as_completed(futures)):
            sid = futures[f]
            try:
                result = f.result()
                explanations[result["id"]] = result
                if "error" in result:
                    gen_errors += 1
                if (i + 1) % 20 == 0 or (i + 1) == len(samples):
                    print(f"    Generated {i+1}/{len(samples)}, errors={gen_errors}")
            except Exception as e:
                explanations[sid] = {"error": str(e), "id": sid}
                gen_errors += 1

    valid_expl = {k: v for k, v in explanations.items() if "error" not in v and v.get("suggestion", "").strip()}
    print(f"  Valid explanations: {len(valid_expl)}/{len(samples)}")

    # Step 2: Judge with Claude
    print(f"  Judging with Claude-Sonnet-4.6...")
    judge_client = AnthropicAPIClient(model="Claude-Sonnet-4.6", default_max_tokens=512)
    sample_by_id = {s["id"]: s for s in samples}

    judge_results = []
    judge_errors = 0
    items = [(sample_by_id[sid], expl) for sid, expl in valid_expl.items() if sid in sample_by_id]

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(judge_with_claude, s, e, judge_client): s["id"] for s, e in items}
        for i, f in enumerate(as_completed(futures)):
            try:
                result = f.result()
                judge_results.append(result)
                if "error" in result:
                    judge_errors += 1
                if (i + 1) % 20 == 0 or (i + 1) == len(items):
                    ok = [r for r in judge_results if "error" not in r]
                    if ok:
                        ca = sum(r["causal_accuracy"] for r in ok) / len(ok)
                        cu = sum(r["correction_usefulness"] for r in ok) / len(ok)
                        vg = sum(r["visual_grounding"] for r in ok) / len(ok)
                        print(f"    [{baseline_name}] {i+1}/{len(items)} | CA={ca:.2f} CU={cu:.2f} VG={vg:.2f} | err={judge_errors}")
            except Exception as e:
                judge_results.append({"error": str(e), "id": futures[f]})
                judge_errors += 1

    return judge_results, explanations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3_8b", choices=["qwen3_8b", "llava_7b"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--baseline", type=str, default=None, help="Run only this baseline (e.g. GPT-5.5)")
    args = parser.parse_args()

    samples = load_samples(args.model)
    print(f"Loaded {len(samples)} samples")

    # Also load HalluScope results for comparison
    halluscope_summary_path = OUTPUT_DIR / args.model / "claude_sonnet_46_summary.json"
    halluscope_summary = None
    if halluscope_summary_path.exists():
        halluscope_summary = json.load(open(halluscope_summary_path))

    all_summaries = []
    if halluscope_summary:
        hs = {
            "method": "HalluScope-8B",
            "avg_causal_accuracy": halluscope_summary["avg_causal_accuracy"],
            "avg_correction_usefulness": halluscope_summary["avg_correction_usefulness"],
            "avg_visual_grounding": halluscope_summary["avg_visual_grounding"],
            "avg_overall": halluscope_summary["avg_overall"],
            "valid": halluscope_summary["valid"],
        }
        all_summaries.append(hs)

    baselines = [args.baseline] if args.baseline else ["Gemini-3-Pro", "GPT-5.5"]
    out_dir = OUTPUT_DIR / args.model / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)

    for bl in baselines:
        judge_results, explanations = run_baseline(bl, samples, max_workers=args.workers)
        summary = compute_summary(judge_results, bl)
        all_summaries.append(summary)

        slug = bl.lower().replace("-", "_").replace(".", "")
        json.dump(judge_results, open(out_dir / f"{slug}_judgments.json", "w"), indent=2, ensure_ascii=False)
        json.dump(list(explanations.values()), open(out_dir / f"{slug}_explanations.json", "w"), indent=2, ensure_ascii=False)
        json.dump(summary, open(out_dir / f"{slug}_summary.json", "w"), indent=2, ensure_ascii=False)

        if "avg_overall" in summary:
            print(f"\n  {bl}: CA={summary['avg_causal_accuracy']:.3f} CU={summary['avg_correction_usefulness']:.3f} VG={summary['avg_visual_grounding']:.3f} Avg={summary['avg_overall']:.3f} (n={summary['valid']})")

    # Combined comparison table
    print(f"\n{'='*60}")
    print(f"Explanation Quality Comparison (Judge: Claude-Sonnet-4.6)")
    print(f"{'='*60}")
    print(f"{'Method':<20} {'CA':>6} {'CU':>6} {'VG':>6} {'Avg':>6} {'N':>5}")
    print("-" * 55)
    for s in all_summaries:
        if "avg_overall" in s:
            print(f"{s['method']:<20} {s['avg_causal_accuracy']:>6.3f} {s['avg_correction_usefulness']:>6.3f} {s['avg_visual_grounding']:>6.3f} {s['avg_overall']:>6.3f} {s.get('valid',''):>5}")

    json.dump(all_summaries, open(out_dir / "comparison.json", "w"), indent=2, ensure_ascii=False)
    print(f"\nSaved to {out_dir}/")


if __name__ == "__main__":
    main()
