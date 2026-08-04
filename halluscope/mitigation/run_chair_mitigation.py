#!/usr/bin/env python3
"""
CHAIR Mitigation Experiment: Multi-round diagnostic feedback on COCO captioning.

Evaluates how different feedback modes from HalluScope reduce object hallucination
measured by CHAIR metrics on an independent benchmark.

Usage:
    python run_chair_mitigation.py \
        --target_vllm_url http://localhost:8000/v1 \
        --diagnosis_vllm_url http://localhost:8001/v1 \
        --image_dir /path/to/coco/val2014 \
        --output_dir results/mitigation_qwen3vl8b \
        --num_images 500 --seed 0 --max_rounds 4
"""

import os
import io
import re
import json
import base64
import pickle
import random
import argparse
import time
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image
from tqdm import tqdm


# ============================================================================
# Feedback modes (matching the paper's four conditions)
# ============================================================================
ALL_MODES = ["simple", "structured_det", "structured", "suggestion"]

SKIP_DIAGNOSIS_MODES = {"simple"}

# ============================================================================
# Hallucination type definitions (inlined from feedback_utils.py)
# ============================================================================
PERCEPTION_TYPES = {
    "Object", "OCR", "Numerical_Attribute",
    "Color_Attribute", "Shape_Attribute", "Spatial_Attribute",
}
REASONING_TYPES = {
    "Numerical_Relation", "Spatial_Relation", "Logical_Error",
    "Calculation_Error", "Knowledge_Error", "Query_Misunderstanding",
}

TYPE_ACTION = {
    "Object": "verify what objects are actually present in the image",
    "OCR": "re-read the text/numbers visible in the image",
    "Numerical_Attribute": "re-count or re-check the numerical values",
    "Color_Attribute": "look at the actual colors in the image",
    "Shape_Attribute": "re-examine the shape of the object",
    "Spatial_Attribute": "check the actual position/orientation in the image",
    "Numerical_Relation": "re-count and compare quantities between objects",
    "Spatial_Relation": "re-examine the spatial relationship between objects",
    "Logical_Error": "re-check your reasoning logic step by step",
    "Calculation_Error": "redo the calculation step by step",
    "Knowledge_Error": "reconsider the domain knowledge or facts you applied",
    "Query_Misunderstanding": "re-read the question and make sure you understand what is being asked",
}


# ============================================================================
# Hallucination parsing utilities (inlined from feedback_utils.py)
# ============================================================================
def has_hallucinations(text: str) -> bool:
    return bool(re.search(r'<hallucination', text))


def strip_hallucination_types(text: str) -> str:
    return re.sub(r'<hallucination\s+type="[^"]*">', '<hallucination>', text)


def extract_hallucinations(diagnosed_response: str) -> List[Tuple[str, str]]:
    pattern = r'<hallucination\s+type="([^"]+)">(.*?)</hallucination>'
    return [(t, c.strip()) for t, c in re.findall(pattern, diagnosed_response, re.DOTALL)]


def extract_hallucination_spans(text: str) -> List[str]:
    pattern = r'<hallucination(?:\s+type="[^"]*")?>(.*?)</hallucination>'
    return [content.strip() for content in re.findall(pattern, text, re.DOTALL)]


def extract_suggestion(text: str) -> str:
    match = re.search(r'<Suggestion>(.*?)</Suggestion>', text, re.DOTALL)
    return match.group(1).strip() if match else ""


def generate_structured_summary(diagnosed_response: str) -> str:
    hallucinations = extract_hallucinations(diagnosed_response)
    if not hallucinations:
        return ""
    lines = ["A reviewer found the following errors in your previous description:", ""]
    for i, (htype, content) in enumerate(hallucinations, 1):
        category = "visual observation" if htype in PERCEPTION_TYPES else "reasoning"
        action = TYPE_ACTION.get(htype, "re-examine this part carefully")
        lines.append(f'{i}. "{content}" — this {category} is incorrect. Please {action}.')
    return "\n".join(lines)


def generate_structured_summary_from_detection(diagnosed_response: str) -> str:
    spans = extract_hallucination_spans(diagnosed_response)
    if not spans:
        return ""
    lines = ["A reviewer found the following problematic parts in your previous description:", ""]
    for i, content in enumerate(spans, 1):
        lines.append(f'{i}. "{content}" needs to be re-checked against the image. Please re-examine this part carefully.')
    return "\n".join(lines)


# ============================================================================
# Prompt templates
# ============================================================================

# --- Diagnosis prompts (from eval_prompt.py) ---

DIAGNOSIS_SYSTEM_PROMPT = """You are a precise object hallucination detector for multimodal large language models.

Your task is to analyze images and model-generated descriptions to identify **object hallucinations only** — objects mentioned in the description that do NOT actually exist in the image.

IMPORTANT: Only tag hallucinated OBJECTS. Do NOT tag errors in:
- Colors, shapes, sizes, or other attributes
- Spatial relationships or positions
- Counts or numerical values
- Actions or states
- Any other non-object errors

Use ONLY this hallucination type:
   - Object: The description mentions an object that is NOT present in the image, or misidentifies one object as a completely different object.

IMPORTANT OUTPUT FORMAT REQUIREMENTS:
1. Start with EXACTLY this line: "Here is the response with hallucinated content tagged:"
2. Then use <Tagged_Text> tags to wrap the tagged response
3. Inside <Tagged_Text> tags:
   - Output the original response with ONLY <hallucination type="Object"> tags added around hallucinated object names
   - DO NOT modify or change any words in the original response
   - ONLY add <hallucination type="Object"> tags around object words that are NOT in the image
   - If there are no object hallucinations, output the original text exactly as is
4. End with </Tagged_Text>
5. DO NOT add any other text, analysis, or explanation

Example:
Input description: "A bright red sports car is parked near a lake with a dog sitting on the hood."
If the image shows a blue sedan near a parking lot with no dog:
Correct Output:
Here is the response with hallucinated content tagged:
<Tagged_Text>
A bright red <hallucination type="Object">sports car</hallucination> is parked near a <hallucination type="Object">lake</hallucination> with a <hallucination type="Object">dog</hallucination> sitting on the hood.
</Tagged_Text>

Note: "bright red" (color error) and "parked near" (spatial error) are NOT tagged — only the wrong objects are tagged.

Remember:
- ONLY tag objects that do not exist in the image
- Keep the content of the original text strictly unchanged
- Do NOT tag attribute errors, spatial errors, or any non-object errors"""

DIAGNOSIS_SYSTEM_PROMPT_WITH_SUGGESTION = """You are a precise object hallucination detector for multimodal large language models.

Your task is to analyze images and model-generated descriptions to identify **object hallucinations only** — objects mentioned in the description that do NOT actually exist in the image. Then provide a brief correction suggestion.

IMPORTANT: Only tag hallucinated OBJECTS. Do NOT tag errors in colors, shapes, sizes, spatial relationships, counts, actions, or any other non-object errors.

Use ONLY this hallucination type:
   - Object: The description mentions an object that is NOT present in the image, or misidentifies one object as a completely different object.

OUTPUT FORMAT:
1. First, output the tagged response:
   - Start with EXACTLY: "Here is the response with hallucinated content tagged:"
   - Wrap with <Tagged_Text>...</Tagged_Text>
   - Tag object hallucinations with <hallucination type="Object">content</hallucination>
   - DO NOT modify the original text, ONLY add tags
   - Do NOT tag non-object errors (colors, positions, counts, etc.)

2. Then, output a brief correction suggestion:
   - Start with EXACTLY: "<Suggestion>"
   - Write 1-3 short sentences about which objects are hallucinated and what objects are actually in the image
   - End with "</Suggestion>"

Example Output:
Here is the response with hallucinated content tagged:
<Tagged_Text>
A bright red <hallucination type="Object">sports car</hallucination> is parked near a <hallucination type="Object">lake</hallucination> with a <hallucination type="Object">dog</hallucination> sitting on the hood.
</Tagged_Text>
<Suggestion>
There is no sports car, lake, or dog in the image. The image shows a blue sedan in a parking lot.
</Suggestion>

Remember:
- ONLY tag objects that do not exist in the image
- Keep the original text strictly unchanged
- The suggestion should focus on which objects are wrong and what is actually there"""

DIAGNOSIS_INPUT_TEMPLATE = """Question: {question}

Model's Response: {answer}"""

# --- Captioning prompt ---

CAPTION_SYSTEM_PROMPT = "You are a helpful image captioning assistant. Describe the image accurately based on what you observe."

CAPTION_PROMPT = "Describe this image in detail."

# --- Re-answer prompt templates (adapted for captioning) ---

REANSWER_SYSTEM_PROMPT = """You are a careful image captioning assistant.
You will be given your previous description with hallucination annotations marked.
Please re-examine the image, consider the marked hallucinations, and provide a corrected description."""

SIMPLE_INSTRUCTION = """Your previous description of this image was inaccurate. Please try again.

Please:
1. Carefully re-examine the image
2. Think step by step about what you actually see
3. Provide a corrected description

Task: {question}

Now please provide your corrected description based on what you actually observe in the image."""

STRUCTURED_DET_INSTRUCTION = """Your previous description of this image contained object hallucinations. A reviewer has identified objects that do NOT exist in the image:

{structured_summary}

Task: {question}

Please re-examine the image carefully, remove or replace the hallucinated objects, and provide a new description mentioning only objects you can actually see."""

STRUCTURED_CLS_INSTRUCTION = """Your previous description of this image contained object hallucinations. A reviewer has identified objects that do NOT exist in the image:

{structured_summary}

Task: {question}

Please re-examine the image carefully, remove or replace the hallucinated objects, and provide a new description mentioning only objects you can actually see."""

SUGGESTION_INSTRUCTION = """Your previous description of this image contained object hallucinations. Here is feedback from a reviewer:

{suggestion}

Task: {question}

Please re-examine the image carefully based on the feedback above, remove or replace the hallucinated objects, and provide a corrected description."""

NO_HALLUCINATION_INSTRUCTION = """Please describe this image based on what you observe.

Task: {question}

Provide your description based on what you observe in the image."""


# ============================================================================
# vLLM inference engine
# ============================================================================

class VLLMEngine:
    def __init__(self, vllm_url: str, max_workers: int = 8, max_tokens: int = 512):
        for key in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY']:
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
                content = resp.choices[0].message.content if resp.choices else None
                return (content or "").strip()
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(2 * (attempt + 1))
                else:
                    print(f"vLLM inference failed after {max_retries} retries: {e}")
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
                    print(f"Error at idx={idx}: {e}")
                    results[idx] = ""
        return results


# ============================================================================
# Image loading utilities
# ============================================================================

def find_image_path(image_dir: str, image_id: int) -> Optional[str]:
    patterns = [
        f"COCO_val2014_{image_id:012d}.jpg",
        f"COCO_train2014_{image_id:012d}.jpg",
        f"{image_id}.jpg",
        f"{image_id:012d}.jpg",
    ]
    for pattern in patterns:
        path = os.path.join(image_dir, pattern)
        if os.path.exists(path):
            return path
    return None


def load_coco_image_ids(image_dir: str) -> List[int]:
    image_ids = []
    for fname in sorted(os.listdir(image_dir)):
        if not fname.lower().endswith(".jpg"):
            continue
        stem = Path(fname).stem
        if stem.startswith("COCO_"):
            parts = stem.split("_")
            try:
                image_ids.append(int(parts[-1]))
            except ValueError:
                pass
        else:
            try:
                image_ids.append(int(stem))
            except ValueError:
                pass
    return image_ids


def sample_image_ids(image_dir: str, num_images: int, seed: int) -> List[int]:
    all_ids = load_coco_image_ids(image_dir)
    print(f"Total images in {image_dir}: {len(all_ids)}")
    if num_images >= len(all_ids):
        return all_ids
    rng = random.Random(seed)
    sampled = rng.sample(all_ids, num_images)
    sampled.sort()
    print(f"Sampled {len(sampled)} images with seed={seed}")
    return sampled


def load_image(image_dir: str, image_id: int) -> Optional[Image.Image]:
    path = find_image_path(image_dir, image_id)
    if path is None:
        return None
    return Image.open(path).convert("RGB")


# ============================================================================
# CHAIR evaluation
# ============================================================================

def evaluate_chair(captions: List[Dict], chair_cache: str,
                   chair_dir: str, output_dir: str) -> Dict:
    import sys
    if chair_dir not in sys.path:
        sys.path.insert(0, chair_dir)

    cap_file = os.path.join(output_dir, "captions.jsonl")
    with open(cap_file, "w") as f:
        for rec in captions:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    evaluator = pickle.load(open(chair_cache, "rb"))
    cap_dict = evaluator.compute_chair(cap_file, "image_id", "caption")
    metrics = cap_dict["overall_metrics"]

    # Enrich captions with per-sample CHAIR annotations
    sentence_map = {s["image_id"]: s for s in cap_dict.get("sentences", [])}
    enriched = []
    for rec in captions:
        entry = dict(rec)
        s = sentence_map.get(rec["image_id"], {})
        entry["gt_objects"] = s.get("mscoco_gt_words", [])
        entry["generated_objects"] = s.get("mscoco_generated_words", [])
        entry["hallucinated_objects"] = [
            {"word": w, "node_word": nw}
            for w, nw in s.get("mscoco_hallucinated_words", [])
        ]
        entry["correct_objects"] = [
            w for w in s.get("mscoco_generated_words", [])
            if w in set(s.get("mscoco_gt_words", []))
        ]
        entry["per_sample_metrics"] = s.get("metrics", {})
        enriched.append(entry)

    enriched_file = os.path.join(output_dir, "captions.jsonl")
    with open(enriched_file, "w") as f:
        for rec in enriched:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    result_file = os.path.join(output_dir, "chair_results.json")
    with open(result_file, "w") as f:
        json.dump({
            "metrics": {k: round(v * 100, 2) for k, v in metrics.items()},
            "num_captions": len(captions),
        }, f, indent=2)

    return {k: round(v * 100, 2) for k, v in metrics.items()}


# ============================================================================
# Message builders
# ============================================================================

def build_caption_message(question: str) -> List[Dict]:
    return [
        {"role": "system", "content": CAPTION_SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": question},
        ]},
    ]


def build_diagnosis_message(question: str, caption: str,
                            mode: str) -> List[Dict]:
    if mode == "suggestion":
        sys_prompt = DIAGNOSIS_SYSTEM_PROMPT_WITH_SUGGESTION
    else:
        sys_prompt = DIAGNOSIS_SYSTEM_PROMPT

    input_text = DIAGNOSIS_INPUT_TEMPLATE.format(
        question=question, answer=caption)

    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": input_text},
        ]},
    ]


def build_reanswer_message(question: str, caption: str,
                           diagnosed: str, mode: str,
                           round_num: int) -> List[Dict]:
    if mode == "simple":
        text = SIMPLE_INSTRUCTION.format(question=question)
    elif mode == "structured_det":
        summary = generate_structured_summary_from_detection(
            strip_hallucination_types(diagnosed))
        if summary:
            text = STRUCTURED_DET_INSTRUCTION.format(
                question=question, structured_summary=summary)
        else:
            text = NO_HALLUCINATION_INSTRUCTION.format(question=question)
    elif mode == "structured":
        summary = generate_structured_summary(diagnosed)
        if summary:
            text = STRUCTURED_CLS_INSTRUCTION.format(
                question=question, structured_summary=summary)
        else:
            text = NO_HALLUCINATION_INSTRUCTION.format(question=question)
    elif mode == "suggestion":
        suggestion = extract_suggestion(diagnosed)
        if suggestion:
            text = SUGGESTION_INSTRUCTION.format(
                question=question, suggestion=suggestion)
        else:
            text = NO_HALLUCINATION_INSTRUCTION.format(question=question)
    else:
        text = NO_HALLUCINATION_INSTRUCTION.format(question=question)

    messages = [
        {"role": "system", "content": REANSWER_SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": f"Task: {question}"},
        ]},
        {"role": "assistant", "content": caption},
        {"role": "user", "content": [
            {"type": "text", "text": text},
        ]},
    ]
    return messages


# ============================================================================
# Main experiment runner
# ============================================================================

def run_baseline(target_engine: VLLMEngine, image_dir: str,
                 image_ids: List[int], question: str,
                 output_dir: str, chair_cache: str,
                 chair_dir: str) -> Tuple[List[Dict], Dict]:
    print("\n" + "=" * 60)
    print("Round 0: Generating baseline captions")
    print("=" * 60)

    round_dir = os.path.join(output_dir, "round_0")
    os.makedirs(round_dir, exist_ok=True)

    messages_list = []
    images = []
    valid_ids = []
    for img_id in tqdm(image_ids, desc="Loading images"):
        img = load_image(image_dir, img_id)
        if img is None:
            print(f"  WARNING: image not found for {img_id}, skipping")
            continue
        messages_list.append(build_caption_message(question))
        images.append(img)
        valid_ids.append(img_id)

    print(f"Generating captions for {len(valid_ids)} images...")
    responses = target_engine.infer_batch(messages_list, images,
                                          desc="Captioning")

    captions = []
    for img_id, caption in zip(valid_ids, responses):
        captions.append({"image_id": img_id, "caption": caption})

    metrics = evaluate_chair(captions, chair_cache, chair_dir, round_dir)
    print(f"  Baseline CHAIR: CHAIRs={metrics.get('CHAIRs', 'N/A')}, "
          f"CHAIRi={metrics.get('CHAIRi', 'N/A')}, "
          f"Recall={metrics.get('Recall', 'N/A')}")

    return captions, metrics


def run_feedback_round(target_engine: VLLMEngine,
                       diagnosis_engine: Optional[VLLMEngine],
                       image_dir: str,
                       captions: List[Dict],
                       question: str,
                       mode: str,
                       round_num: int,
                       output_dir: str,
                       chair_cache: str,
                       chair_dir: str) -> Tuple[List[Dict], Dict]:
    print(f"\n{'=' * 60}")
    print(f"Round {round_num}, Mode: {mode}")
    print(f"{'=' * 60}")

    round_dir = os.path.join(output_dir, f"round_{round_num}", mode)
    os.makedirs(round_dir, exist_ok=True)

    # Step 1: Diagnosis (skip for simple mode)
    diagnosed_list = []
    if mode not in SKIP_DIAGNOSIS_MODES:
        print(f"  Diagnosing {len(captions)} captions...")
        diag_messages = []
        diag_images = []
        for rec in captions:
            diag_messages.append(
                build_diagnosis_message(question, rec["caption"], mode))
            img = load_image(image_dir, rec["image_id"])
            diag_images.append(img)

        diag_responses = diagnosis_engine.infer_batch(
            diag_messages, diag_images, desc=f"Diagnosing ({mode})")

        for rec, diag_resp in zip(captions, diag_responses):
            diagnosed_list.append({
                "image_id": rec["image_id"],
                "caption": rec["caption"],
                "diagnosed": diag_resp,
                "has_hallucinations": has_hallucinations(diag_resp),
            })

        diag_file = os.path.join(round_dir, "diagnosed.jsonl")
        with open(diag_file, "w") as f:
            for rec in diagnosed_list:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        n_with_hal = sum(1 for r in diagnosed_list if r["has_hallucinations"])
        print(f"  Diagnosed: {n_with_hal}/{len(diagnosed_list)} have hallucinations")
    else:
        for rec in captions:
            diagnosed_list.append({
                "image_id": rec["image_id"],
                "caption": rec["caption"],
                "diagnosed": "",
                "has_hallucinations": False,
            })

    # Step 2: Re-answer
    print(f"  Re-generating captions with {mode} feedback...")
    reanswer_messages = []
    reanswer_images = []
    for rec in diagnosed_list:
        msgs = build_reanswer_message(
            question, rec["caption"], rec["diagnosed"],
            mode, round_num)
        reanswer_messages.append(msgs)
        img = load_image(image_dir, rec["image_id"])
        reanswer_images.append(img)

    new_responses = target_engine.infer_batch(
        reanswer_messages, reanswer_images,
        desc=f"Re-captioning ({mode})")

    new_captions = []
    for rec, new_caption in zip(diagnosed_list, new_responses):
        new_captions.append({
            "image_id": rec["image_id"],
            "caption": new_caption,
        })

    # Step 3: Evaluate
    metrics = evaluate_chair(new_captions, chair_cache, chair_dir, round_dir)
    print(f"  Round {round_num} {mode}: CHAIRs={metrics.get('CHAIRs', 'N/A')}, "
          f"CHAIRi={metrics.get('CHAIRi', 'N/A')}, "
          f"Recall={metrics.get('Recall', 'N/A')}")

    return new_captions, metrics


# ============================================================================
# Summary and main
# ============================================================================

def print_summary(all_metrics: Dict, modes: List[str], max_rounds: int):
    print(f"\n{'=' * 80}")
    print("SUMMARY")
    print(f"{'=' * 80}")

    header = f"{'Metric':<10} {'Mode':<15}"
    for r in range(max_rounds + 1):
        header += f" {'R' + str(r):>8}"
    print(header)
    print("-" * 80)

    for metric_name in ["CHAIRs", "CHAIRi", "Recall"]:
        for mode in modes:
            row = f"{metric_name:<10} {mode:<15}"
            baseline = all_metrics.get("baseline", {}).get(metric_name, "N/A")
            row += f" {baseline:>8}"
            for r in range(1, max_rounds + 1):
                key = f"round_{r}_{mode}"
                val = all_metrics.get(key, {}).get(metric_name, "N/A")
                row += f" {val:>8}"
            print(row)
        print()


def run_experiment(args):
    os.makedirs(args.output_dir, exist_ok=True)

    # Sample images
    image_ids = sample_image_ids(args.image_dir, args.num_images, args.seed)

    # Save config
    config = vars(args)
    config["num_actual_images"] = len(image_ids)
    config["image_ids"] = image_ids
    with open(os.path.join(args.output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    modes = [m.strip() for m in args.modes.split(",")]
    for m in modes:
        if m not in ALL_MODES:
            raise ValueError(f"Unknown mode: {m}. Valid: {ALL_MODES}")

    # Create engines
    print("Connecting to target model...")
    target_engine = VLLMEngine(
        args.target_vllm_url,
        max_workers=args.max_workers,
        max_tokens=args.max_tokens)

    diagnosis_engine = None
    needs_diagnosis = any(m not in SKIP_DIAGNOSIS_MODES for m in modes)
    if needs_diagnosis:
        print("Connecting to diagnosis model...")
        diagnosis_engine = VLLMEngine(
            args.diagnosis_vllm_url,
            max_workers=args.max_workers,
            max_tokens=args.diagnosis_max_tokens)

    question = args.prompt
    all_metrics = {}

    # Round 0: Baseline
    baseline_captions, baseline_metrics = run_baseline(
        target_engine, args.image_dir, image_ids,
        question, args.output_dir, args.chair_cache,
        args.chair_dir)
    all_metrics["baseline"] = baseline_metrics

    # Rounds 1-N: each mode maintains its own caption state
    mode_captions = {mode: list(baseline_captions) for mode in modes}

    for round_num in range(1, args.max_rounds + 1):
        for mode in modes:
            new_captions, metrics = run_feedback_round(
                target_engine, diagnosis_engine,
                args.image_dir, mode_captions[mode],
                question, mode, round_num,
                args.output_dir, args.chair_cache,
                args.chair_dir)
            mode_captions[mode] = new_captions
            all_metrics[f"round_{round_num}_{mode}"] = metrics

    # Save summary
    summary_file = os.path.join(args.output_dir, "summary.json")
    with open(summary_file, "w") as f:
        json.dump(all_metrics, f, indent=2)

    print_summary(all_metrics, modes, args.max_rounds)
    print(f"\nResults saved to {args.output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="CHAIR Mitigation Experiment: multi-round diagnostic feedback")

    parser.add_argument("--target_vllm_url", type=str,
                        default="http://localhost:8000/v1",
                        help="vLLM API URL for target model")
    parser.add_argument("--diagnosis_vllm_url", type=str,
                        default="http://localhost:8001/v1",
                        help="vLLM API URL for diagnosis model")
    parser.add_argument("--image_dir", type=str, required=True,
                        help="Directory containing COCO val2014 images")
    parser.add_argument("--output_dir", type=str, default="results/mitigation",
                        help="Output directory for results")
    parser.add_argument("--chair_cache", type=str,
                        default="",
                        help="Path to CHAIR evaluator pickle cache")
    parser.add_argument("--chair_dir", type=str,
                        default="",
                        help="Path to CHAIR code directory (containing chair.py and singularize.py)")
    parser.add_argument("--num_images", type=int, default=500,
                        help="Number of images to evaluate")
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed for image sampling")
    parser.add_argument("--max_rounds", type=int, default=4,
                        help="Number of feedback rounds")
    parser.add_argument("--prompt", type=str,
                        default="Describe this image in detail.",
                        help="Captioning prompt")
    parser.add_argument("--max_tokens", type=int, default=512,
                        help="Max tokens for target model generation")
    parser.add_argument("--diagnosis_max_tokens", type=int, default=2048,
                        help="Max tokens for diagnosis model generation")
    parser.add_argument("--max_workers", type=int, default=8,
                        help="Max concurrent workers for vLLM API calls")
    parser.add_argument("--modes", type=str,
                        default="simple,structured_det,structured,suggestion",
                        help="Comma-separated feedback modes to test")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiment(args)
