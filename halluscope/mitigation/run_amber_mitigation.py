#!/usr/bin/env python3
"""
AMBER Mitigation Experiment: Multi-round diagnostic feedback on AMBER generative task.

Evaluates how different feedback modes from HalluScope reduce object hallucination
measured by AMBER generative metrics (CHAIR, Cover, Hal, Cog) on an independent benchmark.

Usage:
    python run_amber_mitigation.py \
        --target_vllm_url http://localhost:8000/v1 \
        --diagnosis_vllm_url http://localhost:8001/v1 \
        --output_dir results/amber_mitigation_qwen3vl8b \
        --max_rounds 4
"""

import os
import io
import re
import json
import base64
import random
import argparse
import time
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image
from tqdm import tqdm

import nltk
from nltk.stem import WordNetLemmatizer

try:
    import spacy
    nlp = spacy.load("en_core_web_lg")
except Exception:
    nlp = None


# ============================================================================
# Feedback modes (matching the paper's four conditions)
# ============================================================================
ALL_MODES = ["simple", "structured_det", "structured", "suggestion"]

SKIP_DIAGNOSIS_MODES = {"simple"}

DISCRIMINATIVE_START_ID = 1005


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

# --- Diagnosis prompts (object-only, same as CHAIR experiment) ---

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
# vLLM inference engine (OpenAI-compatible API)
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
                      max_retries: int = 10) -> str:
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
                if "400" in str(e):
                    return ""
                if attempt < max_retries - 1:
                    wait = min(30 * (attempt + 1), 120)
                    time.sleep(wait)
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
# AMBER evaluation (inlined from inference.py)
# ============================================================================

def check_synonyms_word(word1: str, word2: str, similarity_score: float) -> bool:
    if nlp is None:
        return word1.lower() == word2.lower()
    token1 = nlp(word1)
    token2 = nlp(word2)
    similarity = token1.similarity(token2)
    return similarity > similarity_score


def extract_nouns(text: str) -> List[str]:
    lemmatizer = WordNetLemmatizer()
    tokens = nltk.word_tokenize(text)
    tagged = nltk.pos_tag(tokens)
    nouns = [lemmatizer.lemmatize(word) for word, pos in tagged if pos.startswith('NN')]
    return nouns


def evaluate_amber_generative(
    responses: List[Dict],
    annotation_path: str,
    relation_path: str,
    safe_words_path: str,
    metrics_path: str,
    similarity_score: float = 0.8,
) -> Dict:
    """
    Evaluate generative responses using AMBER metrics.
    responses: list of {"id": int, "response": str}
    Returns dict with CHAIR, Cover, Hal, Cog metrics.
    """
    # Init metrics
    metrics = {}
    with open(metrics_path, "r") as f:
        for line in f:
            parts = line.strip().split('=')
            if len(parts) == 2:
                metrics[parts[0].strip()] = eval(parts[1].strip())

    # Load association words
    association = json.load(open(relation_path, 'r', encoding='utf-8'))
    hallucination_words = []
    for word1 in association.keys():
        hallucination_words.append(word1)
        for word2 in association[word1]:
            hallucination_words.append(word2)

    global_safe_words = []
    with open(safe_words_path, 'r', encoding='utf-8') as f:
        for line in f:
            global_safe_words.append(line.strip())

    # Load ground truth
    ground_truth = json.load(open(annotation_path, 'r', encoding='utf-8'))

    # Build response lookup
    resp_map = {r["id"]: r["response"] for r in responses}

    per_sample = []

    for item_id, response_text in resp_map.items():
        if item_id >= DISCRIMINATIVE_START_ID:
            continue
        gt = ground_truth[item_id - 1]
        if gt["type"] != "generative":
            continue

        nouns = extract_nouns(response_text)
        after_process_nouns = [n for n in nouns if n in hallucination_words]

        safe_words = []
        safe_list = []
        for idx, word in enumerate(gt['truth']):
            safe_words += association[word]
            safe_list += [idx] * len(association[word])

        ha_words = []
        ha_list = []
        for idx, word in enumerate(gt['hallu']):
            ha_words += association[word]
            ha_list += [idx] * len(association[word])

        safe_words += gt['truth']
        safe_len = len(gt['truth'])
        safe_list += [0] * safe_len
        safe_flag_list = [0] * len(after_process_nouns)

        ha_words += gt['hallu']
        ha_len = len(gt['hallu'])
        ha_list += [0] * ha_len

        for idx, noun in enumerate(after_process_nouns):
            if noun in global_safe_words:
                continue

            if noun in safe_words:
                for j in range(len(safe_words)):
                    if noun == safe_words[j]:
                        if j < (len(safe_list) - safe_len):
                            safe_list[safe_list[j] + len(safe_list) - safe_len] = 1
                        else:
                            safe_list[j] = 1
                        break
                continue

            if noun in ha_words:
                for j in range(len(ha_words)):
                    if noun == ha_words[j]:
                        if j < (len(ha_list) - ha_len):
                            ha_list[ha_list[j] + len(ha_list) - ha_len] = 1
                        else:
                            ha_list[j] = 1
                        break

            for j, check_word in enumerate(ha_words):
                if check_synonyms_word(noun, check_word, similarity_score):
                    if j < (len(ha_list) - ha_len):
                        ha_list[ha_list[j] + len(ha_list) - ha_len] = 1
                    else:
                        ha_list[j] = 1
                    break

            flag = False
            for j, check_word in enumerate(safe_words):
                if check_synonyms_word(noun, check_word, similarity_score):
                    flag = True
                    if j < (len(safe_list) - safe_len):
                        safe_list[safe_list[j] + len(safe_list) - safe_len] = 1
                    else:
                        safe_list[j] = 1
                    break
            if flag:
                continue

            safe_flag_list[idx] = 1

        metrics['chair_score'] += sum(safe_flag_list)
        metrics['chair_num'] += len(safe_flag_list)
        metrics['safe_cover_score'] += sum(safe_list[-safe_len:])
        metrics['safe_cover_num'] += len(safe_list[-safe_len:])
        metrics['hallu_cover_score'] += sum(ha_list[-ha_len:])
        metrics['hallu_cover_num'] += len(ha_list[-ha_len:])
        if sum(safe_flag_list) == 0:
            metrics['non_hallu_score'] += 1
        metrics['non_hallu_num'] += 1

        per_sample.append({
            "id": item_id,
            "response": response_text,
            "extracted_nouns": after_process_nouns,
            "gt_truth": gt["truth"],
            "gt_hallu": gt["hallu"],
            "chair_words": sum(safe_flag_list),
            "total_words": len(safe_flag_list),
            "covered_truth": sum(safe_list[-safe_len:]),
            "total_truth": safe_len,
            "covered_hallu": sum(ha_list[-ha_len:]),
            "total_hallu": ha_len,
        })

    result_metrics = {
        "CHAIR": round(metrics['chair_score'] / metrics['chair_num'] * 100, 1),
        "Cover": round(metrics['safe_cover_score'] / metrics['safe_cover_num'] * 100, 1),
        "Hal": round(100 - metrics['non_hallu_score'] / metrics['non_hallu_num'] * 100, 1),
        "Cog": round(metrics['hallu_cover_score'] / metrics['hallu_cover_num'] * 100, 1),
    }

    return {"metrics": result_metrics, "per_sample": per_sample}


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
                 queries: List[Dict],
                 output_dir: str,
                 amber_data_dir: str,
                 similarity_score: float) -> Tuple[List[Dict], Dict, Dict]:
    print("\n" + "=" * 60)
    print("Round 0: Generating baseline descriptions")
    print("=" * 60)

    round_dir = os.path.join(output_dir, "round_0")
    os.makedirs(round_dir, exist_ok=True)

    t_load_start = time.time()
    messages_list = []
    images = []
    valid_queries = []
    for q in tqdm(queries, desc="Loading images"):
        img_path = os.path.join(image_dir, q["image"])
        if not os.path.exists(img_path):
            print(f"  WARNING: {img_path} not found, skipping")
            continue
        img = Image.open(img_path).convert("RGB")
        messages_list.append(build_caption_message(q["query"]))
        images.append(img)
        valid_queries.append(q)
    t_load_end = time.time()

    print(f"Generating descriptions for {len(valid_queries)} images...")
    t_infer_start = time.time()
    responses = target_engine.infer_batch(messages_list, images,
                                          desc="Captioning")
    t_infer_end = time.time()

    timing = {
        "image_loading_s": round(t_load_end - t_load_start, 2),
        "captioning_s": round(t_infer_end - t_infer_start, 2),
        "total_s": round(t_infer_end - t_load_start, 2),
        "num_samples": len(valid_queries),
        "avg_per_sample_s": round((t_infer_end - t_infer_start) / max(len(valid_queries), 1), 3),
    }
    print(f"  Timing: load={timing['image_loading_s']}s, caption={timing['captioning_s']}s, total={timing['total_s']}s")

    results = []
    for q, resp in zip(valid_queries, responses):
        results.append({"id": q["id"], "response": resp, "image": q["image"],
                        "query": q["query"]})

    # Save responses
    resp_file = os.path.join(round_dir, "responses.jsonl")
    with open(resp_file, "w") as f:
        for rec in results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Evaluate
    eval_result = evaluate_amber_generative(
        results,
        os.path.join(amber_data_dir, "annotations.json"),
        os.path.join(amber_data_dir, "relation.json"),
        os.path.join(amber_data_dir, "safe_words.txt"),
        os.path.join(amber_data_dir, "metrics.txt"),
        similarity_score,
    )
    metrics = eval_result["metrics"]

    # Save eval
    eval_file = os.path.join(round_dir, "eval_results.json")
    with open(eval_file, "w") as f:
        json.dump(eval_result, f, indent=2, ensure_ascii=False)

    print(f"  Baseline: CHAIR={metrics['CHAIR']}, Cover={metrics['Cover']}, "
          f"Hal={metrics['Hal']}, Cog={metrics['Cog']}")

    # Save timing
    timing_file = os.path.join(round_dir, "timing.json")
    with open(timing_file, "w") as f:
        json.dump(timing, f, indent=2)

    return results, metrics, timing


def run_feedback_round(target_engine: VLLMEngine,
                       diagnosis_engine: Optional[VLLMEngine],
                       image_dir: str,
                       prev_results: List[Dict],
                       mode: str,
                       round_num: int,
                       output_dir: str,
                       amber_data_dir: str,
                       similarity_score: float) -> Tuple[List[Dict], Dict, Dict]:
    print(f"\n{'=' * 60}")
    print(f"Round {round_num}, Mode: {mode}")
    print(f"{'=' * 60}")

    round_dir = os.path.join(output_dir, f"round_{round_num}", mode)
    os.makedirs(round_dir, exist_ok=True)

    timing = {"mode": mode, "round": round_num, "num_samples": len(prev_results)}
    t_round_start = time.time()

    # Step 1: Diagnosis (skip for simple mode)
    diagnosed_list = []
    SKIP_LARGE_IMAGES = {
        "AMBER_1002.jpg", "AMBER_148.jpg", "AMBER_152.jpg", "AMBER_153.jpg",
        "AMBER_154.jpg", "AMBER_155.jpg", "AMBER_157.jpg", "AMBER_163.jpg",
        "AMBER_170.jpg", "AMBER_837.jpg", "AMBER_841.jpg", "AMBER_843.jpg",
        "AMBER_844.jpg", "AMBER_845.jpg", "AMBER_847.jpg", "AMBER_851.jpg",
        "AMBER_852.jpg", "AMBER_854.jpg", "AMBER_855.jpg", "AMBER_856.jpg",
        "AMBER_857.jpg", "AMBER_858.jpg", "AMBER_863.jpg", "AMBER_864.jpg",
        "AMBER_866.jpg", "AMBER_867.jpg", "AMBER_869.jpg", "AMBER_870.jpg",
        "AMBER_871.jpg", "AMBER_872.jpg", "AMBER_873.jpg", "AMBER_874.jpg",
        "AMBER_875.jpg", "AMBER_878.jpg", "AMBER_879.jpg", "AMBER_882.jpg",
        "AMBER_884.jpg", "AMBER_885.jpg", "AMBER_886.jpg", "AMBER_889.jpg",
        "AMBER_890.jpg", "AMBER_891.jpg", "AMBER_893.jpg", "AMBER_896.jpg",
        "AMBER_898.jpg", "AMBER_900.jpg", "AMBER_906.jpg", "AMBER_908.jpg",
        "AMBER_910.jpg", "AMBER_913.jpg", "AMBER_914.jpg", "AMBER_919.jpg",
        "AMBER_921.jpg", "AMBER_922.jpg", "AMBER_928.jpg", "AMBER_932.jpg",
        "AMBER_933.jpg", "AMBER_934.jpg", "AMBER_939.jpg", "AMBER_941.jpg",
        "AMBER_944.jpg", "AMBER_945.jpg", "AMBER_946.jpg", "AMBER_947.jpg",
        "AMBER_948.jpg", "AMBER_954.jpg", "AMBER_963.jpg", "AMBER_964.jpg",
        "AMBER_966.jpg", "AMBER_967.jpg", "AMBER_969.jpg", "AMBER_975.jpg",
        "AMBER_978.jpg", "AMBER_989.jpg", "AMBER_995.jpg", "AMBER_996.jpg",
    }
    if mode not in SKIP_DIAGNOSIS_MODES:
        print(f"  Diagnosing {len(prev_results)} descriptions...")
        diag_messages = []
        diag_images = []
        skip_indices = set()
        for i, rec in enumerate(prev_results):
            if rec["image"] in SKIP_LARGE_IMAGES:
                skip_indices.add(i)
                continue
            img_path = os.path.join(image_dir, rec["image"])
            img = Image.open(img_path).convert("RGB")
            diag_messages.append(
                build_diagnosis_message(rec["query"], rec["response"], mode))
            diag_images.append(img)

        t_diag_start = time.time()
        diag_responses = diagnosis_engine.infer_batch(
            diag_messages, diag_images, desc=f"Diagnosing ({mode})")
        t_diag_end = time.time()
        timing["diagnosis_s"] = round(t_diag_end - t_diag_start, 2)

        diag_iter = iter(diag_responses)
        for i, rec in enumerate(prev_results):
            if i in skip_indices:
                diag_resp = ""
            else:
                diag_resp = next(diag_iter)
            diagnosed_list.append({
                "id": rec["id"],
                "image": rec["image"],
                "query": rec["query"],
                "response": rec["response"],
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
        for rec in prev_results:
            diagnosed_list.append({
                "id": rec["id"],
                "image": rec["image"],
                "query": rec["query"],
                "response": rec["response"],
                "diagnosed": "",
                "has_hallucinations": False,
            })

    # Step 2: Re-answer
    print(f"  Re-generating descriptions with {mode} feedback...")
    reanswer_messages = []
    reanswer_images = []
    for rec in diagnosed_list:
        msgs = build_reanswer_message(
            rec["query"], rec["response"], rec["diagnosed"],
            mode, round_num)
        reanswer_messages.append(msgs)
        img_path = os.path.join(image_dir, rec["image"])
        img = Image.open(img_path).convert("RGB")
        reanswer_images.append(img)

    t_reanswer_start = time.time()
    new_responses = target_engine.infer_batch(
        reanswer_messages, reanswer_images,
        desc=f"Re-captioning ({mode})")
    t_reanswer_end = time.time()
    timing["reanswer_s"] = round(t_reanswer_end - t_reanswer_start, 2)

    new_results = []
    for rec, new_resp in zip(diagnosed_list, new_responses):
        new_results.append({
            "id": rec["id"],
            "response": new_resp,
            "image": rec["image"],
            "query": rec["query"],
        })

    # Save responses
    resp_file = os.path.join(round_dir, "responses.jsonl")
    with open(resp_file, "w") as f:
        for rec in new_results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Step 3: Evaluate
    eval_result = evaluate_amber_generative(
        new_results,
        os.path.join(amber_data_dir, "annotations.json"),
        os.path.join(amber_data_dir, "relation.json"),
        os.path.join(amber_data_dir, "safe_words.txt"),
        os.path.join(amber_data_dir, "metrics.txt"),
        similarity_score,
    )
    metrics = eval_result["metrics"]

    eval_file = os.path.join(round_dir, "eval_results.json")
    with open(eval_file, "w") as f:
        json.dump(eval_result, f, indent=2, ensure_ascii=False)

    print(f"  Round {round_num} {mode}: CHAIR={metrics['CHAIR']}, Cover={metrics['Cover']}, "
          f"Hal={metrics['Hal']}, Cog={metrics['Cog']}")

    t_round_end = time.time()
    timing["total_s"] = round(t_round_end - t_round_start, 2)
    timing["avg_per_sample_s"] = round(timing["total_s"] / max(len(prev_results), 1), 3)
    print(f"  Timing: diagnosis={timing.get('diagnosis_s', 0)}s, reanswer={timing['reanswer_s']}s, total={timing['total_s']}s")

    # Save timing
    timing_file = os.path.join(round_dir, "timing.json")
    with open(timing_file, "w") as f:
        json.dump(timing, f, indent=2)

    return new_results, metrics, timing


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

    for metric_name in ["CHAIR", "Cover", "Hal", "Cog"]:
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

    # Load generative queries
    query_file = os.path.join(args.amber_data_dir, "query", "query_generative.json")
    all_queries = json.load(open(query_file, "r", encoding="utf-8"))
    print(f"Loaded {len(all_queries)} generative queries from {query_file}")

    # Optionally subsample
    if args.num_images > 0 and args.num_images < len(all_queries):
        rng = random.Random(args.seed)
        queries = rng.sample(all_queries, args.num_images)
        queries.sort(key=lambda x: x["id"])
        print(f"Sampled {len(queries)} queries with seed={args.seed}")
    else:
        queries = all_queries

    # Save config
    config = vars(args)
    config["num_actual_queries"] = len(queries)
    config["query_ids"] = [q["id"] for q in queries]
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

    all_metrics = {}
    all_timing = {}

    # Round 0: Baseline
    baseline_results, baseline_metrics, baseline_timing = run_baseline(
        target_engine, args.image_dir, queries,
        args.output_dir, args.amber_data_dir,
        args.similarity_score)
    all_metrics["baseline"] = baseline_metrics
    all_timing["baseline"] = baseline_timing

    # Rounds 1-N: each mode maintains its own response state
    mode_results = {mode: list(baseline_results) for mode in modes}

    for round_num in range(1, args.max_rounds + 1):
        for mode in modes:
            new_results, metrics, timing = run_feedback_round(
                target_engine, diagnosis_engine,
                args.image_dir, mode_results[mode],
                mode, round_num,
                args.output_dir, args.amber_data_dir,
                args.similarity_score)
            mode_results[mode] = new_results
            all_metrics[f"round_{round_num}_{mode}"] = metrics
            all_timing[f"round_{round_num}_{mode}"] = timing

    # Save summary
    summary_file = os.path.join(args.output_dir, "summary.json")
    with open(summary_file, "w") as f:
        json.dump(all_metrics, f, indent=2)

    # Save timing summary
    timing_file = os.path.join(args.output_dir, "timing_summary.json")
    with open(timing_file, "w") as f:
        json.dump(all_timing, f, indent=2)

    print_summary(all_metrics, modes, args.max_rounds)

    # Print timing summary
    print(f"\n{'=' * 80}")
    print("TIMING SUMMARY")
    print(f"{'=' * 80}")
    print(f"{'Step':<30} {'Total (s)':>10} {'Avg/sample (s)':>15}")
    print("-" * 60)
    print(f"{'Baseline (R0)':<30} {baseline_timing['captioning_s']:>10} {baseline_timing['avg_per_sample_s']:>15}")
    for key, t in all_timing.items():
        if key == "baseline":
            continue
        diag = t.get('diagnosis_s', 0)
        reans = t.get('reanswer_s', 0)
        print(f"{key:<30} {t['total_s']:>10} {t['avg_per_sample_s']:>15}  (diag={diag}s, reans={reans}s)")

    print(f"\nResults saved to {args.output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="AMBER Mitigation Experiment: multi-round diagnostic feedback")

    parser.add_argument("--target_vllm_url", type=str,
                        default="http://localhost:8000/v1",
                        help="vLLM API URL for target model")
    parser.add_argument("--diagnosis_vllm_url", type=str,
                        default="http://localhost:8001/v1",
                        help="vLLM API URL for diagnosis model")
    parser.add_argument("--amber_data_dir", type=str,
                        default="",
                        help="Path to AMBER data directory")
    parser.add_argument("--image_dir", type=str,
                        default="",
                        help="Directory containing AMBER images")
    parser.add_argument("--output_dir", type=str,
                        default="results/amber_mitigation",
                        help="Output directory for results")
    parser.add_argument("--num_images", type=int, default=0,
                        help="Number of images to evaluate (0 = all 1004)")
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed for subsampling")
    parser.add_argument("--max_rounds", type=int, default=4,
                        help="Number of feedback rounds")
    parser.add_argument("--max_tokens", type=int, default=512,
                        help="Max tokens for target model generation")
    parser.add_argument("--diagnosis_max_tokens", type=int, default=2048,
                        help="Max tokens for diagnosis model generation")
    parser.add_argument("--max_workers", type=int, default=8,
                        help="Max concurrent workers for vLLM API calls")
    parser.add_argument("--modes", type=str,
                        default="simple,structured_det,structured,suggestion",
                        help="Comma-separated feedback modes to test")
    parser.add_argument("--similarity_score", type=float, default=0.8,
                        help="Spacy similarity threshold for AMBER eval")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiment(args)
