"""
Run baseline models (Qwen3-VL-8B, GPT-5.5, Gemini 3 Pro) on HalLoc caption test set.
Uses the same prompt, metrics, and evaluation pipeline as run_halloc_eval.py.

Usage:
    python -m halluscope.eval.run_halloc_baselines \
        --model qwen3-vl-8b \
        --max_workers 8

    python -m halluscope.eval.run_halloc_baselines \
        --model gpt-5.5 \
        --max_workers 8

    python -m halluscope.eval.run_halloc_baselines \
        --model gemini-3-pro \
        --max_workers 8

    # Eval-only (skip inference, just recompute metrics):
    python -m halluscope.eval.run_halloc_baselines --model gpt-5.5 --eval_only
"""

import argparse
import base64
import json
import os
import re
import time
import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Reuse constants and functions from run_halloc_eval
from halluscope.eval.run_halloc_eval import (
    HALLUSCOPE_TO_HALLOC,
    HALLOC_CATEGORIES,
    SYSTEM_PROMPT,
    extract_tags_xml,
    compute_accuracy,
)

# ============================================================================
# Model configs
# ============================================================================

MODEL_CONFIGS = {
    "qwen3-vl-8b": {
        "display_name": "Qwen3-VL-8B",
        "backend": "vllm",
        "model_path": "/path/to/models/Qwen3-VL-8B-Instruct",
        "output_dir": "results/halloc_caption_eval/qwen3-vl-8b",
    },
    "gpt-5.5": {
        "display_name": "GPT-5.5",
        "backend": "chat_api",
        "model_id": "GPT-5.5",
        "output_dir": "results/halloc_caption_eval/gpt-5.5",
    },
    "gemini-3-pro": {
        "display_name": "Gemini 3 Pro Preview",
        "backend": "gemini_api",
        "model_id": "Gemini 3-Pro-Preview",
        "output_dir": "results/halloc_caption_eval/gemini-3-pro",
    },
}


def build_user_text(question: str, answer: str) -> str:
    return (
        f"Here is the prompt given to the model:\n{question}\n\n"
        f"Here is the model's response:\n{answer}\n\n"
        f'Please analyze the image and add <hallucination type="TYPE"> tags to any '
        f"hallucinated content in the model's response, where TYPE is one of: "
        f"Object, OCR, Numerical_Attribute, Color_Attribute, Shape_Attribute, "
        f"Spatial_Attribute, Logical_Error, Calculation_Error, Knowledge_Error, "
        f"Query_Misunderstanding, Numerical_Relation, Spatial_Relation. "
        f"Remember to tag each hallucinated content separately with its specific type!"
    )


# ============================================================================
# Inference engines
# ============================================================================

class VLLMLocalEngine:
    """Engine for local vLLM-served models (Qwen3-VL-8B). Reuses run_halloc_eval.VLLMEngine."""

    def __init__(self, vllm_url: str, max_workers: int = 8, max_tokens: int = 4096):
        from halluscope.eval.run_halloc_eval import VLLMEngine
        self.engine = VLLMEngine(vllm_url, max_workers=max_workers, max_tokens=max_tokens)
        self.max_workers = max_workers

    def infer_batch(self, samples: List[dict], desc: str = "Inferring") -> List[str]:
        from halluscope.eval.run_halloc_eval import build_messages
        from PIL import Image

        msgs_list = []
        images = []
        for s in samples:
            msgs_list.append(build_messages(s["question"], s["test_answer"]))
            images.append(Image.open(s["image_path"]).convert("RGB"))
        return self.engine.infer_batch(msgs_list, images, desc=desc)


class ChatAPIEngine:
    """Engine for OpenAI-compatible API models (GPT-5.5)."""

    def __init__(self, model_id: str, max_workers: int = 8, max_tokens: int = 4096):
        from halluscope.utils.clients.chat_api import ChatAPIClient
        self.client = ChatAPIClient(model=model_id, default_max_tokens=max_tokens)
        self.max_workers = max_workers
        logger.info(f"ChatAPIEngine initialized: model={model_id}")

    def _infer_single(self, question: str, answer: str, image_path: str,
                      max_retries: int = 3) -> str:
        user_text = build_user_text(question, answer)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": user_text},
            ]},
        ]
        for attempt in range(max_retries):
            try:
                return self.client.chat_with_image(
                    messages, image_path
                )
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(2 * (attempt + 1))
                else:
                    logger.error(f"ChatAPI inference failed: {e}")
                    return ""
        return ""

    def infer_batch(self, samples: List[dict], desc: str = "Inferring") -> List[str]:
        results = [""] * len(samples)
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {}
            for i, s in enumerate(samples):
                f = executor.submit(
                    self._infer_single, s["question"], s["test_answer"], s["image_path"]
                )
                futures[f] = i
            for f in tqdm(as_completed(futures), total=len(samples), desc=desc):
                idx = futures[f]
                try:
                    results[idx] = f.result()
                except Exception as e:
                    logger.error(f"Error at index {idx}: {e}")
        return results


class GeminiAPIEngine:
    """Engine for Gemini API models (supports system_instruction + image)."""

    def __init__(self, model_id: str, max_workers: int = 8):
        from halluscope.utils.clients.response_api import GeminiAPIClient
        self.client = GeminiAPIClient(model=model_id)
        self.max_workers = max_workers
        logger.info(f"GeminiAPIEngine initialized: model={model_id}")

    def _infer_single(self, question: str, answer: str, image_path: str,
                      max_retries: int = 3) -> str:
        import requests as req

        user_text = build_user_text(question, answer)

        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode()
        ext = os.path.splitext(image_path)[1].lower()
        mime = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
                '.png': 'image/png', '.webp': 'image/webp'}.get(ext, 'image/jpeg')

        body = {
            "model": self.client.model,
            "system_instruction": {
                "parts": [{"text": SYSTEM_PROMPT}],
            },
            "contents": [{"role": "user", "parts": [
                {"inlineData": {"mimeType": mime, "data": img_b64}},
                {"text": user_text},
            ]}],
            "stream": False,
            "generation_config": {
                "response_modalities": ["TEXT"],
            },
        }

        url = self.client._build_url()
        headers = self.client._build_headers()

        for attempt in range(max_retries):
            try:
                resp = req.post(url, headers=headers, json=body, timeout=300)
                resp.raise_for_status()
                return self.client._parse_response(resp.json())
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(2 * (attempt + 1))
                else:
                    logger.error(f"Gemini inference failed: {e}")
                    return ""
        return ""

    def infer_batch(self, samples: List[dict], desc: str = "Inferring") -> List[str]:
        results = [""] * len(samples)
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {}
            for i, s in enumerate(samples):
                f = executor.submit(
                    self._infer_single, s["question"], s["test_answer"], s["image_path"]
                )
                futures[f] = i
            for f in tqdm(as_completed(futures), total=len(samples), desc=desc):
                idx = futures[f]
                try:
                    results[idx] = f.result()
                except Exception as e:
                    logger.error(f"Error at index {idx}: {e}")
        return results


# ============================================================================
# Inference + evaluation pipeline
# ============================================================================

def run_inference(data: List[dict], engine, output_dir: str,
                  batch_size: int = 50) -> List[dict]:
    pred_path = os.path.join(output_dir, "predictions.jsonl")
    os.makedirs(output_dir, exist_ok=True)

    done_ids = set()
    results = []
    if os.path.exists(pred_path):
        with open(pred_path) as f:
            for line in f:
                r = json.loads(line)
                done_ids.add(r["id"])
                results.append(r)
        logger.info(f"Resuming: {len(done_ids)} already done")

    todo = [s for s in data if s["id"] not in done_ids]
    logger.info(f"To infer: {len(todo)} samples")

    for batch_start in range(0, len(todo), batch_size):
        batch = todo[batch_start:batch_start + batch_size]
        outputs = engine.infer_batch(
            batch,
            desc=f"Batch {batch_start // batch_size + 1}"
        )

        with open(pred_path, "a", encoding="utf-8") as f:
            for s, raw_output in zip(batch, outputs):
                tags = extract_tags_xml(raw_output)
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

    logger.info(f"Inference done: {len(results)} total predictions")
    return results


def main():
    parser = argparse.ArgumentParser(description="Run baseline models on HalLoc caption test")
    parser.add_argument("--model", type=str, required=True,
                        choices=list(MODEL_CONFIGS.keys()),
                        help="Baseline model to evaluate")
    parser.add_argument("--data_path", type=str,
                        default="results/halloc_caption_eval/caption_test.json",
                        help="Path to converted HalLoc caption test data")
    parser.add_argument("--vllm_url", type=str, default="http://localhost:8002/v1",
                        help="vLLM server URL for local models")
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=50)
    parser.add_argument("--eval_only", action="store_true",
                        help="Skip inference, only compute metrics from existing predictions")
    parser.add_argument("--smoke_test", type=int, default=0,
                        help="Run only N samples for smoke testing")
    args = parser.parse_args()

    config = MODEL_CONFIGS[args.model]
    output_dir = config["output_dir"]
    logger.info(f"Model: {config['display_name']}")
    logger.info(f"Output: {output_dir}")

    # Load data
    with open(args.data_path) as f:
        data = json.load(f)
    logger.info(f"Loaded {len(data)} samples from {args.data_path}")

    if args.smoke_test > 0:
        data = data[:args.smoke_test]
        logger.info(f"Smoke test mode: using {len(data)} samples")

    if not args.eval_only:
        backend = config["backend"]
        if backend == "vllm":
            engine = VLLMLocalEngine(args.vllm_url, max_workers=args.max_workers)
        elif backend == "chat_api":
            engine = ChatAPIEngine(config["model_id"], max_workers=args.max_workers)
        elif backend == "gemini_api":
            engine = GeminiAPIEngine(config["model_id"], max_workers=args.max_workers)
        else:
            raise ValueError(f"Unknown backend: {backend}")

        results = run_inference(data, engine, output_dir, batch_size=args.batch_size)
    else:
        pred_path = os.path.join(output_dir, "predictions.jsonl")
        results = []
        with open(pred_path) as f:
            for line in f:
                results.append(json.loads(line))
        logger.info(f"Loaded {len(results)} predictions from {pred_path}")

    print(f"\n{'=' * 70}")
    print(f"Results for {config['display_name']}")
    print(f"{'=' * 70}")
    compute_accuracy(results, output_dir)


if __name__ == "__main__":
    main()
