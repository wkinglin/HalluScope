#!/usr/bin/env python3
"""
SFT Model Evaluation Script - 幻觉检测模型评测

支持XML和JSON两种输出格式
指标：F1-M, F1-IoU, Soft-IoU F1, Macro-F1

数据格式：
{
    "question": "问题",
    "original_answer": "正确答案（无幻觉）",
    "test_answer": "待检测的答案",
    "hallucinated_answer": "带<hallucination>标签的GT答案",
    "json_format_answer": "JSON格式的幻觉标注",
    "image_paths": ["images/source/picture.jpg"]
}
"""

import os
import sys
import json
import csv
import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from PIL import Image

from halluscope.prompts.eval_prompt import SYSTEM_PROMPT, INSTRUCTION, INPUT_TEMPLATE
from halluscope.prompts.eval_prompt import SYSTEM_PROMPT_JSON, INSTRUCTION_JSON, INPUT_TEMPLATE_JSON
from halluscope.eval.metrics import evaluate_sample, aggregate_metrics, HALLUCINATION_TYPES


# ============================================================================
# Tag Extraction
# ============================================================================

def extract_tags_xml(text: str) -> List[Dict[str, str]]:
    tagged_match = re.search(r'<Tagged_Text>(.*?)</Tagged_Text>', text, re.DOTALL)
    if tagged_match:
        text = tagged_match.group(1).strip()

    pattern = r'<hallucination\s+type="([^"]+)">([^<]*)</hallucination>'
    matches = re.findall(pattern, text)
    return [{'type': t, 'content': c.strip()} for t, c in matches]


def extract_tags_json(text: str) -> List[Dict[str, str]]:
    try:
        data = json.loads(text.strip())
        return [{'type': h['type'], 'content': h['text']} for h in data.get('hallucinations', []) if 'type' in h and 'text' in h]
    except:
        pass
    for match in re.findall(r'\{[\s\S]*"hallucinations"[\s\S]*\}', text):
        try:
            data = json.loads(match)
            if 'hallucinations' in data:
                return [{'type': h['type'], 'content': h['text']} for h in data['hallucinations'] if 'type' in h and 'text' in h]
        except:
            continue
    return []


def extract_tags(text: str, fmt: str = 'xml') -> List[Dict[str, str]]:
    return extract_tags_json(text) if fmt == 'json' else extract_tags_xml(text)


# ============================================================================
# Model Inference Engine
# ============================================================================

class ModelInferenceEngine:
    """Local HuggingFace model inference engine."""

    def __init__(self, model_path: str):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_path = model_path

        print(f"Loading model from {model_path}...")
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        if hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer.padding_side = "left"
            self.processor.tokenizer.pad_token_id = self.processor.tokenizer.eos_token_id

        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
        self.model.eval()

        print(f"Model loaded")

    def infer_batch(self, messages: List[List[Dict]], images: List[Image.Image],
                    image_paths: Optional[List[str]] = None) -> List[str]:
        import torch

        if not messages or not images:
            return []

        texts = []
        for msg in messages:
            text = self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            texts.append(text)

        inputs = self.processor(text=texts, images=images, padding=True, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=2048, do_sample=False, temperature=0.0)

        outputs = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
        return [t.strip() for t in self.processor.batch_decode(outputs, skip_special_tokens=True)]


class APIInferenceEngine:
    """API-based inference engine using ModelClient."""

    def __init__(self, model_name: str, max_workers: int = 16):
        from halluscope.utils.clients import ModelClient
        self.client = ModelClient(model_type="api", model_name=model_name)
        self.max_workers = max_workers
        self.display_name = self.client.display_name
        print(f"API engine ready: {self.display_name}")

    def _build_prompt(self, messages: List[Dict]) -> str:
        parts = []
        for msg in messages:
            if msg["role"] == "system":
                parts.append(msg["content"])
            elif msg["role"] == "user":
                content = msg["content"]
                if isinstance(content, list):
                    for item in content:
                        if item.get("type") == "text":
                            parts.append(item["text"])
                else:
                    parts.append(content)
        return "\n\n".join(parts)

    def _infer_one(self, prompt: str, image_path: str) -> str:
        return self.client.generate(prompt=prompt, image_path=image_path)

    def infer_batch(self, messages: List[List[Dict]], images: List[Image.Image],
                    image_paths: Optional[List[str]] = None) -> List[str]:
        if not messages:
            return []
        if not image_paths:
            raise ValueError("API engine requires image_paths")

        prompts = [self._build_prompt(msg) for msg in messages]
        results = [""] * len(prompts)

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(self._infer_one, prompt, img_path): idx
                for idx, (prompt, img_path) in enumerate(zip(prompts, image_paths))
            }
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    print(f"API inference failed for sample {idx}: {e}")
                    results[idx] = ""

        return results


# ============================================================================
# Evaluator
# ============================================================================

class HallucinationEvaluator:
    def __init__(self, test_data_path: str, model_path: str, work_dir: str,
                 output_format: str = 'xml', model_type: str = 'local', max_workers: int = 16):
        self.test_data_path = Path(test_data_path)
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.output_format = output_format
        self.model_type = model_type

        self.model_name = Path(model_path).name if model_type == 'local' else model_path
        self.image_base_dir = self.test_data_path.parent

        if model_type == 'api':
            self.inference_engine = APIInferenceEngine(model_name=model_path, max_workers=max_workers)
        else:
            self.inference_engine = ModelInferenceEngine(model_path)
        self.results = []
        self.metrics_results = []

    def process_batch_samples(self, batch_samples: List[Dict], json_format: bool = False) -> Tuple[List[List[Dict]], List[Image.Image]]:
        if json_format:
            system = SYSTEM_PROMPT_JSON
            instruction = INSTRUCTION_JSON
            input_template = INPUT_TEMPLATE_JSON
        else:
            system = SYSTEM_PROMPT
            instruction = INSTRUCTION
            input_template = INPUT_TEMPLATE

        messages = []
        images = []
        image_paths = []

        for sample in batch_samples:
            input_text = input_template.format(
                question=sample.get('question', ''),
                answer=sample.get('test_answer', '')
            )

            sample_image_paths = sample.get('image_paths', [])
            if isinstance(sample_image_paths, list):
                image_path = sample_image_paths[0] if sample_image_paths else None
            else:
                image_path = sample_image_paths

            if not image_path:
                raise ValueError(f"Sample missing image path: {sample.get('question', '')[:50]}...")

            full_image_path = Path(image_path) if os.path.isabs(image_path) else self.image_base_dir / image_path
            if not full_image_path.exists():
                raise FileNotFoundError(f"Image not found: {full_image_path}")

            images.append(Image.open(full_image_path).convert("RGB"))
            image_paths.append(str(full_image_path))

            text = instruction + "\n\n" + input_text
            msg = [
                {"role": "system", "content": system},
                {"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": text}
                ]}
            ]
            messages.append(msg)

        return messages, images, image_paths

    def evaluate(self, batch_size: int = 16, json_format: bool = False):
        start_time = datetime.now()

        with open(self.test_data_path, 'r', encoding='utf-8') as f:
            test_data = json.load(f)
        print(f"Loaded {len(test_data)} samples")
        print(f"Image base dir: {self.image_base_dir}")

        for batch_start in tqdm(range(0, len(test_data), batch_size), desc="Evaluating"):
            batch_samples = test_data[batch_start:batch_start + batch_size]

            try:
                messages, images, image_paths = self.process_batch_samples(batch_samples, json_format=json_format)

                predictions = self.inference_engine.infer_batch(messages, images, image_paths=image_paths)

                for idx, (sample, prediction) in enumerate(zip(batch_samples, predictions)):
                    sample_idx = batch_start + idx

                    pred_tags = extract_tags(prediction, self.output_format)

                    if json_format:
                        gold_tags = extract_tags_json(sample.get('json_format_answer', '{}'))
                    else:
                        gold_tags = extract_tags_xml(sample.get('hallucinated_answer', ''))

                    clean_answer = sample.get('test_answer', '')

                    metrics = evaluate_sample(
                        pred_hallucinations=[{'text': t['content'], 'type': t['type']} for t in pred_tags],
                        gold_hallucinations=[{'text': t['content'], 'type': t['type']} for t in gold_tags],
                        original_text=clean_answer,
                        all_types=HALLUCINATION_TYPES
                    )
                    self.metrics_results.append(metrics)

                    self.results.append({
                        'sample_id': sample_idx,
                        'image_paths': [image_paths[idx]],
                        'question': sample.get('question', ''),
                        'original_answer': sample.get('original_answer', ''),
                        'test_answer': sample.get('test_answer', ''),
                        'prediction': prediction,
                        'gold_answer': sample.get('hallucinated_answer', '') if not json_format else sample.get('json_format_answer', ''),
                        'pred_tags': pred_tags,
                        'gold_tags': gold_tags,
                        'exact_match': metrics['exact_match'],
                        'f1_m': metrics['f1_m']['f1'],
                        'f1_iou': metrics['f1_iou']['f1'],
                        'soft_iou_f1': metrics['soft_iou_f1']['f1'],
                        'type_classification': metrics['type_classification']
                    })

            except Exception as e:
                import traceback
                print(f"\nError at batch {batch_start}: {e}")
                traceback.print_exc()

        eval_time = (datetime.now() - start_time).total_seconds()
        self.save_and_report(eval_time, len(test_data))

    def save_and_report(self, eval_time: float, total_samples: int):
        agg = aggregate_metrics(self.metrics_results)
        detection = agg.get('detection_metrics', {})
        type_cls = agg.get('type_classification', {})

        suffix = "_json" if self.output_format == 'json' else ""
        with open(self.work_dir / f"evaluation_details{suffix}.json", 'w', encoding='utf-8') as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)

        stats = {
            'detection_metrics': detection,
            'type_classification': type_cls,
            'meta': {
                'total_samples': total_samples,
                'successful_samples': len(self.metrics_results),
                'evaluation_time': eval_time,
                'output_format': self.output_format
            }
        }
        with open(self.work_dir / f"evaluation_statistics{suffix}.json", 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

        print(f"\n{'='*70}")
        print(f"EVALUATION REPORT ({self.output_format.upper()})")
        print(f"{'='*70}")
        print(f"Samples: {total_samples} | Successful: {len(self.metrics_results)} | Time: {eval_time:.1f}s")

        print(f"\n--- Detection Metrics ---")
        em = detection.get('exact_match', {})
        if em:
            print(f"{'Exact Match':<15}: P={em.get('precision',0):.4f} R={em.get('recall',0):.4f} F1={em.get('f1',0):.4f}")
        for name, key in [('F1-M', 'f1_m'), ('F1-IoU', 'f1_iou'), ('Soft-IoU F1', 'soft_iou_f1')]:
            if key in detection:
                print(f"{name:15s}: {detection[key]['mean']:.4f} +/- {detection[key]['std']:.4f}")

        print(f"\n--- Type Classification ---")
        print(f"Macro-F1: {type_cls.get('macro_f1', 0):.4f}")
        print(f"Micro-F1: {type_cls.get('micro_f1', 0):.4f} (P={type_cls.get('micro_precision', 0):.4f} R={type_cls.get('micro_recall', 0):.4f})")

        per_type = type_cls.get('per_type', {})
        if per_type:
            print(f"\n{'Type':25s} {'P':>8s} {'R':>8s} {'F1':>8s} {'N':>6s}")
            print("-" * 60)
            for t in sorted(per_type.keys()):
                m = per_type[t]
                n = m['tp'] + m['fn']
                if n > 0:
                    print(f"{t:25s} {m['precision']:>8.4f} {m['recall']:>8.4f} {m['f1']:>8.4f} {n:>6d}")

        print(f"\nResults saved to {self.work_dir}")

        self._append_to_csv(detection, type_cls, total_samples, eval_time)

    def _append_to_csv(self, detection: dict, type_cls: dict, total_samples: int, eval_time: float):
        csv_path = Path("evaluate.csv")
        def r4(v):
            return f"{v:.4f}" if isinstance(v, (int, float)) else ""
        row = {
            "Model": self.model_name,
            "Test_Data": str(self.test_data_path),
            "Samples": total_samples,
            "EM_P": r4(detection.get("exact_match", {}).get("precision", "")),
            "EM_R": r4(detection.get("exact_match", {}).get("recall", "")),
            "EM_F1": r4(detection.get("exact_match", {}).get("f1", "")),
            "F1_M": r4(detection.get("f1_m", {}).get("mean", "")),
            "F1_IoU": r4(detection.get("f1_iou", {}).get("mean", "")),
            "Soft_IoU_F1": r4(detection.get("soft_iou_f1", {}).get("mean", "")),
            "Macro_F1": r4(type_cls.get("macro_f1", "")),
            "Micro_F1": r4(type_cls.get("micro_f1", "")),
            "Time_s": f"{eval_time:.1f}",
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        write_header = not csv_path.exists()
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if write_header:
                writer.writeheader()
            writer.writerow(row)


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Hallucination Detection Evaluation")
    parser.add_argument('--model', type=str, required=True, help='Model path (local) or model name (API: gemini-3-pro, gemini-3-flash, gpt-5)')
    parser.add_argument('--input_file', type=str, required=True, help='Test data file path')
    parser.add_argument('--output_path', type=str, default='../evaluation_results', help='Output directory')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--output-format', type=str, default='xml', choices=['xml', 'json'], help='Output format')
    parser.add_argument('--model_type', type=str, default='local', choices=['local', 'api'], help='Model type: local (HuggingFace) or api (Gemini/GPT)')
    parser.add_argument('--max_workers', type=int, default=16, help='Max parallel workers for API mode')
    args = parser.parse_args()

    model_name = Path(args.model).name if args.model_type == 'local' else args.model
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = "_json" if args.output_format == 'json' else ""
    work_dir = Path(args.output_path) / model_name / f"T{timestamp}{suffix}"

    print(f"Model: {args.model}")
    print(f"Model Type: {args.model_type}")
    print(f"Data: {args.input_file}")
    print(f"Output: {work_dir}")
    print(f"Format: {args.output_format}")

    evaluator = HallucinationEvaluator(
        test_data_path=args.input_file,
        model_path=args.model,
        work_dir=str(work_dir),
        output_format=args.output_format,
        model_type=args.model_type,
        max_workers=args.max_workers
    )
    evaluator.evaluate(batch_size=args.batch_size, json_format=(args.output_format == 'json'))


if __name__ == "__main__":
    main()
