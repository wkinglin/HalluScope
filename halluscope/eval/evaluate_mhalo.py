#!/usr/bin/env python3
"""
MHALO Evaluation Script V2

Metrics:
- F1-M: Token-based F1 using containment
- F1-IoU: Hard matching F1 with IoU >= 0.5 threshold (Hungarian algorithm)
- IF (Instruction Following): Success rate
"""

import os
import json
import argparse
import re
import csv
import random
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from datetime import datetime
from tqdm import tqdm
import numpy as np

from halluscope.eval.metrics import (
    HallucinationSpan,
    compute_f1_m,
    compute_f1_iou,
    compute_soft_iou_f1,
    set_remove_stopwords,
)
from halluscope.utils.clients import ModelClient
from halluscope.utils.parallel_executor import ParallelProcessor, ProcessResult
from halluscope.eval.mhalo_config import (
    DATASET_CONFIGS,
    DatasetConfig,
    BASIC_COMPRESSED_SYSTEM_MESSAGE_2_SHOT,
    BASIC_MATH_COMPRESSED_SYSTEM_MESSAGE_2_SHOT,
    Criteria_SYSTEM_MESSAGE,
    MATH_Criteria_SYSTEM_MESSAGE,
    Analyze_then_judge_SYSTEM_MESSAGE,
    MATH_Analyze_then_judge_SYSTEM_MESSAGE
)


# ============================================================================
# Span Extraction
# ============================================================================

def extract_hallucination_spans_mhalo(text: str) -> List[Dict]:
    """Extract hallucination spans from MHALO format text"""
    if not isinstance(text, str):
        return []

    pattern = r'<hallucination[^>]*>(.*?)</hallucination>'
    spans = []
    current_pos = 0
    clean_pos = 0

    for match in re.finditer(pattern, text):
        before_match = text[current_pos:match.start()]
        clean_pos += len(before_match)

        hallucination_text = match.group(1)
        start_idx = clean_pos
        end_idx = start_idx + len(hallucination_text)

        spans.append({
            'text': hallucination_text,
            'type': 'Unknown',
            'start': start_idx,
            'end': end_idx
        })

        clean_pos += len(hallucination_text)
        current_pos = match.end()

    return spans


def create_hallucination_spans(hallucinations: List[Dict]) -> List[HallucinationSpan]:
    """Create HallucinationSpan objects from dict list"""
    return [
        HallucinationSpan(
            start=h.get('start', 0),
            end=h.get('end', 0),
            text=h.get('text', ''),
            type=h.get('type', 'Unknown')
        )
        for h in hallucinations
    ]


# ============================================================================
# Sample Preparation
# ============================================================================

def prepare_sample(sample: Dict, dataset_name: str, image_base_dir: Path) -> Optional[Dict]:
    """Prepare evaluation sample"""
    if dataset_name in ["geo_170k", "mathv_360k"]:
        required = ['image', 'hallucinated_solution', 'test_solution', 'question']
        if not all(f in sample for f in required):
            raise ValueError(f"Missing required fields: {[f for f in required if f not in sample]}")

        image_path = image_base_dir / dataset_name / sample['image']
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        return {
            'sample_id': sample.get('id', sample['image']),
            'image_path': str(image_path),
            'gt_solution': sample['hallucinated_solution'],
            'test_solution': sample['test_solution'],
            'prompt': sample['question'],
            'original_solution': sample.get('original_solution')
        }

    elif dataset_name in ['test', "mhal"]:
        required = ['image_path', 'hallucinated_solution', 'test_solution', 'prompt']
        if not all(f in sample for f in required):
            raise ValueError(f"Missing required fields: {[f for f in required if f not in sample]}")

        image_path = image_base_dir / dataset_name / sample['image_path']
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        return {
            'sample_id': sample.get('id', sample['image_path']),
            'image_path': str(image_path),
            'gt_solution': sample['hallucinated_solution'],
            'test_solution': sample['test_solution'],
            'prompt': sample['prompt'],
            'original_solution': sample.get('original_solution')
        }

    else:
        required = ['id', 'image_path', 'hallucinated_solution', 'prompt']
        if not all(f in sample for f in required):
            raise ValueError(f"Missing required fields: {[f for f in required if f not in sample]}")

        image_path = image_base_dir / dataset_name / sample['image_path']
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        return {
            'sample_id': sample['id'],
            'image_path': str(image_path),
            'gt_solution': sample['hallucinated_solution'],
            'test_solution': sample.get('test_solution', sample['hallucinated_solution']),
            'prompt': sample['prompt'],
            'original_solution': sample.get('original_solution')
        }


def prepare_dataset(dataset: List[Dict], dataset_name: str, sample_limit: Optional[int] = None, hallucination_ratio: float = 1.0) -> Tuple[Set[int], Set[int]]:
    """Prepare dataset with positive/negative sample split"""
    samples_with_hal = [i for i, s in enumerate(dataset) if s.get('original_solution') is None]
    samples_without_hal = [i for i, s in enumerate(dataset) if s.get('original_solution') is not None]

    if dataset_name == "test":
        all_indices = samples_with_hal + samples_without_hal
        selected = set(random.sample(all_indices, sample_limit)) if sample_limit and sample_limit < len(all_indices) else set(all_indices)
        return selected, set(samples_with_hal)

    elif dataset_name == "mhal":
        total = sample_limit if sample_limit else len(dataset)
        hal_count = min(int(total * hallucination_ratio), len(samples_with_hal))
        no_hal_count = min(total - hal_count, len(samples_without_hal))

        selected_hal = set(random.sample(samples_with_hal, hal_count))
        selected_no_hal = set(random.sample(samples_without_hal, no_hal_count))
        return selected_hal | selected_no_hal, selected_hal

    else:
        total = sample_limit if sample_limit else len(dataset)
        hal_count = int(total * hallucination_ratio)
        no_hal_count = total - hal_count

        all_indices = list(range(len(dataset)))
        no_hal_count = min(no_hal_count, len(all_indices))
        no_hal_indices = set(random.sample(all_indices, no_hal_count))

        remaining = list(set(all_indices) - no_hal_indices)
        hal_count = min(hal_count, len(remaining))
        hal_indices = set(random.sample(remaining, hal_count))

        return hal_indices | no_hal_indices, hal_indices


# ============================================================================
# Metrics
# ============================================================================

def calculate_metrics(gt_text: str, pred_text: str) -> Dict:
    """Calculate evaluation metrics"""
    gt_spans = create_hallucination_spans(extract_hallucination_spans_mhalo(gt_text))
    pred_spans = create_hallucination_spans(extract_hallucination_spans_mhalo(pred_text))

    return {
        'f1_m': compute_f1_m(pred_spans, gt_spans),
        'f1_iou': compute_f1_iou(pred_spans, gt_spans, iou_threshold=0.5),
        'soft_iou_f1': compute_soft_iou_f1(pred_spans, gt_spans),
        'statistics': {'num_pred_spans': len(pred_spans), 'num_gt_spans': len(gt_spans)}
    }


# ============================================================================
# System Message Helper
# ============================================================================

def get_system_message(config: DatasetConfig, prompt_method: str) -> str:
    """Get system message based on prompt method and dataset"""
    is_math = config.name in ["geo_170k"]

    if prompt_method == "vanilla":
        return config.system_message
    elif prompt_method == "Criteria":
        return MATH_Criteria_SYSTEM_MESSAGE if is_math else Criteria_SYSTEM_MESSAGE
    elif prompt_method == "2-shot":
        return BASIC_MATH_COMPRESSED_SYSTEM_MESSAGE_2_SHOT if is_math else BASIC_COMPRESSED_SYSTEM_MESSAGE_2_SHOT
    elif prompt_method == "Analyze-then-judge":
        return MATH_Analyze_then_judge_SYSTEM_MESSAGE if is_math else Analyze_then_judge_SYSTEM_MESSAGE
    else:
        return config.system_message


# ============================================================================
# MHALOEvaluationProcessor - ParallelProcessor-based API
# ============================================================================

class MHALOEvaluationProcessor(ParallelProcessor):
    """MHALO evaluation processor using ParallelProcessor pattern"""

    def setup(self):
        """Per-process initialization: create ModelClient"""
        self.client = ModelClient(
            model_type=self.config.get('model_type', 'local'),
            model_name=self.config.get('model_name', ''),
            local_model_path=self.config.get('model_path'),
            vllm_url=self.config.get('vllm_url'),
        )

    def process_one(self, item: Dict) -> Dict:
        """Evaluate a single sample"""
        sample = item['sample']
        config = item['config']
        prompt_method = item['prompt_method']

        result = {
            'sample_id': sample['sample_id'],
            'question': sample['prompt'],
            'image_path': os.path.abspath(sample['image_path']),
            'original_answer': sample.get('original_solution'),
            'has_hallucination': sample.get('has_hallucination'),
            'status': 'error'
        }

        try:
            if not os.path.exists(sample['image_path']):
                result['error'] = f"Image not found: {sample['image_path']}"
                return result

            user_prompt = config.user_prompt_template.format(
                prompt=sample['prompt'],
                test_description=sample['test_solution']
            )
            system_message = get_system_message(config, prompt_method)
            full_prompt = f"{system_message}\n\n{user_prompt}"

            max_retries = 3
            for attempt in range(max_retries):
                pred_response = self.client.generate(full_prompt, sample['image_path'])

                if isinstance(pred_response, dict) and 'text' in pred_response:
                    pred_response = pred_response['text']

                result['api_original_response'] = pred_response

                tagged_match = re.search(r'<Tagged_Text>(.*?)</Tagged_Text>', pred_response, re.DOTALL)
                if tagged_match:
                    pred_response = tagged_match.group(1).strip()

                result['prediction'] = pred_response

                text_without_tags = re.sub(r'<hallucination[^>]*>(.*?)</hallucination>', r'\1', pred_response).strip()
                if len(text_without_tags.split()) == len(sample['test_solution'].strip().split()):
                    break

                if attempt < max_retries - 1:
                    print(f"Warning: Word count mismatch, retry {attempt + 1}/{max_retries}")
            else:
                result['status'] = 'format_error'
                return result

            metrics = calculate_metrics(sample['gt_solution'], pred_response)
            result['gt_solution'] = sample['gt_solution']
            result['metrics'] = metrics
            result['f1_m'] = metrics['f1_m']['f1']
            result['f1_iou'] = metrics['f1_iou']['f1']
            result['soft_iou_f1'] = metrics['soft_iou_f1']['f1']
            result['status'] = 'success'

        except Exception as e:
            result['error'] = str(e)
            import traceback
            traceback.print_exc()

        return result


# ============================================================================
# MHALOEvaluator
# ============================================================================

class MHALOEvaluator:
    """MHALO Evaluator"""

    def __init__(
        self,
        model_path: str,
        eval_dir: str,
        output_dir: str,
        image_base_dir: str = None,
        prompt_method: str = "vanilla",
        remove_stopwords: bool = False,
        model_type: str = "local",
        vllm_url: str = None,
        num_processes: int = 1,
        threads_per_process: int = 1,
        hallucination_ratio: float = 1.0,
    ):
        self.model_path = model_path
        self.model_type = model_type
        self.vllm_url = vllm_url
        self.hallucination_ratio = hallucination_ratio
        self.prompt_method = prompt_method
        self.remove_stopwords = remove_stopwords

        self.client = ModelClient(
            model_type=model_type,
            model_name=Path(model_path).name if model_type == 'vllm' else model_path,
            local_model_path=model_path if model_type == 'local' else None,
            vllm_url=vllm_url,
        )
        self.model_name = self.client.display_name

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.image_base_dir = Path(image_base_dir) if image_base_dir else Path(__file__).parent / "mhalo_images"
        self.eval_dir = Path(eval_dir)

        if model_type == "local":
            if num_processes > 1 or threads_per_process > 1:
                print("Warning: Local model does not support parallel inference. Setting to single thread.")
            self.num_processes = 1
            self.threads_per_process = 1
        else:
            self.num_processes = num_processes
            self.threads_per_process = threads_per_process

        print(f"Parallel config: {self.num_processes} processes x {self.threads_per_process} threads")
        set_remove_stopwords(remove_stopwords)

    def evaluate_sample(self, sample: Dict, config: DatasetConfig, max_retries: int = 3) -> Dict:
        """Evaluate a single sample (single-thread mode)"""
        result = {
            'sample_id': sample['sample_id'],
            'question': sample['prompt'],
            'image_path': os.path.abspath(sample['image_path']),
            'original_answer': sample.get('original_solution'),
            'status': 'error'
        }

        try:
            if not os.path.exists(sample['image_path']):
                result['error'] = f"Image not found: {sample['image_path']}"
                return result

            user_prompt = config.user_prompt_template.format(
                prompt=sample['prompt'],
                test_description=sample['test_solution']
            )
            system_message = get_system_message(config, self.prompt_method)
            full_prompt = f"{system_message}\n\n{user_prompt}"

            for attempt in range(max_retries):
                pred_response = self.client.generate(full_prompt, sample['image_path'])

                if isinstance(pred_response, dict) and 'text' in pred_response:
                    pred_response = pred_response['text']

                result['api_original_response'] = pred_response

                tagged_match = re.search(r'<Tagged_Text>(.*?)</Tagged_Text>', pred_response, re.DOTALL)
                if tagged_match:
                    pred_response = tagged_match.group(1).strip()

                result['prediction'] = pred_response

                text_without_tags = re.sub(r'<hallucination[^>]*>(.*?)</hallucination>', r'\1', pred_response).strip()
                if len(text_without_tags.split()) == len(sample['test_solution'].strip().split()):
                    break

                if attempt < max_retries - 1:
                    print(f"Warning: Word count mismatch, retry {attempt + 1}/{max_retries}")
            else:
                result['status'] = 'format_error'
                return result

            metrics = calculate_metrics(sample['gt_solution'], pred_response)
            result['gt_solution'] = sample['gt_solution']
            result['metrics'] = metrics
            result['f1_m'] = metrics['f1_m']['f1']
            result['f1_iou'] = metrics['f1_iou']['f1']
            result['soft_iou_f1'] = metrics['soft_iou_f1']['f1']
            result['status'] = 'success'

        except Exception as e:
            result['error'] = str(e)
            import traceback
            traceback.print_exc()

        return result

    def evaluate_dataset(self, dataset_name: str, sample_limit: Optional[int] = None) -> List[Dict]:
        """Evaluate a dataset"""
        if dataset_name not in DATASET_CONFIGS:
            raise ValueError(f"Unknown dataset: {dataset_name}")

        config = DATASET_CONFIGS[dataset_name]
        data_path = self.eval_dir / config.data_path

        print(f"\n{'='*60}\nEvaluating {dataset_name.upper()} dataset\n{'='*60}")

        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        selected_indices, has_hal_indices = prepare_dataset(data, config.name, sample_limit, self.hallucination_ratio)

        print(f"Loaded {len(data)} samples, selected {len(selected_indices)} samples")
        print(f"  - With hallucination: {len(has_hal_indices)}")
        print(f"  - Without hallucination: {len(selected_indices) - len(has_hal_indices)}")

        prepared_samples = []
        for idx in sorted(selected_indices):
            sample = data[idx]
            prepared = prepare_sample(sample, config.name, self.image_base_dir)
            if prepared is None:
                continue

            has_hal = idx in has_hal_indices
            prepared['has_hallucination'] = has_hal

            if not has_hal:
                if prepared.get('original_solution'):
                    prepared['gt_solution'] = prepared['original_solution']
                    prepared['test_solution'] = prepared['original_solution']
                else:
                    print(f"Warning: Sample {prepared['sample_id']} has no original_solution, skipping")
                    continue

            prepared_samples.append(prepared)

        print(f"Prepared {len(prepared_samples)} samples for evaluation")

        results = []
        total_concurrency = self.num_processes * self.threads_per_process

        if total_concurrency <= 1:
            for prepared in tqdm(prepared_samples, desc=f"Evaluating {dataset_name}"):
                result = self.evaluate_sample(prepared, config)
                result['has_hallucination'] = prepared['has_hallucination']
                results.append(result)

                if result.get('status') == 'success':
                    hal_mark = "+" if prepared['has_hallucination'] else "-"
                    print(f"\n[{hal_mark}] Sample {result['sample_id']}: F1-M={result['f1_m']:.4f}, F1-IoU={result['f1_iou']:.4f}")
        else:
            print(f"Using ParallelProcessor: {self.num_processes} processes x {self.threads_per_process} threads")

            items = [{'sample': p, 'config': config, 'prompt_method': self.prompt_method} for p in prepared_samples]

            processor = MHALOEvaluationProcessor(
                num_processes=self.num_processes,
                threads_per_process=self.threads_per_process,
                show_progress=True,
                model_type=self.model_type,
                model_path=self.model_path,
                model_name=Path(self.model_path).name if self.model_type == 'vllm' else self.model_path,
                vllm_url=self.vllm_url,
            )

            raw_results = processor(items)
            results = processor.get_successful_data(raw_results)

            for failed in processor.get_failed_items(raw_results):
                results.append({'error': failed.error, 'item': failed.item, 'status': 'error'})

            for result in results:
                if result.get('status') == 'success':
                    hal_mark = "+" if result.get('has_hallucination') else "-"
                    print(f"[{hal_mark}] Sample {result['sample_id']}: F1-M={result['f1_m']:.4f}, F1-IoU={result['f1_iou']:.4f}")

        dataset_dir = self.output_dir / dataset_name
        dataset_dir.mkdir(exist_ok=True)

        with open(dataset_dir / f"{dataset_name}_detailed_results.json", 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        return results

    def aggregate_dataset_metrics(self, results: List[Dict]) -> Dict:
        """Aggregate metrics for a dataset"""
        success_results = [r for r in results if r.get('status') == 'success']

        if not results:
            return {'total': 0, 'success': 0, 'if_rate': 0.0,
                    'f1_m': {'mean': 0.0, 'std': 0.0},
                    'f1_iou': {'mean': 0.0, 'std': 0.0},
                    'soft_iou_f1': {'mean': 0.0, 'std': 0.0}}

        f1_m_scores = [r.get('f1_m', 0.0) for r in results]
        f1_iou_scores = [r.get('f1_iou', 0.0) for r in results]
        soft_iou_scores = [r.get('soft_iou_f1', 0.0) for r in results]

        return {
            'total': len(results),
            'success': len(success_results),
            'if_rate': len(success_results) / len(results),
            'f1_m': {'mean': float(np.mean(f1_m_scores)), 'std': float(np.std(f1_m_scores))},
            'f1_iou': {'mean': float(np.mean(f1_iou_scores)), 'std': float(np.std(f1_iou_scores))},
            'soft_iou_f1': {'mean': float(np.mean(soft_iou_scores)), 'std': float(np.std(soft_iou_scores))}
        }

    def evaluate_all(self, datasets: List[str] = None, sample_limit: Optional[int] = None):
        """Evaluate all datasets"""
        if datasets is None:
            datasets = list(DATASET_CONFIGS.keys())

        all_metrics = {}

        for dataset_name in datasets:
            try:
                results = self.evaluate_dataset(dataset_name, sample_limit)
                metrics = self.aggregate_dataset_metrics(results)
                all_metrics[dataset_name] = metrics
                self._print_dataset_summary(dataset_name, metrics)
            except Exception as e:
                print(f"Error evaluating {dataset_name}: {e}")
                import traceback
                traceback.print_exc()

        self._save_summary(all_metrics)

    def _print_dataset_summary(self, dataset_name: str, metrics: Dict):
        """Print dataset summary"""
        print(f"\n--- {dataset_name.upper()} Results ---")
        print(f"Total: {metrics['total']} | Success: {metrics['success']} | IF: {metrics['if_rate']:.4f}")
        print(f"F1-M:        {metrics['f1_m']['mean']:.4f} +/- {metrics['f1_m']['std']:.4f}")
        print(f"F1-IoU:      {metrics['f1_iou']['mean']:.4f} +/- {metrics['f1_iou']['std']:.4f}")
        print(f"Soft-IoU F1: {metrics['soft_iou_f1']['mean']:.4f} +/- {metrics['soft_iou_f1']['std']:.4f}")

    def _save_summary(self, all_metrics: Dict):
        """Save summary results"""
        for name, metrics in all_metrics.items():
            if name != 'average':
                metrics['remove_stopwords'] = self.remove_stopwords

        if all_metrics:
            total_samples = sum(m.get('total', 0) for m in all_metrics.values())
            total_success = sum(m.get('success', 0) for m in all_metrics.values())

            all_metrics['average'] = {
                'total': total_samples,
                'success': total_success,
                'if_rate': float(np.mean([m.get('if_rate', 0) for m in all_metrics.values()])),
                'f1_m': {'mean': float(np.mean([m.get('f1_m', {}).get('mean', 0) for m in all_metrics.values()])), 'std': 0.0},
                'f1_iou': {'mean': float(np.mean([m.get('f1_iou', {}).get('mean', 0) for m in all_metrics.values()])), 'std': 0.0},
                'soft_iou_f1': {'mean': float(np.mean([m.get('soft_iou_f1', {}).get('mean', 0) for m in all_metrics.values()])), 'std': 0.0}
            }

        with open(self.output_dir / "evaluation_summary.json", 'w', encoding='utf-8') as f:
            json.dump(all_metrics, f, ensure_ascii=False, indent=2)

        csv_path = self.output_dir / "evaluation_summary.csv"
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            datasets = [k for k in all_metrics.keys() if k != 'average']
            header = ['Metric'] + datasets + ['average']
            writer.writerow(header)

            writer.writerow(['Total Samples'] + [all_metrics[d].get('total', 0) for d in datasets] + [all_metrics.get('average', {}).get('total', 0)])
            writer.writerow(['Successful Samples'] + [all_metrics[d].get('success', 0) for d in datasets] + [all_metrics.get('average', {}).get('success', 0)])
            writer.writerow(['IF'] + [f"{all_metrics[d].get('if_rate', 0):.4f}" for d in datasets] + [f"{all_metrics.get('average', {}).get('if_rate', 0):.4f}"])
            writer.writerow(['F1-M'] + [f"{all_metrics[d].get('f1_m', {}).get('mean', 0):.4f}" for d in datasets] + [f"{all_metrics.get('average', {}).get('f1_m', {}).get('mean', 0):.4f}"])
            writer.writerow(['F1-IoU'] + [f"{all_metrics[d].get('f1_iou', {}).get('mean', 0):.4f}" for d in datasets] + [f"{all_metrics.get('average', {}).get('f1_iou', {}).get('mean', 0):.4f}"])
            writer.writerow(['Soft-IoU F1'] + [f"{all_metrics[d].get('soft_iou_f1', {}).get('mean', 0):.4f}" for d in datasets] + [f"{all_metrics.get('average', {}).get('soft_iou_f1', {}).get('mean', 0):.4f}"])

        print(f"\n{'='*70}\nEVALUATION REPORT\n{'='*70}")
        print(f"Model: {self.model_name}")
        print(f"Output: {self.output_dir}")

        if 'average' in all_metrics:
            avg = all_metrics['average']
            print(f"\n--- Detection Metrics ---")
            print(f"{'IF (Success Rate)':<20}: {avg['if_rate']:.4f}")
            print(f"{'F1-M':<20}: {avg['f1_m']['mean']:.4f}")
            print(f"{'F1-IoU':<20}: {avg['f1_iou']['mean']:.4f}")
            print(f"{'Soft-IoU F1':<20}: {avg['soft_iou_f1']['mean']:.4f}")

        print(f"\nResults saved to {self.output_dir}")

        self._append_to_evaluate_csv(all_metrics)

    def _append_to_evaluate_csv(self, all_metrics: Dict):
        """Append evaluation results as a row to the global evaluate.csv"""
        csv_path = Path("evaluate.csv")
        mhalo_subsets = ["RLHF-V", "M-HalDetect", "Geo170K", "MathV360K"]

        row = {
            'Group': '',
            'Model': self.model_name,
        }

        for subset in mhalo_subsets:
            m = all_metrics.get(subset, {})
            prefix = f"{subset}_"
            f1_m = m.get('f1_m', {}).get('mean', '')
            f1_iou = m.get('f1_iou', {}).get('mean', '')
            if_rate = m.get('if_rate', '')
            row[prefix + 'F1_M'] = f"{f1_m * 100:.2f}" if isinstance(f1_m, float) else ''
            row[prefix + 'F1_IoU'] = f"{f1_iou * 100:.2f}" if isinstance(f1_iou, float) else ''
            row[prefix + 'IF'] = f"{if_rate * 100:.1f}" if isinstance(if_rate, float) else ''

        avg = all_metrics.get('average', {})
        avg_f1_m = avg.get('f1_m', {}).get('mean', '')
        avg_f1_iou = avg.get('f1_iou', {}).get('mean', '')
        avg_if = avg.get('if_rate', '')
        row['Avg_F1_M'] = f"{avg_f1_m * 100:.2f}" if isinstance(avg_f1_m, float) else ''
        row['Avg_F1_IoU'] = f"{avg_f1_iou * 100:.2f}" if isinstance(avg_f1_iou, float) else ''
        row['Avg_IF'] = f"{avg_if * 100:.1f}" if isinstance(avg_if, float) else ''
        row['Note'] = ''

        headers = [
            'Group', 'Model',
            'RLHF-V_F1_M', 'RLHF-V_F1_IoU', 'RLHF-V_IF',
            'M-HalDetect_F1_M', 'M-HalDetect_F1_IoU', 'M-HalDetect_IF',
            'Geo170K_F1_M', 'Geo170K_F1_IoU', 'Geo170K_IF',
            'MathV360K_F1_M', 'MathV360K_F1_IoU', 'MathV360K_IF',
            'Avg_F1_M', 'Avg_F1_IoU', 'Avg_IF',
            'Note',
        ]

        file_exists = csv_path.exists()
        with open(csv_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

        print(f"Results appended to {csv_path}")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="MHALO Evaluation V2")

    parser.add_argument('--model', type=str, required=True, help='Model path (local/vllm) or model name (api)')
    parser.add_argument('--model-type', type=str, default='local', choices=['local', 'vllm', 'api'],
                        help='Model type: local (HuggingFace), vllm (vLLM server), api (Gemini)')
    parser.add_argument('--vllm-url', type=str, default=None, help='vLLM server URL (e.g., http://localhost:8000/v1)')

    parser.add_argument('--dataset', type=str, default='all', choices=['all'] + list(DATASET_CONFIGS.keys()),
                        help='Dataset to evaluate')
    parser.add_argument('--sample-limit', type=int, default=None, help='Limit samples per dataset')

    parser.add_argument('--eval-dir', type=str, default='./data/mhalo_data',
                        help='Directory containing evaluation data')
    parser.add_argument('--output-dir', type=str, default='./data/evaluation_results',
                        help='Output directory')
    parser.add_argument('--image-base-dir', type=str, default='./data/mhalo_images',
                        help='Base directory for images')

    parser.add_argument('--prompt-method', type=str, default='vanilla',
                        choices=['vanilla', 'Criteria', '2-shot', 'Analyze-then-judge'],
                        help='Prompt method')

    parser.add_argument('--remove-stopwords', action='store_true', help='Remove stopwords when calculating metrics')
    parser.add_argument('--hallucination-ratio', type=float, default=1.0, help='Ratio of hallucination samples')

    parser.add_argument('--num-processes', type=int, default=4, help='Number of processes')
    parser.add_argument('--threads-per-process', type=int, default=96, help='Threads per process')

    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = Path(args.model).name

    suffix = f"_{args.prompt_method}"
    if args.remove_stopwords:
        suffix += "_nostop"

    output_dir = Path(args.output_dir) / model_name / f"MHALO_T{timestamp}{suffix}"

    print(f"Model: {args.model}")
    print(f"Model Type: {args.model_type}")
    print(f"Dataset: {args.dataset}")
    print(f"Prompt Method: {args.prompt_method}")
    print(f"Remove Stopwords: {args.remove_stopwords}")
    print(f"Parallel: {args.num_processes} processes x {args.threads_per_process} threads")
    print(f"Output: {output_dir}")

    evaluator = MHALOEvaluator(
        model_path=args.model,
        eval_dir=args.eval_dir,
        output_dir=str(output_dir),
        image_base_dir=args.image_base_dir,
        prompt_method=args.prompt_method,
        remove_stopwords=args.remove_stopwords,
        model_type=args.model_type,
        vllm_url=args.vllm_url,
        num_processes=args.num_processes,
        threads_per_process=args.threads_per_process,
        hallucination_ratio=args.hallucination_ratio,
    )

    if args.dataset == 'all':
        evaluator.evaluate_all(sample_limit=args.sample_limit)
    else:
        results = evaluator.evaluate_dataset(args.dataset, args.sample_limit)
        metrics = evaluator.aggregate_dataset_metrics(results)
        evaluator._save_summary({args.dataset: metrics})


if __name__ == "__main__":
    main()
