#!/usr/bin/env python3
"""
Sample Augmentation V2 - Hallucination processing module

Based on model_answer results, apply different hallucination processing strategies:
- is_correct=True: Inject hallucinations into correct answers
- is_correct=False: Annotate hallucinations in incorrect answers

Uses ParallelProcessor for multi-threaded parallel processing
"""

import json
import re
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import pandas as pd

from halluscope.utils.data_format import save_dataframe, load_dataframe
from halluscope.utils.clients import ModelClient
from halluscope.utils.logger import StageLogger
from halluscope.utils.parallel_executor import ParallelProcessor
from halluscope.utils.utils import get_image_path
from halluscope.prompts.injection_prompts import HALLUCINATION_TYPES, INJECTION_PROMPT, ANNOTATION_PROMPT
from halluscope.data_generation.tag_normalizer import TagNormalizer


# ============================================================================
# Configuration
# ============================================================================

PERCEPTION_TYPES = [
    'Object', 'OCR', 'Numerical_Attribute', 'Color_Attribute',
    'Shape_Attribute', 'Spatial_Attribute'
]

REASONING_TYPES = [
    'Logical_Errors', 'Calculation_Errors', 'Knowledge_Errors',
    'Query_Misunderstanding', 'Numerical_Relations', 'Spatial_Relations'
]

PERCEPTION_DATASETS = ['COCO2014', 'RealWorldQA', 'OCRBench']
REASONING_DATASETS = ['MMStar', 'MMBench', 'MathVista', 'Geo170K']


# ============================================================================
# Helper functions
# ============================================================================

def get_dataset_category(source: str) -> str:
    source_upper = source.upper()
    for ds in PERCEPTION_DATASETS:
        if ds.upper() in source_upper:
            return 'perception'
    for ds in REASONING_DATASETS:
        if ds.upper() in source_upper:
            return 'reasoning'
    return 'mixed'


def get_hallucination_types(category: str) -> Tuple[List[str], List[str]]:
    if category == 'perception':
        return PERCEPTION_TYPES, REASONING_TYPES
    elif category == 'reasoning':
        return REASONING_TYPES, PERCEPTION_TYPES
    else:
        return PERCEPTION_TYPES + REASONING_TYPES, []


def extract_hallucinated_answer(response: str) -> Tuple[str, List[str]]:
    hallucinated_answer = response.strip()
    type_pattern = r'<hallucination\s+type="([^"]+)">'
    types = list(set(re.findall(type_pattern, hallucinated_answer, re.IGNORECASE)))
    return hallucinated_answer, types


# ============================================================================
# ParallelProcessor pattern
# ============================================================================

class HallucinationAugmentProcessor(ParallelProcessor[Dict, Dict]):

    def setup(self):
        model_name = self.config.get('model_name', 'gemini-3-pro')
        self.llm_client = ModelClient(model_type="api", model_name=model_name)
        self.base_path = Path(self.config.get('base_data_path', ''))
        self.tag_normalizer = TagNormalizer()

    def process_one(self, sample: Dict) -> Dict:
        if isinstance(sample.get('metadata'), str):
            try:
                sample['metadata'] = json.loads(sample['metadata'])
            except (json.JSONDecodeError, ValueError):
                sample['metadata'] = {}

        if sample.get('model_answer') is None or sample.get('model_answer') == "":
            return {**sample, 'processing_mode': None, 'hallucinated_answer': None, 'hallucination_types': []}

        img_path = get_image_path(sample, self.base_path)
        if not img_path or not img_path.exists():
            return {**sample, 'processing_mode': 'failed', 'hallucinated_answer': None,
                    'hallucination_types': [], 'error': 'Image not found'}

        is_correct = sample.get('is_correct')
        source = sample.get('source', '')
        category = get_dataset_category(source)
        primary_types, secondary_types = get_hallucination_types(category)

        if is_correct:
            prompt = INJECTION_PROMPT.format(
                hallucination_types=HALLUCINATION_TYPES,
                dataset_category=category,
                primary_types=', '.join(primary_types),
                secondary_types=', '.join(secondary_types) if secondary_types else 'None',
                question=sample.get('question', ''),
                ground_truth=sample.get('original_answer', ''),
                model_answer=sample.get('model_answer', '')
            )
            processing_mode = 'injection'
        else:
            prompt = ANNOTATION_PROMPT.format(
                hallucination_types=HALLUCINATION_TYPES,
                dataset_category=category,
                primary_types=', '.join(primary_types),
                question=sample.get('question', ''),
                ground_truth=sample.get('original_answer', ''),
                model_answer=sample.get('model_answer', '')
            )
            processing_mode = 'annotation'

        max_retries = 3

        for attempt in range(max_retries):
            response = self.llm_client.generate(image_path=str(img_path), prompt=prompt)
            hallucinated_answer, types = extract_hallucinated_answer(response)

            temp_sample = {
                **sample,
                'processing_mode': processing_mode,
                'dataset_category': category,
                'hallucination_types': types,
                'hallucinated_answer': hallucinated_answer,
            }

            normalized_sample, norm_result = self.tag_normalizer.normalize_sample(temp_sample)

            if norm_result.removed_count == 0:
                if 'metadata' not in normalized_sample:
                    normalized_sample['metadata'] = {}

                normalized_sample['metadata']['normalization'] = {
                    'mapped_count': norm_result.mapped_count,
                    'unchanged_count': norm_result.unchanged_count,
                    'original_types': norm_result.original_types,
                    'normalized_types': norm_result.normalized_types,
                    'retry_count': attempt,
                }
                return normalized_sample

            if attempt == max_retries - 1:
                return {
                    **sample,
                    'processing_mode': 'failed',
                    'hallucinated_answer': None,
                    'hallucination_types': [],
                    'error': f'Invalid tag types after {max_retries} retries: {norm_result.removed_count} tags cannot be mapped',
                    'normalization_details': {
                        'removed_types': norm_result.original_types,
                        'removed_count': norm_result.removed_count,
                        'retry_count': max_retries,
                    }
                }

        return {**sample, 'processing_mode': 'failed', 'error': 'Unexpected error in retry loop'}


class HallucinationProcessor:

    def __init__(self, input_path: str = None, output_dir: str = None, base_data_path: str = None,
                 num_processes: int = 4, threads_per_process: int = 96, config: Optional[Dict] = None,
                 model_name: str = "gemini-3-pro"):
        self.input_path = Path(input_path) if input_path else None
        self.output_dir = Path(output_dir) if output_dir else None
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        self.base_data_path = Path(base_data_path) if base_data_path else None

        self.processor = HallucinationAugmentProcessor(
            num_processes=num_processes,
            threads_per_process=threads_per_process,
            show_progress=True,
            base_data_path=str(base_data_path) if base_data_path else None,
            model_name=model_name
        )

        log_dir = self.output_dir.parent / "logs" if self.output_dir else Path("./logs")
        self.logger = StageLogger(stage_name="step3_augmentation", log_dir=str(log_dir), enable_statistics=True,
                                  file_logging=config.get("file_logging", True) if config else True)
        self.config = {"max_samples": None, "save_intermediate": True}
        if config:
            self.config.update(config)

        self.statistics = {
            "total_samples": 0, "correct_samples": 0, "incorrect_samples": 0,
            "injection_success": 0, "injection_failed": 0,
            "annotation_success": 0, "annotation_failed": 0,
            "by_category": {
                "perception": {"total": 0, "injection": 0, "annotation": 0},
                "reasoning": {"total": 0, "injection": 0, "annotation": 0},
                "mixed": {"total": 0, "injection": 0, "annotation": 0},
            },
            "hallucination_types": {}, "processing_time": 0,
            "normalization": {
                "total_normalized": 0,
                "samples_with_invalid_tags": 0,
                "total_tags_mapped": 0,
                "total_tags_unchanged": 0,
                "total_tags_removed": 0,
                "retry_count": 0,
                "retry_once": 0,
                "retry_twice": 0,
                "retry_three_times": 0
            }
        }

    def load_data(self) -> pd.DataFrame:
        df = load_dataframe(str(self.input_path))
        if self.config["max_samples"]:
            df = df.sample(n=min(self.config["max_samples"], len(df)), random_state=42).reset_index(drop=True)
        self.statistics["total_samples"] = len(df)
        self.logger.logger.info(f"Loaded {len(df)} samples from {self.input_path}")
        return df

    def process(self, input_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        self.logger.start()
        start_time = datetime.now()
        if input_df is not None:
            df = input_df
            self.statistics["total_samples"] = len(df)
        else:
            df = self.load_data()
        samples = df.to_dict('records')

        raw_results = self.processor(samples)
        results = self.processor.get_successful_data(raw_results)

        for r in results:
            mode = r.get('processing_mode')
            category = r.get('dataset_category', 'mixed')
            types = r.get('hallucination_types', [])
            metadata = r.get('metadata', {})
            norm_info = metadata.get('normalization', {})

            if norm_info:
                self.statistics["normalization"]["total_normalized"] += 1
                self.statistics["normalization"]["total_tags_mapped"] += norm_info.get('mapped_count', 0)
                self.statistics["normalization"]["total_tags_unchanged"] += norm_info.get('unchanged_count', 0)

                retry_count = norm_info.get('retry_count', 0)
                if retry_count > 0:
                    self.statistics["normalization"]["retry_count"] += retry_count
                    if retry_count == 1:
                        self.statistics["normalization"]["retry_once"] += 1
                    elif retry_count == 2:
                        self.statistics["normalization"]["retry_twice"] += 1
                    elif retry_count >= 3:
                        self.statistics["normalization"]["retry_three_times"] += 1

            if mode == 'failed' and 'Invalid tag types' in r.get('error', ''):
                self.statistics["normalization"]["samples_with_invalid_tags"] += 1
                norm_details = r.get('normalization_details', {})
                self.statistics["normalization"]["total_tags_removed"] += norm_details.get('removed_count', 0)
                continue

            if category in self.statistics["by_category"]:
                self.statistics["by_category"][category]["total"] += 1

            if mode == 'injection':
                self.statistics["correct_samples"] += 1
                if types:
                    self.statistics["injection_success"] += 1
                    self.statistics["by_category"][category]["injection"] += 1
                else:
                    self.statistics["injection_failed"] += 1
            elif mode == 'annotation':
                self.statistics["incorrect_samples"] += 1
                if types:
                    self.statistics["annotation_success"] += 1
                    self.statistics["by_category"][category]["annotation"] += 1
                else:
                    self.statistics["annotation_failed"] += 1

            for t in types:
                self.statistics["hallucination_types"][t] = self.statistics["hallucination_types"].get(t, 0) + 1

        self.statistics["processing_time"] = (datetime.now() - start_time).total_seconds()
        valid_results = [r for r in results if r.get('processing_mode') not in [None, 'failed']]
        result_df = pd.DataFrame(valid_results)

        self.print_statistics()
        self.logger.end()
        return result_df

    def save_results(self, df: pd.DataFrame):
        save_dataframe(df=df,
                       output_dir=str(self.output_dir),
                       base_name="step3_augmentation",
                       save_parquet=True, save_json=True
                       )

        with open(self.output_dir / "step3_statistics.json", 'w', encoding='utf-8') as f:
            json.dump(self.statistics, f, ensure_ascii=False, indent=2)

    def print_statistics(self):
        s = self.statistics
        self.logger.logger.info(f"Total: {s['total_samples']} | Injection: {s['injection_success']} | Annotation: {s['annotation_success']}")

        norm = s['normalization']
        if norm['total_normalized'] > 0:
            self.logger.logger.info(f"\nTag Normalization Statistics:")
            self.logger.logger.info(f"  Normalized samples: {norm['total_normalized']}")
            self.logger.logger.info(f"  Samples with invalid tags (discarded): {norm['samples_with_invalid_tags']}")
            self.logger.logger.info(f"  Tags mapped: {norm['total_tags_mapped']}")
            self.logger.logger.info(f"  Tags unchanged: {norm['total_tags_unchanged']}")
            self.logger.logger.info(f"  Tags removed: {norm['total_tags_removed']}")

            total_retries = norm['retry_once'] + norm['retry_twice'] + norm['retry_three_times']
            if total_retries > 0:
                self.logger.logger.info(f"\nRetry Statistics:")
                self.logger.logger.info(f"  Samples requiring retry: {total_retries}")
                self.logger.logger.info(f"  Retry once: {norm['retry_once']}")
                self.logger.logger.info(f"  Retry twice: {norm['retry_twice']}")
                self.logger.logger.info(f"  Retry three times: {norm['retry_three_times']}")
                self.logger.logger.info(f"  Total retry attempts: {norm['retry_count']}")


def main():
    parser = argparse.ArgumentParser(description="Step 3: Hallucination Injection & Annotation")
    parser.add_argument("--input_path", type=str, default="./data/pipeline_output/step2_model_answer/step2_model_answer.parquet")
    parser.add_argument("--output_dir", type=str, default="./data/pipeline_output/step3_augmentation/")
    parser.add_argument("--base_data_path", type=str, default="./data/processed")
    parser.add_argument("--num_processes", type=int, default=4)
    parser.add_argument("--threads_per_process", type=int, default=96)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--model_name", type=str, default="gemini-3-pro")
    args = parser.parse_args()

    processor = HallucinationProcessor(
        input_path=args.input_path,
        output_dir=args.output_dir,
        base_data_path=args.base_data_path,
        num_processes=args.num_processes,
        threads_per_process=args.threads_per_process,
        config={"max_samples": args.max_samples},
        model_name=args.model_name
    )

    df = processor.process()
    processor.save_results(df)


if __name__ == "__main__":
    main()
