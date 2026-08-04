#!/usr/bin/env python3
"""
Hallucination Classification - Hallucination tag classification module

Uses ParallelProcessor for multi-threaded parallel processing
"""

import json
import re
import argparse
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
from collections import defaultdict
import pandas as pd

from halluscope.utils.clients import ModelClient
from halluscope.utils.logger import StageLogger
from halluscope.utils.parallel_executor import ParallelProcessor
from halluscope.prompts.injection_prompts import HALLUCINATION_TYPES


VALID_HALLUCINATION_TYPES = [
    'Object', 'OCR', 'Numerical_Attribute', 'Color_Attribute',
    'Shape_Attribute', 'Spatial_Attribute', 'Numerical_Relation',
    'Spatial_Relation', 'Logical_Error',
    'Calculation_Error', 'Knowledge_Error', 'Query_Misunderstanding'
]

CLASSIFICATION_PROMPT = """You are an expert at fine-grained hallucination classification.

## Hallucination Types:
{taxonomy}

## Input:
- **Question**: {question}
- **Output with Hallucinations**: {output_text}

## Task:
Find ALL `<hallucination>` tags and classify each into fine-grained types.
Update each tag: `<hallucination type="TYPE">content</hallucination>`

Return the COMPLETE modified output text with updated tags.
"""


def extract_classified_output(response: str, original_output: str) -> str:
    code_match = re.search(r'```(?:text|json|html)?\s*(.*?)\s*```', response, re.DOTALL)
    if code_match:
        return code_match.group(1).strip()
    if '<hallucination' in response:
        return response.strip()
    return original_output


def count_hallucinations_by_type(text: str) -> Dict[str, int]:
    type_counts = defaultdict(int)
    pattern = r'<hallucination\s+type="([^"]+)"'
    for match in re.findall(pattern, text):
        type_counts[match] += 1
    return dict(type_counts)


class ClassificationProcessor(ParallelProcessor[Dict, Dict]):

    def setup(self):
        self.llm_client = ModelClient(model_type="api", model_name="gemini-3-pro")
        self.raw_client = self.llm_client.client
        self.input_dir = self.config.get('input_dir', '.')

    def process_one(self, sample: Dict) -> Dict:
        question = sample.get('input', '')
        output_text = sample.get('output', '')
        image_path = sample.get('images', [None])[0]

        if '<hallucination>' not in output_text:
            return {**sample, 'classified_output': output_text, 'hallucination_types': {},
                    'classification_success': True}

        prompt = CLASSIFICATION_PROMPT.format(
            taxonomy=HALLUCINATION_TYPES,
            question=question,
            output_text=output_text
        )

        if not image_path:
            raise ValueError("Image path is missing")

        abs_image_path = str(Path(self.input_dir) / Path(image_path))
        response = self.raw_client.generate_response_image(image_path=abs_image_path, prompt=prompt)
        classified_output = extract_classified_output(response, output_text)
        type_counts = count_hallucinations_by_type(classified_output)

        return {**sample, 'classified_output': classified_output, 'hallucination_types': type_counts,
                'classification_success': True}


class HallucinationClassifier:

    def __init__(self, input_path: str, output_dir: str, num_processes: int = 4,
                 threads_per_process: int = 96, config: Optional[Dict] = None):
        self.input_path = Path(input_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.processor = ClassificationProcessor(
            num_processes=num_processes,
            threads_per_process=threads_per_process,
            show_progress=True,
            input_dir=str(self.input_path.parent)
        )

        log_dir = self.output_dir.parent / "logs"
        self.logger = StageLogger(stage_name="hallucination_classification", log_dir=str(log_dir), enable_statistics=True)
        self.config = {"max_samples": None}
        if config:
            self.config.update(config)

        self.statistics = {"total_samples": 0, "samples_with_hallucinations": 0,
                           "classified_samples": 0, "failed_classifications": 0,
                           "type_distribution": defaultdict(int), "processing_time": 0}

    def load_data(self) -> List[Dict]:
        with open(self.input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.statistics["total_samples"] = len(data)

        if self.config["max_samples"]:
            import random
            data = random.sample(data, min(self.config["max_samples"], len(data)))

        for sample in data:
            if '<hallucination' in sample.get('output', ''):
                self.statistics["samples_with_hallucinations"] += 1
        return data

    def classify(self) -> pd.DataFrame:
        self.logger.start()
        start_time = datetime.now()
        samples = self.load_data()

        if not samples:
            return pd.DataFrame()

        raw_results = self.processor(samples)
        results = self.processor.get_successful_data(raw_results)

        for r in results:
            if r.get('classification_success'):
                self.statistics["classified_samples"] += 1
                for h_type, count in r.get('hallucination_types', {}).items():
                    self.statistics["type_distribution"][h_type] += count
            else:
                self.statistics["failed_classifications"] += 1

        self.statistics["processing_time"] = (datetime.now() - start_time).total_seconds()
        result_df = pd.DataFrame(results)
        self.save_results(result_df)
        self.logger.end()
        return result_df

    def save_results(self, df: pd.DataFrame):
        df_copy = df.copy()
        if 'hallucination_types' in df_copy.columns:
            df_copy['hallucination_types'] = df_copy['hallucination_types'].apply(json.dumps)
        df_copy.to_parquet(self.output_dir / "classified_samples.parquet", index=False)
        df.to_json(self.output_dir / "classified_samples.json", orient='records', force_ascii=False, indent=2)

        train_output = [{'instruction': row.get('instruction', ''), 'input': row.get('input', ''),
                         'output': row.get('classified_output', row.get('output', '')),
                         'system': row.get('system', ''), 'history': row.get('history', []),
                         'images': row.get('images', [])} for _, row in df.iterrows()]
        with open(self.output_dir / "train_classified.json", 'w', encoding='utf-8') as f:
            json.dump(train_output, f, ensure_ascii=False, indent=2)

        stats_dict = dict(self.statistics)
        stats_dict["type_distribution"] = dict(stats_dict["type_distribution"])
        with open(self.output_dir / "classification_statistics.json", 'w', encoding='utf-8') as f:
            json.dump(stats_dict, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Hallucination tag classification module")
    parser.add_argument("--input_path", type=str, default="./output/SFT/MHALO_sft_data/train.json")
    parser.add_argument("--output_dir", type=str, default="./output/MHALO_sft_data/classification_results")
    parser.add_argument("--num_processes", type=int, default=4)
    parser.add_argument("--threads_per_process", type=int, default=96)
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    classifier = HallucinationClassifier(
        input_path=args.input_path, output_dir=args.output_dir,
        num_processes=args.num_processes, threads_per_process=args.threads_per_process,
        config={"max_samples": args.max_samples}
    )
    classifier.classify()


if __name__ == "__main__":
    main()
