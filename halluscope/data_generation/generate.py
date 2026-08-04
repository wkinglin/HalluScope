#!/usr/bin/env python3
"""
Data processing and sample generation script

Features:
1. Load multiple datasets (supports all DataSample format datasets)
2. Collect data statistics (dataset distribution, question types, languages, etc.)
3. Apply quality filtering (length, duplicates, invalid MCQ, etc.)
4. MCQ to Open-ending format conversion
5. Generate processing report and output data

Supported datasets:
- MMStar, MMBench, MathVista, OCRBench, RealWorldQA
- COCO2014, MathV360K, Geo170K, ScienceQA
"""

import os
import sys
import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from collections import Counter, defaultdict
import re
import hashlib
from datetime import datetime
import warnings
import argparse
import random

warnings.filterwarnings('ignore')

from halluscope.utils.data_format import DataSample, save_dataframe, load_dataframe
from halluscope.utils.logger import StageLogger

class DatasetProcessor:

    DEFAULT_DATASETS = ["MMStar", "MMBench", "MathVista", "OCRBench", "RealWorldQA", "COCO2014", "Geo170K"]

    def __init__(self, data_dir: str, output_dir: str, datasets: Optional[List[str]] = None, config: Optional[Dict] = None):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        log_dir = self.output_dir.parent / "logs"
        self.logger = StageLogger(
            stage_name="step1_generate",
            log_dir=str(log_dir),
            enable_statistics=True,
            file_logging=config.get("file_logging", True) if config else True
        )

        self.config = {
            "filter": {
                "min_question_length": 1,
                "max_question_length": 2000,
                "min_answer_length": 1,
                "max_answer_length": 3000,
                "max_perplexity": 100,
                "max_special_char_ratio": 0.1,
                "duplicate_threshold": 0.9,
                "min_num_choices": 2,
                "max_num_choices": 10,
            },
            "conversion": {
                "enable_mcq_conversion": True,
                "convert_mcq_ratio": 1.0
            }
        }

        if config:
            self.config.update(config)

        self.datasets = datasets if datasets is not None else self.DEFAULT_DATASETS

        self.statistics = {
            "total_samples": 0,
            "datasets": {},
            "hallucination_types": {},
            "question_types": {},
            "languages": {},
            "filtering": {
                "original_count": 0,
                "filtered_count": 0,
                "filter_rate": 0.0,
                "filters": {}
            },
            "conversion": {
                "mcq_converted": 0,
                "conversion_rate": 0.0,
                "templates_used": {}
            }
        }

        self.conversion_log = []

        self.language_templates = {
            "en": {
                "simple": "The answer is {answer}.",
                "with_subject": "The {subject} is {answer}.",
                "number": "There are {answer}.",
                "what_color": "It is {answer}.",
            },
            "zh": {
                "simple": "答案是{answer}。",
                "with_subject": "{subject}是{answer}。",
            }
        }

    def load_datasets(self) -> pd.DataFrame:
        self.logger.logger.info("=" * 60)
        self.logger.logger.info("Step 1: Load datasets")
        self.logger.logger.info("=" * 60)

        all_data = []

        for dataset_name in self.datasets:
            dataset_path = self.data_dir / dataset_name / f"{dataset_name.lower()}_unified.parquet"

            if not dataset_path.exists():
                error_msg = f"Dataset file not found: {dataset_path}"
                self.logger.logger.error(error_msg)
                raise FileNotFoundError(error_msg)

            self.logger.logger.info(f"Loading {dataset_name}...")
            df = pd.read_parquet(dataset_path)
            self.logger.logger.info(f"  Loaded {len(df)} samples")

            df['dataset'] = dataset_name

            if dataset_name == 'COCO2014':
                df = df.loc[random.sample(df.index.tolist(), 10000)]

            all_data.append(df)

            self.statistics["datasets"][dataset_name] = len(df)

        if not all_data:
            error_msg = "No datasets found!"
            self.logger.logger.error(error_msg)
            raise ValueError(error_msg)

        combined_df = pd.concat(all_data, ignore_index=True)
        self.statistics["total_samples"] = len(combined_df)
        self.statistics["filtering"]["original_count"] = len(combined_df)

        self.logger.logger.info(f"Total loaded {len(combined_df)} samples")

        return combined_df

    def filter_by_test_cases(self, df: pd.DataFrame):
        original_count = len(df)
        old_df = df.copy()

        mask = ~((df['source'].isin(['MathVista', 'MMBench'])) & (df['split'] == 'test'))
        df = df[mask]

        filtered_df = old_df[~old_df.index.isin(df.index)]
        filtered_count = original_count - len(df)
        self.statistics["filtering"]["filters"]["test_cases"] = filtered_count

        self.logger.logger.info(f"  Test cases filter: removed {filtered_count} samples")

        return df, filtered_df

    def filter_by_length(self, df: pd.DataFrame):
        config = self.config["filter"]
        original_count = len(df)
        old_df = df.copy()

        df = df[df['question'].str.len() >= config["min_question_length"]]
        df = df[df['question'].str.len() <= config["max_question_length"]]

        df = df[df['answer'].str.len() >= config["min_answer_length"]]
        df = df[df['answer'].str.len() <= config["max_answer_length"]]


        filtered_df = old_df[~old_df.index.isin(df.index)]
        filtered_count = original_count - len(df)
        self.statistics["filtering"]["filters"]["length"] = filtered_count

        self.logger.logger.info(f"  Length filter: removed {filtered_count} samples")

        return df, filtered_df

    def filter_by_special_chars(self, df: pd.DataFrame):
        config = self.config["filter"]
        original_count = len(df)
        old_df = df.copy()

        def calc_special_char_ratio(text):
            if not text or not isinstance(text, str):
                return 0
            special_chars = re.findall(r'[^a-zA-Z0-9\u4e00-\u9fff\s\.\,\?\!\:\;\-\(\)]', text)
            return len(special_chars) / len(text) if len(text) > 0 else 0

        special_char_ratios = df['question'].apply(calc_special_char_ratio)
        df = df[special_char_ratios <= config["max_special_char_ratio"]]

        filtered_df = old_df[~old_df.index.isin(df.index)]
        filtered_count = original_count - len(df)
        self.statistics["filtering"]["filters"]["special_chars"] = filtered_count

        self.logger.logger.info(f"  Special chars filter: removed {filtered_count} samples")

        return df, filtered_df

    def filter_duplicates(self, df: pd.DataFrame):
        original_count = len(df)
        old_df = df.copy()

        def make_dedup_key(row):
            question = str(row['question']) if pd.notna(row['question']) else ""
            answer = str(row['answer']) if pd.notna(row['answer']) else ""

            choices = row.get('choices')
            if choices is None or (isinstance(choices, float) and pd.isna(choices)):
                choices_str = ""
            elif isinstance(choices, list):
                choices_str = "|".join(str(c) for c in choices)
            else:
                choices_str = str(choices)

            return f"{question}||{choices_str}||{answer}"

        df['_dedup_key'] = df.apply(make_dedup_key, axis=1)

        df = df.drop_duplicates(subset=['_dedup_key'], keep='first')

        df = df.drop(columns=['_dedup_key'])

        filtered_df = old_df[~old_df.index.isin(df.index)]

        filtered_count = original_count - len(df)
        self.statistics["filtering"]["filters"]["duplicates"] = filtered_count

        self.logger.logger.info(f"  Duplicates filter: removed {filtered_count} samples (based on question+choices+answer)")

        return df, filtered_df

    def filter_invalid_mcq(self, df: pd.DataFrame):
        config = self.config["filter"]
        original_count = len(df)
        old_df = df.copy()

        def is_valid_mcq(row):
            if row['question_type'] != 'MCQ':
                return True

            choices = row.get('choices')

            if choices is None or (isinstance(choices, float) and pd.isna(choices)):
                return False

            if len(choices) == 0:
                return False

            if len(choices) < config["min_num_choices"] or len(choices) > config["max_num_choices"]:
                return False

            return True

        df = df[df.apply(is_valid_mcq, axis=1)]

        filtered_df = old_df[~old_df.index.isin(df.index)]
        filtered_count = original_count - len(df)
        self.statistics["filtering"]["filters"]["invalid_mcq"] = filtered_count

        self.logger.logger.info(f"  Invalid MCQ filter: removed {filtered_count} samples")

        return df, filtered_df

    def apply_filters(self, df: pd.DataFrame, save_filtered_data = False) -> pd.DataFrame:
        self.logger.logger.info("")
        self.logger.logger.info("=" * 60)
        self.logger.logger.info("Step 2: Apply data filters")
        self.logger.logger.info("=" * 60)

        original_count = len(df)

        df, filtered_test_cases = self.filter_by_test_cases(df)
        df, filtered_df_length = self.filter_by_length(df)
        # df, filtered_df_special_chars = self.filter_by_special_chars(df)
        df, filtered_df_duplicates = self.filter_duplicates(df)
        df, filtered_df_invalid_mcq = self.filter_invalid_mcq(df)

        self.statistics["filtering"]["filtered_count"] = len(df)
        self.statistics["filtering"]["filter_rate"] = (original_count - len(df)) / original_count

        self.logger.logger.info(f"Filtering done: {original_count} -> {len(df)} ({self.statistics['filtering']['filter_rate']*100:.2f}% filtered)")

        if save_filtered_data:
            if filtered_df_length is not None and len(filtered_df_length) > 0:
                output_path = self.output_dir / "filtered_df_length.json"
                filtered_df_length.to_json(output_path, orient="records", force_ascii=False, lines=False)
                self.logger.logger.info(f"  Saved length-filtered data: {output_path} ({len(filtered_df_length)} samples)")

            if filtered_df_duplicates is not None and len(filtered_df_duplicates) > 0:
                output_path = self.output_dir / "filtered_df_duplicates.json"
                filtered_df_duplicates.to_json(output_path, orient="records", force_ascii=False, lines=False)
                self.logger.logger.info(f"  Saved duplicate-filtered data: {output_path} ({len(filtered_df_duplicates)} samples)")

            if filtered_df_invalid_mcq is not None and len(filtered_df_invalid_mcq) > 0:
                output_path = self.output_dir / "filtered_df_invalid_mcq.json"
                filtered_df_invalid_mcq.to_json(output_path, orient="records", force_ascii=False, lines=False)
                self.logger.logger.info(f"  Saved invalid-MCQ-filtered data: {output_path} ({len(filtered_df_invalid_mcq)} samples)")

        return df

    def detect_language(self, text: str) -> str:
        chinese_chars = re.findall(r'[\u4e00-\u9fff]', text)
        if len(chinese_chars) > 5:
            return "zh"
        return "en"

    def extract_subject_from_question(self, question: str) -> Optional[str]:
        patterns = [
            r"What (?:is |are )?(?:the )?([\w\s]+)\?",
            r"What color is (?:the )?([\w\s]+)\?",
            r"How many ([\w\s]+)",
            r"Which ([\w\s]+)",
        ]

        for pattern in patterns:
            match = re.search(pattern, question, re.IGNORECASE)
            if match:
                return match.group(1).strip()

        return None

    def get_answer_text_from_mcq(self, source: str, answer: str, choices: List[str]) -> str:
        if source == "MathVista":
            return answer

        answer_index = ord(answer.upper()) - ord('A')
        if 0 <= answer_index < len(choices):
            return choices[answer_index]
        return answer


    def convert_mcq_to_open_ending(self, row: pd.Series) -> Tuple[str, Dict]:
        question = row['question']
        answer = row['answer'].strip()
        choices = row['choices']
        source = row['source']
        language = self.detect_language(question)

        answer_text = self.get_answer_text_from_mcq(source, answer, choices)

        converted_answer = ""
        template_used = ""

        if language == "zh":
            converted_answer = f"答案是{answer_text}。"
            template_used = "zh_simple"
        else:
            converted_answer = f"The answer is {answer_text}."
            template_used = "en_simple"

        metadata = {
            "converted_from_mcq": True,
            "original_answer": answer,
            "original_choices": choices,
            "conversion_template": template_used
        }

        self.statistics["conversion"]["templates_used"][template_used] = \
            self.statistics["conversion"]["templates_used"].get(template_used, 0) + 1

        return converted_answer, metadata

    def convert_mcq_samples(self, df: pd.DataFrame) -> pd.DataFrame:
        self.logger.logger.info("")
        self.logger.logger.info("=" * 60)
        self.logger.logger.info("Step 3: MCQ to Open-ending conversion")
        self.logger.logger.info("=" * 60)

        if not self.config["conversion"]["enable_mcq_conversion"]:
            self.logger.logger.info("Conversion not enabled, skipping...")
            return df

        mcq_df = df[df['question_type'] == 'MCQ'].copy()
        non_mcq_df = df[df['question_type'] != 'MCQ'].copy()

        self.logger.logger.info(f"Found {len(mcq_df)} MCQ samples")

        convert_ratio = self.config["conversion"]["convert_mcq_ratio"]
        num_to_convert = int(len(mcq_df) * convert_ratio)

        if num_to_convert < len(mcq_df):
            mcq_to_convert = mcq_df.sample(n=num_to_convert, random_state=42)
            mcq_to_keep = mcq_df[~mcq_df.index.isin(mcq_to_convert.index)]
        else:
            mcq_to_convert = mcq_df
            mcq_to_keep = pd.DataFrame()

        self.logger.logger.info(f"Will convert {len(mcq_to_convert)} samples ({convert_ratio*100:.1f}%)")

        converted_samples = []
        for idx, row in mcq_to_convert.iterrows():
            try:
                new_answer, metadata = self.convert_mcq_to_open_ending(row)

                row_dict = row.to_dict()
                row_dict['answer'] = new_answer
                row_dict['question_type'] = 'open-ending'

                if 'metadata' in row_dict and isinstance(row_dict['metadata'], dict):
                    row_dict['metadata'].update(metadata)
                else:
                    row_dict['metadata'] = metadata

                converted_samples.append(row_dict)

                self.conversion_log.append({
                    "id": row_dict.get('id'),
                    "original_answer": row_dict['metadata']['original_answer'],
                    "converted_answer": new_answer,
                    "template": metadata['conversion_template']
                })

            except Exception as e:
                self.logger.logger.warning(f"Conversion failed (ID: {row.get('id')}): {e}")
                converted_samples.append(row.to_dict())

        converted_df = pd.DataFrame(converted_samples)
        final_df = pd.concat([non_mcq_df, converted_df, mcq_to_keep], ignore_index=True)

        self.statistics["conversion"]["mcq_converted"] = len(mcq_to_convert)
        self.statistics["conversion"]["conversion_rate"] = len(mcq_to_convert) / len(mcq_df) if len(mcq_df) > 0 else 0

        self.logger.logger.info(f"Conversion done: {len(mcq_to_convert)} MCQ -> Open-ending")
        self.logger.logger.info("Template usage:")
        for template, count in sorted(self.statistics["conversion"]["templates_used"].items(), key=lambda x: -x[1]):
            self.logger.logger.info(f"  {template:25s}: {count:6d}")

        return final_df

    def serialize_metadata(self, x):
        if pd.isna(x):
            return json.dumps({})
        if isinstance(x, dict):
            cleaned = {}
            for k, v in x.items():
                if isinstance(v, np.ndarray):
                    cleaned[k] = v.tolist()
                else:
                    cleaned[k] = v
            return json.dumps(cleaned, ensure_ascii=False)
        elif isinstance(x, list):
            return json.dumps(x, ensure_ascii=False)
        else:
            return str(x)

    def save_results(self, df: pd.DataFrame):
        self.logger.logger.info("")
        self.logger.logger.info("=" * 60)
        self.logger.logger.info("Step 4: Save results")
        self.logger.logger.info("=" * 60)

        final_dataset_counts = df['dataset'].value_counts().to_dict()
        self.statistics['final_dataset_counts'] = final_dataset_counts

        self.logger.logger.info("Final dataset counts:")
        total_samples = 0
        for dataset_name in sorted(final_dataset_counts.keys()):
            count = final_dataset_counts[dataset_name]
            original_count = self.statistics["datasets"].get(dataset_name, 0)
            retention_rate = (count / original_count * 100) if original_count > 0 else 0
            self.logger.logger.info(f"  {dataset_name:20s}: {count:6d} / {original_count:6d} ({retention_rate:5.1f}% retained)")
            total_samples += count

        self.logger.logger.info(f"  {'Total':20s}: {total_samples:6d}")

        save_dataframe(
            df=df,
            output_dir=str(self.output_dir),
            base_name="step1_dataset",
            save_parquet=True,
            save_json=True
        )

        stats_path = self.output_dir / "step1_statistics.json"
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(self.statistics, f, ensure_ascii=False, indent=2)
        self.logger.logger.info(f"Saved statistics: {stats_path}")

    def print_statistics(self):
        s = self.statistics
        self.logger.logger.info(f"\n{'='*50}\nSTATISTICS\n{'='*50}")
        self.logger.logger.info(f"Total: {s['total_samples']} | Filtered: {s['filtering']['filtered_count']} | MCQ Converted: {s['conversion']['mcq_converted']}")
        self.logger.logger.info(f"Filter rate: {s['filtering']['filter_rate']*100:.2f}%")
        for name, count in sorted(s['filtering']['filters'].items()):
            self.logger.logger.info(f"  {name}: {count}")

    def process(self, input_df: Optional[pd.DataFrame] = None, save_filtered_data = False) -> pd.DataFrame:
        self.logger.start()

        try:
            if input_df is not None:
                df = input_df
                self.statistics["total_samples"] = len(df)
                self.statistics["filtering"]["original_count"] = len(df)
                self.logger.logger.info(f"Using provided DataFrame: {len(df)} samples")
            else:
                df = self.load_datasets()

            df = self.apply_filters(df, save_filtered_data=save_filtered_data)

            df = self.convert_mcq_samples(df)

            max_samples = self.config.get("max_samples")
            if max_samples and len(df) > max_samples:
                df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
                self.logger.logger.info(f"Sampled {max_samples} from {len(df) + max_samples} samples")

            self.logger.statistics.update({
                "total_samples": self.statistics["total_samples"],
                "filtered_count": self.statistics["filtering"]["filtered_count"],
                "mcq_converted": self.statistics["conversion"]["mcq_converted"]
            })

            self.print_statistics()
            return df

        except Exception as e:
            self.logger.logger.error(f"Error during processing: {str(e)}")
            raise
        finally:
            self.logger.end()


def main():
    parser = argparse.ArgumentParser(description="Step 1: Dataset Filtering & MCQ Conversion")
    parser.add_argument("--data_dir", type=str, default="./data/processed")
    parser.add_argument("--output_dir", type=str, default="./data/pipeline_output/step1_generate")
    parser.add_argument("--datasets", type=str, nargs="+", default=None)
    parser.add_argument("--convert_mcq_ratio", type=float, default=1.0)
    parser.add_argument("--save_filtered_data", action="store_true")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    config = {
        "conversion": {
            "enable_mcq_conversion": True,
            "convert_mcq_ratio": args.convert_mcq_ratio,
        },
        "max_samples": args.max_samples,
    }

    processor = DatasetProcessor(args.data_dir, args.output_dir, datasets=args.datasets, config=config)
    df = processor.process(save_filtered_data=args.save_filtered_data)
    processor.save_results(df)


if __name__ == "__main__":
    main()
