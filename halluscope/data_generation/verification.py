#!/usr/bin/env python3
"""
Sample Verification - Sample quality verification module

Uses ParallelProcessor for multi-threaded parallel processing
"""

import json
import re
import argparse
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
from datetime import datetime

from halluscope.utils.data_format import save_dataframe, load_dataframe, serialize_dataframe_records
from halluscope.utils.logger import StageLogger
from halluscope.utils.clients import ModelClient
from halluscope.utils.parallel_executor import ParallelProcessor
from halluscope.utils.utils import get_image_path
from halluscope.prompts.injection_prompts import HALLUCINATION_TYPES
from halluscope.prompts.verification_prompts import QUALITY_VERIFICATION_PROMPT, TAG_VERIFICATION_PROMPT


def parse_xml_tag(text: str, tag: str) -> str:
    pattern = f"<{tag}>(.*?)</{tag}>"
    match = re.search(pattern, text, re.DOTALL)
    return match.group(1).strip() if match else ""


class VerificationProcessor(ParallelProcessor[Dict, Dict]):

    def setup(self):
        self.llm_client = ModelClient(model_type="api", model_name="gemini-3-pro")
        self.data_base_path = Path(self.config.get('base_data_path', ''))

    def process_one(self, sample: Dict) -> Dict:
        result = sample.copy()

        quality_passed, quality_scores, quality_reason = self._check_quality(sample)
        result['quality_passed'] = quality_passed
        result['quality_scores'] = quality_scores
        result['quality_reason'] = quality_reason

        tag_passed, tag_reason = self._check_tags(sample)
        result['tag_passed'] = tag_passed
        result['tag_reason'] = tag_reason
        result['verified'] = quality_passed and tag_passed

        return result

    def _check_quality(self, sample: Dict) -> Tuple[bool, Dict, str]:
        question = sample.get('original_question', sample.get('question', ''))
        answer = sample.get('hallucinated_answer', '')
        if not answer:
            return False, {}, "Empty answer"

        image_path = get_image_path(sample, self.data_base_path)
        if not image_path:
            return False, {}, "No image found"

        prompt = QUALITY_VERIFICATION_PROMPT.format(question=question, answer=answer)
        response = self.llm_client.generate(prompt, str(image_path))

        decision_text = parse_xml_tag(response, "decision")
        result_match = re.search(r"Result:\s*(PASS|FAIL)", decision_text, re.IGNORECASE)
        passed = result_match and result_match.group(1).upper() == "PASS"

        scores = {}
        scores_text = parse_xml_tag(response, "scores")
        for metric in ['Clarity', 'Fluency', 'Coherence']:
            score_match = re.search(rf"{metric}:\s*(\d+)", scores_text)
            if score_match:
                scores[metric] = int(score_match.group(1))

        reason_match = re.search(r"Reason:\s*(.*)", decision_text, re.DOTALL)
        reason = reason_match.group(1).strip() if reason_match else ""

        return passed, scores, reason

    def _check_tags(self, sample: Dict) -> Tuple[bool, str]:
        question = sample.get('original_question', sample.get('question', ''))
        original_answer = sample.get('original_answer', '')
        hallucinated_answer = sample.get('hallucinated_answer', '')

        if not hallucinated_answer:
            return False, "Empty answer"

        image_path = get_image_path(sample, self.data_base_path)
        if not image_path:
            return False, "No image found"

        prompt = TAG_VERIFICATION_PROMPT.format(
            hallucination_types=HALLUCINATION_TYPES,
            question=question,
            original_answer=original_answer,
            hallucinated_answer=hallucinated_answer
        )
        response = self.llm_client.generate(prompt, str(image_path))

        decision_text = parse_xml_tag(response, "decision")
        result_match = re.search(r"Result:\s*(PASS|FAIL)", decision_text, re.IGNORECASE)
        passed = result_match and result_match.group(1).upper() == "PASS"

        reason_match = re.search(r"Reason:\s*(.*)", decision_text, re.DOTALL)
        reason = reason_match.group(1).strip() if reason_match else ""

        return passed, reason


class SampleVerifier:

    def __init__(self, input_path: str = None, output_dir: str = None,
                 base_data_path: str = None, num_processes: int = 4,
                 threads_per_process: int = 96, config: Optional[Dict] = None):
        self.input_path = Path(input_path) if input_path else None
        self.output_dir = Path(output_dir) if output_dir else None
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        self.processor = VerificationProcessor(
            num_processes=num_processes,
            threads_per_process=threads_per_process,
            show_progress=True,
            base_data_path=base_data_path
        )

        log_dir = self.output_dir.parent / "logs" if self.output_dir else Path("./logs")
        self.logger = StageLogger(stage_name="step4_verification", log_dir=str(log_dir), enable_statistics=True,
                                  file_logging=config.get("file_logging", True) if config else True)

        self.config = {"max_samples": None, "save_intermediate": True, "quality_threshold": 4}
        if config:
            self.config.update(config)

        self.statistics = {"total_samples": 0, "passed_samples": 0, "failed_samples": 0,
                           "failed_quality": 0, "failed_tags": 0, "processing_time": 0}

    def load_data(self) -> pd.DataFrame:
        df = load_dataframe(str(self.input_path))
        if self.config["max_samples"]:
            df = df.sample(self.config["max_samples"])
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

        for sample in results:
            if sample.get('verified', False):
                self.statistics["passed_samples"] += 1
            else:
                self.statistics["failed_samples"] += 1
                if not sample.get('quality_passed', False):
                    self.statistics["failed_quality"] += 1
                if not sample.get('tag_passed', False):
                    self.statistics["failed_tags"] += 1

        self.statistics["processing_time"] = (datetime.now() - start_time).total_seconds()
        result_df = pd.DataFrame(results)

        self.print_statistics()
        self.logger.end()
        return result_df

    def save_results(self, df: pd.DataFrame):
        valid_df = df[df['verified'] == True] if 'verified' in df.columns else pd.DataFrame()
        invalid_df = df[df['verified'] != True] if 'verified' in df.columns else pd.DataFrame()

        if len(valid_df) > 0:
            save_dataframe(df=valid_df, output_dir=str(self.output_dir),
                           base_name="step4_verification", save_parquet=True, save_json=True)
        if len(invalid_df) > 0:
            with open(self.output_dir / "failed_samples.json", 'w', encoding='utf-8') as f:
                json.dump(serialize_dataframe_records(invalid_df), f, ensure_ascii=False, indent=2)

        with open(self.output_dir / "step4_statistics.json", 'w', encoding='utf-8') as f:
            json.dump(self.statistics, f, ensure_ascii=False, indent=2)

    def print_statistics(self):
        s = self.statistics
        self.logger.logger.info(f"Total: {s['total_samples']} | Passed: {s['passed_samples']} | Failed: {s['failed_samples']}")
        if s['failed_samples'] > 0:
            self.logger.logger.info(f"  Failed quality: {s['failed_quality']} | Failed tags: {s['failed_tags']}")


def main():
    parser = argparse.ArgumentParser(description="Step 4: Sample Quality Verification")
    parser.add_argument("--input_path", type=str, default="./data/pipeline_output/step3_augmentation/step3_augmentation.parquet")
    parser.add_argument("--output_dir", type=str, default="./data/pipeline_output/step4_verification/")
    parser.add_argument("--base_data_path", type=str, default="./data/processed")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--num_processes", type=int, default=4)
    parser.add_argument("--threads_per_process", type=int, default=96)
    args = parser.parse_args()

    verifier = SampleVerifier(
        input_path=args.input_path,
        output_dir=args.output_dir,
        base_data_path=args.base_data_path,
        num_processes=args.num_processes,
        threads_per_process=args.threads_per_process,
        config={"max_samples": args.max_samples}
    )

    df = verifier.process()
    verifier.save_results(df)


if __name__ == "__main__":
    main()
