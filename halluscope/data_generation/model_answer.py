#!/usr/bin/env python3
"""
Model Answer Generation
"""

import json
import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
import pandas as pd

from halluscope.utils.data_format import load_dataframe, save_dataframe
from halluscope.utils.logger import StageLogger
from halluscope.utils.parallel_executor import ParallelProcessor
from halluscope.utils.clients import ModelClient
from halluscope.utils.utils import get_image_path
from halluscope.prompts.model_answer_prompts import (
    OPEN_PROMPT, MCQ_PROMPT, JUDGE_PROMPT,
    OPEN_DIRECT_PROMPT, MCQ_DIRECT_PROMPT,
    OPEN_NATURAL_PROMPT, MCQ_NATURAL_PROMPT,
)

# ============================================================================
# Helper functions
# ============================================================================

def format_choices(choices: List[str]) -> str:
    if not choices:
        return ""
    result = []
    for i, c in enumerate(choices):
        text = c.strip()
        if len(text) > 2 and text[0].isalpha() and text[1] in '.)':
            text = text[2:].strip()
        result.append(f"{chr(ord('A') + i)}. {text}")
    return "\n".join(result)


# ============================================================================
# ParallelProcessor pattern
# ============================================================================

class ModelAnswerProcessor(ParallelProcessor[Dict, Dict]):

    def setup(self):
        vllm_url = self.config.get('vllm_url') or "http://127.0.0.1:8000/v1"
        self.client = ModelClient(
            model_type="vllm",
            model_name=self.config.get('model_name', ""),
            vllm_url=vllm_url,
            auto_start_vllm=False
        )
        self.judge_client = ModelClient(
            model_type="api",
            model_name=self.config.get('judge_model_name', "")
        )
        self.base_path = Path(self.config.get('base_data_path', ''))
        self.prompt_mode = self.config.get('prompt_mode', 'cot')

    def process_one(self, sample: Dict) -> Dict:
        result = sample.copy()
        result['model_name'] = self.client.model_name

        img_path = get_image_path(sample, self.base_path)
        if not img_path or not img_path.exists():
            result['model_answer'], result['is_correct'] = None, None
            return result

        question = sample.get('question', '')
        ground_truth = sample.get('original_answer', '')

        is_mcq = sample.get('original_question_type') == 'MCQ'
        def _get_choices(s):
            for key in ('original_choices', 'choices'):
                val = s.get(key)
                if val is not None:
                    if hasattr(val, 'tolist'):
                        val = val.tolist()
                    if isinstance(val, list) and len(val) > 0:
                        return val
            return []

        if self.prompt_mode == 'direct':
            if is_mcq:
                prompt = MCQ_DIRECT_PROMPT.format(question=question, choices=format_choices(_get_choices(sample)))
            else:
                prompt = OPEN_DIRECT_PROMPT.format(question=question)
        elif self.prompt_mode == 'natural':
            if is_mcq:
                prompt = MCQ_NATURAL_PROMPT.format(question=question, choices=format_choices(_get_choices(sample)))
            else:
                prompt = OPEN_NATURAL_PROMPT.format(question=question)
        else:
            if is_mcq:
                prompt = MCQ_PROMPT.format(question=question, choices=format_choices(_get_choices(sample)))
            else:
                prompt = OPEN_PROMPT.format(question=question)

        model_answer = self.client.generate(prompt, str(img_path))

        judge_prompt = JUDGE_PROMPT.format(
            question=question,
            ground_truth=ground_truth,
            model_answer=model_answer
        )
        try:
            resp = self.judge_client.generate(judge_prompt)
            is_correct = "CORRECT" in resp.upper() and "INCORRECT" not in resp.upper()
        except:
            is_correct = False

        result['model_answer'] = model_answer
        result['is_correct'] = is_correct
        return result


class ModelAnswerGenerator:

    def __init__(self, input_path: str = None, output_dir: str = None,
                 base_data_path: str = None, num_processes: int = 4,
                 threads_per_process: int = 96, config: Optional[Dict] = None):
        self.input_path = Path(input_path) if input_path else None
        self.output_dir = Path(output_dir) if output_dir else None
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        self.base_data_path = Path(base_data_path) if base_data_path else None

        self.config = {"max_samples": None, "model_name": "",
                       "judge_model_name": "Gemini 3-Pro-Preview",
                       "vllm_url": "http://127.0.0.1:8000/v1",
                       "prompt_mode": "cot"}
        if config:
            self.config.update(config)

        model_name = self.config.get('model_name', '')
        judge_model_name = self.config.get('judge_model_name', 'Gemini 3-Pro-Preview')
        vllm_url = self.config.get('vllm_url', 'http://127.0.0.1:8000/v1')

        self.processor = ModelAnswerProcessor(
            num_processes=num_processes,
            threads_per_process=threads_per_process,
            show_progress=True,
            model_name=model_name,
            judge_model_name=judge_model_name,
            base_data_path=str(base_data_path) if base_data_path else None,
            vllm_url=vllm_url,
            prompt_mode=self.config.get('prompt_mode', 'cot'),
        )

        self.client = ModelClient(model_type="vllm", model_name=model_name, vllm_url=vllm_url, auto_start_vllm=True)

        log_dir = self.output_dir.parent / "logs" if self.output_dir else Path("./logs")
        self.logger = StageLogger("step2_model_answer", str(log_dir), enable_statistics=True,
                                  file_logging=self.config.get("file_logging", True))

        self.statistics = {
            'total': 0, 'success': 0, 'failed': 0,
            'correct': 0, 'incorrect': 0, 'mcq': 0, 'open': 0,
            'processing_time': 0
        }

    def load_data(self) -> pd.DataFrame:
        df = load_dataframe(str(self.input_path))
        if self.config.get("max_samples"):
            df = df.sample(self.config["max_samples"])
        self.statistics["total"] = len(df)
        self.logger.logger.info(f"Loaded {len(df)} samples from {self.input_path}")
        return df

    def process(self, input_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        self.logger.start()
        start_time = datetime.now()

        if input_df is not None:
            df = input_df
            self.statistics['total'] = len(df)
        else:
            df = self.load_data()

        samples = df.to_dict('records')
        self.statistics['total'] = len(samples)

        raw_results = self.processor(samples)
        results = self.processor.get_successful_data(raw_results)

        for failed in self.processor.get_failed_items(raw_results):
            results.append({'error': failed.error, 'item': failed.item})

        for r in results:
            if isinstance(r, dict) and r.get('model_answer') is not None:
                self.statistics['success'] += 1
                self.statistics['correct' if r.get('is_correct') else 'incorrect'] += 1
                self.statistics['mcq' if r.get('original_question_type') == 'MCQ' else 'open'] += 1
            else:
                self.statistics['failed'] += 1

        self.statistics['processing_time'] = (datetime.now() - start_time).total_seconds()

        valid_results = [r for r in results if isinstance(r, dict) and r.get('model_answer') not in [None, ""]]
        result_df = pd.DataFrame(valid_results)

        self.print_statistics()
        self.logger.end()
        return result_df

    def save_results(self, df: pd.DataFrame):
        save_dataframe(df=df, output_dir=str(self.output_dir),
                       base_name="step2_model_answer",
                       save_parquet=True, save_json=True)

        stats = {
            **self.statistics,
            'model': self.client.display_name,
            'valid_samples': len(df)
        }
        with open(self.output_dir / "step2_statistics.json", 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

    def print_statistics(self):
        s = self.statistics
        self.logger.logger.info(f"\n{'='*50}\nSTATISTICS\n{'='*50}")
        self.logger.logger.info(f"Total: {s['total']} | Success: {s['success']} | Failed: {s['failed']}")
        self.logger.logger.info(f"Correct: {s['correct']} ({100*s['correct']/max(s['success'],1):.1f}%) | MCQ: {s['mcq']} | Open: {s['open']}")
        self.logger.logger.info(f"Time: {s['processing_time']:.1f}s ({s['processing_time']/max(s['total'],1):.2f}s/sample)")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Step 2: Model Answer Generation")
    parser.add_argument('--input_path', type=str, default="./data/pipeline_output/step1_generate/step1_dataset.parquet")
    parser.add_argument('--output_dir', type=str, default="./data/pipeline_output/step2_model_answer/")
    parser.add_argument('--base_data_path', type=str, default="./data/processed")
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--model_name', type=str, default='Qwen3-VL-8B-Instruct')
    parser.add_argument('--judge_model_name', type=str, default="Gemini 3-Pro-Preview")
    parser.add_argument('--vllm_url', type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument('--num_processes', type=int, default=4)
    parser.add_argument('--threads_per_process', type=int, default=96)
    parser.add_argument('--prompt_mode', type=str, choices=['cot', 'direct', 'natural'], default='cot',
                        help="Prompt mode: 'cot' for chain-of-thought, 'direct' for answer only")
    args = parser.parse_args()

    generator = ModelAnswerGenerator(
        input_path=args.input_path,
        output_dir=args.output_dir,
        base_data_path=args.base_data_path,
        num_processes=args.num_processes,
        threads_per_process=args.threads_per_process,
        config={
            "max_samples": args.max_samples,
            "model_name": args.model_name,
            "judge_model_name": args.judge_model_name,
            "vllm_url": args.vllm_url,
            "prompt_mode": args.prompt_mode,
        }
    )

    df = generator.process()

    generator.save_results(df)


if __name__ == "__main__":
    main()
