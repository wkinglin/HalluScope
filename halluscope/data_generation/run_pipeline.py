#!/usr/bin/env python3
"""
V2 Pipeline Runner - End-to-end data production pipeline

Steps:
  1. Dataset Filtering & MCQ Conversion
  2. Model Answer Generation
  3. Hallucination Injection & Annotation
  4. Quality Verification
"""

import sys
import traceback
import argparse
import random
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from halluscope.utils.data_format import load_dataframe
from halluscope.utils.logger import PipelineLogger, StepStatus
from halluscope.data_generation.generate import DatasetProcessor
from halluscope.data_generation.model_answer import ModelAnswerGenerator
from halluscope.data_generation.augmentation import HallucinationProcessor
from halluscope.data_generation.verification import SampleVerifier

STEP_NAMES = {
    1: ("step1_generate", "Dataset Filtering & MCQ Conversion"),
    2: ("step2_model_answer", "Model Answer Generation"),
    3: ("step3_augmentation", "Hallucination Injection & Annotation"),
    4: ("step4_verification", "Quality Verification"),
}


class PipelineRunnerV2:

    def __init__(self, args):
        self.args = args
        self.data_dir = Path(args.data_dir)
        self.output_base = Path(args.output_dir)
        self.output_base.mkdir(parents=True, exist_ok=True)
        self.logger = PipelineLogger(
            log_dir=str(self.output_base / "logs"),
            pipeline_name="MH_V2_Pipeline"
        )

    def _output_dir(self, step: int) -> Path:
        return self.output_base / STEP_NAMES[step][0]

    def _output_file(self, step: int) -> Path:
        dir_name, _ = STEP_NAMES[step]
        return self.output_base / dir_name / f"{dir_name}.parquet"

    def _create_processor(self, step: int):
        args = self.args
        out = str(self._output_dir(step))
        data = str(self.data_dir)
        fl = False
        if step == 1:
            return DatasetProcessor(
                data_dir=data, output_dir=out,
                datasets=args.datasets,
                config={"conversion": {"enable_mcq_conversion": True,
                                       "convert_mcq_ratio": args.convert_mcq_ratio},
                        "max_samples": args.max_samples,
                        "file_logging": fl})
        if step == 2:
            return ModelAnswerGenerator(
                output_dir=out, base_data_path=data,
                num_processes=args.num_processes,
                threads_per_process=args.threads_per_process,
                config={"max_samples": args.max_samples,
                        "model_name": args.model_name,
                        "judge_model_name": args.judge_model_name,
                        "vllm_url": args.vllm_url,
                        "prompt_mode": args.prompt_mode,
                        "file_logging": fl})
        if step == 3:
            return HallucinationProcessor(
                output_dir=out, base_data_path=data,
                num_processes=args.num_processes,
                threads_per_process=args.threads_per_process,
                config={"max_samples": args.max_samples,
                        "file_logging": fl})
        if step == 4:
            return SampleVerifier(
                output_dir=out, base_data_path=data,
                num_processes=args.num_processes,
                threads_per_process=args.threads_per_process,
                config={"max_samples": args.max_samples,
                        "file_logging": fl})

    def _run_step(self, step: int, input_df: Optional[pd.DataFrame] = None) -> Optional[pd.DataFrame]:
        _, step_name = STEP_NAMES[step]
        output_dir = self._output_dir(step)
        try:
            self.logger.start_step(step, step_name,
                                   input_path=str(self.data_dir) if step == 1 else f"DataFrame ({len(input_df)} rows)",
                                   output_dir=str(output_dir))
            processor = self._create_processor(step)
            if step == 1:
                df = processor.process(save_filtered_data=self.args.save_filtered_data)
                input_count = processor.statistics.get("filtering", {}).get("original_count", len(df))
            else:
                df = processor.process(input_df=input_df)
                input_count = len(input_df)

            is_final = (step == 4)
            if self.args.save_intermediate or is_final:
                processor.save_results(df)

            output_count = len(df[df['verified'] == True]) if step == 4 and 'verified' in df.columns else len(df)
            self.logger.end_step(step, StepStatus.SUCCESS,
                                 input_samples=input_count, output_samples=output_count,
                                 metadata={"statistics": processor.statistics})
            return df

        except Exception as e:
            error_msg = f"Step {step} failed: {e}\n{traceback.format_exc()}"
            self.logger.end_step(step, StepStatus.FAILED, error_message=error_msg)
            self.logger.add_global_error(error_msg)
            return None

    def run(self) -> bool:
        start_step = self.args.start_step
        self.logger.start_pipeline(config={
            "data_dir": str(self.data_dir),
            "output_dir": str(self.output_base),
            "start_step": start_step,
            "max_samples": self.args.max_samples,
            "model_name": self.args.model_name,
        })

        df = None
        if start_step > 1:
            prev_file = self._output_file(start_step - 1)
            if not prev_file.exists():
                self.logger.add_global_error(f"Previous step output not found: {prev_file}")
                self.logger.end_pipeline(status="failed")
                return False
            df = load_dataframe(str(prev_file))

        all_success = True
        for step in range(start_step, 5):
            df = self._run_step(step, df)
            if df is None:
                all_success = False
                break

        self.logger.end_pipeline(status="success" if all_success else "failed")
        self._print_summary()
        return all_success

    def _print_summary(self):
        summary = self.logger.get_summary()
        print(f"\n{'=' * 70}")
        print(f"PIPELINE: {summary['successful_steps']}/{summary['total_steps']} steps succeeded")
        for step_num in sorted(self.logger.steps.keys()):
            step = self.logger.steps[step_num]
            tag = "[OK]" if step.status == StepStatus.SUCCESS else "[FAIL]"
            line = f"  {tag} Step {step_num}: {step.step_name}"
            if step.input_samples is not None and step.output_samples is not None:
                line += f"  ({step.input_samples} -> {step.output_samples})"
            if step.duration_seconds:
                line += f"  [{step.duration_seconds:.1f}s]"
            print(line)
        print(f"Output: {self._output_dir(4)}")
        print(f"{'=' * 70}\n")


def main():
    parser = argparse.ArgumentParser(description="V2 Pipeline Runner (Step 1-4)")
    parser.add_argument("--data_dir", type=str, default="./data/processed")
    parser.add_argument("--output_dir", type=str, default="./data/result/test")
    parser.add_argument("--datasets", type=str, nargs="+", default=None)
    parser.add_argument("--convert_mcq_ratio", type=float, default=1.0)
    parser.add_argument("--save_filtered_data", action="store_true")
    parser.add_argument("--save_intermediate", action="store_true")
    parser.add_argument("--model_name", type=str, default="Qwen3-VL-8B-Instruct")
    parser.add_argument("--judge_model_name", type=str, default="Gemini 3-Pro-Preview")
    parser.add_argument("--vllm_url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--prompt_mode", type=str, default="direct", choices=["cot", "direct"])
    parser.add_argument("--num_processes", type=int, default=4)
    parser.add_argument("--threads_per_process", type=int, default=96)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start_step", type=int, default=1, choices=[1, 2, 3, 4])
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    runner = PipelineRunnerV2(args)
    return 0 if runner.run() else 1


if __name__ == "__main__":
    sys.exit(main())
