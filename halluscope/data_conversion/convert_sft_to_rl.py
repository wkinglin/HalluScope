#!/usr/bin/env python3
"""
SFT to RL Data Converter - 将 SFT JSON 格式数据转换为 RL 训练用的 Parquet 格式

功能：
1. 读取符合 Alpaca 格式的 SFT JSON 数据
2. 转换为 EasyR1/RL 训练兼容的 Parquet 格式
3. 处理图片路径（转为绝对路径）
4. 拼接 Problem 字段 (System + Instruction + Input)

注意：
SFT 数据通常不包含 Ground Truth (GT) 答案（只有模型生成的 Output）。
如果 Reward Function 需要 GT（如 Hallucination Detection），
请确保后续流程能处理缺失的 GT，或者通过 --original_data_path 参数提供原始数据进行合并（暂未实现复杂合并）。
本脚本默认将 ground_truth_answer 设为空字符串或与 clean_answer 相同（视配置而定）。

Usage:
    python convert_sft_to_rl.py --input_json ../output/sft/train.json --output_dir ../output/rl/ --image_root ../output/sft/
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any
import pandas as pd
from datetime import datetime
import random

from halluscope.prompts.eval_prompt import SYSTEM_PROMPT, INSTRUCTION, INPUT_TEMPLATE


class SFTtoRLConverter:
    def __init__(
        self,
        input_json_path: str,
        output_dir: str,
        add_system_prompt: bool = False,
        val_ratio: float = 0.1,
        seed: int = 42
    ):
        self.input_json_path = Path(input_json_path)
        self.output_dir = Path(output_dir)
        self.add_system_prompt = add_system_prompt
        self.val_ratio = val_ratio
        self.seed = seed

        # 确保输出目录存在
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Set random seed
        random.seed(self.seed)

    def load_sft_data(self) -> List[Dict]:
        """加载 SFT JSON 数据"""
        if not self.input_json_path.exists():
            raise FileNotFoundError(f"Input file not found: {self.input_json_path}")

        with open(self.input_json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        print(f"Loaded {len(data)} samples from {self.input_json_path}")
        return data

    def process_sample(self, item: Dict, idx: int) -> Dict:
        """处理单个样本"""
        # 1. 提取基础字段
        # SFT: instruction, input, output, system, images
        instruction = item.get("instruction", "")
        input_text = item.get("input", "")
        output_text = item.get("output", "") # 这是 hallucinated answer
        system = item.get("system", "")
        images = item.get("images", [])

        # 2. 构建 RL 的 Problem 字段
        # Problem = System + Instruction + Input
        # 注意: SFT 的 Input 通常已经是格式化过的 (Question + Clean Answer)

        parts = []
        if system:
            system = system.replace("<image>", "</image/>")
            parts.append(system)
        if instruction:
            instruction = instruction.replace("<image>", "</image/>")
            parts.append(instruction)
        if input_text:
            parts.append(input_text)

        problem = "\n\n".join(parts)

        if "<image>" not in problem:
            raise ValueError(f"Sample {idx} missing <image> tag in problem text.")

        if len(images) == 0:
            raise ValueError(f"Sample {idx} has no images associated with it.")

        if problem.count("<image>") != len(images):
            raise ValueError(f"Sample {idx} has mismatched number of <image> tags and images list.")

        # 4. 构建 RL 样本
        rl_sample = {
            "problem": problem,
            "answer": output_text,         # Model Solution
            "images": images,

            # 元数据
            "sample_id": f"sft_convert_{idx}",
            "question": input_text,        # 粗略地把 input 当作 context/question
        }

        return rl_sample

    def convert(self):
        """执行转换流程"""
        print(f"Starting conversion from {self.input_json_path}...")

        sft_data = self.load_sft_data()
        rl_data = []
        errors = 0

        for i, item in enumerate(sft_data):
            try:
                sample = self.process_sample(item, i)
                rl_data.append(sample)
            except Exception as e:
                print(f"Error processing sample {i}: {e}")
                errors += 1
                continue

        if errors > 0:
            print(f"Processed {len(rl_data)} samples with {errors} errors.")

        # Shuffle and Split
        print(f"Shuffling data with seed {self.seed}...")
        random.shuffle(rl_data)

        val_size = int(len(rl_data) * self.val_ratio)
        val_data = rl_data[:val_size]
        train_data = rl_data[val_size:]

        # Save Train
        if train_data:
            df_train = pd.DataFrame(train_data)
            train_output = self.output_dir / "train.parquet"
            df_train.to_parquet(train_output, index=False)
            print(f"✓ Saved {len(df_train)} training samples to {train_output}")

            # Print columns from train data
            print("\nOutput Columns:", df_train.columns.tolist())

        # Save Val/Test
        if val_data:
            df_val = pd.DataFrame(val_data)
            val_output = self.output_dir / "test.parquet"
            df_val.to_parquet(val_output, index=False)
            print(f"✓ Saved {len(df_val)} validation samples to {val_output}")

        print("Warning: 'ground_truth_answer' is empty. Reward functions relying on GT may fail.")

def main():
    parser = argparse.ArgumentParser(description="Convert SFT JSON to RL Parquet format")
    parser.add_argument("--input", type=str, required=True, help="Path to SFT JSON file (e.g., train.json)")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save output parquet files")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Validation set ratio (default: 0.1)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")

    args = parser.parse_args()

    converter = SFTtoRLConverter(
        input_json_path=args.input,
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        seed=args.seed
    )

    converter.convert()

if __name__ == "__main__":
    main()
