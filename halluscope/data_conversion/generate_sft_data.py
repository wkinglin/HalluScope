#!/usr/bin/env python3
"""
SFT Data Generator - 生成标准SFT训练格式数据

功能：
1. 将验证后的幻觉数据转换为标准SFT格式
2. 生成 Hugging Face Dataset 格式（支持推送到 Hub）
3. 生成 Alpaca 格式的 JSON 数据
4. 按90%/10%比例划分训练集和测试集

输出格式（Alpaca格式）：
{
    "instruction": "人类指令（必填）",
    "input": "人类输入（选填）",
    "output": "模型回答（必填）",
    "system": "系统提示词（选填）",
    "images": ["相对路径"]
}

"""

import os
import sys
import json
import argparse
import random
import re
from pathlib import Path
from typing import Dict, List, Any, Optional, Generator
from datetime import datetime
from tqdm import tqdm
import numpy as np
import pandas as pd
from PIL import Image

from datasets import Dataset, DatasetDict, Sequence
from datasets import Image as ImageData

from halluscope.prompts.eval_prompt import SYSTEM_PROMPT, MHALO_FT_PROMPT, INSTRUCTION, INPUT_TEMPLATE, ANSWER_TEMPLATE
from halluscope.prompts.eval_prompt import SYSTEM_PROMPT_JSON, INSTRUCTION_JSON, INPUT_TEMPLATE_JSON
from halluscope.utils.utils import count_hallucination_types, get_clean_answer, convert_hallucinated_answer_to_json
from halluscope.utils.data_format import load_dataframe


def strip_hallucination_types(text: str) -> str:
    return re.sub(r'<hallucination\s+type="[^"]*">', '<hallucination>', text)

class SFTDataGenerator:
    """SFT格式数据生成器"""

    PROMPT_MODES = {
        "cls": {"system": SYSTEM_PROMPT, "strip_types": False},
        "mhalo": {"system": MHALO_FT_PROMPT, "strip_types": True},
    }

    def __init__(
        self,
        input_path: str,
        output_dir: str,
        data_base_path: str = "../../data",
        prompt_mode: str = "cls"
    ):
        self.input_path = Path(input_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.data_base_path = Path(data_base_path)
        self.prompt_mode = prompt_mode
        if prompt_mode not in self.PROMPT_MODES:
            raise ValueError(f"Unknown prompt_mode: {prompt_mode}, must be one of {list(self.PROMPT_MODES.keys())}")

        # 统计信息
        self.statistics = {
            "total_samples": 0,
            "processing_time": 0,
            "hallucination_type_distribution": {}
        }

    def load_data(self) -> pd.DataFrame:
        """加载输入数据"""
        df = load_dataframe(self.input_path)
        self.statistics["total_samples"] = len(df)
        return df

    def generate_sample(self, row, json_format=False):
        """将单个样本转换为SFT格式，返回字典或None"""
        try:
            question = row.get('original_question', row.get('question', ''))
            hallucinated_answer = row.get('hallucinated_answer', '')
            ground_truth_answer = row.get('cot_model_answer', '')
            clean_answer = get_clean_answer(hallucinated_answer)

            # 处理图片路径（添加 source 前缀）
            source = row.get('source', '')
            image_paths = row.get('image_paths', [])

            # 处理 numpy array
            if isinstance(image_paths, np.ndarray):
                image_paths = image_paths.tolist()

            for img_path in image_paths:
                abs_img_path = self.data_base_path / source / img_path
                if abs_img_path.exists():
                    try:
                        image = Image.open(abs_img_path).convert("RGB")

                        # 确保输出目录存在（包括子目录）
                        output_img_path = self.output_dir / img_path
                        output_img_path.parent.mkdir(parents=True, exist_ok=True)
                        image.save(output_img_path)

                    except Exception as e:
                        print(f"Warning: Failed to load/save image {abs_img_path}: {e}")
                        continue

            mode_cfg = self.PROMPT_MODES[self.prompt_mode]
            output_answer = strip_hallucination_types(hallucinated_answer) if mode_cfg["strip_types"] else hallucinated_answer

            if json_format:
                json_output = convert_hallucinated_answer_to_json(hallucinated_answer)
                sft_sample = {
                    "instruction": INSTRUCTION_JSON,
                    "input": INPUT_TEMPLATE_JSON.format(question=question, answer=clean_answer),
                    "output": json_output,
                    "system": SYSTEM_PROMPT_JSON,
                    "images_path": image_paths,
                }
            else:
                sft_sample = {
                    "instruction": INSTRUCTION,
                    "input": INPUT_TEMPLATE.format(question=question, answer=clean_answer),
                    "output": ANSWER_TEMPLATE.format(answer=output_answer),
                    "system": mode_cfg["system"],
                    "images_path": image_paths,
                }

            return sft_sample

        except Exception as e:
            print(f"Warning: Failed to process sample: {e}")
            return None

    def convert_df_to_sft(self, df: pd.DataFrame, json_format=False) -> List[Dict]:
        """转换DataFrame为SFT格式样本列表"""
        samples = []
        skipped = 0

        for _, row in tqdm(df.iterrows(), total=len(df), desc="Converting samples"):
            sample = self.generate_sample(row, json_format)
            if sample is not None:
                samples.append(sample)
            else:
                skipped += 1

        print(f"✓ 成功转换 {len(samples)} 个样本，跳过 {skipped} 个样本")
        return samples

    def save_alpaca_json(self, samples: List[Dict], filename: str = "train.json"):
        """保存Alpaca格式JSON文件"""
        alpaca_data = []
        for sample in samples:
            alpaca_sample = {
                "instruction": sample["instruction"],
                "input": sample["input"],
                "output": sample["output"],
                "system": sample["system"],
                "images": sample['images_path']
            }
            alpaca_data.append(alpaca_sample)

        output_path = self.output_dir / filename
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(alpaca_data, f, ensure_ascii=False, indent=4)
        print(f"✓ 保存训练数据: {output_path}")

    def save_dataset_info(self):
        dataset_info = {
            "hallucination_sft_train": {
                "file_name": "train.json",
                "formatting": "alpaca",
                "columns": {
                    "prompt": "instruction",
                    "query": "input",
                    "response": "output",
                    "system": "system",
                    "images": "images"
                }
            }
        }

        with open(self.output_dir / "dataset_info.json", "w", encoding="utf-8") as f:
            json.dump(dataset_info, f, ensure_ascii=False, indent=4)

    def save_results(self, samples: List[Dict]):
        """保存结果到指定目录和格式"""

        # 更新统计信息
        self.statistics["total_samples"] = len(samples)

        # 保存为 Alpaca JSON 格式
        self.save_alpaca_json(samples, "train.json")

        # 保存数据集信息
        self.save_dataset_info()

        # 保存统计信息
        stats_path = self.output_dir / "generation_statistics.json"
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(self.statistics, f, ensure_ascii=False, indent=4)

    def process(self, json_format=False):
        """执行数据生成流程"""
        print("\n" + "=" * 60)
        print("SFT数据生成器 - Hallucination Detection")
        print("=" * 60)

        start_time = datetime.now()

        # 加载数据
        df = self.load_data()

        # 处理样本
        samples = self.convert_df_to_sft(df, json_format)

        # 计算处理时间
        end_time = datetime.now()
        self.statistics["processing_time"] = (end_time - start_time).total_seconds()

        # 保存
        self.save_results(samples)

        # 打印统计信息
        self.print_statistics()

    def print_statistics(self):
        """打印统计信息"""
        print("\n" + "=" * 60)
        print("生成统计")
        print("=" * 60)

        print(f"\n总样本数: {self.statistics['total_samples']}")
        print(f"处理时间: {self.statistics['processing_time']:.2f} 秒")


# ============================================================================
# Main
# ============================================================================


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="生成SFT格式训练数据")
    parser.add_argument("--input_path", type=str, required=True, help="Input data path (JSON)")
    parser.add_argument("--output_dir", type=str, default="./data/SFT_Data/output", help="Output directory")
    parser.add_argument("--data_base_path", type=str, default="./data/processed", help="Base path for image data")
    parser.add_argument("--json_format", action="store_true", help="是否生成JSON格式的SFT数据")
    parser.add_argument("--prompt_mode", type=str, default="cls", choices=["cls", "mhalo"],
                        help="Prompt mode: cls (with type classification) or mhalo (without type, matching MHALO eval)")

    args = parser.parse_args()

    if not os.path.exists(args.input_path):
        print(f"Error: 输入文件不存在: {args.input_path}")
        sys.exit(1)

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir, exist_ok=True)
        if not os.path.exists(args.output_dir + "/images"):
            os.makedirs(args.output_dir + "/images", exist_ok=True)

    # 创建生成器
    generator = SFTDataGenerator(
        input_path=args.input_path,
        output_dir=args.output_dir,
        data_base_path=args.data_base_path,
        prompt_mode=args.prompt_mode
    )

    # 执行生成
    generator.process(args.json_format)

if __name__ == "__main__":
    main()
