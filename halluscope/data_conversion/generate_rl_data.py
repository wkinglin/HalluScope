#!/usr/bin/env python3
"""
RL Data Generator - 生成用于强化学习训练的数据集

功能：
1. 将验证后的幻觉数据转换为RL训练格式
2. 生成 Hugging Face Dataset 格式，支持推送到 Hub
3. 支持 GRPO/PPO 等强化学习算法的数据格式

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

from halluscope.prompts.eval_prompt import SYSTEM_PROMPT, MHALO_FT_PROMPT, INPUT_TEMPLATE, INSTRUCTION, ANSWER_TEMPLATE
from halluscope.utils.utils import count_hallucination_types, get_clean_answer
from halluscope.utils.data_format import load_dataframe

# ============================================================================
# RL Data Generator
# ============================================================================

class RLDataGenerator:
    """RL格式数据生成器"""

    PROMPT_MODES = {
        "cls": {"system": SYSTEM_PROMPT, "strip_types": False},
        "mhalo": {"system": MHALO_FT_PROMPT, "strip_types": True},
    }

    def __init__(
        self,
        input_path: str,
        output_dir: str,
        data_base_path: str = "../../data",
        val_ratio: float = 0.05,
        seed: int = 42,
        prompt_mode: str = "cls",
    ):
        """
        初始化生成器

        Args:
            input_path: 输入数据路径（verified_dataset.parquet 或 .json）
            output_dir: 输出目录
            data_base_path: 统一数据基础路径
            val_ratio: 验证集比例（默认0.05）
            seed: 随机种子（默认42）
        """
        self.input_path = Path(input_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.data_base_path = Path(data_base_path)
        self.val_ratio = val_ratio
        self.seed = seed
        self.prompt_mode = prompt_mode
        if prompt_mode not in self.PROMPT_MODES:
            raise ValueError(f"Unknown prompt_mode: {prompt_mode}, must be one of {list(self.PROMPT_MODES.keys())}")

        # 设置随机种子
        random.seed(seed)
        np.random.seed(seed)

        # 统计信息
        self.statistics = {
            "total_samples": 0,
            "train_samples": 0,
            "val_samples": 0,
            "processing_time": 0,
        }

    def load_data(self) -> pd.DataFrame:
        """加载验证后的数据"""
        df = load_dataframe(str(self.input_path))
        self.statistics["total_samples"] = len(df)
        print(f"加载 {len(df)} 条样本")

        return df

    def generate_sample(self, row):
        """将单个样本转换为RL格式，返回字典或None"""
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

            valid_image_paths = []

            for img_path in image_paths:
                abs_img_path = self.data_base_path / source / img_path
                if abs_img_path.exists():
                    try:
                        image = Image.open(abs_img_path).convert("RGB")

                        # 确保输出目录存在（包括子目录）
                        output_img_path = self.output_dir  / img_path
                        output_img_path.parent.mkdir(parents=True, exist_ok=True)
                        image.save(output_img_path)
                        valid_image_paths.append(img_path)

                    except Exception as e:
                        print(f"Warning: Failed to load/save image {abs_img_path}: {e}")
                        continue

            if not valid_image_paths:
                return None  # 返回 None 表示失败

            # 处理问题
            mode_cfg = self.PROMPT_MODES[self.prompt_mode]
            system_prompt = mode_cfg["system"]
            if mode_cfg["strip_types"]:
                hallucinated_answer = re.sub(r'<hallucination\s+type="[^"]*">', '<hallucination>', hallucinated_answer)
            parts = [p for p in [system_prompt, INSTRUCTION, INPUT_TEMPLATE.format(question=question, answer=clean_answer)] if p]
            problem = "\n\n".join(parts)
            answer = ANSWER_TEMPLATE.format(answer=hallucinated_answer)

            # 构建样本
            sample = {
                "images": valid_image_paths,
                "problem": problem,
                "answer": answer,
                # 额外的元数据
                "sample_id": row.get('id', ''),
                "question" : question,
                "ground_truth_answer": ground_truth_answer,
                "clean_hallucinated_answer": clean_answer,
            }

            return sample

        except Exception as e:
            print(f"Warning: Failed to process sample: {e}")
            return None

    def convert_df_to_rl(self, df: pd.DataFrame) -> List[Dict]:
        """将DataFrame转换为RL格式样本列表"""
        samples = []
        skipped = 0

        for _, row in tqdm(df.iterrows(), total=len(df), desc="Converting samples"):
            sample = self.generate_sample(row)
            if sample is not None:
                samples.append(sample)
            else:
                skipped += 1

        print(f"✓ 成功转换 {len(samples)} 个样本，跳过 {skipped} 个样本")
        return samples

    def split_samples(self, samples: List[Dict]):
        """划分训练集和测试集"""
        random.shuffle(samples)
        total_samples = len(samples)
        val_size = int(total_samples * self.val_ratio)
        val_samples = samples[:val_size]
        train_samples = samples[val_size:]

        self.statistics["train_samples"] = len(train_samples)
        self.statistics["val_samples"] = len(val_samples)

        return train_samples, val_samples

    # 转换为 DataFrame 并保存
    def prepare_for_parquet(self, samples):
        """准备数据用于 Parquet 保存，排除不可序列化的对象"""
        parquet_samples = []
        for sample in samples:
            parquet_sample = {
                "images": sample.get("images", ""),
                "problem": sample["problem"],
                "answer": sample["answer"],  # EasyR1 期望 solution 字段

                "sample_id": sample.get("sample_id", ""),
                "question": sample.get("question", ""),
                "ground_truth_answer": sample.get("ground_truth_answer", ""),
            }
            parquet_samples.append(parquet_sample)
        return parquet_samples

    def process(self):
        """处理数据并生成RL格式数据集"""
        print("\n" + "=" * 60)
        print("开始生成RL格式数据集")
        print("=" * 60)

        start_time = datetime.now()

        df = self.load_data()

        # 处理样本
        samples = self.convert_df_to_rl(df)

        # 划分训练集和验证集
        train_samples, val_samples = self.split_samples(samples)

        # 更新统计信息
        self.statistics["total_samples"] = len(samples)
        self.statistics["train_samples"] = len(train_samples)
        self.statistics["val_samples"] = len(val_samples)

        # 保存训练集
        train_parquet_path = self.output_dir / "train.parquet"
        train_json_path = self.output_dir / "train.json"

        train_parquet = self.prepare_for_parquet(train_samples)
        df_train = pd.DataFrame(train_parquet)

        # 保存为 Parquet
        df_train.to_parquet(train_parquet_path, index=False)

        # 保存为 JSON
        with open(train_json_path, 'w', encoding='utf-8') as f:
            json.dump(train_parquet, f, ensure_ascii=False, indent=4)

        print(f"✓ 训练数据已保存到: {train_parquet_path}")
        print(f"✓ 训练数据已保存到: {train_json_path}")
        print(f"训练集样本数: {self.statistics['train_samples']}")

        # 保存验证集
        val_parquet_path = self.output_dir / "val.parquet"
        val_json_path = self.output_dir / "val.json"

        val_parquet = self.prepare_for_parquet(val_samples)
        df_val = pd.DataFrame(val_parquet)

        # 保存为 Parquet
        df_val.to_parquet(val_parquet_path, index=False)

        # 保存为 JSON
        with open(val_json_path, 'w', encoding='utf-8') as f:
            json.dump(val_parquet, f, ensure_ascii=False, indent=4)

        print(f"✓ 验证数据已保存到: {val_parquet_path}")
        print(f"✓ 验证数据已保存到: {val_json_path}")
        print(f"验证集样本数: {self.statistics['val_samples']}")

        # 计算处理时间
        end_time = datetime.now()
        self.statistics["processing_time"] = (end_time - start_time).total_seconds()
        print(f"处理时间: {self.statistics['processing_time']:.2f} 秒")


# ============================================================================
# Main
# ============================================================================

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="生成RL格式训练数据")
    parser.add_argument("--input_path", type=str, required=True, help="Input data path (JSON)")
    parser.add_argument("--output_dir", type=str, default="./data/RL_Data/output", help="Output directory")
    parser.add_argument("--data_base_path", type=str, default="./data/processed", help="Base path for image data")
    parser.add_argument("--val_ratio", type=float, default=0.05, help="验证集比例（默认0.05）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认42）")
    parser.add_argument("--prompt_mode", type=str, default="cls", choices=["cls", "mhalo"],
                        help="Prompt模式: cls(带类型分类) 或 mhalo(无类型)")

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("RL数据生成器 - Hallucination Detection")
    print("=" * 60)
    print(f"验证集比例: {args.val_ratio}")
    print(f"随机种子: {args.seed}")

    # 创建生成器
    generator = RLDataGenerator(
        input_path=args.input_path,
        output_dir=args.output_dir,
        data_base_path=args.data_base_path,
        val_ratio=args.val_ratio,
        seed=args.seed,
        prompt_mode=args.prompt_mode,
    )

    # 执行生成
    generator.process()

    print("\n" + "=" * 60)
    print("✓ RL数据生成完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
