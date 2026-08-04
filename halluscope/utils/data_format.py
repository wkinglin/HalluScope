#!/usr/bin/env python3
"""
统一数据格式定义 - Unified Data Format for MH Pipeline

贯穿整个数据处理pipeline（Step 1-4）的统一、扁平化数据格式。
所有步骤使用相同的字段结构，避免嵌套和复杂性。

作者：WK, Antigravity
日期：2026-01-23
"""

from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Any
from enum import Enum
from pathlib import Path
import json
import pandas as pd
import numpy as np

# ============================================================================
# 预定义的幻觉类型
# ============================================================================

HALLUCINATION_TYPES = [
    # Perception-based
    'Object',
    'OCR',
    'Numerical_Attribute',
    'Color_Attribute',
    'Shape_Attribute',
    'Spatial_Attribute',
    # Reasoning-based
    'Logical_Error',
    'Calculation_Error',
    'Knowledge_Error',
    'Query_Misunderstanding',
    'Numerical_Relation',
    'Spatial_Relation'
]

# ============================================================================
# 枚举定义
# ============================================================================

class HallucinationType(Enum):
    """幻觉类型枚举（标准12类）"""
    # 感知幻觉 (Perception)
    OBJECT = "Object"
    OCR = "OCR"
    NUMERICAL_ATTRIBUTE = "Numerical_Attribute"
    COLOR_ATTRIBUTE = "Color_Attribute"
    SHAPE_ATTRIBUTE = "Shape_Attribute"
    SPATIAL_ATTRIBUTE = "Spatial_Attribute"

    # 推理幻觉 (Reasoning)
    LOGICAL_ERROR = "Logical_Error"
    CALCULATION_ERROR = "Calculation_Error"
    KNOWLEDGE_ERROR = "Knowledge_Error"
    QUERY_MISUNDERSTANDING = "Query_Misunderstanding"
    NUMERICAL_RELATION = "Numerical_Relation"
    SPATIAL_RELATION = "Spatial_Relation"

    @classmethod
    def get_valid_types(cls) -> set:
        """获取所有有效的类型值"""
        return {member.value for member in cls}

    @classmethod
    def is_valid(cls, type_str: str) -> bool:
        """检查字符串是否为有效类型"""
        return type_str in cls.get_valid_types()


# ============================================================================
# 统一数据格式（扁平化设计）
# ============================================================================

@dataclass
class DataSample:
    """
    统一样本格式 - 扁平化设计，贯穿整个Pipeline

    所有步骤共享相同的字段结构，字段会随着pipeline进展逐步填充。
    命名约定：
    - 无前缀: 核心字段（所有步骤）
    - original_*: 原始值（用于对比）
    - hallucination_*: 幻觉相关字段（Step 2填充）
    - verified_*: 验证相关字段（Step 4填充）
    """

    # ==================== 核心字段（所有步骤共享） ====================
    id: str                                    # 唯一标识符
    source: str                                # 数据来源
    question: str                              # 问题文本
    answer: str                                # 当前答案

    # ==================== 问题元数据 ====================
    question_type: str = "open-ending"         # 问题类型: MCQ / open-ending
    choices: Optional[List[str]] = None        # 选项列表（MCQ）
    image_paths: List[str] = field(default_factory=list)  # 图像路径

    # ==================== 分类信息 ====================
    split: str = "train"                       # 数据集划分
    subject: Optional[str] = None              # 学科
    language: str = "en"                       # 语言

    # ==================== 原始值（用于对比和追溯） ====================
    original_answer: Optional[str] = None      # 原始答案
    original_question_type: Optional[str] = None  # 原始问题类型
    original_choices: Optional[List[str]] = None  # 原始选项

    # ==================== 模型回答相关 ====================
    model_name: Optional[str] = None           # 生成答案的模型名称
    model_answer: Optional[str] = None         # 模型生成的答案
    is_correct: Optional[bool] = None        # 答案是否正确

    # ==================== 幻觉相关（Step 2填充） ====================
    hallucination_types: List[str] = field(default_factory=list)  # 实际注入的幻觉类型列表
    hallucinated_answer: Optional[str] = None  # 幻觉答案（带标签）

    # CoT相关
    cot_thinking: Optional[str] = None         # CoT思维过程
    cot_model_answer: Optional[str] = None     # CoT模型答案

    # ==================== 验证相关（Step 4填充） ====================
    verified: bool = False                     # 是否通过验证
    quality_passed: Optional[bool] = False      # 质量检查是否通过
    quality_scores: Optional[Dict[str, int]] = None  # 质量评分 (Clarity, Fluency, Coherence)
    quality_reason: Optional[str] = None       # 质量检查原因
    tag_passed: Optional[bool] = False          # 标签检查是否通过
    tag_reason: Optional[str] = None           # 标签检查原因

    # ==================== 元数据 ====================
    metadata: Dict[str, Any] = field(default_factory=dict)  # 扩展元数据

    def to_dict(self) -> Dict:
        """转换为字典"""
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """转换为JSON字符串"""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_dict(cls, data: Dict) -> 'DataSample':
        """从字典创建实例"""
        # 处理默认值
        if 'image_paths' not in data:
            data['image_paths'] = []
        if 'hallucination_types' not in data:
            data['hallucination_types'] = []
        if 'metadata' not in data:
            data['metadata'] = {}
        return cls(**data)


# ============================================================================
# 辅助函数
# ============================================================================

def create_base_sample(
    id: str,
    source: str,
    question: str,
    answer: str,
    **kwargs
) -> DataSample:
    """
    创建基础样本

    Args:
        id: 样本ID
        source: 数据来源
        question: 问题
        answer: 答案
        **kwargs: 其他可选参数

    Returns:
        DataSample 实例
    """
    return DataSample(
        id=id,
        source=source,
        question=question,
        answer=answer,
        original_answer=answer,
        **kwargs
    )


# ============================================================================
# 统一序列化工具函数
# ============================================================================

# 需要在 Parquet 中序列化为 JSON 字符串的列
JSON_COLUMNS = [
    'hallucination_types',
    'metadata',
    'choices',
    'original_choices',
    'image_paths',
    'quality_scores',
    'verification_info'
]


def serialize_value(obj: Any) -> Any:
    """
    递归序列化对象，处理 numpy 数组和复杂类型

    Args:
        obj: 任意 Python 对象

    Returns:
        可 JSON 序列化的对象
    """
    # 先处理数组类型（避免 pd.isna 对数组返回数组）
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    # 检查是否是标量值的 NaN/None（避免对数组使用 pd.isna）
    elif obj is None:
        return None
    elif isinstance(obj, float) and pd.isna(obj):
        return None
    elif hasattr(obj, '__iter__') and not isinstance(obj, (str, dict)):
        # 处理列表等可迭代对象
        if isinstance(obj, list):
            return [serialize_value(item) for item in obj]
        else:
            # 其他可迭代对象转换为列表
            return [serialize_value(item) for item in obj]
    elif isinstance(obj, dict):
        return {k: serialize_value(v) for k, v in obj.items()}
    else:
        return obj


def deserialize_json_field(value: Any) -> Any:
    """
    反序列化 JSON 字符串字段

    Args:
        value: 可能是 JSON 字符串的值

    Returns:
        反序列化后的对象
    """
    # 如果是字符串类型，尝试解析 JSON
    if isinstance(value, str) and value.strip():
        parsed = value
        for _ in range(3):
            if not (isinstance(parsed, str) and parsed.strip()):
                break
            try:
                next_value = json.loads(parsed)
            except (json.JSONDecodeError, ValueError):
                break
            if next_value == parsed:
                break
            parsed = next_value
        return parsed
    # 如果是 None、NaN 或 pd.NA，返回 None
    elif value is None or (isinstance(value, float) and pd.isna(value)) or value is pd.NA:
        return None
    # 其他情况（包括列表、字典、数组等），直接返回原值
    else:
        return value


def prepare_dataframe_for_parquet(
    df: pd.DataFrame,
    json_columns: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    准备 DataFrame 以保存为 Parquet 格式

    将复杂类型（列表、字典）转换为 JSON 字符串，避免 PyArrow 类型错误

    Args:
        df: 原始 DataFrame
        json_columns: 需要序列化的列名列表，默认使用 JSON_COLUMNS

    Returns:
        处理后的 DataFrame
    """
    if json_columns is None:
        json_columns = JSON_COLUMNS

    df_clean = df.copy()

    for col in json_columns:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].apply(
                lambda x: json.dumps(serialize_value(x), ensure_ascii=False)
                if x is not None and not (isinstance(x, float) and pd.isna(x))
                else None
            )

    return df_clean


def load_dataframe_from_parquet(
    file_path: str,
    json_columns: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    从 Parquet 文件加载 DataFrame 并反序列化 JSON 字段

    Args:
        file_path: Parquet 文件路径
        json_columns: 需要反序列化的列名列表，默认使用 JSON_COLUMNS

    Returns:
        反序列化后的 DataFrame
    """
    if json_columns is None:
        json_columns = JSON_COLUMNS

    df = pd.read_parquet(file_path)

    for col in json_columns:
        if col in df.columns:
            df[col] = df[col].apply(deserialize_json_field)

    return df


def serialize_dataframe_records(df: pd.DataFrame) -> List[Dict]:
    """
    将 DataFrame 转换为可序列化的字典列表（用于保存 JSON）

    Args:
        df: DataFrame

    Returns:
        序列化后的字典列表
    """
    return [serialize_value(record) for record in df.to_dict('records')]


def save_dataframe(
    df: pd.DataFrame,
    output_dir: str,
    base_name: str,
    save_parquet: bool = True,
    save_json: bool = True,
    json_columns: Optional[List[str]] = None
):
    """
    统一保存 DataFrame 为 Parquet 和/或 JSON 格式

    Args:
        df: 要保存的 DataFrame
        output_dir: 输出目录
        base_name: 基础文件名（不含扩展名）
        save_parquet: 是否保存 Parquet 文件
        save_json: 是否保存 JSON 文件
        json_columns: 需要序列化的列名列表
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if json_columns is None:
        json_columns = JSON_COLUMNS

    # 保存 Parquet
    if save_parquet:
        parquet_path = output_path / f"{base_name}.parquet"
        df_parquet = prepare_dataframe_for_parquet(df, json_columns)
        df_parquet.to_parquet(parquet_path, index=False, engine='pyarrow')
        print(f"✓ 保存 Parquet: {parquet_path}")

    # 保存 JSON
    if save_json:
        json_path = output_path / f"{base_name}.json"
        serialized_data = serialize_dataframe_records(df)
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(serialized_data, f, ensure_ascii=False, indent=2)
        print(f"✓ 保存 JSON: {json_path}")


def load_dataframe(
    file_path: str,
    json_columns: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    统一加载 DataFrame（自动检测文件格式并处理序列化）

    Args:
        file_path: 文件路径（.parquet, .json, .jsonl）
        json_columns: 需要反序列化的列名列表

    Returns:
        加载后的 DataFrame
    """
    file_path = Path(file_path)

    if file_path.suffix == '.parquet':
        return load_dataframe_from_parquet(str(file_path), json_columns)
    elif file_path.suffix == '.json':
        return pd.read_json(file_path)
    elif file_path.suffix == '.jsonl':
        return pd.read_json(file_path, lines=True)
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")


# 导出
__all__ = [
    'DataSample',
    'HallucinationType',
    'create_base_sample',
    'serialize_value',
    'deserialize_json_field',
    'prepare_dataframe_for_parquet',
    'load_dataframe_from_parquet',
    'serialize_dataframe_records',
    'save_dataframe',
    'load_dataframe',
    'JSON_COLUMNS',
]
