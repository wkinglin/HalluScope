# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Hallucination Classification-Only Reward Function

在 hallucination_detection_and_classification.py 的基础上移除检测 reward，
仅保留：
1. 分类奖励 - 基于最优一对一 IoU 匹配的类型匹配得分
2. 格式奖励 - 确保输出格式正确且原文保持不变

最终奖励：
    R = format * classification
"""

import re
import numpy as np
from typing import Any, Dict, List, Tuple
from dataclasses import dataclass

from scipy.optimize import linear_sum_assignment


# ============================================================================
# Metadata
# ============================================================================

REWARD_NAME = "hallucination_classification_only"
REWARD_TYPE = "batch"


# ============================================================================
# Constants
# ============================================================================

VALID_HALLUCINATION_TYPES = {
    "Object", "OCR",
    "Numerical_Attribute", "Color_Attribute", "Shape_Attribute", "Spatial_Attribute",
    "Numerical_Relation", "Spatial_Relation",
    "Logical_Error", "Calculation_Error", "Knowledge_Error", "Query_Misunderstanding"
}


# ============================================================================
# Data Structures
# ============================================================================

@dataclass
class HallucinationSpan:
    """幻觉标注片段"""
    start: int
    end: int
    text: str
    hal_type: str


# ============================================================================
# Helper Functions
# ============================================================================

def strip_tags(text: str) -> str:
    """Strip all markup tags and normalize whitespace to get clean text."""
    tagged_match = re.search(r'<Tagged_Text>(.*?)</Tagged_Text>', text, re.DOTALL)
    if tagged_match:
        text = tagged_match.group(1)
    text = re.sub(r'<hallucination[^>]*>', '', text)
    text = re.sub(r'</hallucination>', '', text)
    text = re.sub(r'</?Tagged_Text>', '', text)
    return ' '.join(text.split())


def normalize_type(hal_type: str) -> str:
    """标准化幻觉类型名称"""
    if not hal_type:
        return "Unknown"
    if hal_type in VALID_HALLUCINATION_TYPES:
        return hal_type
    return "Unknown"


def extract_hallucination_spans(text: str) -> List[HallucinationSpan]:
    """
    从带标签的文本中提取幻觉片段

    支持以下格式（仅小写）：
    1. <hallucination type="Object">content</hallucination>
    2. <hallucination>content</hallucination>
    """
    if not isinstance(text, str):
        return []

    tagged_match = re.search(r'<Tagged_Text>(.*?)</Tagged_Text>', text, re.DOTALL)
    if tagged_match:
        text = tagged_match.group(1)

    spans = []
    pattern = r'<hallucination(?:\s+type="([^"]+)")?>(.*?)</hallucination>'

    for match in re.finditer(pattern, text, re.DOTALL):
        hal_type = match.group(1) if match.group(1) else "Unknown"
        hal_content = match.group(2)

        prefix_text = text[:match.start()]
        prefix_clean = re.sub(r'<hallucination(?:\s+type="[^"]+")?>', '', prefix_text)
        prefix_clean = re.sub(r'</hallucination>', '', prefix_clean)

        start_word = len(prefix_clean.split()) if prefix_clean.strip() else 0
        hal_words = hal_content.split()
        end_word = start_word + len(hal_words)

        if hal_content.strip():
            spans.append(HallucinationSpan(
                start=start_word,
                end=end_word,
                text=hal_content.strip(),
                hal_type=normalize_type(hal_type),
            ))

    spans.sort(key=lambda x: x.start)
    return spans


def calculate_span_iou(span1: HallucinationSpan, span2: HallucinationSpan) -> float:
    """计算两个片段的 IoU"""
    intersection_start = max(span1.start, span2.start)
    intersection_end = min(span1.end, span2.end)

    if intersection_end <= intersection_start:
        return 0.0

    intersection = intersection_end - intersection_start
    union = (span1.end - span1.start) + (span2.end - span2.start) - intersection

    return intersection / union if union > 0 else 0.0


def get_optimal_matches(
    pred_spans: List[HallucinationSpan],
    gt_spans: List[HallucinationSpan],
) -> List[Tuple[int, int, float]]:
    """
    使用匈牙利算法获取最优一对一匹配

    Returns:
        匹配列表，每个元素为 (pred_idx, gt_idx, iou)
    """
    p = len(pred_spans)
    g = len(gt_spans)

    if p == 0 or g == 0:
        return []

    iou_matrix = np.zeros((p, g))
    cost_matrix = np.zeros((p, g))

    for i, pred_span in enumerate(pred_spans):
        for j, gt_span in enumerate(gt_spans):
            iou = calculate_span_iou(pred_span, gt_span)
            iou_matrix[i, j] = iou
            cost_matrix[i, j] = 1 - iou

    pred_indices, gt_indices = linear_sum_assignment(cost_matrix)

    matches = []
    for pi, gi in zip(pred_indices, gt_indices):
        matches.append((pi, gi, iou_matrix[pi, gi]))

    return matches


# ============================================================================
# Core Reward Functions
# ============================================================================

def format_reward(response: str, ground_truth: str = "") -> float:
    """
    Format reward - check if output format is correct and text is preserved.

    Returns:
        1.0 if no format/text-preservation errors, else 0.0
    """
    if not response or not isinstance(response, str):
        return 0.0

    errors = 0

    tagged_open = len(re.findall(r'<Tagged_Text>', response))
    tagged_close = len(re.findall(r'</Tagged_Text>', response))
    if tagged_open != 1 or tagged_close != 1:
        errors += abs(tagged_open - 1) + abs(tagged_close - 1)

    open_tags = len(re.findall(r'<hallucination(?:\s+type="[^"]+")?>', response))
    close_tags = len(re.findall(r'</hallucination>', response))
    errors += abs(open_tags - close_tags)

    type_pattern = r'<hallucination\s+type="([^"]+)">'
    for hal_type in re.findall(type_pattern, response):
        if normalize_type(hal_type) == "Unknown":
            errors += 1

    nested_pattern = r'<hallucination[^>]*>(?:(?!</hallucination>).)*<hallucination[^>]*>'
    errors += len(re.findall(nested_pattern, response, re.DOTALL))

    empty_pattern = r'<hallucination(?:\s+type="[^"]+")?>\s*</hallucination>'
    errors += len(re.findall(empty_pattern, response))

    if ground_truth:
        pred_clean = strip_tags(response)
        gt_clean = strip_tags(ground_truth)
        if pred_clean != gt_clean:
            errors += 1

    return 1.0 if errors == 0 else 0.0


def classification_reward(response: str, ground_truth: str) -> float:
    """
    Soft classification reward - IoU-weighted type matching.

    R_cls = sum(IoU for type-matched pairs) / g
    """
    pred_spans = extract_hallucination_spans(response)
    gt_spans = extract_hallucination_spans(ground_truth)

    p = len(pred_spans)
    g = len(gt_spans)

    if p == 0 and g == 0:
        return 1.0

    if p == 0 or g == 0:
        return 0.0

    matches = get_optimal_matches(pred_spans, gt_spans)
    if not matches:
        return 0.0

    total_score = 0.0
    for pred_idx, gt_idx, iou in matches:
        if iou > 0 and pred_spans[pred_idx].hal_type == gt_spans[gt_idx].hal_type:
            total_score += iou

    return total_score / g


# ============================================================================
# Main Compute Function (EasyR1 Interface)
# ============================================================================

def compute_score(
    reward_inputs: List[Dict[str, Any]],
) -> List[Dict[str, float]]:
    """
    Compute classification-only reward scores.

    R = format * classification
    """
    scores = []

    for reward_input in reward_inputs:
        response = reward_input.get("response", "")
        ground_truth = reward_input.get("ground_truth", "")

        format_score = format_reward(response, ground_truth)
        classification_score = classification_reward(response, ground_truth)
        overall = format_score * classification_score

        scores.append({
            "overall": overall,
            "format": format_score,
            "classification": classification_score,
        })

    return scores
