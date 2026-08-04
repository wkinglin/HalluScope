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
Simplified Hallucination Detection Reward Function

简化版幻觉检测奖励函数，专注于位置检测：
1. 检测奖励 - 基于 IOU 的位置匹配
2. 数量一致性奖励 - 强制预测span数量与GT一致，防止hack
3. 格式奖励 - 确保输出格式正确
"""

import re
import math
import numpy as np
from typing import Any, Dict, List, Tuple
from dataclasses import dataclass

from scipy.optimize import linear_sum_assignment


# ============================================================================
# Metadata
# ============================================================================

REWARD_NAME = "hallucination_detection_simplified"
REWARD_TYPE = "batch"  # 支持批量计算


# ============================================================================
# Constants
# ============================================================================

# 有效的幻觉类型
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

    注意：大写的 <Hallucination> 不会被匹配，以限制模型输出格式

    Args:
        text: 带幻觉标签的文本

    Returns:
        幻觉片段列表
    """
    if not isinstance(text, str):
        return []

    # Extract content inside <Tagged_Text> tags
    tagged_match = re.search(r'<Tagged_Text>(.*?)</Tagged_Text>', text, re.DOTALL)
    if tagged_match:
        text = tagged_match.group(1)

    spans = []
    pattern = r'<hallucination(?:\s+type="([^"]+)")?>(.*?)</hallucination>'

    for match in re.finditer(pattern, text, re.DOTALL):
        hal_type = match.group(1) if match.group(1) else "Unknown"
        hal_content = match.group(2)

        prefix_text = text[:match.start()]
        prefix_clean = re.sub(r'<hallucination(?:\s+type="[^"]+")?>',  '', prefix_text)
        prefix_clean = re.sub(r'</hallucination>', '', prefix_clean)

        start_word = len(prefix_clean.split()) if prefix_clean.strip() else 0
        hal_words = hal_content.split()
        end_word = start_word + len(hal_words)

        if hal_content.strip():
            spans.append(HallucinationSpan(
                start=start_word,
                end=end_word,
                text=hal_content.strip(),
                hal_type=normalize_type(hal_type)
            ))

    spans.sort(key=lambda x: x.start)
    return spans


def calculate_span_iou(span1: HallucinationSpan, span2: HallucinationSpan) -> float:
    """计算两个片段的 IOU"""
    intersection_start = max(span1.start, span2.start)
    intersection_end = min(span1.end, span2.end)

    if intersection_end <= intersection_start:
        return 0.0

    intersection = intersection_end - intersection_start
    union = (span1.end - span1.start) + (span2.end - span2.start) - intersection

    return intersection / union if union > 0 else 0.0


def get_optimal_matches(
    pred_spans: List[HallucinationSpan],
    gt_spans: List[HallucinationSpan]
) -> List[Tuple[int, int, float]]:
    """
    使用匈牙利算法获取最优一对一匹配

    Args:
        pred_spans: 预测的幻觉片段列表
        gt_spans: 真实的幻觉片段列表

    Returns:
        匹配列表，每个元素为 (pred_idx, gt_idx, iou)
    """
    p = len(pred_spans)
    g = len(gt_spans)

    if p == 0 or g == 0:
        return []

    # 构建IoU矩阵和cost矩阵
    iou_matrix = np.zeros((p, g))
    cost_matrix = np.zeros((p, g))

    for i, pred_span in enumerate(pred_spans):
        for j, gt_span in enumerate(gt_spans):
            iou = calculate_span_iou(pred_span, gt_span)
            iou_matrix[i, j] = iou
            cost_matrix[i, j] = 1 - iou

    # 匈牙利算法求最优匹配
    pred_indices, gt_indices = linear_sum_assignment(cost_matrix)

    # 构建匹配结果
    matches = []
    for pi, gi in zip(pred_indices, gt_indices):
        iou = iou_matrix[pi, gi]
        matches.append((pi, gi, iou))

    return matches


# ============================================================================
# Core Reward Functions
# ============================================================================

def format_reward(response: str, ground_truth: str = "") -> float:
    """
    Format reward - check if output format is correct and text is preserved.

    Checks:
    1. <Tagged_Text> and </Tagged_Text> wrapper tags exist and are paired
    2. Hallucination tags are properly closed
    3. Types are valid
    4. No nested hallucination tags
    5. No empty content hallucination tags
    6. Text preservation: clean text must match ground_truth clean text

    Args:
        response: Model output text
        ground_truth: Ground truth tagged text for text preservation check

    Returns:
        Format reward score (0 or 1)
    """

    if not response or not isinstance(response, str):
        return 0.0

    errors = 0

    # 0. Check <Tagged_Text> wrapper tags
    tagged_open = len(re.findall(r'<Tagged_Text>', response))
    tagged_close = len(re.findall(r'</Tagged_Text>', response))
    if tagged_open != 1 or tagged_close != 1:
        errors += abs(tagged_open - 1) + abs(tagged_close - 1)

    # 1. Check hallucination tags are properly closed
    open_tags = len(re.findall(r'<hallucination(?:\s+type="[^"]+")?>', response))
    close_tags = len(re.findall(r'</hallucination>', response))
    errors += abs(open_tags - close_tags)

    # 2. Check types are valid
    type_pattern = r'<hallucination\s+type="([^"]+)">'
    types = re.findall(type_pattern, response)
    for t in types:
        if normalize_type(t) == "Unknown":
            errors += 1

    # 3. Check nested hallucination tags
    nested_pattern = r'<hallucination[^>]*>(?:(?!</hallucination>).)*<hallucination[^>]*>'
    nested_count = len(re.findall(nested_pattern, response, re.DOTALL))
    errors += nested_count

    # 4. Check empty content hallucination tags
    empty_pattern = r'<hallucination(?:\s+type="[^"]+")?>\s*</hallucination>'
    empty_count = len(re.findall(empty_pattern, response))
    errors += empty_count

    # 5. Text preservation: clean text must match ground_truth
    if ground_truth:
        pred_clean = strip_tags(response)
        gt_clean = strip_tags(ground_truth)
        if pred_clean != gt_clean:
            errors += 1

    return 1.0 if errors == 0 else 0.0


def count_penalty(pred_count: int, gt_count: int) -> float:
    """
    Count penalty based on absolute difference.

    R_count = exp(-(p - g)^2 / g)

    Args:
        pred_count: Number of predicted spans (p)
        gt_count: Number of ground truth spans (g)

    Returns:
        Count consistency score [0, 1], 1.0 when p == g
    """
    if pred_count == 0 and gt_count == 0:
        return 1.0
    if gt_count == 0:
        return 0.0

    return math.exp(-(pred_count - gt_count) ** 2 / gt_count)


def detection_reward(
    response: str,
    ground_truth: str,
) -> Tuple[float, float]:
    """
    Soft-IoU detection reward with count penalty.

    R_det = R_content × exp(-λ * (log(p/g))^2)

    R_content uses soft IoU matching (no hard threshold):
    1. Hungarian algorithm for optimal one-to-one matching
    2. Sum ALL matched IoU values (partial matches contribute proportionally)
    3. R_content = iou_sum / g (denominator is GT count, not min(p,g))
       This ensures adding a correct span never decreases R_content.

    Args:
        response: Model predicted tagged text
        ground_truth: Ground truth tagged text

    Returns:
        (detection_score, count_penalty_score)
    """
    pred_spans = extract_hallucination_spans(response)
    gt_spans = extract_hallucination_spans(ground_truth)

    p = len(pred_spans)
    g = len(gt_spans)

    if p == 0 and g == 0:
        return 1.0, 1.0

    if p == 0 or g == 0:
        return 0.0, 0.0

    matches = get_optimal_matches(pred_spans, gt_spans)

    iou_sum = sum(iou for _, _, iou in matches)

    r_content = iou_sum / g

    count_penalty_score = count_penalty(p, g)

    final_score = r_content * count_penalty_score

    return final_score, count_penalty_score


# ============================================================================
# Main Compute Function (EasyR1 Interface)
# ============================================================================

def compute_score(
    reward_inputs: List[Dict[str, Any]],
) -> List[Dict[str, float]]:
    """
    Compute reward scores (batch interface).

    R = R_format × R_det
    R_det = (iou_sum / g) × exp(-(p-g)²/g)

    Args:
        reward_inputs: List of dicts with "response" and "ground_truth"

    Returns:
        List of score dicts with overall, format, detection, count
    """
    scores = []

    for reward_input in reward_inputs:
        response = reward_input.get("response", "")
        ground_truth = reward_input.get("ground_truth", "")

        format_score = format_reward(response, ground_truth)
        detection_score, count_score = detection_reward(
            response,
            ground_truth,
        )

        overall = format_score * detection_score

        scores.append({
            "overall": overall,
            "format": format_score,
            "detection": detection_score,
            "count": count_score,
        })

    return scores
