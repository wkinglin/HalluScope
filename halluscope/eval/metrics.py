#!/usr/bin/env python3
"""
幻觉检测评测指标模块

实现 METRIC.MD 中定义的所有评测指标：
1. F1-M：基于包含关系的原始F1指标
2. F1-IoU：基于IoU硬匹配的F1指标（阈值0.5）
3. Soft-IoU F1：基于IoU软匹配的F1指标
4. 幻觉类型分类指标：Macro-F1等

修改说明：
- 所有指标基于token（词）级别计算，而非字符级别
- 排除标点符号和空白token
- PMR/PMP计算修正，最大值为1
- 支持停用词过滤（可选）

作者：WK
日期：2026-01-27
更新：2026-02-04 - 添加停用词控制参数
"""

import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from typing import List, Dict, Tuple, Optional, Set
from scipy.optimize import linear_sum_assignment
from dataclasses import dataclass, field
from collections import defaultdict

from halluscope.utils.data_format import HALLUCINATION_TYPES


# ============================================================================
# Stopwords
# ============================================================================

def _load_stopwords():
    try:
        english_stopwords = set(stopwords.words('english'))
        chinese_stopwords = set(stopwords.words('chinese'))
    except LookupError:
        nltk.download('stopwords', quiet=True)
        english_stopwords = set(stopwords.words('english'))
        chinese_stopwords = set(stopwords.words('chinese'))

    return english_stopwords | chinese_stopwords

_ALL_STOPWORDS = None

def get_stopwords() -> Set[str]:
    global _ALL_STOPWORDS
    if _ALL_STOPWORDS is None:
        _ALL_STOPWORDS = _load_stopwords()
    return _ALL_STOPWORDS

_REMOVE_STOPWORDS = False


def set_remove_stopwords(remove: bool):
    global _REMOVE_STOPWORDS
    _REMOVE_STOPWORDS = remove


def get_remove_stopwords() -> bool:
    return _REMOVE_STOPWORDS


# ============================================================================
# Token Processing
# ============================================================================

def tokenize(text: str, remove_stopwords: Optional[bool] = None) -> List[str]:
    if not text:
        return []

    should_remove = remove_stopwords if remove_stopwords is not None else _REMOVE_STOPWORDS

    raw_tokens = text.split()

    valid_tokens = []

    stopwords_set = get_stopwords() if should_remove else None

    for token in raw_tokens:
        cleaned = re.sub(r'^[^\w]+|[^\w]+$', '', token)
        if cleaned and re.search(r'[a-zA-Z0-9\u4e00-\u9fff]', cleaned):
            cleaned_lower = cleaned.lower()

            if should_remove and cleaned_lower in stopwords_set:
                continue

            valid_tokens.append(cleaned_lower)

    return valid_tokens


def tokens_to_set(text: str, remove_stopwords: Optional[bool] = None) -> Set[str]:
    return set(tokenize(text, remove_stopwords))


# ============================================================================
# Data Structures
# ============================================================================

@dataclass
class HallucinationSpan:
    start: int
    end: int
    text: str
    type: str
    _tokens: List[str] = field(default=None, repr=False, compare=False)
    _tokens_no_stopwords: List[str] = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self._tokens is None:
            self._tokens = tokenize(self.text, remove_stopwords=False)
        if self._tokens_no_stopwords is None:
            self._tokens_no_stopwords = tokenize(self.text, remove_stopwords=True)

    @property
    def tokens(self) -> List[str]:
        if _REMOVE_STOPWORDS:
            if self._tokens_no_stopwords is None:
                self._tokens_no_stopwords = tokenize(self.text, remove_stopwords=True)
            return self._tokens_no_stopwords
        else:
            if self._tokens is None:
                self._tokens = tokenize(self.text, remove_stopwords=False)
            return self._tokens

    @property
    def token_set(self) -> Set[str]:
        return set(self.tokens)

    @property
    def token_count(self) -> int:
        return len(self.tokens)

    @property
    def length(self) -> int:
        return self.end - self.start

    def __hash__(self):
        return hash((self.start, self.end, self.text, self.type))


# ============================================================================
# Token-level Span Operations
# ============================================================================

def compute_token_intersection(span1: HallucinationSpan, span2: HallucinationSpan) -> int:
    overlap_start = max(span1.start, span2.start)
    overlap_end = min(span1.end, span2.end)

    if overlap_end <= overlap_start:
        return 0

    common_tokens = span1.token_set & span2.token_set
    return len(common_tokens)


def compute_token_union(span1: HallucinationSpan, span2: HallucinationSpan) -> int:
    all_tokens = span1.token_set | span2.token_set
    return len(all_tokens)


def compute_iou(span1: HallucinationSpan, span2: HallucinationSpan) -> float:
    intersection = compute_token_intersection(span1, span2)
    union = compute_token_union(span1, span2)
    if union == 0:
        return 0.0
    return intersection / union


# ============================================================================
# Span Creation Helpers
# ============================================================================

def create_spans_from_tags(
    original_text: str,
    hallucinations: List[Dict[str, str]]
) -> List[HallucinationSpan]:
    spans = []
    search_start = 0

    for h in hallucinations:
        text = h.get('text', h.get('content', ''))
        h_type = h.get('type', 'Unknown')

        idx = original_text.find(text, search_start)
        if idx == -1:
            idx = original_text.find(text)

        if idx != -1:
            span = HallucinationSpan(
                start=idx,
                end=idx + len(text),
                text=text,
                type=h_type
            )
            spans.append(span)

    return spans


def create_spans_from_text_list(
    texts: List[str],
    types: List[str],
    original_text: str
) -> List[HallucinationSpan]:
    hallucinations = [{'text': t, 'type': tp} for t, tp in zip(texts, types)]
    return create_spans_from_tags(original_text, hallucinations)


# ============================================================================
# F1-M Metric (Token Overlap)
# ============================================================================

def compute_pmr(gold_span: HallucinationSpan, pred_spans: List[HallucinationSpan]) -> float:
    if gold_span.token_count == 0:
        return 0.0

    max_ratio = 0.0
    for pred in pred_spans:
        intersection = compute_token_intersection(pred, gold_span)
        ratio = intersection / gold_span.token_count
        max_ratio = max(max_ratio, ratio)

    return min(max_ratio, 1.0)


def compute_pmp(pred_span: HallucinationSpan, gold_spans: List[HallucinationSpan]) -> float:
    if pred_span.token_count == 0:
        return 0.0

    max_ratio = 0.0
    for gold in gold_spans:
        intersection = compute_token_intersection(pred_span, gold)
        ratio = intersection / pred_span.token_count
        max_ratio = max(max_ratio, ratio)

    return min(max_ratio, 1.0)


def compute_f1_m(
    pred_spans: List[HallucinationSpan],
    gold_spans: List[HallucinationSpan]
) -> Dict[str, float]:
    if len(gold_spans) == 0 and len(pred_spans) == 0:
        return {'precision': 1.0, 'recall': 1.0, 'f1': 1.0}

    if len(gold_spans) == 0:
        return {'precision': 0.0, 'recall': 1.0, 'f1': 0.0}

    if len(pred_spans) == 0:
        return {'precision': 1.0, 'recall': 0.0, 'f1': 0.0}

    recall_sum = sum(compute_pmr(g, pred_spans) for g in gold_spans)
    recall = recall_sum / len(gold_spans)

    precision_sum = sum(compute_pmp(p, gold_spans) for p in pred_spans)
    precision = precision_sum / len(pred_spans)

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


# ============================================================================
# F1-IoU Metric (Hard Matching, IoU >= 0.5)
# ============================================================================

def build_iou_matrix(
    pred_spans: List[HallucinationSpan],
    gold_spans: List[HallucinationSpan]
) -> np.ndarray:
    n = len(pred_spans)
    m = len(gold_spans)

    if n == 0 or m == 0:
        return np.zeros((max(n, 1), max(m, 1)))

    iou_matrix = np.zeros((n, m))
    for i, pred in enumerate(pred_spans):
        for j, gold in enumerate(gold_spans):
            iou_matrix[i, j] = compute_iou(pred, gold)

    return iou_matrix


def hungarian_matching(
    cost_matrix: np.ndarray,
    maximize: bool = True
) -> List[Tuple[int, int]]:
    if cost_matrix.size == 0:
        return []

    if maximize:
        cost_matrix = -cost_matrix

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    return list(zip(row_ind.tolist(), col_ind.tolist()))


def compute_f1_iou(
    pred_spans: List[HallucinationSpan],
    gold_spans: List[HallucinationSpan],
    iou_threshold: float = 0.5
) -> Dict[str, float]:
    n = len(pred_spans)
    m = len(gold_spans)

    if n == 0 and m == 0:
        return {'precision': 1.0, 'recall': 1.0, 'f1': 1.0, 'matched_count': 0}

    if n == 0 or m == 0:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'matched_count': 0}

    iou_matrix = build_iou_matrix(pred_spans, gold_spans)

    binary_matrix = (iou_matrix >= iou_threshold).astype(float)

    matches = hungarian_matching(binary_matrix, maximize=True)

    matched_count = sum(
        1 for i, j in matches
        if i < n and j < m and iou_matrix[i, j] >= iou_threshold
    )

    f1 = 2 * matched_count / (n + m) if (n + m) > 0 else 0.0
    precision = matched_count / n if n > 0 else 0.0
    recall = matched_count / m if m > 0 else 0.0

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'matched_count': matched_count
    }


# ============================================================================
# Soft-IoU F1 Metric
# ============================================================================

def compute_optimal_matching(
    pred_spans: List[HallucinationSpan],
    gold_spans: List[HallucinationSpan]
) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    iou_matrix = build_iou_matrix(pred_spans, gold_spans)

    if len(pred_spans) == 0 or len(gold_spans) == 0:
        return [], iou_matrix

    matches = hungarian_matching(iou_matrix, maximize=True)

    return matches, iou_matrix


def compute_soft_iou_f1(
    pred_spans: List[HallucinationSpan],
    gold_spans: List[HallucinationSpan]
) -> Dict[str, float]:
    n = len(pred_spans)
    m = len(gold_spans)

    if n == 0 and m == 0:
        return {
            'precision': 1.0,
            'recall': 1.0,
            'f1': 1.0,
            'iou_sum': 0.0,
            'matches': []
        }

    if n == 0 or m == 0:
        return {
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0,
            'iou_sum': 0.0,
            'matches': []
        }

    matches, iou_matrix = compute_optimal_matching(pred_spans, gold_spans)

    iou_sum = sum(
        iou_matrix[i, j] for i, j in matches
        if i < n and j < m
    )

    precision = iou_sum / n
    recall = iou_sum / m

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'iou_sum': iou_sum,
        'matches': matches
    }


# ============================================================================
# Type Classification Metrics
# ============================================================================

def compute_type_classification_metrics(
    pred_spans: List[HallucinationSpan],
    gold_spans: List[HallucinationSpan],
    all_types: Optional[List[str]] = None
) -> Dict[str, Dict[str, float]]:
    matches, iou_matrix = compute_optimal_matching(pred_spans, gold_spans)

    if all_types is None:
        all_types = set()
        for span in pred_spans + gold_spans:
            all_types.add(span.type)
        all_types = list(all_types)

    type_stats = {t: {'tp': 0, 'fp': 0, 'fn': 0} for t in all_types}

    matched_pred_indices = set()
    matched_gold_indices = set()

    for i, j in matches:
        if i < len(pred_spans) and j < len(gold_spans):
            iou = iou_matrix[i, j]
            if iou > 0:
                pred_type = pred_spans[i].type
                gold_type = gold_spans[j].type

                matched_pred_indices.add(i)
                matched_gold_indices.add(j)

                if pred_type == gold_type:
                    if pred_type in type_stats:
                        type_stats[pred_type]['tp'] += 1
                    else:
                        type_stats[pred_type] = {'tp': 1, 'fp': 0, 'fn': 0}
                else:
                    if pred_type in type_stats:
                        type_stats[pred_type]['fp'] += 1
                    else:
                        type_stats[pred_type] = {'tp': 0, 'fp': 1, 'fn': 0}

                    if gold_type in type_stats:
                        type_stats[gold_type]['fn'] += 1
                    else:
                        type_stats[gold_type] = {'tp': 0, 'fp': 0, 'fn': 1}

    for i, pred in enumerate(pred_spans):
        if i not in matched_pred_indices:
            if pred.type in type_stats:
                type_stats[pred.type]['fp'] += 1
            else:
                type_stats[pred.type] = {'tp': 0, 'fp': 1, 'fn': 0}

    for j, gold in enumerate(gold_spans):
        if j not in matched_gold_indices:
            if gold.type in type_stats:
                type_stats[gold.type]['fn'] += 1
            else:
                type_stats[gold.type] = {'tp': 0, 'fp': 0, 'fn': 1}

    results = {}
    f1_scores = []

    for t, stats in type_stats.items():
        tp = stats['tp']
        fp = stats['fp']
        fn = stats['fn']

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0

        results[t] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'tp': tp,
            'fp': fp,
            'fn': fn
        }

        if tp + fn > 0:
            f1_scores.append(f1)

    macro_f1 = np.mean(f1_scores) if f1_scores else 0.0

    results['macro'] = {
        'macro_f1': macro_f1,
        'num_types': len(f1_scores)
    }

    return results

# ============================================================================
# Exact Match Metric
# ============================================================================

def normalize_text(text: str) -> str:
    import re
    return re.sub(r'\s+', ' ', text.lower().strip())


def compute_exact_match(
    pred_tags: List[HallucinationSpan],
    gold_tags: List[HallucinationSpan]
) -> Dict[str, float]:
    pred_set = {(t.type, normalize_text(t.text)) for t in pred_tags}
    gold_set = {(t.type, normalize_text(t.text)) for t in gold_tags}

    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {'precision': precision, 'recall': recall, 'f1': f1, 'tp': tp, 'fp': fp, 'fn': fn}

# ============================================================================
# Combined Evaluation
# ============================================================================

def evaluate_all_metrics(
    pred_spans: List[HallucinationSpan],
    gold_spans: List[HallucinationSpan],
    all_types: Optional[List[str]] = None,
    iou_threshold: float = 0.5,
    remove_stopwords: Optional[bool] = None
) -> Dict[str, any]:
    original_setting = get_remove_stopwords()
    if remove_stopwords is not None:
        set_remove_stopwords(remove_stopwords)

    try:
        results = {
            'exact_match': compute_exact_match(pred_spans, gold_spans),
            'f1_m': compute_f1_m(pred_spans, gold_spans),
            'f1_iou': compute_f1_iou(pred_spans, gold_spans, iou_threshold),
            'soft_iou_f1': compute_soft_iou_f1(pred_spans, gold_spans),
            'type_classification': compute_type_classification_metrics(pred_spans, gold_spans, all_types),
            'statistics': {
                'num_pred_spans': len(pred_spans),
                'num_gold_spans': len(gold_spans),
                'remove_stopwords': get_remove_stopwords()
            }
        }
        return results
    finally:
        set_remove_stopwords(original_setting)


def aggregate_metrics(
    all_results: List[Dict[str, any]]
) -> Dict[str, any]:
    if not all_results:
        return {}

    f1_m_scores = [r['f1_m']['f1'] for r in all_results]
    f1_iou_scores = [r['f1_iou']['f1'] for r in all_results]
    soft_iou_f1_scores = [r['soft_iou_f1']['f1'] for r in all_results]

    total_tp = sum(r.get('exact_match', {}).get('tp', 0) for r in all_results)
    total_fp = sum(r.get('exact_match', {}).get('fp', 0) for r in all_results)
    total_fn = sum(r.get('exact_match', {}).get('fn', 0) for r in all_results)
    em_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    em_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    em_f1 = 2 * em_precision * em_recall / (em_precision + em_recall) if (em_precision + em_recall) > 0 else 0.0

    type_stats = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0})

    for r in all_results:
        type_cls = r.get('type_classification', {})
        for t, stats in type_cls.items():
            if t != 'macro' and isinstance(stats, dict) and 'tp' in stats:
                type_stats[t]['tp'] += stats['tp']
                type_stats[t]['fp'] += stats['fp']
                type_stats[t]['fn'] += stats['fn']

    aggregated_type_metrics = {}
    f1_scores = []

    for t, stats in type_stats.items():
        tp = stats['tp']
        fp = stats['fp']
        fn = stats['fn']

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        aggregated_type_metrics[t] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'tp': tp,
            'fp': fp,
            'fn': fn
        }

        if tp + fn > 0:
            f1_scores.append(f1)

    macro_f1 = np.mean(f1_scores) if f1_scores else 0.0

    micro_tp = sum(s['tp'] for s in type_stats.values())
    micro_fp = sum(s['fp'] for s in type_stats.values())
    micro_fn = sum(s['fn'] for s in type_stats.values())
    micro_p = micro_tp / (micro_tp + micro_fp) if (micro_tp + micro_fp) > 0 else 0.0
    micro_r = micro_tp / (micro_tp + micro_fn) if (micro_tp + micro_fn) > 0 else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0

    return {
        'detection_metrics': {
            'exact_match': {
                'precision': em_precision,
                'recall': em_recall,
                'f1': em_f1,
                'tp': total_tp,
                'fp': total_fp,
                'fn': total_fn
            },
            'f1_m': {
                'mean': np.mean(f1_m_scores),
                'std': np.std(f1_m_scores)
            },
            'f1_iou': {
                'mean': np.mean(f1_iou_scores),
                'std': np.std(f1_iou_scores)
            },
            'soft_iou_f1': {
                'mean': np.mean(soft_iou_f1_scores),
                'std': np.std(soft_iou_f1_scores)
            }
        },
        'type_classification': {
            'per_type': aggregated_type_metrics,
            'macro_f1': macro_f1,
            'micro_f1': micro_f1,
            'micro_precision': micro_p,
            'micro_recall': micro_r,
            'num_types': len(f1_scores)
        },
        'num_samples': len(all_results)
    }

# ============================================================================
# Convenience Interface
# ============================================================================

def evaluate_sample(
    pred_hallucinations: List[Dict[str, str]],
    gold_hallucinations: List[Dict[str, str]],
    original_text: str,
    all_types: Optional[List[str]] = None,
    remove_stopwords: Optional[bool] = None
) -> Dict[str, any]:
    pred_spans = create_spans_from_tags(original_text, pred_hallucinations)
    gold_spans = create_spans_from_tags(original_text, gold_hallucinations)

    results = evaluate_all_metrics(pred_spans, gold_spans, all_types, remove_stopwords=remove_stopwords)
    return results


# ============================================================================
# Test Code
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Testing Hallucination Metrics Module")
    print("=" * 60)

    original_text = "The bright red sports car is quickly racing past a beautiful lake with three flying dragons."

    pred_hallucinations = [
        {'text': 'bright red', 'type': 'Color_Attribute'},
        {'text': 'sports', 'type': 'Object'},
        {'text': 'quickly racing', 'type': 'Spatial_Attribute'},
        {'text': 'beautiful lake', 'type': 'Object'},
        {'text': 'three', 'type': 'Numerical_Attribute'},
        {'text': 'dragons', 'type': 'Object'}
    ]

    gold_hallucinations = [
        {'text': 'bright red', 'type': 'Color_Attribute'},
        {'text': 'sports', 'type': 'Object'},
        {'text': 'quickly racing', 'type': 'Spatial_Attribute'},
        {'text': 'beautiful lake', 'type': 'Object'},
        {'text': 'three', 'type': 'Numerical_Attribute'},
        {'text': 'flying', 'type': 'Spatial_Attribute'},
        {'text': 'dragons', 'type': 'Object'}
    ]

    results = evaluate_sample(
        pred_hallucinations,
        gold_hallucinations,
        original_text,
        HALLUCINATION_TYPES
    )

    print("\n--- Detection Metrics ---")
    print(f"F1-M:        {results['f1_m']['f1']:.4f}")
    print(f"F1-IoU:      {results['f1_iou']['f1']:.4f}")
    print(f"Soft-IoU F1: {results['soft_iou_f1']['f1']:.4f}")

    print("\n--- Type Classification Metrics ---")
    print(f"Macro-F1:    {results['type_classification']['macro']['macro_f1']:.4f}")

    print("\n--- Per-Type Metrics ---")
    for t, metrics in results['type_classification'].items():
        if t != 'macro' and isinstance(metrics, dict) and 'f1' in metrics:
            if metrics['tp'] + metrics['fp'] + metrics['fn'] > 0:
                print(f"  {t:25s}: P={metrics['precision']:.3f}, R={metrics['recall']:.3f}, F1={metrics['f1']:.3f}")

    print("\nTest completed!")
