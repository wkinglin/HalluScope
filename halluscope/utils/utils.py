import re
import json
from typing import Dict
from pathlib import Path

def count_hallucination_types(text: str) -> Dict[str, int]:
    """
    统计文本中的幻觉类型分布

    Args:
        text: 带有<hallucination>标签的文本

    Returns:
        幻觉类型计数字典
    """
    pattern = r'<hallucination\s+type="([^"]+)">'
    types = re.findall(pattern, text)
    counts = {}
    for t in types:
        counts[t] = counts.get(t, 0) + 1
    return counts

def get_clean_answer(text: str) -> str:
    """
    去除文本中的<hallucination>标签，返回纯净文本

    Args:
        text: 带有<hallucination>标签的文本

    Returns:
        去除标签后的纯净文本
    """
    clean_text = re.sub(r'</?hallucination(?:\s+type="[^"]+")?>', '', text)
    return clean_text

def convert_hallucinated_answer_to_json(hallucinated_answer: str) -> str:
    """
    将带有 <hallucination> 标签的文本转换为 JSON 格式

    Args:
        hallucinated_answer: 包含 <hallucination type="...">text</hallucination> 标签的文本

    Returns:
        JSON 格式的字符串，格式为:
        {
          "hallucinations": [
            {"text": "幻觉文本片段", "type": "幻觉类型"}
          ]
        }
    """
    # 提取所有幻觉标签
    pattern = r'<hallucination\s+type="([^"]+)">([^<]*)</hallucination>'
    matches = re.findall(pattern, hallucinated_answer)

    # 构建 JSON 结构
    hallucinations = []
    for hallucination_type, text in matches:
        hallucinations.append({
            "text": text.strip(),
            "type": hallucination_type
        })

    # 转换为 JSON 字符串
    result = {
        "hallucinations": hallucinations
    }

    return json.dumps(result, ensure_ascii=False, indent=2)

def get_image_path(sample: Dict, base_path: Path) -> Path:
    """获取图片绝对路径"""
    paths = sample.get('image_paths', [])
    if hasattr(paths, 'tolist'):
        paths = paths.tolist()
    elif isinstance(paths, str):
        try:
            paths = json.loads(paths)
        except (json.JSONDecodeError, TypeError):
            paths = [paths]
    elif not isinstance(paths, list):
        paths = list(paths) if paths else []

    if not paths or not paths[0]:
        return None
    return base_path / sample.get('source', '') / paths[0]
