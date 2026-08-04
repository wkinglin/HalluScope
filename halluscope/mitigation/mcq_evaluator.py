#!/usr/bin/env python3
"""
MCQ Evaluator - Answer extraction and evaluation utilities for multiple-choice questions.
"""

import re
from typing import Optional, List, Dict


def extract_mcq_answer(response: str, num_choices: int = 4) -> Optional[str]:
    """
    Extract A/B/C/D answer from model response.

    Args:
        response: Model's response text
        num_choices: Number of choices (default 4 for A/B/C/D)

    Returns:
        Extracted answer letter (A/B/C/D) or None if not found
    """
    valid_answers = [chr(65 + i) for i in range(num_choices)]

    # Pattern 1: "The answer is X" or "answer is X"
    patterns = [
        r'(?:the\s+)?answer\s+is\s*[:\s]*([A-Z])',
        r'(?:the\s+)?correct\s+answer\s+is\s*[:\s]*([A-Z])',
        r'(?:I\s+)?choose\s*[:\s]*([A-Z])',
        r'(?:my\s+)?final\s+answer\s*[:\s]*([A-Z])',
        r'(?:Therefore|So|Thus)[,\s]+(?:the\s+)?answer\s+is\s*[:\s]*([A-Z])',
    ]

    for pattern in patterns:
        match = re.search(pattern, response, re.IGNORECASE)
        if match and match.group(1).upper() in valid_answers:
            return match.group(1).upper()

    # Pattern 2: Standalone letter at end of response (e.g., "... A." or "... A")
    end_match = re.search(r'\b([A-Z])\s*\.?\s*$', response.strip())
    if end_match and end_match.group(1) in valid_answers:
        return end_match.group(1)

    # Pattern 3: Last standalone capital letter in the response
    matches = re.findall(r'\b([A-Z])\b', response)
    for m in reversed(matches):
        if m in valid_answers:
            return m

    return None


def compare_answers(predicted: Optional[str], ground_truth: str) -> bool:
    """
    Compare predicted answer with ground truth.

    Args:
        predicted: Predicted answer (may be None)
        ground_truth: Ground truth answer

    Returns:
        True if answers match, False otherwise
    """
    if predicted is None:
        return False
    return predicted.upper() == ground_truth.upper()


def format_choices(choices: List[str]) -> str:
    """
    Format choices list as string with A/B/C/D labels.

    Args:
        choices: List of choice strings

    Returns:
        Formatted choices string
    """
    return "\n".join([f"{chr(65 + i)}. {choice}" for i, choice in enumerate(choices)])


def count_hallucinations(text: str) -> Dict[str, int]:
    """
    Count hallucinations by type in a diagnosed response.

    Args:
        text: Text containing <hallucination type="...">...</hallucination> tags

    Returns:
        Dictionary mapping hallucination type to count
    """
    from collections import defaultdict

    type_counts = defaultdict(int)
    pattern = r'<hallucination\s+type="([^"]+)">'
    matches = re.findall(pattern, text)

    for match in matches:
        type_counts[match] += 1

    return dict(type_counts)


def has_hallucinations(text: str) -> bool:
    """
    Check if text contains any hallucination tags.

    Args:
        text: Text to check

    Returns:
        True if hallucination tags found, False otherwise
    """
    return '<hallucination' in text


def remove_hallucination_tags(text: str) -> str:
    """
    Remove all hallucination tags from text, keeping the content.

    Args:
        text: Text with hallucination tags

    Returns:
        Clean text without tags
    """
    text = re.sub(r'<hallucination[^>]*>', '', text)
    text = re.sub(r'</hallucination>', '', text)
    return text
