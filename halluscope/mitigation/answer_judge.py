#!/usr/bin/env python3
"""
Answer Judge - Uses LLM to judge correctness of free-form VQA answers.
"""

import re
import time
import random
from typing import List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from halluscope.utils.clients.response_api import GeminiAPIClient as GeminiClient


JUDGE_PROMPT = """You are an answer correctness judge. Given a question and its ground truth answer, determine if the model's response is correct.

Question: {question}

Ground Truth Answer: {ground_truth}

Model's Response: {model_response}

Is the model's response correct? The model's response is correct if it conveys the same essential information as the ground truth, even if phrased differently. Minor differences in wording or additional explanations are acceptable as long as the core answer is correct.

Reply with only YES or NO."""


def judge_correctness(question: str, ground_truth: str, model_response: str, client: GeminiClient) -> bool:
    prompt = JUDGE_PROMPT.format(
        question=question,
        ground_truth=ground_truth,
        model_response=model_response,
    )
    try:
        response = client.generate_response(prompt, max_retries=5, timeout=60)
        return response.strip().upper().startswith("YES")
    except Exception as e:
        print(f"Judge error: {e}")
        return False


def judge_correctness_batch(
    samples: List[Dict],
    response_key: str = "model_response",
    max_workers: int = 16,
) -> List[bool]:
    client = GeminiClient()
    results = [False] * len(samples)

    def _judge_single(idx: int) -> tuple:
        s = samples[idx]
        correct = judge_correctness(
            question=s.get("question", ""),
            ground_truth=s.get("original_answer", ""),
            model_response=s.get(response_key, ""),
            client=client,
        )
        return idx, correct

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_judge_single, i): i for i in range(len(samples))}
        for f in as_completed(futures):
            try:
                idx, correct = f.result()
                results[idx] = correct
            except Exception as e:
                idx = futures[f]
                print(f"Judge batch error (idx={idx}): {e}")
                results[idx] = False

    return results
