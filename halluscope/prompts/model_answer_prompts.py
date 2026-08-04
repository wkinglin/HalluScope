#!/usr/bin/env python3
"""
Model Answer Generation Prompts

Prompts for generating model answers (CoT and Direct modes)
and judging answer correctness.

Used by: src/pipeline/v2/step2_model_answer.py
"""

# ============================================================================
# CoT (Chain-of-Thought) Prompts
# ============================================================================

# MCQ CoT Prompt
MCQ_PROMPT = """You are an expert visual question answering assistant.

**Question:** {question}

**Choices:**
{choices}

**Instructions:** Analyze the image carefully and think step by step.
1. Generate a step-by-step reasoning process that naturally leads to the correct answer
2. Show your complete thought process and analysis
3. Make sure your reasoning is logical, coherent, and educational
4. Finally, conclude with the provided correct answer

## Important
- Be thorough in your reasoning and analysis
- Consider all relevant information from the question
- Your reasoning should naturally lead to the answer
- Make the reasoning process natural and instructive

Please provide your reasoning and answer:
"""

# Open-ending CoT Prompt
OPEN_PROMPT = """You are an expert visual question answering assistant.

**Question:** {question}

**Instructions:** Analyze the image carefully and think step by step.
1. Generate a step-by-step reasoning process that naturally leads to the correct answer
2. Show your complete thought process and analysis
3. Make sure your reasoning is logical, coherent, and educational
4. Finally, conclude with the provided correct answer

## Important
- Be thorough in your reasoning and analysis
- Consider all relevant information from the question
- Your reasoning should naturally lead to the answer
- Make the reasoning process natural and instructive

Please provide your reasoning and answer:
"""

# ============================================================================
# Direct (No CoT) Prompts
# ============================================================================

MCQ_DIRECT_PROMPT = """You are an expert visual question answering assistant.

**Question:** {question}

**Choices:**
{choices}

**Instructions:** Analyze the image carefully and provide your answer directly.
- Do NOT include any reasoning, explanation, or step-by-step analysis
- Just give the final answer concisely

Your answer:
"""

OPEN_DIRECT_PROMPT = """You are an expert visual question answering assistant.

**Question:** {question}

**Instructions:** Analyze the image carefully and provide your answer directly.
- Do NOT include any reasoning, explanation, or step-by-step analysis
- Just give the final answer concisely

Your answer:
"""

# ============================================================================
# Natural (Brief Explanation) Prompts
# ============================================================================

MCQ_NATURAL_PROMPT = """You are an expert visual question answering assistant.

**Question:** {question}

**Choices:**
{choices}

**Instructions:** Analyze the image and provide a brief explanation followed by your answer.
- Give a short analysis of what you observe in the image relevant to the question
- Then state your final answer
- Keep your response concise but informative — do not write a lengthy step-by-step reasoning

Your answer:
"""

OPEN_NATURAL_PROMPT = """You are an expert visual question answering assistant.

**Question:** {question}

**Instructions:** Analyze the image and provide a brief explanation followed by your answer.
- Give a short analysis of what you observe in the image relevant to the question
- Then state your final answer
- Keep your response concise but informative — do not write a lengthy step-by-step reasoning

Your answer:
"""

# ============================================================================
# Judge Prompt
# ============================================================================
JUDGE_PROMPT = """Determine if the model's answer is semantically correct compared to the ground truth.
- For numerical answers: exact match required
- For descriptive answers: semantic equivalence is sufficient

Question: {question}
Ground Truth: {ground_truth}
Model Answer: {model_answer}

## Instructions Determine if the Model Answer is consistent with the Ground Truth Answer. Consider:
1. The core meaning/result should be the same
2. Numerical answers should match exactly
3. For multiple choice, the selected option should match

Respond with ONLY one of the following:
"CORRECT" or "INCORRECT"

Your response:
"""
