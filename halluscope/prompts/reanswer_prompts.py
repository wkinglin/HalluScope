#!/usr/bin/env python3
"""
Re-answer Prompts for Hallucination Mitigation Experiment

Prompt templates for Step 3: Re-answering with hallucination diagnosis feedback.
"""

REANSWER_SYSTEM_PROMPT = """You are a careful visual question answering assistant.
You will be given your previous answer with hallucination annotations marked.
Please re-examine the image, consider the marked hallucinations, and provide a corrected answer."""

REANSWER_INSTRUCTION = """Your previous response to this question contained some hallucinations (marked with <hallucination type="TYPE">content</hallucination> tags).

The hallucination tags indicate parts of your previous response that were incorrect or not supported by the image. The type attribute tells you what kind of error it was:

Perception-based Hallucinations:
- Object: The model incorrectly identifies the presence, absence, or category of an object in the image. This includes hallucinating objects that do not exist, missing visible objects, or misclassifying one object as another.
- OCR: The model fails to correctly recognize or transcribe visible text, numbers, or symbols in the image. This includes incorrect reading, omission, or substitution of characters.
- Numerical_Attribute: The model misinterprets numerical values directly associated with a single object or visual element, such as counts, measurements, or quantities.
- Color_Attribute: The model incorrectly identifies the color of an object or visual region. This includes stating a wrong color or hallucinating a color that is not visually supported.
- Shape_Attribute: The model misrecognizes the geometric or structural shape of an object, such as confusing round, rectangular, or irregular forms.
- Spatial_Attribute: The model incorrectly describes the absolute position, orientation, or distance of an object in the image, such as left/right, top/bottom, near/far, or facing direction.

Reasoning-based Hallucinations:
- Numerical_Relation: The model misinterprets numerical relationships between two or more objects, such as relative counts, proportions, or ratios.
- Spatial_Relation: The model incorrectly reasons about spatial relationships between multiple objects, such as relative positions, ordering, or containment.
- Logical_Error: The model produces an incorrect conclusion due to flawed logical reasoning, such as invalid causal inference, contradiction, or unsupported deduction.
- Calculation_Error: The model performs incorrect mathematical operations, such as addition, subtraction, multiplication, or equation solving.
- Knowledge_Error: The model applies incorrect domain knowledge, violates common sense, or uses invalid rules, formulas, or concepts.
- Query_Misunderstanding: The model misunderstands the intent or constraints of the user query and produces an irrelevant or inappropriate response.

Please:
1. Carefully re-examine the image
2. Pay special attention to the parts marked as hallucinations, understand the error type, and correct them
3. Provide a corrected answer based on what you actually see in the image

Question: {question}

Choices:
{choices}

Your Previous Response (with hallucinations marked):
{diagnosed_response}

Now please provide your corrected answer. First explain your reasoning based on what you actually observe in the image, then clearly state your final answer (A, B, C, or D)."""

REANSWER_INSTRUCTION_NO_HALLUCINATION = """Please answer the following multiple-choice question based on the image.

Question: {question}

Choices:
{choices}

Provide your reasoning based on what you observe in the image, then clearly state your final answer (A, B, C, or D)."""

MCQ_SYSTEM_PROMPT = """You are a helpful visual question answering assistant. Analyze the image carefully and answer the multiple-choice question. Provide your reasoning first, then give your final answer."""

MCQ_INSTRUCTION = """Please answer the following multiple-choice question based on the image.

Question: {question}

Choices:
{choices}

Provide your reasoning based on what you observe in the image, then clearly state your final answer (A, B, C, or D)."""

# ===== Free-form VQA Prompts (for test_set_800 mitigation) =====

FREEFORM_SYSTEM_PROMPT = """You are a helpful visual question answering assistant. Analyze the image carefully and answer the question. Provide your reasoning first, then give your final answer."""

FREEFORM_INSTRUCTION = """Please answer the following question based on the image.

Question: {question}

Provide your answer based on what you observe in the image."""

FREEFORM_REANSWER_SYSTEM_PROMPT = """You are a careful visual question answering assistant.
You will be given your previous answer with hallucination annotations marked.
Please re-examine the image, consider the marked hallucinations, and provide a corrected answer."""

FREEFORM_CLS_INSTRUCTION = """Your previous response to this question contained some hallucinations (marked with <hallucination type="TYPE">content</hallucination> tags).

The hallucination tags indicate parts of your previous response that were incorrect or not supported by the image. The type attribute tells you what kind of error it was:

Perception-based Hallucinations:
- Object: The model incorrectly identifies the presence, absence, or category of an object in the image. This includes hallucinating objects that do not exist, missing visible objects, or misclassifying one object as another.
- OCR: The model fails to correctly recognize or transcribe visible text, numbers, or symbols in the image. This includes incorrect reading, omission, or substitution of characters.
- Numerical_Attribute: The model misinterprets numerical values directly associated with a single object or visual element, such as counts, measurements, or quantities.
- Color_Attribute: The model incorrectly identifies the color of an object or visual region. This includes stating a wrong color or hallucinating a color that is not visually supported.
- Shape_Attribute: The model misrecognizes the geometric or structural shape of an object, such as confusing round, rectangular, or irregular forms.
- Spatial_Attribute: The model incorrectly describes the absolute position, orientation, or distance of an object in the image, such as left/right, top/bottom, near/far, or facing direction.

Reasoning-based Hallucinations:
- Numerical_Relation: The model misinterprets numerical relationships between two or more objects, such as relative counts, proportions, or ratios.
- Spatial_Relation: The model incorrectly reasons about spatial relationships between multiple objects, such as relative positions, ordering, or containment.
- Logical_Error: The model produces an incorrect conclusion due to flawed logical reasoning, such as invalid causal inference, contradiction, or unsupported deduction.
- Calculation_Error: The model performs incorrect mathematical operations, such as addition, subtraction, multiplication, or equation solving.
- Knowledge_Error: The model applies incorrect domain knowledge, violates common sense, or uses invalid rules, formulas, or concepts.
- Query_Misunderstanding: The model misunderstands the intent or constraints of the user query and produces an irrelevant or inappropriate response.

Please:
1. Carefully re-examine the image
2. Pay special attention to the parts marked as hallucinations, understand the error type, and correct them
3. Provide a corrected answer based on what you actually see in the image

Question: {question}

Your Previous Response (with hallucinations marked):
{diagnosed_response}

Now please provide your corrected answer based on what you actually observe in the image."""

FREEFORM_DET_ONLY_INSTRUCTION = """Your previous response to this question contained some hallucinations (marked with <hallucination>content</hallucination> tags).

The hallucination tags indicate parts of your previous response that were incorrect or not supported by the image.

Please:
1. Carefully re-examine the image
2. Pay special attention to the parts marked as hallucinations and correct them
3. Provide a corrected answer based on what you actually see in the image

Question: {question}

Your Previous Response (with hallucinations marked):
{diagnosed_response}

Now please provide your corrected answer based on what you actually observe in the image."""

FREEFORM_SIMPLE_INSTRUCTION = """Your previous answer to this question was incorrect. Please try again.

Please:
1. Carefully re-examine the image
2. Think step by step about what you actually see
3. Provide a corrected answer

Question: {question}

Now please provide your corrected answer based on what you actually observe in the image."""

FREEFORM_CLS_HINT_INSTRUCTION = """Your previous response to this question contained some errors. Here is your previous response with errors marked, along with specific correction guidance:

Question: {question}

Your Previous Response (with errors marked):
{diagnosed_response}

Correction Guidance:
{correction_hints}

Please:
1. Carefully re-examine the image, focusing on the specific issues noted above
2. Correct each marked error following the guidance provided
3. Provide a corrected answer based on what you actually see in the image

Now please provide your corrected answer."""

FREEFORM_CLS_DETAIL_INSTRUCTION = """Your previous response to this question contained some errors. Here is your previous response with errors marked, along with specific correction guidance:

Question: {question}

Your Previous Response (with errors marked):
{diagnosed_response}

Correction Guidance:
{correction_hints}

Please:
1. Carefully re-examine the image, focusing on the specific issues noted above
2. Correct each marked error following the guidance provided
3. Provide a corrected answer based on what you actually see in the image

Now please provide your corrected answer."""

FREEFORM_SUGGESTION_INSTRUCTION = """Your previous answer to this question had some issues. Here is feedback from a reviewer:

{suggestion}

Question: {question}

Please re-examine the image carefully based on the feedback above and provide a corrected answer."""

FREEFORM_STRUCTURED_INSTRUCTION = """Your previous answer to this question had some issues. A reviewer has identified the following problems:

{structured_summary}

Question: {question}

Please re-examine the image carefully, correct the issues listed above, and provide a new answer."""

FREEFORM_STRUCTURED_WITH_RESPONSE_INSTRUCTION = """Your previous answer to this question had some issues. Here is your previous answer and the problems identified by a reviewer:

Your Previous Answer:
{previous_response}

Issues Found:
{structured_summary}

Question: {question}

Please re-examine the image carefully, correct the issues listed above, and provide a new answer."""

FREEFORM_NO_HALLUCINATION_INSTRUCTION = """Please answer the following question based on the image.

Question: {question}

Provide your answer based on what you observe in the image."""

FREEFORM_SIMPLE_PLUS_INSTRUCTION = """Your previous answer to this question was incorrect.

Your Previous Answer:
{previous_response}

Please:
1. Carefully re-examine the image
2. Think step by step about what you actually see
3. Provide a corrected answer

Question: {question}

Now please provide your corrected answer based on what you actually observe in the image."""

# ===== MCQ Re-answer Prompts =====

MCQ_SIMPLE_INSTRUCTION = """Your previous answer to this question was incorrect. Please try again.

Question: {question}

Choices:
{choices}

Please re-examine the image carefully and provide your corrected answer (A, B, C, or D)."""

MCQ_SIMPLE_PLUS_INSTRUCTION = """Your previous answer to this question was incorrect.

Your Previous Answer:
{previous_response}

Question: {question}

Choices:
{choices}

Please re-examine the image carefully and provide your corrected answer (A, B, C, or D)."""

MCQ_DET_ONLY_INSTRUCTION = """Your previous response to this question contained some hallucinations (marked with <hallucination>content</hallucination> tags).

The hallucination tags indicate parts of your previous response that were incorrect or not supported by the image.

Question: {question}

Choices:
{choices}

Your Previous Response (with hallucinations marked):
{diagnosed_response}

Please re-examine the image, correct the marked errors, and provide your final answer (A, B, C, or D)."""

MCQ_STRUCTURED_INSTRUCTION = """Your previous answer to this question had some issues. A reviewer has identified the following problems:

{structured_summary}

Question: {question}

Choices:
{choices}

Please re-examine the image carefully, correct the issues listed above, and provide your final answer (A, B, C, or D)."""

MCQ_STRUCTURED_PLUS_INSTRUCTION = """Your previous answer to this question had some issues. Here is your previous answer and the problems identified by a reviewer:

Your Previous Answer:
{previous_response}

Issues Found:
{structured_summary}

Question: {question}

Choices:
{choices}

Please re-examine the image carefully, correct the issues listed above, and provide your final answer (A, B, C, or D)."""

MCQ_SUGGESTION_INSTRUCTION = """Your previous answer to this question had some issues. Here is feedback from a reviewer:

{suggestion}

Question: {question}

Choices:
{choices}

Please re-examine the image carefully based on the feedback above and provide your corrected answer (A, B, C, or D)."""

MCQ_NO_HALLUCINATION_INSTRUCTION = """Please answer the following multiple-choice question based on the image.

Question: {question}

Choices:
{choices}

Provide your reasoning based on what you observe in the image, then clearly state your final answer (A, B, C, or D)."""
