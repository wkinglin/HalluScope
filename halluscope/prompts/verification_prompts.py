#!/usr/bin/env python3
"""
Sample Verification Prompts

Prompts for quality verification and hallucination tag validation.

Used by: src/pipeline/v2/step4_verification.py
"""

# Quality Verification Prompt (Clarity, Fluency, Coherence)
QUALITY_VERIFICATION_PROMPT = """You are an expert linguistic quality evaluator. Your task is to evaluate the quality of a generated answer for a Visual Question Answering (VQA) task.

**IMPORTANT**: The answer contains hallucination tags in the format `<hallucination type="TYPE">content</hallucination>`. When evaluating quality, you should **IGNORE the actual content inside the hallucination tags** (as it represents intentionally injected errors). Focus only on evaluating the overall text structure, fluency, and coherence of the answer as a whole.

You need to evaluate the answer on three specific dimensions:
1. **Clarity**: Is the answer easy to understand? Are the sentences well-structured? (Ignore the hallucinated content itself)
2. **Fluency**: Is the language natural and grammatically correct? Does the text flow smoothly? (Ignore the hallucinated content itself)
3. **Coherence**: Does the answer structure make sense? Is the text internally consistent in terms of formatting and flow? (Ignore the factual errors in hallucination tags)

## Input Data:
- Question: {question}
- Answer: {answer}

## Evaluation Instructions:
1. Analyze the answer based on the three dimensions above.
2. **Remember**: Ignore the factual correctness of content inside `<hallucination>` tags - those are intentionally wrong.
3. Evaluate the linguistic quality, structure, and readability of the overall text.
4. Assign a score from 1 to 5 for each dimension (1 = Very Poor, 5 = Excellent).
5. Provide a brief explanation for your scores.
6. Determine if the sample is "PASS" or "FAIL".
   - PASS criteria: All scores >= 4.
   - FAIL criteria: Any score < 4.

## Output Format:
<analysis>
Brief analysis of clarity, fluency, and coherence (ignoring hallucinated content accuracy).
</analysis>

<scores>
Clarity: [1-5]
Fluency: [1-5]
Coherence: [1-5]
</scores>

<decision>
Result: [PASS/FAIL]
Reason: [Brief reason for decision]
</decision>
"""


# Hallucination Tag Verification Prompt
TAG_VERIFICATION_PROMPT = """You are an expert data quality auditor for a Hallucination Dataset. Your task is to verify the accuracy and correctness of hallucination tags injected into an answer.

The answer contains tags in the format: `<hallucination type="TYPE">content</hallucination>`.

## Allowed Hallucination Types:
{hallucination_types}

You need to verify:
1. **Syntax**: Are the tags properly formatted? (Opening and closing tags match, type attribute exists).
2. **Type Correctness**: Is the `type` attribute one of the allowed types listed above?
3. **Content Logic**: Does the content inside the tag actually represent a hallucination (error) compared to a correct/plausible reality? (Note: You might not have the image, so judge based on the provided "Original Answer" as the ground truth).
4. **Context**: Does the surrounding text flow naturally?

## Input Data:
- Question: {question}
- Original Answer (Ground Truth): {original_answer}
- Hallucinated Answer (Target): {hallucinated_answer}

## Evaluation Instructions:
1. Compare the Hallucinated Answer against the Original Answer.
2. Check every `<hallucination>` tag in the target answer.
3. Verify if the tagged content contradicts the original answer or introduces an error consistent with its `type`.
4. Verify if the non-tagged parts are consistent with the original answer (unless they were modified to support the hallucination).

## Output Format:
<analysis>
Analysis of the tags and their logical correctness compared to the original answer.
</analysis>

<validation>
Syntax_Valid: [Yes/No]
Types_Valid: [Yes/No]
Logic_Valid: [Yes/No]
</validation>

<decision>
Result: [PASS/FAIL]
Reason: [Brief reason. If FAIL, specify which tag or issue caused it.]
</decision>
"""
