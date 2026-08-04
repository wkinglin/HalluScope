import re
from typing import Dict, List
from PIL import Image
from pathlib import Path

PERCEPTION_TYPES = {
    "Object", "OCR", "Numerical_Attribute",
    "Color_Attribute", "Shape_Attribute", "Spatial_Attribute",
}
REASONING_TYPES = {
    "Numerical_Relation", "Spatial_Relation", "Logical_Error",
    "Calculation_Error", "Knowledge_Error", "Query_Misunderstanding",
}

TYPE_ACTION = {
    "Object": "verify what objects are actually present in the image",
    "OCR": "re-read the text/numbers visible in the image",
    "Numerical_Attribute": "re-count or re-check the numerical values",
    "Color_Attribute": "look at the actual colors in the image",
    "Shape_Attribute": "re-examine the shape of the object",
    "Spatial_Attribute": "check the actual position/orientation in the image",
    "Numerical_Relation": "re-count and compare quantities between objects",
    "Spatial_Relation": "re-examine the spatial relationship between objects",
    "Logical_Error": "re-check your reasoning logic step by step",
    "Calculation_Error": "redo the calculation step by step",
    "Knowledge_Error": "reconsider the domain knowledge or facts you applied",
    "Query_Misunderstanding": "re-read the question and make sure you understand what is being asked",
}

SKIP_DIAGNOSIS_MODES = {"simple", "simple_plus"}


def strip_hallucination_types(text: str) -> str:
    return re.sub(r'<hallucination\s+type="[^"]*">', '<hallucination>', text)


def extract_hallucinations(diagnosed_response: str) -> List[tuple]:
    pattern = r'<hallucination\s+type="([^"]+)">(.*?)</hallucination>'
    return [(t, c.strip()) for t, c in re.findall(pattern, diagnosed_response, re.DOTALL)]


def extract_hallucination_spans(text: str) -> List[str]:
    pattern = r'<hallucination(?:\s+type="[^"]*")?>(.*?)</hallucination>'
    return [content.strip() for content in re.findall(pattern, text, re.DOTALL)]


def extract_suggestion(text: str) -> str:
    match = re.search(r'<Suggestion>(.*?)</Suggestion>', text, re.DOTALL)
    return match.group(1).strip() if match else ""


def generate_structured_summary(diagnosed_response: str) -> str:
    hallucinations = extract_hallucinations(diagnosed_response)
    if not hallucinations:
        return ""
    lines = ["A reviewer found the following errors in your previous answer:", ""]
    for i, (htype, content) in enumerate(hallucinations, 1):
        category = "visual observation" if htype in PERCEPTION_TYPES else "reasoning"
        action = TYPE_ACTION.get(htype, "re-examine this part carefully")
        lines.append(f'{i}. "{content}" \u2014 this {category} is incorrect. Please {action}.')
    return "\n".join(lines)


def generate_structured_summary_from_detection(diagnosed_response: str) -> str:
    spans = extract_hallucination_spans(diagnosed_response)
    if not spans:
        return ""

    lines = ["A reviewer found the following problematic parts in your previous answer:", ""]
    for i, content in enumerate(spans, 1):
        lines.append(f'{i}. "{content}" needs to be re-checked against the image. Please re-examine this part carefully.')
    return "\n".join(lines)


def load_image_absolute(sample: Dict) -> "Image.Image":
    return Image.open(sample['image_paths'][0]).convert("RGB")


def load_image_relative(sample: Dict, image_base_dir: str) -> "Image.Image":
    img_path = sample.get('image_paths', [None])[0]
    return Image.open(Path(image_base_dir) / img_path).convert("RGB")
