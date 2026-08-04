#!/usr/bin/env python3
"""
Tag Normalizer - Hallucination tag normalizer

Before verification, map LLM-generated non-standard tags to unified HallucinationType.

Features:
1. Map similar tag names (e.g. Calculation_Errors -> Calculation_Error) to standard types
2. Remove completely unrelated tags and restore to original content
3. Collect normalization statistics
"""

import re
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum


# ============================================================================
# Standard hallucination types (exactly matching HallucinationType in data_models.py)
# Only these 12 types are valid, all other variants need to be mapped to these types
# ============================================================================

VALID_HALLUCINATION_TYPES = {
    "Object",
    "OCR",
    "Numerical_Attribute",
    "Color_Attribute",
    "Shape_Attribute",
    "Spatial_Attribute",
    "Numerical_Relation",
    "Spatial_Relation",
    "Logical_Error",
    "Calculation_Error",
    "Knowledge_Error",
    "Query_Misunderstanding",
}


# ============================================================================
# Tag mapping rules
# ============================================================================

TAG_MAPPING = {
    # ==================== Object ====================
    "object": "Object",
    "OBJECT": "Object",
    "Objects": "Object",
    "Object_Hallucination": "Object",
    "Object_Hallucinations": "Object",
    "Entity": "Object",
    "Entity_Hallucination": "Object",

    # ==================== OCR ====================
    "ocr": "OCR",
    "Ocr": "OCR",
    "OCR_Error": "OCR",
    "OCR_Errors": "OCR",

    # ==================== Numerical_Attribute ====================
    "numerical_attribute": "Numerical_Attribute",
    "Numerical Attribute": "Numerical_Attribute",
    "NumericalAttribute": "Numerical_Attribute",
    "Numerical_Attributes": "Numerical_Attribute",
    "Number_Attribute": "Numerical_Attribute",
    "Count_Error": "Numerical_Attribute",
    "Quantity_Error": "Numerical_Attribute",

    # ==================== Color_Attribute ====================
    "color_attribute": "Color_Attribute",
    "Color Attribute": "Color_Attribute",
    "ColorAttribute": "Color_Attribute",
    "Color_Attributes": "Color_Attribute",
    "Colour_Attribute": "Color_Attribute",
    "Color_Error": "Color_Attribute",
    "Color": "Color_Attribute",

    # ==================== Shape_Attribute ====================
    "shape_attribute": "Shape_Attribute",
    "Shape Attribute": "Shape_Attribute",
    "ShapeAttribute": "Shape_Attribute",
    "Shape_Attributes": "Shape_Attribute",
    "Shape_Error": "Shape_Attribute",
    "Size_Attribute": "Shape_Attribute",
    "Size Attribute": "Shape_Attribute",
    "Form_Attribute": "Shape_Attribute",

    # ==================== Spatial_Attribute ====================
    "spatial_attribute": "Spatial_Attribute",
    "Spatial Attribute": "Spatial_Attribute",
    "SpatialAttribute": "Spatial_Attribute",
    "Spatial_Attributes": "Spatial_Attribute",
    "Position_Attribute": "Spatial_Attribute",
    "Location_Attribute": "Spatial_Attribute",
    "Direction_Attribute": "Spatial_Attribute",

    # ==================== Numerical_Relation ====================
    "numerical_relation": "Numerical_Relation",
    "Numerical Relation": "Numerical_Relation",
    "NumericalRelation": "Numerical_Relation",
    "Numerical_Relations": "Numerical_Relation",
    "Numerical Relations": "Numerical_Relation",
    "NumericalRelations": "Numerical_Relation",
    "Number_Relation": "Numerical_Relation",
    "Count_Relation": "Numerical_Relation",

    # ==================== Spatial_Relation ====================
    "spatial_relation": "Spatial_Relation",
    "Spatial Relation": "Spatial_Relation",
    "SpatialRelation": "Spatial_Relation",
    "Spatial_Relations": "Spatial_Relation",
    "Spatial Relations": "Spatial_Relation",
    "SpatialRelations": "Spatial_Relation",
    "Position_Relation": "Spatial_Relation",
    "Location_Relation": "Spatial_Relation",
    "Size_Relation": "Spatial_Relation",
    "Size_Relations": "Spatial_Relation",
    "Size Relations": "Spatial_Relation",

    # ==================== Logical_Error ====================
    "logical_error": "Logical_Error",
    "Logical Error": "Logical_Error",
    "LogicalError": "Logical_Error",
    "Logical_Errors": "Logical_Error",
    "Logical Errors": "Logical_Error",
    "LogicalErrors": "Logical_Error",
    "Logic_Error": "Logical_Error",
    "Logic_Errors": "Logical_Error",
    "Reasoning": "Logical_Error",
    "Reasoning_Error": "Logical_Error",
    "Reasoning_Errors": "Logical_Error",
    "Reasoning Error": "Logical_Error",
    "Reasoning Errors": "Logical_Error",
    "Reasoning_Hallucination": "Logical_Error",
    "Reasoning_Hallucinations": "Logical_Error",
    "Reasoning Hallucinations": "Logical_Error",
    "Reasoning Hallucination": "Logical_Error",
    "Inference_Error": "Logical_Error",

    # ==================== Calculation_Error ====================
    "calculation_error": "Calculation_Error",
    "Calculation Error": "Calculation_Error",
    "CalculationError": "Calculation_Error",
    "Calculation_Errors": "Calculation_Error",
    "Calculation Errors": "Calculation_Error",
    "CalculationErrors": "Calculation_Error",
    "Calc_Error": "Calculation_Error",
    "Math_Error": "Calculation_Error",
    "Arithmetic_Error": "Calculation_Error",

    # ==================== Knowledge_Error ====================
    "knowledge_error": "Knowledge_Error",
    "Knowledge Error": "Knowledge_Error",
    "KnowledgeError": "Knowledge_Error",
    "Knowledge_Errors": "Knowledge_Error",
    "Knowledge Errors": "Knowledge_Error",
    "KnowledgeErrors": "Knowledge_Error",
    "Factual_Error": "Knowledge_Error",
    "Factual_Errors": "Knowledge_Error",
    "Fact_Error": "Knowledge_Error",

    # ==================== Query_Misunderstanding ====================
    "query_misunderstanding": "Query_Misunderstanding",
    "Query Misunderstanding": "Query_Misunderstanding",
    "QueryMisunderstanding": "Query_Misunderstanding",
    "Query_Misunderstandings": "Query_Misunderstanding",
    "Question_Misunderstanding": "Query_Misunderstanding",
}


# ============================================================================
# Invalid tags list (completely unrelated, should be removed)
# ============================================================================

INVALID_TAGS = {
    "None",
    "Unknown",
    "Other",
    "General",
    "Misc",
    "N/A",
    "",
}


# ============================================================================
# Normalization result
# ============================================================================

@dataclass
class NormalizationResult:
    original_text: str
    normalized_text: str
    original_types: List[str]
    normalized_types: List[str]
    mapped_count: int
    removed_count: int
    unchanged_count: int
    mapping_details: List[Dict]

    def to_dict(self) -> Dict:
        return {
            "original_text": self.original_text,
            "normalized_text": self.normalized_text,
            "original_types": self.original_types,
            "normalized_types": self.normalized_types,
            "mapped_count": self.mapped_count,
            "removed_count": self.removed_count,
            "unchanged_count": self.unchanged_count,
            "mapping_details": self.mapping_details
        }


# ============================================================================
# Tag normalizer
# ============================================================================

class TagNormalizer:

    def __init__(self):
        self.valid_types = VALID_HALLUCINATION_TYPES
        self.tag_mapping = TAG_MAPPING
        self.invalid_tags = INVALID_TAGS

        self.statistics = {
            "total_processed": 0,
            "total_tags_found": 0,
            "total_mapped": 0,
            "total_removed": 0,
            "total_unchanged": 0,
            "mapping_distribution": {},
            "removed_types": {},
        }

    def _is_valid_type(self, tag_type: str) -> bool:
        return tag_type in self.valid_types

    def _normalize_type(self, tag_type: str) -> Tuple[Optional[str], str]:
        tag_type = tag_type.strip()

        if tag_type in self.invalid_tags or not tag_type:
            return None, "removed"

        if self._is_valid_type(tag_type):
            return tag_type, "unchanged"

        if tag_type in self.tag_mapping:
            mapped_type = self.tag_mapping[tag_type]
            return mapped_type, "mapped"

        normalized_key = self._fuzzy_normalize(tag_type)
        for valid_type in self.valid_types:
            if self._fuzzy_normalize(valid_type) == normalized_key:
                return valid_type, "mapped"

        partial_match = self._partial_match(tag_type)
        if partial_match:
            return partial_match, "mapped"

        return None, "removed"

    def _fuzzy_normalize(self, text: str) -> str:
        return text.lower().replace("_", "").replace(" ", "").replace("-", "")

    def _partial_match(self, tag_type: str) -> Optional[str]:
        tag_lower = tag_type.lower()

        keyword_rules = [
            (["calculation", "calc"], "Calculation_Error"),
            (["logical", "logic", "reasoning"], "Logical_Error"),
            (["knowledge", "factual", "fact"], "Knowledge_Error"),
            (["object", "entity"], "Object"),
            (["ocr", "text", "character"], "OCR"),
            (["numerical", "number", "count", "quantity"], "Numerical_Attribute"),
            (["color", "colour"], "Color_Attribute"),
            (["shape", "form", "size"], "Shape_Attribute"),
            (["spatial", "position", "location", "direction"], "Spatial_Attribute"),
            (["query", "question", "misunderstand"], "Query_Misunderstanding"),
        ]

        for keywords, target_type in keyword_rules:
            for keyword in keywords:
                if keyword in tag_lower:
                    return target_type

        return None

    def normalize_text(self, text: str) -> NormalizationResult:
        self.statistics["total_processed"] += 1

        original_types = []
        normalized_types = []
        mapping_details = []
        mapped_count = 0
        removed_count = 0
        unchanged_count = 0
        has_invalid_tags = False

        pattern = r'<hallucination\s+type="([^"]+)">(.*?)</hallucination>'

        def replace_tag(match):
            nonlocal mapped_count, removed_count, unchanged_count, has_invalid_tags

            original_type = match.group(1)
            content = match.group(2)

            original_types.append(original_type)
            self.statistics["total_tags_found"] += 1

            normalized_type, action = self._normalize_type(original_type)

            detail = {
                "original_type": original_type,
                "normalized_type": normalized_type,
                "action": action,
                "content": content[:50] + "..." if len(content) > 50 else content
            }
            mapping_details.append(detail)

            if action == "unchanged":
                unchanged_count += 1
                self.statistics["total_unchanged"] += 1
                normalized_types.append(original_type)
                return match.group(0)

            elif action == "mapped":
                mapped_count += 1
                self.statistics["total_mapped"] += 1
                normalized_types.append(normalized_type)

                mapping_key = f"{original_type} -> {normalized_type}"
                self.statistics["mapping_distribution"][mapping_key] = \
                    self.statistics["mapping_distribution"].get(mapping_key, 0) + 1

                return f'<hallucination type="{normalized_type}">{content}</hallucination>'

            else:
                removed_count += 1
                self.statistics["total_removed"] += 1
                has_invalid_tags = True

                self.statistics["removed_types"][original_type] = \
                    self.statistics["removed_types"].get(original_type, 0) + 1

                return match.group(0)

        normalized_text = re.sub(pattern, replace_tag, text, flags=re.DOTALL)

        return NormalizationResult(
            original_text=text,
            normalized_text=normalized_text if not has_invalid_tags else "",
            original_types=original_types,
            normalized_types=normalized_types,
            mapped_count=mapped_count,
            removed_count=removed_count,
            unchanged_count=unchanged_count,
            mapping_details=mapping_details
        )

    def normalize_sample(self, sample: Dict) -> Tuple[Dict, NormalizationResult]:
        hallucinated_answer = sample.get("hallucinated_answer", "")

        if not hallucinated_answer:
            return sample, NormalizationResult(
                original_text="",
                normalized_text="",
                original_types=[],
                normalized_types=[],
                mapped_count=0,
                removed_count=0,
                unchanged_count=0,
                mapping_details=[]
            )

        result = self.normalize_text(hallucinated_answer)

        normalized_sample = sample.copy()
        normalized_sample["hallucinated_answer"] = result.normalized_text
        normalized_sample["hallucination_types"] = result.normalized_types

        if "metadata" not in normalized_sample:
            normalized_sample["metadata"] = {}
        normalized_sample["metadata"]["normalization"] = {
            "original_types": result.original_types,
            "mapped_count": result.mapped_count,
            "removed_count": result.removed_count
        }

        return normalized_sample, result

    def get_statistics(self) -> Dict:
        return self.statistics.copy()

    def print_statistics(self):
        print("\n" + "=" * 60)
        print("Tag Normalization Statistics")
        print("=" * 60)

        print(f"\nProcessed samples: {self.statistics['total_processed']}")
        print(f"Tags found: {self.statistics['total_tags_found']}")
        print(f"  - Unchanged: {self.statistics['total_unchanged']}")
        print(f"  - Mapped: {self.statistics['total_mapped']}")
        print(f"  - Removed: {self.statistics['total_removed']}")

        if self.statistics['mapping_distribution']:
            print("\nMapping distribution:")
            for mapping, count in sorted(
                self.statistics['mapping_distribution'].items(),
                key=lambda x: -x[1]
            ):
                print(f"  {mapping}: {count}")

        if self.statistics['removed_types']:
            print("\nRemoved invalid types:")
            for removed_type, count in sorted(
                self.statistics['removed_types'].items(),
                key=lambda x: -x[1]
            ):
                print(f"  {removed_type}: {count}")

        print("=" * 60 + "\n")


# ============================================================================
# Convenience functions
# ============================================================================

def normalize_hallucination_tags(text: str) -> str:
    normalizer = TagNormalizer()
    result = normalizer.normalize_text(text)
    return result.normalized_text


def normalize_sample_tags(sample: Dict) -> Dict:
    normalizer = TagNormalizer()
    normalized_sample, _ = normalizer.normalize_sample(sample)
    return normalized_sample


# ============================================================================
# Test code
# ============================================================================

if __name__ == "__main__":
    test_text = """
    The answer is <hallucination type="Calculation_Errors">42</hallucination> and
    the color is <hallucination type="Color_Attribute">blue</hallucination>.
    There are <hallucination type="Reasoning_Hallucinations">several issues</hallucination> with this.
    The object is <hallucination type="Attribute_Hallucination">large</hallucination>.
    Also <hallucination type="Unknown">something weird</hallucination> happened.
    """

    normalizer = TagNormalizer()
    result = normalizer.normalize_text(test_text)

    print("Original text:")
    print(result.original_text)
    print("\nNormalized:")
    print(result.normalized_text)
    print("\nMapping details:")
    for detail in result.mapping_details:
        print(f"  {detail['original_type']} -> {detail['normalized_type']} ({detail['action']})")

    normalizer.print_statistics()
