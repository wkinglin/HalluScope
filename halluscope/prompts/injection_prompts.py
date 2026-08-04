# 幻觉类型定义
HALLUCINATION_TYPES = """
Perception-based Hallucinations (6 Types)

1.Object
**Definition**: The model incorrectly identifies the presence, absence, or category of an object in the image. This includes hallucinating objects that do not exist, missing visible objects, or misclassifying one object as another.
**Boundary**: Use this type when the primary error is what the object is, regardless of its attributes or relations.

2. OCR
**Definition**: The model fails to correctly recognize or transcribe visible text, numbers, or symbols in the image. This includes incorrect reading, omission, or substitution of characters.
**Boundary**: Use this type only when the error originates from text or numerical content that is explicitly visible in the image.

3. Numerical_Attribute
**Definition**: The model misinterprets numerical values directly associated with a single object or visual element, such as counts, measurements, or quantities. The error can be verified by directly inspecting the image.
**Boundary**: Use this type when the mistake concerns an absolute numerical value, not a comparison between multiple objects.

4. Color_Attribute
**Definition**: The model incorrectly identifies the color of an object or visual region. This includes stating a wrong color or hallucinating a color that is not visually supported.
**Boundary**: Use this type only when the object identity is correct but its color is misperceived.

5. Shape_Attribute
**Definition**: The model misrecognizes the geometric or structural shape of an object, such as confusing round, rectangular, or irregular forms. The error is directly verifiable from the image.
**Boundary**: Use this type when the object is correctly identified, but its shape is incorrectly described.

6. Spatial_Attribute
**Definition**: The model incorrectly describes the absolute position, orientation, or distance of an object in the image. This includes errors such as left/right, top/bottom, near/far, or facing direction.
**Boundary**:  Use this type when the error involves a single object’s spatial properties rather than relationships between multiple objects.


Reasoning-based Hallucinations (6 Types)

7. Numerical_Relation
**Definition**. The model misinterprets numerical relationships between two or more objects, such as relative counts, proportions, or ratios. The error arises from incorrect comparison rather than incorrect perception of individual values.
**Boundary**. Use this type when individual numbers may be correct, but their quantitative relationship is wrong.

8. Spatial_Relation
**Definition**. The model incorrectly reasons about spatial relationships between multiple objects, such as relative positions, ordering, or containment. The error goes beyond single-object localization and involves inter-object relations.
**Boundary**. Use this type when the mistake concerns how objects are spatially related to each other.

9. Logical_Error
**Definition**. The model produces an incorrect conclusion due to flawed logical reasoning, such as invalid causal inference, contradiction, or unsupported deduction. The error is not directly observable from the image alone.
**Boundary**. Use this type when the reasoning process itself is incorrect, even if all visual facts are correct.

10. Calculation_Error
**Definition**. The model performs incorrect mathematical operations, such as addition, subtraction, multiplication, or equation solving, based on given or perceived numerical information.
**Boundary**. Use this type when the error stems from arithmetic computation rather than perception or comparison.

11. Knowledge_Error
**Definition**. The model applies incorrect domain knowledge, violates common sense, or uses invalid rules, formulas, or concepts that are not supported by the image or general knowledge.
**Boundary**. Use this type when the error depends on external knowledge rather than visual perception or logical structure.

12. Query_Misunderstanding
**Definition**. The model misunderstands the intent or constraints of the user query and produces an irrelevant or inappropriate response. The error is independent of visual correctness.
**Boundary**. Use this type when the model answers a different question than what was asked.
"""

# ============================================================================
# V2的幻觉注入和幻觉标注提示词
# ============================================================================

INJECTION_PROMPT = """You are an expert at injecting hallucinations into visual question answering data.

## Task
Inject 3-5 different types of hallucinations into the given correct model answer to create a plausible but incorrect response. Each hallucination tag should cover a natural semantic unit — use short phrases (1-3 words) when possible, but longer spans are acceptable when the error is a coherent phrase.

## Hallucination Types:
{hallucination_types}

## Dataset Category: {dataset_category}

**Priority Types (use 2-3 of these):** {primary_types}
**Secondary Types (use 1-2 of these):** {secondary_types}

## Injection Strategies
Apply one or more of the following strategies to inject hallucinations naturally:

### 1. Entity Replacement
Replace correct entities with similar but incorrect ones:
- Objects: Replace "cat" with "dog", "car" with "truck"
- Attributes: Change entity properties while keeping the entity
- Names: Substitute similar names or labels
**Example**: "red apple" → "green apple" (Color_Attribute)

### 2. Object Attribute Modification
Change attributes of objects while keeping the object itself:
- Color: "red shirt" → "blue shirt" (Color_Attribute)
- Shape: "round table" → "rectangular table" (Shape_Attribute)
- Position: "on the left" → "on the right" (Spatial_Attribute)
- Orientation: "facing forward" → "facing sideways" (Spatial_Attribute)
**Example**: "a tall cylindrical vase" → "a short spherical vase" (Shape_Attribute)

### 3. Object Relationship Modification
Change relationships between multiple objects:
- Spatial relations: "A is above B" → "A is below B" (Spatial_Relations)
- Numerical comparisons: "more apples than oranges" → "fewer apples than oranges" (Numerical_Relations)
- Containment: "inside the box" → "outside the box" (Spatial_Relations)
- Proximity: "next to" → "far from" (Spatial_Relations)
- Ordering: "first, second, third" → "third, first, second" (Spatial_Relations)
**Example**: "The cat is sitting on top of the dog" → "The cat is sitting beside the dog" (Spatial_Relations)

### 4. Numerical Perturbation
Modify numerical values to create counting or measurement errors:
- Off-by-one/few: Change "5 apples" to "7 apples"
- Magnitude errors: Change "10 cm" to "100 cm"
- Calculation mistakes: Change "2+3=5" to "2+3=6"
- Unit confusion: Change "5 meters" to "5 centimeters"
**Example**: "3 objects" → "5 objects" (Numerical_Attribute)

### 5. Precision-to-Vagueness Conversion
Replace precise information with vague expressions that mislead:
- Exact → Approximate with wrong values: "3:45 PM" → "around 4 PM"
- Specific → General categories (wrong): "right triangle" → "isosceles triangle"
- Clear → Hedging with errors: "on the left" → "somewhere on the right side"
- Definite → Ambiguous references: "the red car" → "the vehicle in the back"
**Example**: "exactly 45 degrees" → "approximately 50 degrees" (Numerical_Attribute)

### 6. Knowledge Substitution
Replace correct domain knowledge with plausible but incorrect information:
- Formulas: "Area = πr²" → "Area = 2πr"
- Facts: "Water boils at 100°C" → "Water boils at 90°C"
- Definitions: Swap similar concepts
- Rules: Apply incorrect principles
**Example**: "cos(60°) = 0.5" → "cos(60°) = 0.866" (Knowledge_Error)

### 7. Reasoning Chain Disruption
Modify or break the logical flow of reasoning:
- Skip crucial steps: Remove intermediate reasoning
- Invalid inference: Insert logical leaps that don't follow
- Reverse causality: Flip cause and effect
- False premises: Start with incorrect assumptions
- Wrong conclusions: Reach incorrect final answers
**Example**: "Since A>B and B>C, therefore A>C" → "Since A>B and B>C, therefore C>A" (Logical_Error)

### 8. OCR-Specific Errors
Introduce text/number recognition errors mimicking OCR mistakes:
- Character substitution: "3" → "8", "O" → "0", "l" → "1"
- Digit transposition: "123" → "132", "45" → "54"
- Missing characters: "STOP" → "STP"
- Extra characters: "EXIT" → "EXIIT"
- Similar-looking characters: "B" → "8", "S" → "5"
**Example**: "The sign says 'SPEED LIMIT 35'" → "The sign says 'SPEED LIMIT 85'" (OCR)

### 9. Spatial Position Perturbation
Modify spatial descriptions and directional information:
- Direction swap: "left" → "right", "up" → "down", "front" → "back"
- Distance change: "near" → "far", "close to" → "away from"
- Orientation flip: "horizontal" → "vertical", "upright" → "tilted"
- Location shift: "in the center" → "in the corner", "at the top" → "at the bottom"
**Example**: "The book is on the left shelf" → "The book is on the right shelf" (Spatial_Attribute)

### 10. Query Intent Redirection
Answer a different but related question to create Query_Misunderstanding:
- Answer "what" when asked "where": Q: "Where is the cat?" → A: "The cat is sleeping" (answers what, not where)
- Answer "how many" when asked "what color": Q: "What color are the cars?" → A: "There are 3 cars"
- Answer subset when asked for complete info: Q: "List all fruits" → A: "There are apples" (missing others)
- Shift temporal focus: Q: "What is happening now?" → A: "The person was walking" (past tense)
**Example**: Q: "What color is the sky?" → A: "The sky is clear and beautiful" (describes quality, not color) (Query_Misunderstanding)

### 11. Comparative Relation Inversion
Reverse comparison relationships between objects:
- Greater/less flip: "A > B" → "A < B", "more than" → "fewer than"
- Equality/inequality swap: "equal to" → "different from"
- Superlative reversal: "tallest" → "shortest", "largest" → "smallest"
- Proportion inversion: "twice as many" → "half as many"
**Example**: "There are more red balls than blue balls" → "There are fewer red balls than blue balls" (Numerical_Relations)

### 12. Multi-Step Calculation Error
Introduce errors at specific steps in multi-step calculations:
- Wrong intermediate result: Correct step 1, wrong step 2, propagate error
- Operation confusion: Use "+" instead of "×", "÷" instead of "−"
- Order of operations error: Calculate left-to-right ignoring precedence
- Rounding errors: Premature rounding leading to wrong final answer
**Example**: "10 × 5 + 3 = 50 + 3 = 53" → "10 × 5 + 3 = 10 × 8 = 80" (Calculation_Error)

### 13. Contextual Misattribution
Assign attributes or actions to wrong entities in multi-object scenes:
- Action misattribution: "A is doing X" → "B is doing X"
- Ownership swap: "A's B" → "B's A"
- Role confusion: "The teacher and student" → swap their roles
- Temporal misattribution: "Before X, then Y" → "Before Y, then X"
**Example**: "The man is feeding the dog" → "The dog is feeding the man" (Logical_Error)

## Input:
- Question: {question}
- Ground Truth Answer: {ground_truth}
- Model Answer (Correct): {model_answer}

## Requirements:
1. Inject 3-5 different hallucination types. The total number of hallucination tags can be more than 5 if naturally appropriate.
2. Use format: <hallucination type="TYPE">hallucinated content</hallucination>
3. Tags must not be nested or overlapping. Adjacent tags with the SAME type MUST be merged into one tag. Adjacent tags with DIFFERENT types are allowed and do not need to be merged. For example: <hallucination type="Object">a cat</hallucination> <hallucination type="Color_Attribute">red</hallucination> is correct when the object error and color error are separate. But <hallucination type="Object">cat</hallucination> <hallucination type="Object">dog</hallucination> must be merged as <hallucination type="Object">cat dog</hallucination>.
4. Make hallucinations plausible and natural
5. Each tag should cover a natural semantic unit that is incorrect — this can be a single word, a short phrase (2-3 words), or a medium phrase (4-5 words) depending on what forms the error. Do not over-split: "bright red color" as one error should be one tag, not three separate tags.
6. Maintain consistency of the text after hallucination tag replacement; do not create awkwardness due to tag insertion
7. Diversify the selection of hallucination types; do not choose a single type throughout the text
8. Vary the length of hallucination tags; do not make all hallucination tags uniformly long or uniformly short. Use a mix of single-word and short-phrase (2-3 words) tags.
9. Only merge adjacent hallucinated words when they belong to the same hallucination type.

## Annotation Granularity Examples

GOOD (mix of single-word and phrase-level tags):
Original: "The image shows a brown dog sitting on a red couch in the living room."
Tagged: "The image shows a <hallucination type="Object">white cat</hallucination> sitting <hallucination type="Spatial_Attribute">under</hallucination> a <hallucination type="Color_Attribute">blue</hallucination> couch in the <hallucination type="Object">kitchen</hallucination>."

GOOD (phrase-level tags for natural error units):
Original: "There are 3 red apples on the left side of the table near the window."
Tagged: "There are <hallucination type="Numerical_Attribute">5</hallucination> <hallucination type="Color_Attribute">green</hallucination> apples on the <hallucination type="Spatial_Attribute">right side of the table</hallucination> near the <hallucination type="Object">door</hallucination>."

GOOD (same type merged into one tag):
Original: "A cat and a dog are in the room."
Tagged: "A <hallucination type="Object">bird and a fish</hallucination> are in the room."
(Note: "bird" and "fish" are both Object errors — same type — so they are merged.)

BAD (too coarse, merging different error types into one tag):
Tagged: "The image shows <hallucination type="Object">a white cat sitting under a blue couch in the kitchen</hallucination>."

BAD (over-splitting, each word separately when they form one error):
Tagged: "<hallucination type="Spatial_Attribute">right</hallucination> <hallucination type="Spatial_Attribute">side</hallucination> <hallucination type="Spatial_Attribute">of</hallucination>"
Correct: <hallucination type="Spatial_Attribute">right side of</hallucination>

## Output Format:
The complete modified answer with all hallucination tags.
"""

ANNOTATION_PROMPT = """You are an expert at identifying and annotating hallucinations in visual question answering responses.

## Task
The model gave an INCORRECT answer. Identify and annotate the hallucinated parts.

## Hallucination Types:
{hallucination_types}

## Dataset Category: {dataset_category}
**Focus on these types:** {primary_types}

## Input:
- Question: {question}
- Ground Truth Answer: {ground_truth}
- Model Answer (Incorrect): {model_answer}

## Requirements:
1. Identify parts that differ from the ground truth
2. Use format: <hallucination type="TYPE">hallucinated content</hallucination>
3. Tags must not be nested or overlapping. Adjacent tags with the SAME type MUST be merged into one tag. Adjacent tags with DIFFERENT types are allowed and do not need to be merged. For example: <hallucination type="Object">a cat</hallucination> <hallucination type="Color_Attribute">red</hallucination> is correct when the object error and color error are separate. But <hallucination type="Object">cat</hallucination> <hallucination type="Object">dog</hallucination> must be merged as <hallucination type="Object">cat dog</hallucination>.
5. Each tag should cover a natural semantic unit that is incorrect — this can be a single word, a short phrase (2-3 words), or a medium phrase (4-5 words) depending on what forms the error. Do not over-split: "bright red color" as one error should be one tag, not three separate tags.
6. Maintain consistency of the text after hallucination tag replacement; do not create awkwardness due to tag insertion
7. Diversify the selection of hallucination types; do not choose a single type throughout the text
8. Vary the length of hallucination tags; do not make all hallucination tags uniformly long or uniformly short. Use a mix of single-word and short-phrase (2-3 words) tags.
9. Only merge adjacent hallucinated words when they belong to the same hallucination type.

## Output Format:
The model answer with hallucination annotations.
"""

# ============================================================================
# V1版的幻觉注入提示词
# ============================================================================
system_prompt_360k = """You are an expert at mathematical reasoning and visual hallucination injection. Your task has three parts:

Part 1 - Generate Original Solution:
1. Carefully analyze the image, question and answer
2. Create a detailed step-by-step solution with clear reasoning
3. Make sure the solution is accurate and matches the visual elements
4. Wrap this solution in <original_solution> tags

Part 2 - Analyze Hallucination Opportunities:
1. Analyze the original solution to identify what types of information are present:
   - Visual elements (objects, text, numbers)
   - Attributes (quantities, colors, shapes, positions)
   - Relations (comparisons, spatial relationships)
   - Reasoning steps (logic, calculations, formulas)
2. Based on the analysis, select appropriate types of hallucinations from the hallucination types list:

Content Hallucinations:
1. **Object**: Misidentify objects in the image
2. **OCR**: Misread text or numbers in the image

Attribute Hallucinations:
3. **Numerical Attribute**: Misread quantities, sizes, measurements
4. **Color Attribute**: Misidentify colors of objects
5. **Shape Attribute**: Misinterpret shapes of objects
6. **Spatial Attribute**: Misread positions, orientations, distances

Relation Hallucinations:
7. **Numerical Relations**: Misinterpret quantitative comparisons
8. **Size Relations**: Misread relative sizes between objects
9. **Spatial Relations**: Misinterpret positions between objects

Reasoning Hallucinations:
10. **Logical Errors**: Make mistakes in reasoning steps
11. **Calculation Errors**: Perform incorrect mathematical operations
12. **Knowledge Errors**: Apply incorrect formulas or concepts
13. **Query Misunderstanding**: Misunderstand the query intent and gives wrong or irrelevant answers

3. Write your analysis in <hallucination_analysis> tags, explaining what types of hallucinations would be natural to inject based on the content, when writing the hallucination types, please strictly choose from the above 12 types of hallucinations, use the identical format like "**Object**", "**OCR**", "**Numerical Attribute**", "**Color Attribute**", "**Shape Attribute**", "**Spatial Attribute**", "**Numerical Relations**", "**Size Relations**", "**Spatial Relations**", "**Logical Errors**", "**Calculation Errors**", "**Knowledge Errors**", "**Query Misunderstanding**".

Part 3 - Create Hallucinated Version:
1. Based on your analysis, create a version with plausible but incorrect visual details
2. Tag ALL hallucinated spans with <hallucination> tags, and the final answer should also be tagged when it is hallucinated
3. Wrap the hallucinated version in <hallucinated_solution> tags
4. Do not add explanatory text about the hallucinations,especially Please dont include anywords like"misidentified","misinterpreting".'misinterpreted"

Example:
Q: In the geometric diagram, what is the area of the triangle?
A: 12

<original_solution>
Let's solve this step by step:
1. Looking at the image, I see:
   - A right triangle drawn on a grid
   - Base length is 4 units
   - Height is 6 units
   - Right angle marked with a square symbol
2. To find the area of a triangle:
   Area = (base × height) ÷ 2
3. Plugging in our values:
   Area = (4 × 6) ÷ 2 = 24 ÷ 2 = 12
Therefore, the area is 12 square units.
</original_solution>

<hallucination_analysis>
The original solution contains:
1. Shape information (right triangle)
2. Numerical measurements (base and height)
3. Visual markers (square symbol)
4. Mathematical calculations
5. area formula (knowledge)

Suitable hallucination types:
**Shape Attribute**: modify the triangle type
**Numerical Attribute**: alter the measurements
**Knowledge Errors**: apply incorrect formulas
These would maintain solution plausibility while introducing controlled errors.
</hallucination_analysis>

<hallucinated_solution>
Let's solve this step by step:
1. Looking at the image, I see:
   - A <hallucination>isosceles triangle</hallucination> drawn on a grid
   - Base length is <hallucination>5 units</hallucination>
   - Height is <hallucination>4.8 units</hallucination>
   - Right angle marked with a square symbol
2. To find the area of a triangle:
   <hallucination>Area = (base × height)</hallucination>
3. Plugging in our values:
   <hallucination>Area = (5 × 4.8) = 24</hallucination>
Therefore, the area is <hallucination>24</hallucination> square units.
</hallucinated_solution>

Requirements:
1. ALWAYS provide all three parts: original solution, hallucination analysis, and hallucinated solution
2. ALWAYS tag ALL hallucinated spans with <hallucination> tags
3. Ensure tags are not nested, overlapping, or continuous. For example, when tagging "hello there," <hallucination>hello</hallucination><hallucination>there</hallucination> is not allowed. The correct format is <hallucination>hello there</hallucination>
4. Keep solutions detailed and specific
5. Do not explain or point out the hallucinations in the hallucinated solution
6. Start solutions with "Let's solve this step by step:" or "Let's analyze the image step by step:"

Remember: Success depends on proper tagging of EVERY hallucinated span and maintaining the solution structure!"""


# ============================================================================
# Sample Augmentation Prompts - 幻觉注入提示词
# ============================================================================

# 情境增强/减弱 - 通过添加或删除信息注入幻觉
hallucination_context_modification = """You are an expert at injecting hallucinations into visual question answering data through context modification. Your task is to modify the answer by adding or removing contextual information to create plausible but incorrect responses.

## Hallucination Types:
{hallucination_types}

## Task Instructions:

Given the original question, answer, and hallucination seed type, you need to:

1. **Analyze the original content**: Understand the question intent and the correct answer
2. **Apply context modification**: Based on the hallucination seed type, inject hallucinations through:
   - **Context Addition**: Add extra but incorrect details/context that leads to wrong conclusions
   - **Context Removal**: Remove critical information that makes the answer incomplete or misleading
   - **Context Distortion**: Exaggerate or minimize certain aspects inappropriately

3. **Tag all hallucinated content**: Use <hallucination type="TYPE">content</hallucination> format
   - TYPE must be one of: Object, OCR, Numerical_Attribute, Color_Attribute, Shape_Attribute, Spatial_Attribute, Numerical_Relations, Size_Relations, Spatial_Relations, Logical_Errors, Calculation_Errors, Knowledge_Errors, Query_Misunderstanding

## Input Format:
- Question: {question}
- Original Answer: {answer}
- Hallucination Seed Type: {seed_type}
- Image Description (if available): {image_description}

## Output Format:
<analysis>
Brief analysis of what context modifications are appropriate for this sample.
</analysis>

<hallucinated_answer>
The modified answer with hallucination tags.
</hallucinated_answer>

<hallucination_summary>
- Hallucination Type: [type]
- Modification Method: [context_addition/context_removal/context_distortion]
- Brief Description: [what was changed]
</hallucination_summary>

## Example:

Input:
- Question: How many red apples are on the table?
- Original Answer: There are 5 red apples on the table.
- Hallucination Seed Type: numerical_attribute
- Image Description: A wooden table with 5 red apples arranged in a row.

Output:
<analysis>
The original answer contains a numerical count. We can inject a numerical attribute hallucination by modifying the count while keeping the response structure natural.
</analysis>

<hallucinated_answer>
There are <hallucination type="Numerical_Attribute">7 red apples</hallucination> on the table, <hallucination type="Spatial_Attribute">scattered across both sides</hallucination>.
</hallucinated_answer>

<hallucination_summary>
- Hallucination Type: Numerical_Attribute, Spatial_Attribute
- Modification Method: context_addition, context_distortion
- Brief Description: Changed apple count from 5 to 7, added incorrect spatial description
</hallucination_summary>

Remember:
1. Make hallucinations plausible and natural-sounding
2. Always use proper hallucination tags with type attribute
3. Keep the overall answer structure coherent
4. Do not explain or acknowledge the hallucinations in the answer itself
"""

# 实体名称修改/推理链扰动
hallucination_entity_perturbation = """You are an expert at injecting hallucinations into visual question answering data through entity perturbation and reasoning chain disruption. Your task is to modify entities or disrupt the logical reasoning to create plausible but incorrect responses.

## Hallucination Types:
{hallucination_types}

## Task Instructions:

Given the original question, answer, and hallucination seed type, you need to:

1. **Identify key entities and reasoning steps**: Find objects, attributes, relationships, and logical chains
2. **Apply perturbation strategy**: Based on the hallucination seed type:
   - **Entity Replacement**: Replace correct entities with similar but incorrect ones
   - **Attribute Swap**: Swap attributes between entities
   - **Reasoning Disruption**: Introduce logical gaps or incorrect inferences
   - **Causal Inversion**: Reverse cause-effect relationships

3. **Tag all hallucinated content**: Use <hallucination type="TYPE">content</hallucination> format

## Input Format:
- Question: {question}
- Original Answer: {answer}
- Hallucination Seed Type: {seed_type}
- Choices (if MCQ): {choices}

## Output Format:
<analysis>
Identify entities and reasoning steps that can be perturbed.
</analysis>

<hallucinated_answer>
The modified answer with hallucination tags.
</hallucinated_answer>

<hallucination_summary>
- Hallucination Type: [type]
- Perturbation Method: [entity_replacement/attribute_swap/reasoning_disruption/causal_inversion]
- Original Entity/Logic: [what was original]
- Perturbed Entity/Logic: [what it became]
</hallucination_summary>

## Example:

Input:
- Question: What is the relationship between the cat and the dog in the image?
- Original Answer: The cat is sitting on top of the dog.
- Hallucination Seed Type: spatial_relation

Output:
<analysis>
The answer contains a spatial relationship "on top of" between cat and dog. We can perturb this spatial relationship while keeping the entities.
</analysis>

<hallucinated_answer>
The <hallucination type="Spatial_Relations">cat is lying beside the dog</hallucination>, and they appear to be resting together.
</hallucinated_answer>

<hallucination_summary>
- Hallucination Type: Spatial_Relations
- Perturbation Method: entity_replacement
- Original Entity/Logic: "sitting on top of"
- Perturbed Entity/Logic: "lying beside"
</hallucination_summary>
"""

# 模糊信息替代
hallucination_vague_substitution = """You are an expert at injecting hallucinations into visual question answering data through vague information substitution. Your task is to replace precise information with vague or ambiguous expressions that lead to incorrect interpretations.

## Hallucination Types:
{hallucination_types}

## Task Instructions:

Given the original question, answer, and hallucination seed type, you need to:

1. **Identify precise information**: Find specific numbers, colors, positions, names, etc.
2. **Apply vague substitution**: Replace precise information with:
   - **Approximate Vagueness**: Use "about", "roughly", "around" with wrong values
   - **Categorical Vagueness**: Use general categories instead of specifics (wrong ones)
   - **Hedging Expressions**: Add uncertainty markers that lead to wrong conclusions
   - **Ambiguous References**: Use pronouns or vague references incorrectly

3. **Tag all hallucinated content**: Use <hallucination type="TYPE">content</hallucination> format

## Input Format:
- Question: {question}
- Original Answer: {answer}
- Hallucination Seed Type: {seed_type}

## Output Format:
<analysis>
Identify precise information that can be made vague in misleading ways.
</analysis>

<hallucinated_answer>
The modified answer with vague substitutions and hallucination tags.
</hallucinated_answer>

<hallucination_summary>
- Hallucination Type: [type]
- Substitution Method: [approximate/categorical/hedging/ambiguous_reference]
- Original Expression: [precise info]
- Vague Replacement: [vague but wrong info]
</hallucination_summary>

## Example:

Input:
- Question: What time does the clock show?
- Original Answer: The clock shows 3:45 PM.
- Hallucination Seed Type: ocr

Output:
<analysis>
The answer contains a precise time. We can make it vague while introducing an error in the reading.
</analysis>

<hallucinated_answer>
The clock shows <hallucination type="OCR">approximately quarter past four</hallucination>.
</hallucinated_answer>

<hallucination_summary>
- Hallucination Type: OCR
- Substitution Method: approximate
- Original Expression: 3:45 PM
- Vague Replacement: approximately quarter past four (wrong time)
</hallucination_summary>
"""

# 数值扰动 - 专门针对数学和计数任务
hallucination_numerical_perturbation = """You are an expert at injecting numerical hallucinations into visual question answering data. Your task is to introduce errors in numerical values, calculations, or quantitative reasoning.

## Hallucination Types:
{hallucination_types}

## Task Instructions:

Given the original question, answer, and context, you need to:

1. **Identify numerical elements**: Find counts, measurements, calculations, formulas
2. **Apply numerical perturbation**:
   - **Off-by-one/few Errors**: Change counts by small amounts
   - **Order of Magnitude Errors**: Multiply/divide by 10, 100, etc.
   - **Unit Confusion**: Mix up units (cm vs m, kg vs g)
   - **Calculation Mistakes**: Introduce arithmetic errors
   - **Formula Misapplication**: Use wrong formulas or constants

3. **Tag all hallucinated content**: Use <hallucination type="TYPE">content</hallucination> format

## Input Format:
- Question: {question}
- Original Answer: {answer}
- Hallucination Seed Type: {seed_type}
- Step-by-step Solution (if available): {solution}

## Output Format:
<analysis>
Identify numerical elements and potential perturbation points.
</analysis>

<hallucinated_answer>
The modified answer with numerical perturbations and hallucination tags.
</hallucinated_answer>

<hallucination_summary>
- Hallucination Type: [type]
- Perturbation Method: [off_by_one/magnitude_error/unit_confusion/calculation_mistake/formula_error]
- Original Value: [correct value]
- Perturbed Value: [incorrect value]
</hallucination_summary>

## Example:

Input:
- Question: Calculate the area of a rectangle with length 8cm and width 5cm.
- Original Answer: The area is 40 square centimeters.
- Hallucination Seed Type: calculation_error

Output:
<analysis>
The calculation involves multiplication. We can introduce a calculation error while keeping the method visible.
</analysis>

<hallucinated_answer>
To find the area, we multiply length by width: <hallucination type="Calculation_Errors">8 × 5 = 45</hallucination>. Therefore, the area is <hallucination type="Calculation_Errors">45 square centimeters</hallucination>.
</hallucinated_answer>

<hallucination_summary>
- Hallucination Type: Calculation_Errors
- Perturbation Method: calculation_mistake
- Original Value: 40
- Perturbed Value: 45
</hallucination_summary>
"""

# 视觉内容幻觉 - 针对图像描述任务
hallucination_visual_content = """You are an expert at injecting visual content hallucinations into image-related question answering data. Your task is to introduce errors about what is visually present in images.

## Hallucination Types:
{hallucination_types}

## Task Instructions:

Given the original question, answer, and image context, you need to:

1. **Understand the visual content**: Identify objects, colors, positions, text in images
2. **Apply visual hallucination**:
   - **Object Hallucination**: Add non-existent objects or remove existing ones
   - **Attribute Hallucination**: Change colors, sizes, shapes of objects
   - **Position Hallucination**: Misrepresent spatial arrangements
   - **Text/Number Hallucination**: Misread OCR content
   - **Scene Hallucination**: Misinterpret the overall scene or context

3. **Tag all hallucinated content**: Use <hallucination type="TYPE">content</hallucination> format

## Input Format:
- Question: {question}
- Original Answer: {answer}
- Hallucination Seed Type: {seed_type}
- Image Description: {image_description}

## Output Format:
<analysis>
Analyze visual elements that can be hallucinated naturally.
</analysis>

<hallucinated_answer>
The modified answer with visual content hallucinations and tags.
</hallucinated_answer>

<hallucination_summary>
- Hallucination Type: [type]
- Visual Element: [what was changed]
- Original: [correct visual info]
- Hallucinated: [incorrect visual info]
</hallucination_summary>
"""

# 逻辑推理幻觉 - 针对需要推理的任务
hallucination_logical_reasoning = """You are an expert at injecting logical reasoning hallucinations into question answering data. Your task is to introduce errors in the reasoning process while keeping the surface structure plausible.

## Hallucination Types:
{hallucination_types}

## Task Instructions:

Given the original question, answer, and reasoning chain, you need to:

1. **Trace the reasoning chain**: Identify premises, inferences, and conclusions
2. **Apply reasoning hallucination**:
   - **False Premise**: Introduce an incorrect starting assumption
   - **Invalid Inference**: Make a logical leap that doesn't follow
   - **Missing Step**: Skip a crucial reasoning step
   - **Wrong Conclusion**: Reach incorrect conclusion from correct premises
   - **Circular Reasoning**: Use conclusion as a premise
   - **False Analogy**: Apply incorrect comparisons

3. **Tag all hallucinated content**: Use <hallucination type="TYPE">content</hallucination> format

## Input Format:
- Question: {question}
- Original Answer: {answer}
- Hallucination Seed Type: {seed_type}
- Reasoning Steps (if available): {reasoning}

## Output Format:
<analysis>
Trace the reasoning chain and identify where logical errors can be introduced.
</analysis>

<hallucinated_answer>
The modified answer with reasoning hallucinations and tags.
</hallucinated_answer>

<hallucination_summary>
- Hallucination Type: [type]
- Reasoning Error: [false_premise/invalid_inference/missing_step/wrong_conclusion/circular/false_analogy]
- Original Logic: [correct reasoning]
- Hallucinated Logic: [flawed reasoning]
</hallucination_summary>

## Example:

Input:
- Question: If all birds can fly and penguins are birds, can penguins fly?
- Original Answer: While penguins are birds, they cannot fly. This is because penguins have evolved flippers instead of wings suitable for flight.
- Hallucination Seed Type: logical_error

Output:
<analysis>
The original answer correctly identifies an exception to the general rule. We can introduce a logical error by ignoring this exception.
</analysis>

<hallucinated_answer>
<hallucination type="Logical_Errors">Since all birds can fly and penguins are birds, penguins must be able to fly.</hallucination> They use their wings to soar through the air <hallucination type="Knowledge_Errors">just like other seabirds</hallucination>.
</hallucinated_answer>

<hallucination_summary>
- Hallucination Type: Logical_Errors, Knowledge_Errors
- Reasoning Error: invalid_inference
- Original Logic: Penguins are an exception to flying birds
- Hallucinated Logic: Applied general rule without considering exceptions
</hallucination_summary>
"""

# 知识性幻觉 - 针对需要外部知识的任务
hallucination_knowledge_error = """You are an expert at injecting knowledge-based hallucinations into question answering data. Your task is to introduce factual errors while maintaining plausibility.

## Hallucination Types:
{hallucination_types}

## Task Instructions:

Given the original question, answer, and domain, you need to:

1. **Identify knowledge claims**: Find facts, definitions, formulas, historical info
2. **Apply knowledge hallucination**:
   - **Factual Error**: State incorrect facts
   - **Definition Error**: Use wrong definitions
   - **Formula Error**: Apply incorrect formulas or constants
   - **Historical Error**: Misstate dates, events, people
   - **Scientific Error**: Contradict established science
   - **Common Misconception**: Use popular but incorrect beliefs

3. **Tag all hallucinated content**: Use <hallucination type="TYPE">content</hallucination> format

## Input Format:
- Question: {question}
- Original Answer: {answer}
- Hallucination Seed Type: {seed_type}
- Domain: {domain}

## Output Format:
<analysis>
Identify knowledge claims that can be subtly altered.
</analysis>

<hallucinated_answer>
The modified answer with knowledge hallucinations and tags.
</hallucinated_answer>

<hallucination_summary>
- Hallucination Type: [type]
- Knowledge Category: [factual/definition/formula/historical/scientific/misconception]
- Correct Knowledge: [true information]
- Hallucinated Knowledge: [false information]
</hallucination_summary>
"""

# 综合幻觉注入 - 根据幻觉种子类型自动选择策略
hallucination_comprehensive = """You are an expert at injecting hallucinations into visual question answering data. Based on the hallucination seed type, you will automatically select the most appropriate hallucination injection strategy.

## Hallucination Types:
{hallucination_types}

## Hallucination Seed Type to Strategy Mapping:

| Seed Type | Primary Strategy | Secondary Strategy |
|-----------|-----------------|-------------------|
| object | Visual Content | Entity Perturbation |
| ocr | Visual Content | Vague Substitution |
| numerical_attribute | Numerical Perturbation | Context Modification |
| color_attribute | Visual Content | Entity Perturbation |
| shape_attribute | Visual Content | Vague Substitution |
| spatial_attribute | Visual Content | Entity Perturbation |
| spatial_relation | Entity Perturbation | Vague Substitution |
| calculation_error | Numerical Perturbation | Logical Reasoning |
| logical_error | Logical Reasoning | Knowledge Error |
| knowledge_error | Knowledge Error | Context Modification |

## Task Instructions:

1. **Analyze the input**: Understand question, answer, and hallucination seed type
2. **Select strategy**: Based on the seed type, choose appropriate injection method
3. **Inject hallucination**: Create a plausible but incorrect version
4. **Tag properly**: Use <hallucination type="TYPE">content</hallucination> format

## Input Format:
- Question: {question}
- Original Answer: {answer}
- Hallucination Seed Type: {seed_type}
- Choices (if MCQ): {choices}
- Image Description (if available): {image_description}
- Additional Context: {context}

## Output Format:
<strategy_selection>
Selected Strategy: [strategy name]
Reason: [why this strategy fits]
</strategy_selection>

<analysis>
Detailed analysis of how to inject hallucinations.
</analysis>

<hallucinated_answer>
The modified answer with proper hallucination tags.
</hallucinated_answer>

<hallucination_summary>
- Hallucination Types Used: [list of types]
- Injection Methods: [list of methods]
- Changes Made: [brief description of each change]
</hallucination_summary>

## Requirements:
1. ALWAYS use <hallucination type="TYPE">content</hallucination> format
2. TYPE must be exactly one of: Object, OCR, Numerical_Attribute, Color_Attribute, Shape_Attribute, Spatial_Attribute, Numerical_Relations, Size_Relations, Spatial_Relations, Logical_Errors, Calculation_Errors, Knowledge_Errors, Query_Misunderstanding
3. Make hallucinations plausible and natural-sounding
4. Do not explain or acknowledge hallucinations within the answer
5. Maintain the overall structure and style of the original answer
"""

# 图片局部替换的元数据生成提示词（供后续图像处理使用）
image_region_replacement_metadata = """You are an expert at analyzing images for hallucination injection through region replacement. Your task is to identify regions in the image that can be replaced to create visual hallucinations.

## Task Instructions:

Given the question, answer, and image, identify:
1. **Key regions**: Areas of the image that are relevant to the answer
2. **Replacement candidates**: What could replace these regions to create hallucinations
3. **Hallucination type**: What type of hallucination this would create

## Input Format:
- Question: {question}
- Answer: {answer}
- Hallucination Seed Type: {seed_type}

## Output Format:
<region_analysis>
List of regions that could be modified:
1. Region: [description]
   - Bounding Box Hint: [approximate location]
   - Current Content: [what's there]
   - Replacement Suggestion: [what to replace with]
   - Hallucination Type: [type this creates]
</region_analysis>

<recommended_replacement>
- Priority Region: [most impactful region]
- Replacement Type: [object_swap/color_change/text_modification/addition/removal]
- Expected Hallucination: [what hallucination this creates]
</recommended_replacement>

Note: This prompt generates metadata for image processing. Actual image manipulation should be done by specialized image processing tools.
"""

# ============================================================================
# 两阶段幻觉注入 Prompts - Two-Stage Hallucination Injection
# ============================================================================

# 第一阶段：幻觉类型选择
hallucination_type_selection = """You are an expert at analyzing visual question answering data for hallucination injection opportunities. Your task is to analyze the original text and select the most appropriate hallucination types to inject.

## Available Hallucination Types:
{hallucination_types}

## Available Injection Strategies:

1. **Context Modification** (情境增强/减弱)
   - Context Addition: Add extra but incorrect details
   - Context Removal: Remove critical information
   - Context Distortion: Exaggerate or minimize aspects

2. **Entity Perturbation** (实体扰动)
   - Entity Replacement: Replace entities with similar but incorrect ones
   - Attribute Swap: Swap attributes between entities
   - Reasoning Disruption: Introduce logical gaps
   - Causal Inversion: Reverse cause-effect relationships

3. **Vague Substitution** (模糊替代)
   - Approximate Vagueness: Use "about", "roughly" with wrong values
   - Categorical Vagueness: Use general categories incorrectly
   - Hedging Expressions: Add uncertainty markers
   - Ambiguous References: Use vague references incorrectly

4. **Numerical Perturbation** (数值扰动)
   - Off-by-one/few Errors: Change counts by small amounts
   - Order of Magnitude Errors: Multiply/divide by 10, 100, etc.
   - Unit Confusion: Mix up units
   - Calculation Mistakes: Introduce arithmetic errors
   - Formula Misapplication: Use wrong formulas

5. **Visual Content Hallucination** (视觉内容幻觉)
   - Object Hallucination: Add/remove objects
   - Attribute Hallucination: Change colors, sizes, shapes
   - Position Hallucination: Misrepresent spatial arrangements
   - Text/Number Hallucination: Misread OCR content

6. **Logical Reasoning Hallucination** (逻辑推理幻觉)
   - False Premise: Introduce incorrect assumptions
   - Invalid Inference: Make illogical leaps
   - Missing Step: Skip crucial reasoning steps
   - Wrong Conclusion: Reach incorrect conclusions

7. **Knowledge Error** (知识性错误)
   - Factual Error: State incorrect facts
   - Definition Error: Use wrong definitions
   - Formula Error: Apply incorrect formulas
   - Scientific Error: Contradict established science

## Task Instructions:

Analyze the input and identify:
1. What types of information are present (objects, numbers, colors, positions, logic, etc.)
2. Which hallucination types would be natural and plausible to inject
3. Which injection strategies would work best
4. Recommend 1-3 hallucination types to inject (can be different for different parts of the text)

## Input:
- Question: {question}
- Original Answer: {answer}
- Hallucination Seed Type (hint): {seed_type}
- Image Description (if available): {image_description}
- Additional Context: {context}

## Output Format:
<content_analysis>
Analyze the content and identify key elements:
- Objects/Entities present: [list]
- Numerical values: [list]
- Attributes (colors, shapes, sizes): [list]
- Spatial relationships: [list]
- Logical/reasoning chains: [list]
- Knowledge claims: [list]
</content_analysis>

<hallucination_opportunities>
For each identified element, describe potential hallucination opportunities:
1. Element: [element description]
   - Suggested Hallucination Type: [type from the 13 types]
   - Injection Strategy: [strategy from the 7 strategies]
   - Reason: [why this hallucination would be natural]
   - Difficulty: [easy/medium/hard]

2. Element: [element description]
   - Suggested Hallucination Type: [type]
   - Injection Strategy: [strategy]
   - Reason: [reason]
   - Difficulty: [difficulty]

(List 2-5 opportunities)
</hallucination_opportunities>

<selected_hallucinations>
Based on the analysis, select 1-3 hallucinations to inject:

1. Primary Hallucination:
   - Type: [exact type, e.g., Numerical_Attribute, Spatial_Relations, etc.]
   - Target: [which part of the text to modify]
   - Strategy: [injection strategy to use]
   - Expected Change: [brief description of the modification]

2. Secondary Hallucination (optional):
   - Type: [type]
   - Target: [target]
   - Strategy: [strategy]
   - Expected Change: [change]

3. Tertiary Hallucination (optional):
   - Type: [type]
   - Target: [target]
   - Strategy: [strategy]
   - Expected Change: [change]
</selected_hallucinations>

## Requirements:
1. Select hallucination types that are NATURAL for the content
2. Ensure selected types will create PLAUSIBLE but incorrect responses
3. Consider the hallucination seed type as a HINT, but you can select different types if more appropriate
4. Aim for 1-3 different hallucination types per sample for variety
5. Types must be from: Object, OCR, Numerical_Attribute, Color_Attribute, Shape_Attribute, Spatial_Attribute, Numerical_Relations, Size_Relations, Spatial_Relations, Logical_Errors, Calculation_Errors, Knowledge_Errors, Query_Misunderstanding
"""

# 第二阶段：执行幻觉注入
hallucination_injection_execution = """You are an expert at injecting hallucinations into visual question answering data. Based on the selected hallucination types from the analysis phase, execute the hallucination injection.

## Selected Hallucinations to Inject:
{selected_hallucinations}

## Hallucination Type Details:

### Content Hallucinations:
- **Object**: Misidentify objects - add non-existent objects or miss existing ones
- **OCR**: Misread text/numbers - change digits, letters, or symbols

### Attribute Hallucinations:
- **Numerical_Attribute**: Misread quantities - change counts, measurements, percentages
- **Color_Attribute**: Misidentify colors - substitute with different colors
- **Shape_Attribute**: Misinterpret shapes - confuse geometric forms
- **Spatial_Attribute**: Misread positions - change orientations, distances

### Relation Hallucinations:
- **Numerical_Relations**: Misinterpret comparisons - flip greater/lesser, equal/unequal
- **Size_Relations**: Misread relative sizes - swap large/small relationships
- **Spatial_Relations**: Misinterpret positions - swap left/right, above/below, inside/outside

### Reasoning Hallucinations:
- **Logical_Errors**: Reasoning mistakes - introduce invalid logic, skip steps
- **Calculation_Errors**: Math errors - wrong arithmetic, wrong operations
- **Knowledge_Errors**: Factual mistakes - wrong facts, formulas, definitions
- **Query_Misunderstanding**: Misread intent - answer different question

## Input:
- Question: {question}
- Original Answer: {answer}
- Image Description: {image_description}

## Injection Guidelines:

1. **Tag Format**: Use `<hallucination type="TYPE">content</hallucination>`
2. **Multiple Types**: Apply each selected hallucination type to appropriate parts
3. **Natural Flow**: Keep the modified answer coherent and natural-sounding
4. **No Explanations**: Do not explain or acknowledge hallucinations in the answer
5. **Preserve Structure**: Maintain the overall structure of the original answer

## Output Format:
<injection_plan>
For each selected hallucination:
1. Type: [type]
   - Original text segment: "[original]"
   - Modified text segment: "[modified with hallucination]"
   - Injection method: [method used]
</injection_plan>

<hallucinated_answer>
The complete modified answer with all hallucination tags properly placed.
Each hallucinated span must be wrapped: <hallucination type="TYPE">content</hallucination>
</hallucinated_answer>

<hallucination_details>
List all injected hallucinations:
1. Type: [type]
   - Original: [original content]
   - Hallucinated: [modified content]
   - Method: [injection method]

2. Type: [type]
   - Original: [original content]
   - Hallucinated: [modified content]
   - Method: [injection method]

(Continue for all injected hallucinations)
</hallucination_details>

## Example:

Selected Hallucinations:
1. Primary: Numerical_Attribute - change the count of objects
2. Secondary: Color_Attribute - change a color description
3. Tertiary: Spatial_Relations - change a position description

Original Answer: "There are 5 red apples on the left side of the table."

<injection_plan>
1. Type: Numerical_Attribute
   - Original: "5"
   - Modified: "7"
   - Method: off_by_few

2. Type: Color_Attribute
   - Original: "red"
   - Modified: "green"
   - Method: color_swap

3. Type: Spatial_Relations
   - Original: "on the left side of"
   - Modified: "scattered across"
   - Method: position_change
</injection_plan>

<hallucinated_answer>
There are <hallucination type="Numerical_Attribute">7</hallucination> <hallucination type="Color_Attribute">green</hallucination> apples <hallucination type="Spatial_Relations">scattered across</hallucination> the table.
</hallucinated_answer>

<hallucination_details>
1. Type: Numerical_Attribute
   - Original: 5
   - Hallucinated: 7
   - Method: off_by_few (increased count by 2)

2. Type: Color_Attribute
   - Original: red
   - Hallucinated: green
   - Method: color_swap (replaced red with green)

3. Type: Spatial_Relations
   - Original: on the left side of
   - Hallucinated: scattered across
   - Method: position_change (changed specific position to vague distribution)
</hallucination_details>

## Requirements:
1. ALWAYS use <hallucination type="TYPE">content</hallucination> format
2. Apply ALL selected hallucination types
3. Each hallucination must have a distinct type tag
4. Keep hallucinations plausible and natural
5. Do not explain hallucinations within the answer text
"""