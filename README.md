# HalluScope

Fine-grained hallucination diagnosis for multimodal large language models — detection, classification, and explanation in one pass.

## Overview

HalluScope trains a lightweight diagnostic model that takes an image + model response and outputs span-level hallucination annotations with 12 fine-grained types:

```xml
<Tagged_Text>
The <hallucination type="Color_Attribute">bright red</hallucination>
<hallucination type="Object">sports</hallucination> car is
<hallucination type="Spatial_Attribute">parked near a lake</hallucination>.
</Tagged_Text>
```

**Hallucination Taxonomy** (6 perception + 6 reasoning):

| Category | Types |
|----------|-------|
| Perception | Object, OCR, Numerical_Attribute, Color_Attribute, Shape_Attribute, Spatial_Attribute |
| Reasoning | Logical_Error, Calculation_Error, Knowledge_Error, Query_Misunderstanding, Numerical_Relation, Spatial_Relation |

## Installation

```bash
pip install -e .

# With training dependencies
pip install -e ".[sft]"    # SFT (LLaMA-Factory)
pip install -e ".[rl]"     # RL (EasyR1/veRL)
pip install -e ".[all]"    # Full
```

---

## Pipeline

The full pipeline follows three stages: **Data Generation → Training → Evaluation / Mitigation**.

### 1. Data Generation

Generate span-level hallucination annotations for source datasets using injection + annotation dual strategy.

```bash
# Run the full data generation pipeline
python -m halluscope.data_generation.run_pipeline \
    --input_dir data/source \
    --output_dir data/pipeline_output
```

**Pipeline stages** (`halluscope/data_generation/`):

| Module | Role |
|--------|------|
| `model_answer.py` | Get target model responses |
| `generate.py` | Inject/annotate hallucinations via Gemini |
| `hallucination_classification.py` | Classify hallucination types |
| `verification.py` | Three-stage QC (label, text quality, tag consistency) |
| `augmentation.py` | Data augmentation for rare types |
| `tag_normalizer.py` | Normalize hallucination tags |

**Convert to training formats** (`halluscope/data_conversion/`):

```bash
# Generate SFT data (Alpaca format)
python -m halluscope.data_conversion.generate_sft_data \
    --input data/pipeline_output \
    --output data/train/sft

# Generate RL data (Parquet format)
python -m halluscope.data_conversion.generate_rl_data \
    --input data/pipeline_output \
    --output data/train/rl
```

See [data/README.md](data/README.md) for data format documentation and statistics.

---

### 2. Training

Two-stage training: SFT → RL (GRPO with multi-granularity reward).

#### SFT

```bash
bash scripts/train_sft.sh \
    --name halluscope-8b \
    --data data/train/sft
```

#### RL (GRPO)

```bash
bash scripts/train_rl.sh \
    --name halluscope-8b-rl \
    --data data/train/rl \
    --model checkpoints/merged/halluscope-8b \
    --reward cls \
    --lam 0.3
```

Or run both stages sequentially:

```bash
bash scripts/train_sft_then_rl.sh \
    --sft-data data/train/sft \
    --rl-data data/train/rl
```

**RL Reward Function** (`halluscope/reward/`):

```
R = I_format × ((1 - λ) × R_det + λ × R_cls)
```

| Component | Description |
|-----------|-------------|
| `I_format` | Binary format gate (XML parseable or not) |
| `R_det` | Hungarian-matched soft-IoU + Gaussian count penalty |
| `R_cls` | IoU-gated type classification reward |
| `λ` | Detection/classification balance (default: 0.3) |

Reward variants: `detection_only.py`, `classification_only.py`, `detection_and_classification.py`.

**Config**: `configs/grpo.yaml` (GRPO hyperparameters), `configs/hallucination_detection.jinja` (chat template).

---

### 3. Evaluation

#### HalluScope Benchmark (Classification)

```bash
bash scripts/eval.sh /path/to/model
```

Metrics: Macro-F1, Micro-F1, per-type F1 (12 classes), F1_M, F1_IoU.

#### MHALO Benchmark (Detection)

```bash
bash scripts/eval_mhalo.sh /path/to/model all
```

Metrics: F1_M (exact match), F1_IoU (IoU ≥ 0.5).

#### Programmatic Evaluation

```python
from halluscope.eval.evaluate import HallucinationEvaluator

evaluator = HallucinationEvaluator(model_path="/path/to/model")
results = evaluator.evaluate(input_file="benchmark/classification/all_test_eval.json")
```

---

### 4. Mitigation

Use HalluScope as a diagnostic feedback model to reduce hallucinations in target VLMs.

```bash
bash scripts/run_mitigation.sh \
    --model /path/to/target-model \
    --benchmark mmstar \
    --detector /path/to/halluscope-8b
```

Feedback modes (`halluscope/mitigation/`):

| Mode | Signal |
|------|--------|
| Self-Refine | "Try again" (no diagnosis) |
| CRITIC-Det | Span locations only |
| CRITIC-Cls | Spans + type labels |
| HalluScope | Spans + types + explanation |

Standalone mitigation scripts for benchmarks:
- `run_chair_mitigation.py` — COCO captioning (CHAIRs/CHAIRi)
- `run_amber_mitigation.py` — AMBER generative (CHAIR/Cover/Hal/Cog)

---

## Project Structure

```
HalluScope/
├── halluscope/                    # Main package
│   ├── data_generation/           #   Annotation pipeline (inject/annotate/verify)
│   ├── data_conversion/           #   Convert to SFT/RL formats
│   ├── eval/                      #   Evaluation (HalluScope, MHALO, HalLoc)
│   ├── reward/                    #   RL reward functions
│   ├── mitigation/                #   Diagnosis-driven feedback
│   ├── prompts/                   #   Prompt templates
│   └── utils/                     #   Utilities
├── configs/                       # Training configs (GRPO YAML, chat template)
├── scripts/                       # Shell scripts (train/eval/mitigation)
├── data/                          # Training data (source → merge → train)
├── benchmark/                     # Evaluation benchmarks
├── models/                        # Model checkpoints
└── results/                       # Experiment results
```

## Models

| Model | Base | Training | HuggingFace |
|-------|------|----------|-------------|
| HalluScope-8B | Qwen3-VL-8B-Instruct | SFT + GRPO (λ=0.3) | [Coming Soon]() |
| HalluScope-4B | Qwen3-VL-4B-Instruct | SFT + GRPO (λ=0.3) | [Coming Soon]() |

## Citation

```bibtex
@inproceedings{halluscope2025,
  title={HalluScope: A Fine-Grained Benchmark and Multi-Dimensional Taxonomy for Multimodal Hallucination Detection},
  author={},
  booktitle={},
  year={2025}
}
```

## License

Apache License 2.0
