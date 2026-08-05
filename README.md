# HalluScope

Fine-grained hallucination diagnosis for multimodal large language models — detection, classification, and explanation in one pass.

**Resources:**
- 🤗 Models: [HalluScope-8B](https://huggingface.co/wkinglin/HalluScope-8B) · [HalluScope-4B](https://huggingface.co/wkinglin/HalluScope-4B)
- 🤗 Dataset: [HalluScope-30K](https://huggingface.co/datasets/wkinglin/HalluScope-30K)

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
    --input_dir <source_data_dir> \
    --output_dir <output_dir>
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
    --input <output_dir> \
    --output <sft_dir>

# Generate RL data (Parquet format)
python -m halluscope.data_conversion.generate_rl_data \
    --input <output_dir> \
    --output <rl_dir>
```

The processed dataset is released on HuggingFace: [HalluScope-30K](https://huggingface.co/datasets/wkinglin/HalluScope-30K).

---

### 2. Training

Two-stage training: SFT → RL (GRPO with multi-granularity reward).

#### SFT

```bash
bash scripts/train_sft.sh \
    --name halluscope-8b \
    --data <sft_dir>
```

#### RL (GRPO)

```bash
bash scripts/train_rl.sh \
    --name halluscope-8b-rl \
    --data <rl_dir> \
    --model <sft_checkpoint> \
    --reward cls \
    --lam 0.3
```

Or run both stages sequentially:

```bash
bash scripts/train_sft_then_rl.sh \
    --sft-data <sft_dir> \
    --rl-data <rl_dir>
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
results = evaluator.evaluate(input_file="<benchmark_test_file>")
```

The classification benchmark is released on HuggingFace under the `benchmark`
config of [HalluScope-30K](https://huggingface.co/datasets/wkinglin/HalluScope-30K).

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
└── scripts/                       # Shell scripts (train/eval/mitigation)
```

> Data, benchmarks, and model weights are **not** included in this repository.
> Download them from HuggingFace (see [Models & Data](#models--data)).

## Models & Data

| Resource | Base / Size | HuggingFace |
|----------|-------------|-------------|
| HalluScope-8B | Qwen3-VL-8B-Instruct, SFT + GRPO (λ=0.3) | [wkinglin/HalluScope-8B](https://huggingface.co/wkinglin/HalluScope-8B) |
| HalluScope-4B | Qwen3-VL-4B-Instruct, SFT + GRPO (λ=0.3) | [wkinglin/HalluScope-4B](https://huggingface.co/wkinglin/HalluScope-4B) |
| HalluScope-30K | 27,666 train + 733 benchmark | [wkinglin/HalluScope-30K](https://huggingface.co/datasets/wkinglin/HalluScope-30K) |

## Citation

```bibtex
@inproceedings{jin2026halluscope,
  title     = {HalluScope: Fine-grained Hallucination Diagnosis for Multimodal Large Language Models},
  author    = {Jin, Weilin and Wang, Mingyu and Li, Wenbo and Huang, Haoyang and Wu, Yifan and Li, Ying and Huang, Gang and Wu, Zhonghai},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia (MM '26)},
  year      = {2026}
}
```

## License

Apache License 2.0
