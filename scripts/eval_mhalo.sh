#!/bin/bash
# Evaluate model on MHALO benchmark
# Usage: bash scripts/eval_mhalo.sh <model_path> [dataset] [hallucination_ratio]

MODEL_PATH=${1:?"Usage: bash scripts/eval_mhalo.sh <model_path> [dataset] [hallucination_ratio]"}
MHALO_DATASET=${2:-"all"}
MODEL_TYPE=local
HALLUCINATION_RATIO=${3:-"1"}

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_DIR=${PROJECT_ROOT}/data/evaluation_results

cd ${PROJECT_ROOT}

python -m halluscope.eval.evaluate_mhalo \
    --model $MODEL_PATH \
    --model-type $MODEL_TYPE \
    --dataset $MHALO_DATASET \
    --output-dir $OUTPUT_DIR \
    --hallucination-ratio $HALLUCINATION_RATIO
