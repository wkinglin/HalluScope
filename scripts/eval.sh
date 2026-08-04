#!/bin/bash
# Evaluate model on HalluScope benchmark
# Usage: bash scripts/eval.sh <model_path> [local|api] [max_workers]

MODEL=${1:?"Usage: bash scripts/eval.sh <model_path> [local|api] [max_workers]"}
MODEL_TYPE=${2:-"local"}
MAX_WORKERS=${3:-32}

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_DATA=${PROJECT_ROOT}/data/benchmark/test.json
OUTPUT_DIR=${PROJECT_ROOT}/data/evaluation_results

cd ${PROJECT_ROOT}

if [ "$MODEL_TYPE" = "api" ]; then
    echo "=== Evaluating API model: $MODEL ==="
    python -m halluscope.eval.evaluate \
        --input_file $TEST_DATA \
        --model $MODEL \
        --model_type api \
        --output-format xml \
        --output_path $OUTPUT_DIR \
        --max_workers $MAX_WORKERS \
        --batch-size $MAX_WORKERS
else
    echo "=== Evaluating local model: $MODEL ==="
    python -m halluscope.eval.evaluate \
        --input_file $TEST_DATA \
        --model $MODEL \
        --model_type local \
        --output-format xml \
        --output_path $OUTPUT_DIR
fi
