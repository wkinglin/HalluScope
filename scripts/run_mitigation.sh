#!/bin/bash
# Run hallucination mitigation pipeline
# Usage: bash scripts/run_mitigation.sh [options]
#
# Examples:
#   # Initial inference on a benchmark
#   bash scripts/run_mitigation.sh infer \
#       --model /path/to/target-model \
#       --input data/benchmark/test.json \
#       --output_dir data/mitigation_results \
#       --data_type freeform
#
#   # Multi-round feedback mitigation
#   bash scripts/run_mitigation.sh feedback \
#       --mode structured \
#       --data_type freeform \
#       --diagnosis_model /path/to/halluscope-detector \
#       --target_model /path/to/target-model \
#       --input data/mitigation_results/results.json \
#       --output_dir data/mitigation_results/feedback \
#       --base_total 500 --base_correct 300

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd ${PROJECT_ROOT}

python -m halluscope.mitigation.mitigation_runner "$@"
