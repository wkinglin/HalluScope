#!/bin/bash
# RL GRPO Training with EasyR1/veRL
# Usage: bash scripts/train_rl.sh --name <experiment_name> --data <rl_data_dir> [options]
#
# Required:
#   --name          Experiment name
#   --data          RL data directory under data/RL_Data/
#
# Optional:
#   --model         Model path (default: Qwen/Qwen3-VL-8B-Instruct)
#   --reward        Reward type: cls, cls_only, det (default: cls)
#   --max-steps     Max training steps (default: 200)
#   --gpus          Number of GPUs per node (default: 2)
#   --lam           Lambda for cls reward (default: 0.3)

set -x

MODEL_PATH="Qwen/Qwen3-VL-8B-Instruct"
REWARD_TYPE="cls"
MAX_STEPS=200
N_GPUS=2
LAM=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --name) EXPERIMENT_NAME="$2"; shift 2;;
        --data) RL_DATA_DIR="$2"; shift 2;;
        --model) MODEL_PATH="$2"; shift 2;;
        --reward) REWARD_TYPE="$2"; shift 2;;
        --max-steps) MAX_STEPS="$2"; shift 2;;
        --gpus) N_GPUS="$2"; shift 2;;
        --lam) LAM="$2"; shift 2;;
        *) echo "Unknown option: $1"; exit 1;;
    esac
done

if [ -z "$EXPERIMENT_NAME" ] || [ -z "$RL_DATA_DIR" ]; then
    echo "Error: --name and --data are required"
    exit 1
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR=${PROJECT_ROOT}/data/RL_Data/${RL_DATA_DIR}

if [ ! -d "$DATA_DIR" ]; then
    echo "Error: RL data directory not found: $DATA_DIR"
    exit 1
fi

case $REWARD_TYPE in
    cls) REWARD_FUNC="./halluscope/reward/detection_and_classification.py:compute_score";;
    cls_only) REWARD_FUNC="./halluscope/reward/classification_only.py:compute_score";;
    det) REWARD_FUNC="./halluscope/reward/detection_only.py:compute_score";;
    *) echo "Error: --reward must be one of cls, cls_only, det"; exit 1;;
esac

echo "=========================================="
echo "RL GRPO Training: ${EXPERIMENT_NAME}"
echo "=========================================="
echo "Model:      ${MODEL_PATH}"
echo "Data:       ${DATA_DIR}"
echo "Reward:     ${REWARD_TYPE} (${REWARD_FUNC})"
echo "Lambda:     ${LAM:-default}"
echo "Max Steps:  ${MAX_STEPS}"
echo "GPUs:       ${N_GPUS}"
echo "=========================================="

cd ${PROJECT_ROOT}

REWARD_KWARGS_ARGS=""
if [[ -n "$LAM" ]]; then
    REWARD_KWARGS_ARGS="${REWARD_KWARGS_ARGS} worker.reward.reward_function_kwargs.lam=${LAM}"
fi

python3 -m verl.trainer.main \
    config=./configs/grpo.yaml \
    data.train_files=./${DATA_DIR#${PROJECT_ROOT}/}/train.parquet \
    data.val_files=./${DATA_DIR#${PROJECT_ROOT}/}/val.parquet \
    data.image_dir=./${DATA_DIR#${PROJECT_ROOT}/}/ \
    data.format_prompt=./configs/hallucination_detection.jinja \
    worker.actor.model.model_path=${MODEL_PATH} \
    worker.reward.reward_function=${REWARD_FUNC} \
    trainer.experiment_name=${EXPERIMENT_NAME} \
    trainer.n_gpus_per_node=${N_GPUS} \
    trainer.total_epochs=3 \
    trainer.max_steps=${MAX_STEPS} \
    ${REWARD_KWARGS_ARGS}
