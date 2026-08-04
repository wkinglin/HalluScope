#!/bin/bash
# End-to-end pipeline: SFT -> Merge LoRA -> RL
# Usage: bash scripts/train_sft_then_rl.sh --sft-data <dir> --rl-data <dir> [options]
#
# Required:
#   --sft-data       SFT data dir name under data/SFT_Data/
#   --rl-data        RL data dir name under data/RL_Data/
#
# Optional:
#   --model          Base model path (default: Qwen/Qwen3-VL-8B-Instruct)
#   --reward         Reward type: cls, cls_only, det (default: cls)
#   --lam            Lambda for reward function (default: 0.3)
#   --sft-epochs     SFT epochs (default: 1)
#   --rl-max-steps   RL max steps (default: 200)
#   --gpus           GPUs per node (default: 2)
#   --skip-sft       Skip SFT stage
#   --skip-merge     Skip merge stage
#   --skip-rl        Stop after merge

set -euo pipefail

BASE_MODEL="Qwen/Qwen3-VL-8B-Instruct"
REWARD_TYPE="cls"
SFT_EPOCHS=1
RL_MAX_STEPS=200
N_GPUS=2
LAM=""
SKIP_SFT=false
SKIP_MERGE=false
SKIP_RL=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --sft-data) SFT_DATA_DIR="$2"; shift 2;;
        --rl-data) RL_DATA_DIR="$2"; shift 2;;
        --model) BASE_MODEL="$2"; shift 2;;
        --reward) REWARD_TYPE="$2"; shift 2;;
        --lam) LAM="$2"; shift 2;;
        --sft-epochs) SFT_EPOCHS="$2"; shift 2;;
        --rl-max-steps) RL_MAX_STEPS="$2"; shift 2;;
        --gpus) N_GPUS="$2"; shift 2;;
        --skip-sft) SKIP_SFT=true; shift;;
        --skip-merge) SKIP_MERGE=true; shift;;
        --skip-rl) SKIP_RL=true; shift;;
        *) echo "Unknown option: $1"; exit 1;;
    esac
done

if [[ -z "${SFT_DATA_DIR:-}" || -z "${RL_DATA_DIR:-}" ]]; then
    echo "Error: --sft-data and --rl-data are required"
    exit 1
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_BASENAME="$(basename "${BASE_MODEL}")"
SFT_EXPERIMENT_NAME="${MODEL_BASENAME}-SFT@${SFT_DATA_DIR#sft_}"
RL_EXPERIMENT_NAME="${SFT_EXPERIMENT_NAME}--RL-${REWARD_TYPE}@${RL_DATA_DIR#rl_}"

echo "=========================================="
echo "SFT -> Merge -> RL Pipeline"
echo "=========================================="
echo "Base Model: ${BASE_MODEL}"
echo "SFT Data:   ${SFT_DATA_DIR}"
echo "RL Data:    ${RL_DATA_DIR}"
echo "Reward:     ${REWARD_TYPE}"
echo "=========================================="

# Step 1: SFT
if [[ "$SKIP_SFT" != true ]]; then
    bash "${PROJECT_ROOT}/scripts/train_sft.sh" \
        --name "${SFT_EXPERIMENT_NAME}" \
        --data "${SFT_DATA_DIR}" \
        --model "${BASE_MODEL}" \
        --epochs "${SFT_EPOCHS}"
fi

# Step 2: Merge LoRA
if [[ "$SKIP_MERGE" != true ]]; then
    bash "${PROJECT_ROOT}/scripts/merge_lora.sh" \
        --adapter-path "${PROJECT_ROOT}/checkpoints/lora/${SFT_EXPERIMENT_NAME}" \
        --base-model "${BASE_MODEL}"
fi

# Step 3: RL
if [[ "$SKIP_RL" == true ]]; then
    echo "Skipping RL stage (--skip-rl)"
    exit 0
fi

MERGED_MODEL_PATH="${PROJECT_ROOT}/checkpoints/merged/${SFT_EXPERIMENT_NAME}"

RL_ARGS=(
    --name "${RL_EXPERIMENT_NAME}"
    --data "${RL_DATA_DIR}"
    --model "${MERGED_MODEL_PATH}"
    --reward "${REWARD_TYPE}"
    --max-steps "${RL_MAX_STEPS}"
    --gpus "${N_GPUS}"
)
if [[ -n "$LAM" ]]; then
    RL_ARGS+=(--lam "${LAM}")
fi

bash "${PROJECT_ROOT}/scripts/train_rl.sh" "${RL_ARGS[@]}"
