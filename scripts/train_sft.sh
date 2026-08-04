#!/bin/bash
# SFT Training with LLaMA-Factory
# Usage: bash scripts/train_sft.sh --name <experiment_name> --data <sft_data_dir> [options]
#
# Required:
#   --name          Experiment name
#   --data          SFT data directory under data/SFT_Data/
#
# Optional:
#   --model         Base model path (default: Qwen/Qwen3-VL-8B-Instruct)
#   --rank          LoRA rank (default: 8)
#   --alpha         LoRA alpha (default: 16)
#   --epochs        Training epochs (default: 1)
#   --batch-size    Per-device batch size (default: 8)
#   --save-steps    Save checkpoint every N steps (default: 50)

set -e

MODEL_PATH="Qwen/Qwen3-VL-8B-Instruct"
LORA_RANK=8
LORA_ALPHA=16
NUM_EPOCHS=1
SAVE_STEPS=50
LOG_STEPS=100
BATCH_SIZE=8

while [[ $# -gt 0 ]]; do
    case $1 in
        --name) EXPERIMENT_NAME="$2"; shift 2;;
        --data) SFT_DATA_DIR="$2"; shift 2;;
        --model) MODEL_PATH="$2"; shift 2;;
        --rank) LORA_RANK="$2"; shift 2;;
        --alpha) LORA_ALPHA="$2"; shift 2;;
        --epochs) NUM_EPOCHS="$2"; shift 2;;
        --batch-size) BATCH_SIZE="$2"; shift 2;;
        --save-steps) SAVE_STEPS="$2"; shift 2;;
        *) echo "Unknown option: $1"; exit 1;;
    esac
done

if [ -z "$EXPERIMENT_NAME" ] || [ -z "$SFT_DATA_DIR" ]; then
    echo "Error: --name and --data are required"
    exit 1
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CHECKPOINT_DIR="${PROJECT_ROOT}/checkpoints/lora/${EXPERIMENT_NAME}"
DATASET_DIR="${PROJECT_ROOT}/data/SFT_Data/${SFT_DATA_DIR}"

if [ ! -d "$DATASET_DIR" ]; then
    echo "Error: SFT data directory not found: $DATASET_DIR"
    exit 1
fi

echo "=========================================="
echo "SFT Training: ${EXPERIMENT_NAME}"
echo "=========================================="
echo "Model:      ${MODEL_PATH}"
echo "Data:       ${DATASET_DIR}"
echo "LoRA:       rank=${LORA_RANK}, alpha=${LORA_ALPHA}"
echo "Epochs:     ${NUM_EPOCHS}"
echo "Batch Size: ${BATCH_SIZE}"
echo "=========================================="

TRAIN_YAML=$(mktemp /tmp/lora_train_XXXXXX.yaml)
cat > "$TRAIN_YAML" <<EOF
### model
model_name_or_path: ${MODEL_PATH}
trust_remote_code: true

### method
stage: sft
do_train: true
finetuning_type: lora
lora_rank: ${LORA_RANK}
lora_alpha: ${LORA_ALPHA}
lora_dropout: 0
lora_target: all
freeze_vision_tower: true
freeze_multi_modal_projector: true

### dataset
dataset: hallucination_sft_train
dataset_dir: ${DATASET_DIR}
template: qwen3_vl_nothink
cutoff_len: 4096
max_samples: 100000
streaming: false
preprocessing_num_workers: 16
dataloader_num_workers: 4

### output
output_dir: ${CHECKPOINT_DIR}
logging_steps: ${LOG_STEPS}
save_steps: ${SAVE_STEPS}
plot_loss: true
overwrite_output_dir: true
save_only_model: false
report_to: [wandb]

### train
per_device_train_batch_size: ${BATCH_SIZE}
gradient_accumulation_steps: 8
learning_rate: 5.0e-5
num_train_epochs: ${NUM_EPOCHS}
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
ddp_timeout: 180000000
resume_from_checkpoint: null

# multimodal training params
image_max_pixels: 589824
image_min_pixels: 1024
video_max_pixels: 65536
video_min_pixels: 256
EOF

llamafactory-cli train "$TRAIN_YAML"
rm -f "$TRAIN_YAML"

echo "Training complete. Checkpoints saved to: ${CHECKPOINT_DIR}"
