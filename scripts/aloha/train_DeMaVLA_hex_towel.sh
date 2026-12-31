#!/bin/bash
set -euo pipefail

export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"

QWEN_PATH="${QWEN3_VL_PATH:-/data/public/models/base/Qwen/Qwen3-VL-4B-Instruct}"
PRETRAIN_VLA_PATH="${PRETRAIN_VLA_PATH:-/path/to/DeMaVLA-pretrained-ckpt}"
DATA_CFG="${DATA_CFG:-yaml/cfg_hex_towel.yaml}"
OUTPUT="${OUTPUT_DIR:-./checkpoints/hex_towel_demavla}"
NUM_GPUS="${NUM_GPUS:-1}"
MASTER_PORT="${MASTER_PORT:-29605}"

mkdir -p "$OUTPUT"

deepspeed --master_port "$MASTER_PORT" --num_gpus="$NUM_GPUS" --num_nodes=1 \
  ./training_DeMaVLA/train_DeMaVLA.py \
  --deepspeed scripts/zero2.json \
  --use_reasoning_as_instructions False \
  --flash_attn False \
  --chunk_size 50 \
  --state_dim 14 \
  --action_dim 14 \
  --vla_model_name 'DeMaVLA' \
  --task_name hex_towel \
  --relative_control False \
  --annotation_dir None \
  --pretrain_vlm_backbone_path "$QWEN_PATH" \
  --bf16 True \
  --output_dir "$OUTPUT" \
  --max_steps 50000 \
  --resize_image_size "(224,224)" \
  --per_device_train_batch_size 8 \
  --gradient_accumulation_steps 1 \
  --save_strategy "steps" \
  --save_steps 5000 \
  --save_total_limit 10 \
  --learning_rate 1e-5 \
  --weight_decay 0.0 \
  --warmup_ratio 0.01 \
  --lr_scheduler_type "cosine" \
  --logging_steps 10 \
  --tf32 True \
  --model_max_length 2048 \
  --gradient_checkpointing False \
  --dataloader_num_workers 4 \
  --data_cfg_path "$DATA_CFG" \
  --pretrain_vla_path "$PRETRAIN_VLA_PATH"
