#!/usr/bin/env bash
# Single GPU; arguments after the script override the launch defaults.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONNOUSERSITE=1 USE_TF=0 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
LAB="$(dirname "$PWD")"
exec python -u -m training_DeMaVLA.train_hex_lora \
    --base "${PRETRAIN_VLA_PATH:-$LAB/models/DeMaVLA/pretrain}" \
    --qwen "${QWEN3_VL_PATH:-$LAB/models/Qwen3-VL-4B-Instruct}" \
    --data-cfg "${DATA_CFG:-yaml/cfg_hex_parallel.yaml}" \
    --output "${OUTPUT_DIR:-$LAB/checkpoints/demavla_hex_expert_lora}" "$@"
