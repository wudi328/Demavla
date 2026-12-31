#!/usr/bin/env bash
# Single GPU; arguments after the script override the launch defaults.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONNOUSERSITE=1 USE_TF=0 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
# Only explicit environment overrides precede CLI flags. Python resolves YAML defaults.
overrides=()
if [[ -n ${DATA_CFG:-} ]]; then overrides+=(--data-cfg "$DATA_CFG"); fi
if [[ -n ${PRETRAIN_VLA_PATH:-} ]]; then overrides+=(--base "$PRETRAIN_VLA_PATH"); fi
if [[ -n ${QWEN3_VL_PATH:-} ]]; then overrides+=(--qwen "$QWEN3_VL_PATH"); fi
if [[ -n ${OUTPUT_DIR:-} ]]; then overrides+=(--output "$OUTPUT_DIR"); fi
exec python -u -m training_DeMaVLA.train_hex_lora "${overrides[@]}" "$@"
