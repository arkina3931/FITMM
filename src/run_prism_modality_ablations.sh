#!/usr/bin/env bash
set -euo pipefail

DATASET="${1:-baby}"
GPU_ID="${2:-0}"
MODELS=(
  PRISM
  PRISM_WO_TEXT
  PRISM_WO_IMAGE
)

cd "$(dirname "$0")"
for MODEL in "${MODELS[@]}"; do
  python main.py --model "${MODEL}" --dataset "${DATASET}" --gpu_id "${GPU_ID}"
done
