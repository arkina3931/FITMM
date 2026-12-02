#!/usr/bin/env bash
set -euo pipefail

DATASET="${1:-baby}"
GPU_ID="${2:-0}"
MODELS=(
  PRISM_WO_M1
  PRISM_WO_M2
  PRISM_WO_M3
  PRISM_WO_M4
)

cd "$(dirname "$0")"
for MODEL in "${MODELS[@]}"; do
  python main.py --model "${MODEL}" --dataset "${DATASET}" --gpu_id "${GPU_ID}"
done
