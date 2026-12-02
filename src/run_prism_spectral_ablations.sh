#!/usr/bin/env bash
set -euo pipefail

DATASET="${1:-baby}"
GPU_ID="${2:-0}"
MODELS=(
  PRISM
  PRISM_FREQ_DIFFUSION
  PRISM_FREQ_PPR
  PRISM_FREQ_BERNSTEIN
  PRISM_WO_M2
)

cd "$(dirname "$0")"
for MODEL in "${MODELS[@]}"; do
  python main.py --model "${MODEL}" --dataset "${DATASET}" --gpu_id "${GPU_ID}"
done
