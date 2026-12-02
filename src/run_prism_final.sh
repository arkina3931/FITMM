#!/usr/bin/env bash
set -euo pipefail

DATASET="${1:-baby}"
GPU_ID="${2:-0}"

cd "$(dirname "$0")"
python main.py --model PRISM --dataset "${DATASET}" --gpu_id "${GPU_ID}"
