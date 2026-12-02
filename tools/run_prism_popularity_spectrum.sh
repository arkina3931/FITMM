#!/usr/bin/env bash
# Example: bash tools/run_prism_popularity_spectrum.sh /media/main/zhangyi/FITMM-main/src/saved 0
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CHECKPOINT_DIR="${1:-${ROOT}/src/saved}"
GPU_ID="${2:-0}"
OUTPUT="${3:-${ROOT}/artifacts/prism_popularity_spectrum/trained}"
PYTHON="${PYTHON:-python}"
"${PYTHON}" "${ROOT}/tools/prism_popularity_spectrum.py" export \
  --checkpoint-dir "${CHECKPOINT_DIR}" --data-root "${ROOT}/data" \
  --gpu-id "${GPU_ID}" --groups 5 --output "${OUTPUT}"
