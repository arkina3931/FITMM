#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET="${1:-clothing}"
GPU_ID="${2:-0}"
OUTPUT="${3:-${ROOT}/artifacts/prism_entity_case/${DATASET}}"
PYTHON="${PYTHON:-python}"
"${PYTHON}" "${ROOT}/tools/prism_entity_case.py" export --dataset "${DATASET}" \
  --pngrec-checkpoint "${ROOT}/src/saved/PNGRec-${DATASET}-best.pt" \
  --prism-checkpoint "${ROOT}/src/saved/PRISM-${DATASET}-best.pt" \
  --data-root "${ROOT}/data" --gpu-id "${GPU_ID}" \
  --sample-size "${SAMPLE_SIZE:-200}" --output "${OUTPUT}"
