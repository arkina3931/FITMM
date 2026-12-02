#!/usr/bin/env bash
# Train/analyze the three variants with independent checkpoint directories.
# Usage: bash tools/run_prism_interest.sh clothing 0 ./artifacts/interest ./fixed.json
set -euo pipefail
DATASET="${1:-clothing}"
GPU="${2:-0}"
OUTPUT="${3:-artifacts/prism_interest/${DATASET}}"
CONFIG="${4:-}"
PYTHON="${PYTHON:-python}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
read -r -a SEEDS <<< "${SEEDS:-999 2026 2027}"
CONFIG_ARGS=()
if [[ -n "${CONFIG}" ]]; then CONFIG_ARGS=(--config "${CONFIG}"); fi
SUMMARIES=()
for variant in full single wo_m3; do
  model=PRISM
  if [[ "${variant}" == wo_m3 ]]; then model=PRISM_WO_M3; fi
  for seed in "${SEEDS[@]}"; do
    run="${OUTPUT}/${variant}/seed_${seed}"
    ckpt="${run}/checkpoint/${model}-${DATASET}-best.pt"
    if [[ ! -f "${ckpt}" ]]; then
      "${PYTHON}" "${SCRIPT_DIR}/prism_interest.py" train --dataset "${DATASET}" \
        --variant "${variant}" --seed "${seed}" --gpu-id "${GPU}" \
        --output "${run}/checkpoint" "${CONFIG_ARGS[@]}"
    fi
    if [[ ! -f "${run}/analysis/summary.json" ]]; then
      "${PYTHON}" "${SCRIPT_DIR}/prism_interest.py" analyze --checkpoint "${ckpt}" \
        --output "${run}/analysis" --gpu-id "${GPU}" --no-plots
    fi
    "${PYTHON}" "${SCRIPT_DIR}/prism_interest.py" plot --input "${run}/analysis" --projection pca
    SUMMARIES+=("${run}/analysis/summary.json")
  done
done
"${PYTHON}" "${SCRIPT_DIR}/prism_interest.py" summarize --summaries "${SUMMARIES[@]}" \
  --output "${OUTPUT}/seed_summary.csv"
