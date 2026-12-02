#!/usr/bin/env bash
set -euo pipefail

DATASET="${1:-clothing}"
GPU0="${2:-0}"
GPU1="${3:-1}"

MODELS=(
  PRISM_WO_FREQ
  PRISM_WO_LOW
  PRISM_WO_MID
  PRISM_WO_HIGH
  PRISM_GLOBAL_GATE
  PRISM_WO_IB
  PRISM_FIXED_FREQ_MIX
)

cd "$(dirname "$0")"

run_on_gpu() {
  local GPU_ID="$1"
  shift
  local MODELS_TO_RUN=("$@")

  for MODEL in "${MODELS_TO_RUN[@]}"; do
    echo "========================================"
    echo "Running ${MODEL} on GPU ${GPU_ID}"
    echo "Dataset: ${DATASET}"
    echo "========================================"

    python main.py \
      --model "${MODEL}" \
      --dataset "${DATASET}" \
      --gpu_id "${GPU_ID}"
  done
}

# 按模型序号交替分配给两张 GPU
GPU0_MODELS=()
GPU1_MODELS=()

for i in "${!MODELS[@]}"; do
  if (( i % 2 == 0 )); then
    GPU0_MODELS+=("${MODELS[$i]}")
  else
    GPU1_MODELS+=("${MODELS[$i]}")
  fi
done

echo "GPU ${GPU0}: ${GPU0_MODELS[*]}"
echo "GPU ${GPU1}: ${GPU1_MODELS[*]}"

# 两张卡并行，每张卡内部串行
run_on_gpu "${GPU0}" "${GPU0_MODELS[@]}" &
PID0=$!

run_on_gpu "${GPU1}" "${GPU1_MODELS[@]}" &
PID1=$!

wait "${PID0}"
STATUS0=$?

wait "${PID1}"
STATUS1=$?

if [[ "${STATUS0}" -ne 0 || "${STATUS1}" -ne 0 ]]; then
  echo "Some experiments failed."
  exit 1
fi

echo "All experiments finished."