#!/usr/bin/env bash
set -euo pipefail

PV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${PV_DIR}/.." && pwd)"

MODEL_DIR="${MODEL_DIR:-${PROJECT_DIR}/weights/miniViT_v2_distilled}"
DATA_DIR="${DATA_DIR:-${PV_DIR}/QcalEval}"
OUTPUT_DIR="${OUTPUT_DIR:-${PV_DIR}/outputs_v2/pv_tuned_qcaleval}"
DEVICE="${DEVICE:-cuda:0}"

DATA_ARGS=(--data_dir "${DATA_DIR}")
if [[ "${ALLOW_MISSING_IMAGES:-0}" == "1" ]]; then
  DATA_ARGS+=(--allow_missing_images)
fi

python3 "${PV_DIR}/validate_qcaleval.py" "${DATA_ARGS[@]}"

TRAIN_ARGS=("${DATA_ARGS[@]}")
if [[ "${UPDATE_NON_QUANTIZED:-0}" == "1" ]]; then
  TRAIN_ARGS+=(--update_non_quantized_parameters)
fi
if [[ "${GRADIENT_CHECKPOINTING:-1}" == "1" ]]; then
  TRAIN_ARGS+=(--gradient_checkpointing)
fi
if [[ -n "${DRY_RUN_STEPS:-}" ]]; then
  TRAIN_ARGS+=(--dry_run_steps "${DRY_RUN_STEPS}")
fi
if [[ -n "${MAX_QUANTIZED_LAYERS:-}" ]]; then
  TRAIN_ARGS+=(--max_quantized_layers "${MAX_QUANTIZED_LAYERS}")
fi

python3 "${PV_DIR}/train_pv_tuning.py" \
  --model_dir "${MODEL_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --device "${DEVICE}" \
  --epochs "${EPOCHS:-1}" \
  --batch_size "${BATCH_SIZE:-1}" \
  --gradient_accumulation_steps "${GRAD_ACCUM:-8}" \
  --max_length "${MAX_LENGTH:-4096}" \
  --lr "${LR:-3e-4}" \
  --code_lr "${CODE_LR:-1e-2}" \
  --max_code_change_per_step "${MAX_CODE_CHANGE_PER_STEP:-1e-3}" \
  --beam_size "${BEAM_SIZE:-1}" \
  --log_every_steps "${LOG_EVERY_STEPS:-1}" \
  --save_every_steps "${SAVE_EVERY_STEPS:-0}" \
  "${TRAIN_ARGS[@]}"
