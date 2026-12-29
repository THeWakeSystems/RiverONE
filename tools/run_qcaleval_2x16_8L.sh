#!/bin/bash
# QCalEval inference — AQLM 2x16 8L MLP-only on 4 GPUs
# Q1-Q4 parallel, Q5-Q6 after (sequential on same GPUs)

set -euo pipefail

REPORTS_TAG="qcaleval_aqlm_2x16_8L_mlp_only"
MODEL_PATH="/home/lxy/workspace/RiverOne-QC-4B-v1-AQLM-miniViT/AQLM/RiverOne-QC-4B-v2-AQLM-2x16-8L-MLPonly"

SCRIPTS_DIR="/home/lxy/workspace/RiverOne_ZeroShot_v1.2_Test/scripts"
DATA_ROOT="/home/lxy/workspace/RiverOne_ZeroShot_v1.2_Test/Data"
REPORTS_ROOT="${REPORTS_ROOT:-/home/lxy/workspace/RiverOne_ZeroShot_v1.2_Test/reports/${REPORTS_TAG}}"

mkdir -p "$REPORTS_ROOT"/Q{1..6}

export LD_PRELOAD="$HOME/.local/cuda-compat/libnvrtc.so.13.0:$HOME/.local/cuda-compat/libnvrtc-builtins.so.13.0"

RUNNER="${SCRIPTS_DIR}/run_qcaleval_aqlm.py"

run_phase() {
  local first=$1 last=$2 q rc status=0
  local -a pids
  for ((q = first; q <= last; q++)); do
    python3 "$RUNNER" --question "q$q" --model-path "$MODEL_PATH" \
      --data-root "$DATA_ROOT" --reports-root "$REPORTS_ROOT" \
      --device "cuda:$((q - first))" > "${REPORTS_ROOT}/Q$q/run.log" 2>&1 &
    pids[q]=$!
  done

  # A bare wait returns success even when a worker fails. Reap every sibling
  # before returning the first nonzero status in question order.
  for ((q = first; q <= last; q++)); do
    wait "${pids[q]}" || {
      rc=$?
      echo "Q$q failed (exit $rc). See ${REPORTS_ROOT}/Q$q/run.log" >&2
      if ((status == 0)); then
        status=$rc
      fi
    }
  done
  return "$status"
}

echo "=== Phase 1: Q1-Q4 on 4 GPUs ==="
run_phase 1 4
echo "Phase 1 done."

echo ""
echo "=== Phase 2: Q5-Q6 on 2 GPUs ==="
run_phase 5 6
echo "Phase 2 done."
echo "All QCalEval inference complete!"
