#!/bin/bash
# Exercise the launcher with fake workers, without a model, CUDA or data files.
set -euo pipefail

launcher="$(dirname "$0")/run_qcaleval_2x16_8L.sh"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

cat > "$tmp/python3" <<'WORKER'
#!/bin/bash
set -eu
[[ $2 == --question && $8 == --reports-root && $9 == "$REPORTS_ROOT" && ${10} == --device ]]
echo "$3 ${11}"
if [[ $3 == "$FAIL_QUESTION" ]]; then
  exit 17
fi
WORKER
chmod +x "$tmp/python3"

check_run() {
  local failure=$1 expected=$2 last=$3 rc=0 q
  export REPORTS_ROOT="$tmp/reports $failure"
  PATH="$tmp:$PATH" FAIL_QUESTION="$failure" bash "$launcher" > "$tmp/output" 2>&1 || rc=$?
  if [[ $rc != "$expected" ]]; then
    cat "$tmp/output" >&2
    echo "Expected exit $expected for $failure, got $rc" >&2
    exit 1
  fi
  for ((q = 1; q <= last; q++)); do
    grep -Fxq "q$q cuda:$(((q - 1) % 4))" "$REPORTS_ROOT/Q$q/run.log"
  done
  if [[ $expected == 0 ]]; then
    grep -Fxq 'All QCalEval inference complete!' "$tmp/output"
  else
    grep -Fq "Q${failure#q} failed (exit $expected)" "$tmp/output"
    if grep -Fq 'All QCalEval inference complete!' "$tmp/output"; then
      echo "Reported success after $failure failed" >&2
      exit 1
    fi
  fi
}

check_run none 0 6
check_run q2 17 4
[[ ! -e "$REPORTS_ROOT/Q5/run.log" && ! -e "$REPORTS_ROOT/Q6/run.log" ]]
check_run q6 17 6
