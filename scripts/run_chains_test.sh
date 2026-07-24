#!/usr/bin/env bash
#
# run_chains_test.sh — fast end-to-end smoke test of the reproduction pipeline.
#
# Runs every model's chains exactly as in the paper EXCEPT with a tiny sample
# count (default 100) and few seeds (default 2), then reads the produced samples
# back and prints a lightweight per-method evaluation (evaluate_test.py).
#
# This is for checking that "run -> read -> evaluate" works, not for
# reproducing the paper's numbers (those need the full counts; use scripts/run_chains.sh).
#
# Usage:
#   ./scripts/run_chains_test.sh [model] [backend]
#     model    = all | walk | geometric | gmm | poly   (default: all)
#     backend  = all | lazyppl | nphmc                 (default: all)
#
#   TEST_COUNT=100   sample count for the test chains
#   NSEEDS=2         number of seeds/chains per run
#   PYTHON=python3   interpreter
#
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_COUNT="${TEST_COUNT:-100}"
NSEEDS="${NSEEDS:-2}"
MODEL="${1:-all}"
BACKEND="${2:-all}"
PY="${PYTHON:-python3}"

echo ">>> [1/2] Generating tiny chains (count=$TEST_COUNT, seeds=0..$((NSEEDS - 1)), model=$MODEL, backend=$BACKEND)"
COUNT_OVERRIDE="$TEST_COUNT" NSEEDS="$NSEEDS" PYTHON="$PY" "$ROOT/scripts/run_chains.sh" "$MODEL" "$BACKEND"
run_rc=$?

echo
echo ">>> [2/2] Reading back and evaluating the test chains"
"$PY" "$ROOT/scripts/evaluate_test.py" --count "$TEST_COUNT" --model "$MODEL"
eval_rc=$?

echo
if [ "$run_rc" -eq 0 ] && [ "$eval_rc" -eq 0 ]; then
  echo ">>> Smoke test OK."
else
  echo ">>> Smoke test finished with problems (run rc=$run_rc, eval rc=$eval_rc) — see output above."
  exit 1
fi
