#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
EXP="$ROOT/tests/operators/lifetch/experiments"
PROD="$ROOT/csrc/operators/lightning_indexer_with_fetch/op_host/nextgen"
if [[ $# -ge 1 ]]; then
  OUT="$1"
else
  OUT=$(mktemp -d /tmp/nextgen-planner-p1.XXXXXX)
fi
mkdir -p "$OUT"

exec > >(tee "$OUT/run.log") 2>&1

echo "===== NEXTGEN DYNAMIC PLANNER P1 HOST ORACLE ====="
git -C "$ROOT" rev-parse HEAD
g++ --version | sed -n '1p'

g++ -std=c++17 -O3 -Wall -Wextra -Werror -ffp-contract=off \
  "$EXP/nextgen_planner_p1_oracle.cpp" \
  -o "$OUT/nextgen_planner_p1_oracle"

"$OUT/nextgen_planner_p1_oracle" | tee "$OUT/oracle.log"

grep -Fxq "NEXTGEN_PLANNER_P1_ORACLE_PASS" "$OUT/oracle.log"
test "$(grep -c '^P1_BASELINE_PASS ' "$OUT/oracle.log")" = 4
grep -q '^P1_TARGET_SWEEP_PASS ' "$OUT/oracle.log"
grep -q '^P1_GENERAL_RANKING_PASS ' "$OUT/oracle.log"
grep -q '^P1_HOLDOUT_MATRIX_PASS ' "$OUT/oracle.log"
grep -q '^P1_HOST_BENCHMARK_PASS ' "$OUT/oracle.log"

sha256sum \
  "$PROD/planner_core.hpp" \
  "$PROD/mtp_planner.h" \
  "$PROD/mtp_planner.cpp" \
  "$PROD/device_plan.h" \
  "$PROD/device_plan.cpp" \
  "$EXP/nextgen_planner_p1_oracle.cpp" \
  "$EXP/run_nextgen_planner_p1_oracle.sh" \
  "$OUT/nextgen_planner_p1_oracle" \
  "$OUT/oracle.log" \
  > "$OUT/evidence-sha256.txt"

echo "NEXTGEN_PLANNER_P1_HOST_ORACLE_PASS"
echo "OUTPUT_DIR=$OUT"
