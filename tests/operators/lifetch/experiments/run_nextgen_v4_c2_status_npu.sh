#!/usr/bin/env bash
# C2.3 NPU gate: persistent per-thread Host workspace plus staged DevicePlan.
# Rebuild the unified opt-in bridge from this exact worktree before running.
set -Eeuo pipefail
umask 077
[[ $# == 5 ]] || {
  echo "Usage: $0 CANN_ROOT UNIFIED_LIBRARY CASE PHYSICAL_NPU OUTPUT_DIR" >&2
  exit 2
}
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
CANN=$(realpath "$1")
LIB=$(realpath "$2")
CASE="$3"
PHYSICAL="$4"
OUT="$5"
ASYNC_CHAIN="${NEXTGEN_C2_ASYNC_CHAIN:-0}"
[[ "$ASYNC_CHAIN" == 0 || "$ASYNC_CHAIN" == 1 ]]
[[ "$CASE" == smoke || "$CASE" == v07 || "$CASE" == v08 || "$CASE" == v09 || "$CASE" == v10 ]]
[[ "$PHYSICAL" == 0 || "$PHYSICAL" == 6 || "$PHYSICAL" == 7 ]]
test -s "$CANN/set_env.sh"
test -s "$LIB"
test -z "$(git -C "$ROOT" status --porcelain)"
mkdir -p "$OUT"
OUT=$(realpath "$OUT")
SCRIPT=$(realpath "$0")
REL=$(realpath --relative-to="$ROOT" "$SCRIPT")
test "$(git -C "$ROOT" hash-object "$SCRIPT")" = "$(git -C "$ROOT" rev-parse "HEAD:$REL")"
COMMIT=$(git -C "$ROOT" rev-parse HEAD)
printf '%s\n' "$COMMIT" > "$OUT/test_commit.txt"
printf '%s\n' "$PHYSICAL" > "$OUT/physical_npu.txt"
sha256sum "$SCRIPT" "$LIB" \
  "$ROOT/tests/operators/lifetch/experiments/nextgen_v4_c2_staging_test.py" \
  "$ROOT/tests/operators/lifetch/experiments/nextgen_v3b_topk_test.py" \
  "$ROOT/tests/operators/lifetch/experiments/nextgen_v4_c23_planner_diff_test.py" \
  "$ROOT/tests/operators/lifetch/experiments/run_nextgen_v4_c23_host_workspace.sh" \
  > "$OUT/input-sha256.txt"
export USER="${USER:-$(id -un)}"
set +u
source "$CANN/set_env.sh"
set -Eeuo pipefail
export ASCEND_RT_VISIBLE_DEVICES="$PHYSICAL" DEVICE_ID=0
export ASCEND_HOME_PATH="$CANN" ASCEND_CANN_PACKAGE_PATH="$CANN"
export SOC_VERSION=Ascend950DT_9582
PYTHON="${PYTHON:-python3}"
echo "OUTPUT_DIR=$OUT"
echo "TEST_COMMIT=$COMMIT"
echo "PHYSICAL_NPU=$PHYSICAL CASE=$CASE ASYNC_CHAIN=$ASYNC_CHAIN"
echo "===== 1. DEVICEPLAN HOST PACK + ASYNC H2D ====="
"$PYTHON" -u "$ROOT/tests/operators/lifetch/experiments/nextgen_v4_c2_staging_test.py" \
  --library "$LIB" --cann "$CANN" --output "$OUT/device-plan-h2d.json" \
  2>&1 | tee "$OUT/device-plan-h2d.log"
echo "===== 2. SCORE / LOCAL / GLOBAL EAGER + GRAPH STATUS ====="
TOPK_ARGS=(--mode device --planner "$LIB" --unified-library "$LIB" \
  --cann "$CANN" --case "$CASE" --output "$OUT/topk-$CASE.json" \
  --device-plan)
if [[ "$ASYNC_CHAIN" == 1 ]]; then
  TOPK_ARGS+=(--async-chain)
fi
"$PYTHON" -u "$ROOT/tests/operators/lifetch/experiments/nextgen_v3b_topk_test.py" \
  "${TOPK_ARGS[@]}" \
  2>&1 | tee "$OUT/topk-$CASE.log"
grep -Fq "V3B_DEVICE_PLAN_H2D_PASS count" "$OUT/topk-$CASE.log"
grep -Fq "V3B_DEVICE_PLAN_H2D_PASS adaptive" "$OUT/topk-$CASE.log"
grep -Fq "V3B_DEVICE_PLAN_BINDING_PASS count" "$OUT/topk-$CASE.log"
grep -Fq "V3B_DEVICE_PLAN_BINDING_PASS adaptive" "$OUT/topk-$CASE.log"
if [[ "$ASYNC_CHAIN" == 1 ]]; then
  grep -Fq "V3B_ASYNC_CHAIN_PASS count" "$OUT/topk-$CASE.log"
  grep -Fq "V3B_ASYNC_CHAIN_PASS adaptive" "$OUT/topk-$CASE.log"
fi
sha256sum "$OUT/device-plan-h2d.json" "$OUT/topk-$CASE.json" \
  "$OUT/device-plan-h2d.log" "$OUT/topk-$CASE.log" > "$OUT/evidence-sha256.txt"
grep -Eq "^C2_2_DEVICE_PLAN_H2D_PASS([[:space:]]|$)" "$OUT/device-plan-h2d.log"
grep -Fq "V3B_CASE_PASS $CASE" "$OUT/topk-$CASE.log"
if [[ "$ASYNC_CHAIN" == 1 ]]; then
  echo "C2_2_2_ASYNC_CHAIN_PASS"
else
  echo "C2_2_1_DEVICEPLAN_KERNEL_PASS"
fi
echo "C2_2_STATUS_NPU_PASS"
echo "OUTPUT_DIR=$OUT"
