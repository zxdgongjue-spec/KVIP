#!/usr/bin/env bash
# C2.1: compile the Host Planner and variable-K DevicePlan contract directly.
# CPU-only regression; no CANN, NPU launch, H2D, or runtime certification.
set -Eeuo pipefail
umask 077
WT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
SRC="$WT/csrc/operators/lightning_indexer_with_fetch"
EXP="$WT/tests/operators/lifetch/experiments"
test -z "$(git -C "$WT" status --porcelain)"
OUT=$(mktemp -d /tmp/nextgen-c21-varlen-planner.XXXXXX)
echo "OUTPUT_DIR=$OUT"
git -C "$WT" rev-parse HEAD
sha256sum "$SRC/op_host/nextgen/mtp_planner.cpp" \
          "$SRC/op_host/nextgen/mtp_planner.h" \
          "$SRC/op_host/nextgen/planner_core.hpp" \
          "$SRC/op_host/nextgen/device_plan.h" \
          "$SRC/op_host/nextgen/device_plan.cpp" \
          "$SRC/include/runtime_shape.h" \
          "$EXP/nextgen_v4_b4_device_plan.cpp" \
          "$EXP/run_nextgen_v4_b4_device_plan.sh" > "$OUT/source-sha256.txt"
g++ -std=c++17 -O3 -DNDEBUG -fPIC -Wall -Wextra -Werror -ffp-contract=off \
    -I"$SRC/op_host/nextgen" -I"$SRC/include" \
    "$EXP/nextgen_v4_b4_device_plan.cpp" \
    "$SRC/op_host/nextgen/mtp_planner.cpp" \
    "$SRC/op_host/nextgen/device_plan.cpp" \
    -o "$OUT/test"
"$OUT/test" | tee "$OUT/run.log"
test "$(grep -c '^DEVICE_PLAN_PACK_PASS ' "$OUT/run.log")" = 42
test "$(grep -c '^FIXED_H_CASE_PASS ' "$OUT/run.log")" = 16
test "$(grep -c '^FIXED_H_REJECT_PASS ' "$OUT/run.log")" = 3
test "$(grep -c '^B1_H128K_DYNAMIC_PROBE ' "$OUT/run.log")" = 2
test "$(grep -c '^VARLEN_CASE_PASS ' "$OUT/run.log")" = 5
grep -Fq 'B1_H128K_DYNAMIC_PROBE F18_one128k_15short label=7 mode=1 N=46 max_tiles=128 max_trunks=2 count_max=1024 auto_max=128 selected_split=1' "$OUT/run.log"
grep -Fq 'B1_H128K_DYNAMIC_PROBE F19_two128k_14short_q56 label=7 mode=1 N=61 max_tiles=240 max_trunks=9 count_max=1024 auto_max=240 selected_split=1' "$OUT/run.log"
grep -Fxq B4_DEVICE_PLAN_HOST_CONTRACT_PASS "$OUT/run.log"
grep -Fxq C2_1_VARLEN_DEVICE_PLAN_HOST_CONTRACT_PASS "$OUT/run.log"
grep -Fxq C2_1_NEXTGEN_SHAPE_ADMISSION_PASS "$OUT/run.log"
sha256sum "$OUT/test" "$OUT/run.log" "$OUT/source-sha256.txt" > "$OUT/evidence-sha256.txt"
echo C2_1_VARLEN_DEVICE_PLAN_CPU_REGRESSION_PASS
echo "OUTPUT_DIR=$OUT"
