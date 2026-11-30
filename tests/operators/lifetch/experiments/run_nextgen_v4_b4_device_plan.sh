#!/usr/bin/env bash
# CPU-only: actual frozen PIC planner + new host staging packer.
set -Eeuo pipefail
umask 077
WT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
SRC="$WT/csrc/operators/lightning_indexer_with_fetch"
EXP="$WT/tests/operators/lifetch/experiments"
BUILD=/tmp/nextgen-b3-bridge-build.vkNFf3
PIC="$BUILD/on/CMakeFiles/nextgen_host_planner.dir/op_host/nextgen/mtp_planner.cpp.o"
test -z "$(git -C "$WT" status --porcelain)"
sha256sum --strict -c "$BUILD/evidence-sha256.txt"
printf '%s  %s\n' 3f8e508caacd2f47704cfaeee9f1438c31b81c9cfbf87fe530be7171fd171df1 "$SRC/op_host/nextgen/mtp_planner.cpp" | sha256sum --strict -c -
OUT=$(mktemp -d /tmp/nextgen-b4-device-plan.XXXXXX)
echo "OUTPUT_DIR=$OUT"
git -C "$WT" rev-parse HEAD
g++ -std=c++17 -O3 -DNDEBUG -fPIC -Wall -Wextra -Werror -ffp-contract=off \
    -c "$SRC/op_host/nextgen/device_plan.cpp" -o "$OUT/device_plan.o"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -ffp-contract=off \
    -I"$SRC/op_host/nextgen" -I"$SRC/include" \
    "$EXP/nextgen_v4_b4_device_plan.cpp" "$PIC" "$OUT/device_plan.o" -o "$OUT/test"
"$OUT/test" | tee "$OUT/run.log"
test "$(grep -c '^DEVICE_PLAN_PACK_PASS ' "$OUT/run.log")" = 32
test "$(grep -c '^FIXED_H_CASE_PASS ' "$OUT/run.log")" = 16
test "$(grep -c '^FIXED_H_REJECT_PASS ' "$OUT/run.log")" = 3
grep -Fxq B4_DEVICE_PLAN_HOST_CONTRACT_PASS "$OUT/run.log"
sha256sum "$PIC" "$OUT/device_plan.o" "$OUT/test" "$OUT/run.log" > "$OUT/evidence-sha256.txt"
test -z "$(git -C "$WT" status --porcelain)"
echo B4_DEVICE_PLAN_PACK_EVIDENCE_COMPLETE
echo "OUTPUT_DIR=$OUT"
