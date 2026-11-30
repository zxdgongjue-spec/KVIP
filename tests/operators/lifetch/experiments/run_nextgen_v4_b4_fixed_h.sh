#!/usr/bin/env bash
# Reuse the actual production PIC object. No rebuild of kernels, no NPU.
set -Eeuo pipefail
umask 077
WT=/tmp/KVIP-nextgen-v4-b3-freeze
BASE=dbb7c5c4c9b9a11134c9a97e759166fdfa5f8539
BUILD=/tmp/nextgen-b3-bridge-build.vkNFf3
test "$#" = 1
REF=$1
SRC="$WT/csrc/operators/lightning_indexer_with_fetch"
PIC="$BUILD/on/CMakeFiles/nextgen_host_planner.dir/op_host/nextgen/mtp_planner.cpp.o"
test "$(git -C "$WT" rev-parse HEAD)" = "$BASE"
test -z "$(git -C "$WT" status --porcelain)"
test -s "$PIC"
test -s "$BUILD/evidence-sha256.txt"
sha256sum --strict -c "$BUILD/evidence-sha256.txt"
OUT=$(mktemp -d /tmp/nextgen-b4-fixed-h.XXXXXX)
echo "OUTPUT_DIR=$OUT"
git -C "$WT" show "$REF:tests/operators/lifetch/experiments/nextgen_v4_b4_fixed_h.cpp" > "$OUT/fixed_h.cpp"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -ffp-contract=off \
    -I"$SRC/op_host/nextgen" -I"$SRC/include" "$OUT/fixed_h.cpp" "$PIC" -o "$OUT/fixed_h"
"$OUT/fixed_h" | tee "$OUT/run.log"
test "$(grep -c '^FIXED_H_CASE_PASS ' "$OUT/run.log")" = 14
test "$(grep -c '^FIXED_H_REJECT_PASS ' "$OUT/run.log")" = 3
test "$(grep -c '^FIXED_H_PLAN ' "$OUT/run.log")" = 28
grep -Fxq B4_FIXED_H_HOST_CONTRACT_PASS "$OUT/run.log"
sha256sum "$PIC" "$OUT/fixed_h.cpp" "$OUT/fixed_h" "$OUT/run.log" > "$OUT/evidence-sha256.txt"
test -z "$(git -C "$WT" status --porcelain)"
echo B4_FIXED_H_EVIDENCE_COMPLETE
echo "OUTPUT_DIR=$OUT"
