#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
WT=/tmp/KVIP-nextgen-v4-b3-host-planner
BASE=c439885976962950bbaebb165a7bdcfe10615477
PROD="$WT/csrc/operators/lightning_indexer_with_fetch/op_host/nextgen"
test "$#" = 1
TEST_REF=$1
LEGACY=/tmp/nextgen-b3-3a-stack-controlled/legacy_o3.o
NORMAL=/tmp/nextgen-b3-3a-stack-controlled/prod_o3.o
NI=/tmp/nextgen-b3-3a-noinline-effective/run.NbjOpa/mtp_planner.o
test "$(git -C "$WT" rev-parse HEAD)" = "$BASE"
git -C "$WT" diff --quiet HEAD
test "$(git -C "$WT" status --porcelain)" = '?? csrc/operators/lightning_indexer_with_fetch/op_host/nextgen/'
command -v objcopy
command -v g++
printf '%s  %s\n' \
  1387feb5ebe74d8ba34a20dee69dd3f932869d5baa6f65801dbc4b6a278a315a "$LEGACY" \
  0ebfaece43de03211cb2e28c6fbe7922be91c6d1898862e0ad5a61d31dbb49cf "$NORMAL" \
  9d0ed3f9476b4c0cb086ad5353541e7330dfe2969563f99910473a693eed499c "$NI" \
  d02ffa6d8cbf68815ad741d26c52c2d8fb2c535903553310bd5e88f55eac6770 "$PROD/planner_core.hpp" \
  c2355597df0838afd495826aaa2ae66c21d6257ed75c6fdc2c09c0f07a25e0e2 "$PROD/mtp_planner.h" \
  3f8e508caacd2f47704cfaeee9f1438c31b81c9cfbf87fe530be7171fd171df1 "$PROD/mtp_planner.cpp" \
  | sha256sum --strict -c -
OUT=$(mktemp -d /tmp/nextgen-b3-three-way.XXXXXX)
echo "OUTPUT_DIR=$OUT"
git -C "$WT" show "$TEST_REF:tests/operators/lifetch/experiments/nextgen_v4_b3_three_way.cpp" > "$OUT/harness.cpp"
# Rename entry points on copies only. Reuse existing O3 machine code.
objcopy --redefine-sym mtp_plan=legacy_mtp_plan "$LEGACY" "$OUT/legacy.o"
objcopy --redefine-sym mtp_plan=ni_mtp_plan "$NI" "$OUT/noinline.o"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -ffp-contract=off \
  -I"$PROD" "$OUT/harness.cpp" "$OUT/legacy.o" "$NORMAL" "$OUT/noinline.o" -o "$OUT/compare"
nm -g --defined-only "$OUT/compare" | grep -F -e ' T mtp_plan' -e ' T legacy_mtp_plan' -e ' T ni_mtp_plan'
g++ --version | sed -n '1p'
"$OUT/compare" "$OUT/raw.tsv" | tee "$OUT/run.log"
test "$(grep -c '^CASE_PARITY_PASS ' "$OUT/run.log")" = 11
test "$(grep -c '^CASE_REJECT_PASS ' "$OUT/run.log")" = 3
test "$(grep -c '^CPU .* rep=0 ' "$OUT/run.log")" = 66
test "$(wc -l < "$OUT/raw.tsv")" = 198001
grep -Fxq B3_THREE_WAY_HARNESS_PASS "$OUT/run.log"
git -C "$WT" diff --quiet HEAD
test "$(git -C "$WT" rev-parse HEAD)" = "$BASE"
sha256sum "$OUT/harness.cpp" "$OUT/compare" "$OUT/raw.tsv" "$OUT/run.log" > "$OUT/evidence-sha256.txt"
echo B3_THREE_WAY_EXACT_PARITY_PASS
echo B3_THREE_WAY_CPU_MEASUREMENT_COMPLETE
echo "OUTPUT_DIR=$OUT"
