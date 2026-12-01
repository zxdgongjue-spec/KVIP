#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

[[ $# == 3 ]] || {
    echo "Usage: $0 KVIP_C25_WORKTREE C2_2_BASELINE_WORKTREE OUTPUT_DIR" >&2
    exit 2
}

WT=$(realpath "$1")
BASE_WT=$(realpath "$2")
OUT=$3
PYTHON=${PYTHON:-python3}
CXX=${CXX:-g++}
BASE_SHA=b936d55cb57bcf34574ccfcbe03a82c8c5e77cb7

HOST="$WT/csrc/operators/lightning_indexer_with_fetch/op_host/nextgen"
TESTDIR="$WT/tests/operators/lifetch/experiments"
CORE="$HOST/planner_core.hpp"
PLANNER="$HOST/mtp_planner.cpp"
HEADER="$HOST/mtp_planner.h"
SHIM="$TESTDIR/nextgen_v4_c25_profile_shim.cpp"
TEST="$TESTDIR/nextgen_v4_c25_host_profile_test.py"
RUNNER="$TESTDIR/run_nextgen_v4_c25_host_profile.sh"
C23_RUNNER="$TESTDIR/run_nextgen_v4_c23_host_workspace.sh"
C23_TEST="$TESTDIR/nextgen_v4_c23_planner_diff_test.py"

echo "===== 1. SOURCE / WORKTREE VALIDATION ====="
test -d "$WT"
test -d "$BASE_WT"
test -f "$CORE"
test -f "$PLANNER"
test -f "$HEADER"
test -f "$SHIM"
test -f "$TEST"
test -f "$RUNNER"
test -f "$C23_RUNNER"
test -f "$C23_TEST"
test -x "$(command -v "$PYTHON")"
test -x "$(command -v "$CXX")"
test ! -e "$OUT"

ROOT=$(git -C "$WT" rev-parse --show-toplevel)
test "$ROOT" = "$WT"
test -z "$(git -C "$WT" status --porcelain)"
git -C "$WT" diff --check

test "$(git -C "$BASE_WT" rev-parse HEAD)" = "$BASE_SHA"
test -z "$(git -C "$BASE_WT" status --porcelain)"

grep -Fq 'static_assert(sizeof(Task) == 8)' "$CORE"
grep -Fq 'static_assert(sizeof(Plan) == 3228' "$CORE"
grep -Fq 'static_assert(sizeof(PlannerWorkspace) <= 70 * 1024' "$PLANNER"
grep -Fq 'uint32_t mtp_workspace_bytes()' "$PLANNER"
grep -Fq '60 * 1024 <= workspace_bytes <= 70 * 1024' "$C23_TEST"

for file in "$SHIM" "$TEST" "$RUNNER" "$C23_RUNNER" "$C23_TEST"; do
    rel=$(realpath --relative-to="$WT" "$file")
    working_sha=$(git -C "$WT" hash-object "$file")
    committed_sha=$(git -C "$WT" rev-parse "HEAD:$rel")
    test "$working_sha" = "$committed_sha"
done

mkdir -p "$OUT"
OUT=$(realpath "$OUT")
COMMIT=$(git -C "$WT" rev-parse HEAD)
printf '%s\n' "$COMMIT" > "$OUT/source-commit.txt"
printf '%s\n' "$("$CXX" --version | sed -n '1p')" > "$OUT/compiler.txt"
printf '%s\n' "$("$PYTHON" --version 2>&1)" > "$OUT/python.txt"

echo "C25_SOURCE_VALIDATION_PASS"
echo "SOURCE_COMMIT=$COMMIT"
echo "BASELINE_COMMIT=$BASE_SHA"

echo
echo "===== 2. C2.4 EXACT DIFFERENTIAL + STACK AUDIT ====="
C24_OUT="$OUT/c24-differential"
"$CXX" --version >/dev/null
PYTHON="$PYTHON" CXX="$CXX" \
    bash "$C23_RUNNER" "$BASE_WT" "$WT" "$C24_OUT" \
    2>&1 | tee "$OUT/c24-differential.log"

grep -Fq 'C23_PLANNER_EXACT_EQUIVALENCE_PASS' "$OUT/c24-differential.log"
grep -Fxq 'C23_STACK_FRAME_BUDGET_PASS' "$OUT/c24-differential.log"
grep -Fxq 'C23_HOST_WORKSPACE_AUDIT_PASS' "$OUT/c24-differential.log"
test -s "$C24_OUT/planner-diff.json"
test -s "$C24_OUT/libcandidate_planner.so"
test -s "$C24_OUT/candidate.su"
echo "C24_EXACT_EQUIVALENCE_PASS"

echo
echo "===== 3. PYTHON / SHELL SYNTAX ====="
bash -n "$RUNNER"
PYTHONPYCACHEPREFIX="$OUT/pycache" \
    "$PYTHON" -m py_compile "$TEST"
echo "C25_SCRIPT_SYNTAX_PASS"

echo
echo "===== 4. BUILD PROFILE-ONLY HOST LIBRARY ====="
FLAGS=(-std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror
       -fPIC -fstack-usage)

"$CXX" "${FLAGS[@]}" -I"$HOST" \
    -c "$SHIM" -o "$OUT/profile.o"

"$CXX" -shared "$OUT/profile.o" -o "$OUT/libc25_host_profile.so"

test -s "$OUT/libc25_host_profile.so"
test -s "$OUT/profile.su"
nm -D --defined-only "$OUT/libc25_host_profile.so" \
    > "$OUT/dynamic-symbols.txt"
grep -Eq '[[:space:]]T mtp_plan_profile$' "$OUT/dynamic-symbols.txt"
grep -Eq '[[:space:]]T mtp_workspace_bytes$' "$OUT/dynamic-symbols.txt"

echo "C25_PROFILE_BUILD_PASS"

echo
echo "===== 5. SERIAL STAGE PROFILE + EXACT OUTPUT CHECK ====="
"$PYTHON" -u "$TEST" \
    --library "$OUT/libc25_host_profile.so" \
    --output "$OUT/profile.json" \
    --samples 300 \
    --warmup 30 \
    --workers 8 \
    --concurrent-loops 100 \
    2>&1 | tee "$OUT/profile.log"

grep -Fxq 'C25_HOST_PLANNER_PROFILE_PASS' "$OUT/profile.log"
grep -Fq 'C25_CONCURRENT_PASS' "$OUT/profile.log"
test -s "$OUT/profile.json"

echo
echo "===== 6. EVIDENCE INTEGRITY ====="
sha256sum "$CORE" "$PLANNER" "$HEADER" "$SHIM" "$TEST" "$RUNNER" \
    "$C23_RUNNER" "$C23_TEST" \
    > "$OUT/input-sha256.txt"
sha256sum "$C24_OUT/libbaseline_planner.so" \
    "$C24_OUT/libcandidate_planner.so" "$C24_OUT/planner-diff.json" \
    "$C24_OUT/baseline.su" "$C24_OUT/candidate.su" \
    "$OUT/libc25_host_profile.so" "$OUT/profile.o" "$OUT/profile.su" \
    "$OUT/profile.json" "$OUT/profile.log" "$OUT/c24-differential.log" \
    "$OUT/dynamic-symbols.txt" "$OUT/compiler.txt" "$OUT/python.txt" \
    "$OUT/source-commit.txt" \
    > "$OUT/evidence-sha256.txt"

sha256sum -c "$OUT/input-sha256.txt"
sha256sum -c "$OUT/evidence-sha256.txt"

echo
echo "C25_HOST_PROFILE_PASS"
echo "OUTPUT_DIR=$OUT"
