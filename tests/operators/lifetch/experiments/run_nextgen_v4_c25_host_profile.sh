#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

[[ $# == 2 ]] || {
    echo "Usage: $0 KVIP_WORKTREE OUTPUT_DIR" >&2
    exit 2
}

WT=$(realpath "$1")
OUT=$2
PYTHON=\${PYTHON:-python3}
CXX=\${CXX:-g++}

HOST="$WT/csrc/operators/lightning_indexer_with_fetch/op_host/nextgen"
TESTDIR="$WT/tests/operators/lifetch/experiments"
CORE="$HOST/planner_core.hpp"
PLANNER="$HOST/mtp_planner.cpp"
HEADER="$HOST/mtp_planner.h"
SHIM="$TESTDIR/nextgen_v4_c25_profile_shim.cpp"
TEST="$TESTDIR/nextgen_v4_c25_host_profile_test.py"
RUNNER="$TESTDIR/run_nextgen_v4_c25_host_profile.sh"

echo "===== 1. SOURCE / WORKTREE VALIDATION ====="
test -d "$WT"
test -f "$CORE"
test -f "$PLANNER"
test -f "$HEADER"
test -f "$SHIM"
test -f "$TEST"
test -f "$RUNNER"
test -x "$(command -v "$PYTHON")"
test -x "$(command -v "$CXX")"
test ! -e "$OUT"

ROOT=$(git -C "$WT" rev-parse --show-toplevel)
test "$ROOT" = "$WT"
test -z "$(git -C "$WT" status --porcelain)"
git -C "$WT" diff --check

grep -Fq 'static_assert(sizeof(Task) == 8)' "$CORE"
grep -Fq 'static_assert(sizeof(Plan) == 3228' "$CORE"
grep -Fq 'static_assert(sizeof(PlannerWorkspace) <= 70 * 1024' "$PLANNER"
grep -Fq 'uint32_t mtp_workspace_bytes()' "$PLANNER"
grep -Fq '60 * 1024 <= workspace_bytes <= 70 * 1024' \
    "$TESTDIR/nextgen_v4_c23_planner_diff_test.py"

for file in "$SHIM" "$TEST" "$RUNNER"; do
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

echo
echo "===== 2. PYTHON / SHELL SYNTAX ====="
bash -n "$RUNNER"
PYTHONPYCACHEPREFIX="$OUT/pycache" \
    "$PYTHON" -m py_compile "$TEST"
echo "C25_SCRIPT_SYNTAX_PASS"

echo
echo "===== 3. BUILD PROFILE-ONLY HOST LIBRARY ====="
FLAGS=(-std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror
       -fPIC -fstack-usage)

"$CXX" "\${FLAGS[@]}" -I"$HOST" \
    -c "$SHIM" -o "$OUT/profile.o"

"$CXX" -shared "$OUT/profile.o" -o "$OUT/libc25_host_profile.so"

test -s "$OUT/libc25_host_profile.so"
test -s "$OUT/profile.su"
nm -D --defined-only "$OUT/libc25_host_profile.so" \
    > "$OUT/dynamic-symbols.txt"
grep -Fxq '0000000000000000 T mtp_plan_profile' "$OUT/dynamic-symbols.txt" || \
    grep -Eq '[[:space:]]T mtp_plan_profile

echo "C25_PROFILE_BUILD_PASS"

echo
echo "===== 4. SERIAL STAGE PROFILE + EXACT OUTPUT CHECK ====="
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
echo "===== 5. EVIDENCE INTEGRITY ====="
sha256sum "$CORE" "$PLANNER" "$HEADER" "$SHIM" "$TEST" "$RUNNER" \
    > "$OUT/input-sha256.txt"
sha256sum "$OUT/libc25_host_profile.so" "$OUT/profile.o" \
    "$OUT/profile.su" "$OUT/profile.json" "$OUT/profile.log" \
    "$OUT/compiler.txt" "$OUT/python.txt" "$OUT/source-commit.txt" \
    > "$OUT/evidence-sha256.txt"

sha256sum -c "$OUT/input-sha256.txt"
sha256sum -c "$OUT/evidence-sha256.txt"

echo
echo "C25_HOST_PROFILE_PASS"
echo "OUTPUT_DIR=$OUT"
 "$OUT/dynamic-symbols.txt"
grep -Eq '[[:space:]]T mtp_workspace_bytes

echo "C25_PROFILE_BUILD_PASS"

echo
echo "===== 4. SERIAL STAGE PROFILE + EXACT OUTPUT CHECK ====="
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
echo "===== 5. EVIDENCE INTEGRITY ====="
sha256sum "$CORE" "$PLANNER" "$HEADER" "$SHIM" "$TEST" "$RUNNER" \
    > "$OUT/input-sha256.txt"
sha256sum "$OUT/libc25_host_profile.so" "$OUT/profile.o" \
    "$OUT/profile.su" "$OUT/profile.json" "$OUT/profile.log" \
    "$OUT/compiler.txt" "$OUT/python.txt" "$OUT/source-commit.txt" \
    > "$OUT/evidence-sha256.txt"

sha256sum -c "$OUT/input-sha256.txt"
sha256sum -c "$OUT/evidence-sha256.txt"

echo
echo "C25_HOST_PROFILE_PASS"
echo "OUTPUT_DIR=$OUT"
 "$OUT/dynamic-symbols.txt"

echo "C25_PROFILE_BUILD_PASS"

echo
echo "===== 4. SERIAL STAGE PROFILE + EXACT OUTPUT CHECK ====="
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
echo "===== 5. EVIDENCE INTEGRITY ====="
sha256sum "$CORE" "$PLANNER" "$HEADER" "$SHIM" "$TEST" "$RUNNER" \
    > "$OUT/input-sha256.txt"
sha256sum "$OUT/libc25_host_profile.so" "$OUT/profile.o" \
    "$OUT/profile.su" "$OUT/profile.json" "$OUT/profile.log" \
    "$OUT/compiler.txt" "$OUT/python.txt" "$OUT/source-commit.txt" \
    > "$OUT/evidence-sha256.txt"

sha256sum -c "$OUT/input-sha256.txt"
sha256sum -c "$OUT/evidence-sha256.txt"

echo
echo "C25_HOST_PROFILE_PASS"
echo "OUTPUT_DIR=$OUT"
