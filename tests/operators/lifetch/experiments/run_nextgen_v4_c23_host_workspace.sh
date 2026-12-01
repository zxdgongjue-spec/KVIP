#!/usr/bin/env bash
set -Eeuo pipefail

BASE_WT=${1:?usage: $0 BASELINE_WORKTREE CANDIDATE_WORKTREE OUTPUT_DIR}
CANDIDATE_WT=${2:?usage: $0 BASELINE_WORKTREE CANDIDATE_WORKTREE OUTPUT_DIR}
OUT=${3:?usage: $0 BASELINE_WORKTREE CANDIDATE_WORKTREE OUTPUT_DIR}
PYTHON=${PYTHON:-python3}
CXX=${CXX:-g++}

BASE_HOST="$BASE_WT/csrc/operators/lightning_indexer_with_fetch/op_host/nextgen"
CAND_HOST="$CANDIDATE_WT/csrc/operators/lightning_indexer_with_fetch/op_host/nextgen"
TEST="$CANDIDATE_WT/tests/operators/lifetch/experiments/nextgen_v4_c23_planner_diff_test.py"

test -f "$BASE_HOST/mtp_planner.cpp"
test -f "$CAND_HOST/mtp_planner.cpp"
test -f "$TEST"
mkdir -p "$OUT"

FLAGS=(-std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -fPIC -fstack-usage)

echo "===== 1. BUILD BASELINE PLANNER ====="
"$CXX" "${FLAGS[@]}" -I"$BASE_HOST" -c "$BASE_HOST/mtp_planner.cpp" -o "$OUT/baseline.o"
"$CXX" -shared "$OUT/baseline.o" -o "$OUT/libbaseline_planner.so"

echo
echo "===== 2. BUILD C2.3 PLANNER ====="
"$CXX" "${FLAGS[@]}" -I"$CAND_HOST" -c "$CAND_HOST/mtp_planner.cpp" -o "$OUT/candidate.o"
"$CXX" -shared "$OUT/candidate.o" -o "$OUT/libcandidate_planner.so"

echo
echo "===== 3. EXACT OUTPUT + THREAD-LOCAL ISOLATION ====="
"$PYTHON" "$TEST" \
  --baseline "$OUT/libbaseline_planner.so" \
  --candidate "$OUT/libcandidate_planner.so" \
  --output "$OUT/planner-diff.json"

echo
echo "===== 4. STACK USAGE COMPARISON ====="
test -s "$OUT/libbaseline_planner.so"
test -s "$OUT/libcandidate_planner.so"
test -s "$OUT/planner-diff.json"
test -s "$OUT/baseline.su"
test -s "$OUT/candidate.su"

"$PYTHON" - "$OUT/baseline.su" "$OUT/candidate.su" <<'PY'
import pathlib, sys

def read(path):
    rows = []
    for line in pathlib.Path(path).read_text().splitlines():
        fields = line.rsplit("\t", 2)
        if len(fields) != 3:
            continue
        try:
            size = int(fields[1])
        except ValueError:
            continue
        rows.append((size, fields[0], fields[2]))
    return rows

base = read(sys.argv[1])
cand = read(sys.argv[2])
if not base or not cand:
    raise SystemExit("missing GCC .su stack usage records")
for name, rows in (("BASELINE", base), ("CANDIDATE", cand)):
    print(f"{name}_TOP_STACK_FRAMES")
    for size, function, kind in sorted(rows, reverse=True)[:12]:
        print(f"{size:8d} bytes  {kind:10s}  {function}")
base_max = max(x[0] for x in base)
cand_max = max(x[0] for x in cand)
print(f"BASELINE_MAX_FRAME_BYTES={base_max}")
print(f"CANDIDATE_MAX_FRAME_BYTES={cand_max}")
if cand_max > 16 * 1024:
    raise SystemExit("C2.3 stack frame exceeds 16 KiB budget")
print("C23_STACK_FRAME_BUDGET_PASS")
PY

echo
echo "C23_HOST_WORKSPACE_AUDIT_PASS"
