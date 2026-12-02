#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
CXX="${CXX:-g++}"
OUT="${1:-/tmp/nextgen-prefetch-p0-host-tests}"

INCLUDE="$ROOT/csrc/operators/lightning_indexer_with_fetch/include"
OP_KERNEL_INCLUDE="$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel"
LAYOUT_SOURCE="$ROOT/tests/operators/lifetch/experiments/nextgen_prefetch_workspace_layout_test.cpp"
CANDIDATE_SOURCE="$ROOT/tests/operators/lifetch/experiments/nextgen_prefetch_candidate_oracle_test.cpp"

LAYOUT_BIN="$OUT/nextgen_prefetch_workspace_layout_test"
CANDIDATE_BIN="$OUT/nextgen_prefetch_candidate_oracle_test"

test -f "$INCLUDE/nextgen_prefetch_abi.h"
test -f "$OP_KERNEL_INCLUDE/nextgen_stage_status.h"
test ! -e "$OUT"
mkdir -p "$OUT"

git -C "$ROOT" rev-parse HEAD > "$OUT/test_commit.txt"
git -C "$ROOT" branch --show-current > "$OUT/test_branch.txt"
date -u +%FT%TZ > "$OUT/test_time_utc.txt"
uname -a > "$OUT/host_uname.txt"
"$CXX" --version > "$OUT/compiler_version.txt"
python3 --version > "$OUT/python_version.txt"

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror \
    -I"$INCLUDE" "$LAYOUT_SOURCE" -o "$LAYOUT_BIN"

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror \
    -I"$INCLUDE" -I"$OP_KERNEL_INCLUDE" \
    "$CANDIDATE_SOURCE" -o "$CANDIDATE_BIN"

"$LAYOUT_BIN" | tee "$OUT/layout.stdout.log"
"$CANDIDATE_BIN" | tee "$OUT/candidate.stdout.log"

grep -Fx "NEXTGEN_PREFETCH_WORKSPACE_LAYOUT_PASS" "$OUT/layout.stdout.log"
grep -Fx "NEXTGEN_PREFETCH_CANDIDATE_ORACLE_PASS" "$OUT/candidate.stdout.log"
grep -Fx "EPOCH_GATE_ORACLE_PASS" "$OUT/candidate.stdout.log"
grep -F "KERNEL_COMPACTION_MODEL_PASS cross_query_dedup" "$OUT/candidate.stdout.log"
grep -F "KERNEL_COMPACTION_MODEL_PASS q0_empty_later_queries" "$OUT/candidate.stdout.log"
grep -F "KERNEL_COMPACTION_MODEL_PASS q0_budget_priority" "$OUT/candidate.stdout.log"

python3 "$SCRIPT_DIR/nextgen_cache_visibility_contract_test.py" "$ROOT" \
    | tee "$OUT/cache_visibility_contract.stdout.log"
grep -Fx "NEXTGEN_CACHE_VISIBILITY_CONTRACT_PASS" "$OUT/cache_visibility_contract.stdout.log"

python3 "$SCRIPT_DIR/nextgen_prefetch_service_contract_test.py" "$ROOT" \
    | tee "$OUT/prefetch_service_contract.stdout.log"
grep -Fx "NEXTGEN_PREFETCH_SERVICE_CONTRACT_PASS" "$OUT/prefetch_service_contract.stdout.log"

sha256sum \
    "$INCLUDE/nextgen_prefetch_abi.h" \
    "$INCLUDE/api.h" \
    "$INCLUDE/context.h" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/pipeline_types.h" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_stage_status.h" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/streaming.cpp" \
    "$ROOT/python/kvip/operators/lifetch/workspace.py" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_finalize.cpp" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/indexer/indexer_vector.h" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/staged_topk_classify.h" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/compact_misses.h" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_prefetch_candidate.cpp" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_prefetch_service.cpp" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_host/nextgen_launch.cpp" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/CMakeLists.txt" \
    "$LAYOUT_SOURCE" \
    "$CANDIDATE_SOURCE" \
    "$SCRIPT_DIR/nextgen_cache_visibility_contract_test.py" \
    "$SCRIPT_DIR/nextgen_prefetch_service_contract_test.py" \
    "$SCRIPT_DIR/run_nextgen_prefetch_p0_host_tests.sh" \
    "$LAYOUT_BIN" \
    "$CANDIDATE_BIN" \
    "$OUT/layout.stdout.log" \
    "$OUT/candidate.stdout.log" \
    "$OUT/cache_visibility_contract.stdout.log" \
    "$OUT/test_commit.txt" \
    "$OUT/test_branch.txt" \
    "$OUT/test_time_utc.txt" \
    "$OUT/host_uname.txt" \
    "$OUT/compiler_version.txt" \
    "$OUT/python_version.txt" \
    > "$OUT/evidence-sha256.txt"

sha256sum -c "$OUT/evidence-sha256.txt"
echo "NEXTGEN_PREFETCH_P0_HOST_TESTS_PASS"
