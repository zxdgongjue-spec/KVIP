#!/usr/bin/env bash
# V4-C2.1 unified opt-in build. Compile/link only; no NPU context or kernel launch.
set -Eeuo pipefail
umask 077
[[ $# == 3 ]] || {
  echo "Usage: $0 CANN_ROOT KVAF_URMA_INCLUDE SOC_VERSION" >&2
  exit 2
}
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
SRC="$ROOT/csrc/operators/lightning_indexer_with_fetch"
CANN=$(realpath "$1")
KVAF_INCLUDE=$(realpath "$2")
SOC="$3"
[[ "$SOC" == "Ascend950DT_9582" ]]
test -f "$CANN/set_env.sh"
test -f "$CANN/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
test -f "$KVAF_INCLUDE/kvaf_batch_get_device.h"
test -z "$(git -C "$ROOT" status --porcelain)"

OUT=$(mktemp -d /tmp/nextgen-v4-c21-unified.XXXXXX)
echo "OUTPUT_DIR=$OUT"
git -C "$ROOT" rev-parse HEAD | tee "$OUT/test_commit.txt"
export USER="${USER:-$(id -un)}"

# CANN 9.2.1 probes optional driver metadata with grep. The sourced vendor
# script may also change shell options; invoke it in an if-condition so
# errexit is ignored throughout the sourced file, even if it runs "set -e".
# Keep pipefail enabled and nounset disabled only during vendor initialization.
CANN_SOURCE_LOG="$OUT/cann-set-env.log"
set +u
if source "$CANN/set_env.sh" > >(tee "$CANN_SOURCE_LOG") 2>&1; then
  CANN_SOURCE_RC=0
else
  CANN_SOURCE_RC=$?
fi
# Re-establish the runner's strict policy explicitly after the vendor script.
set -Eeuo pipefail
if [[ "$CANN_SOURCE_RC" -ne 0 ]]; then
  echo "CANN_ENV_SOURCE_FAILED rc=$CANN_SOURCE_RC log=$CANN_SOURCE_LOG" >&2
  exit 6
fi
if [[ -z "${ASCEND_HOME_PATH:-}" || ! -d "$ASCEND_HOME_PATH" ]]; then
  echo "CANN_ENV_INVALID_ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-UNSET}" >&2
  exit 6
fi
export ASCEND_HOME_PATH="$CANN" ASCEND_CANN_PACKAGE_PATH="$CANN" SOC_VERSION="$SOC"
PYTHON="${PYTHON:-$(command -v python3)}"
echo "CANN_ENV_SOURCE_PASS ASCEND_HOME_PATH=$ASCEND_HOME_PATH"

echo "===== 0. PREFETCH REUSE SOURCE CONTRACT ====="
"$PYTHON" "$ROOT/tests/operators/lifetch/experiments/nextgen_prefetch_reuse_contract_test.py" "$ROOT"

args=(-DRUN_MODE=npu "-DSOC_VERSION=$SOC" "-DASCEND_CANN_PACKAGE_PATH=$CANN"
      "-DKVAF_INCLUDE=$KVAF_INCLUDE" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
      "-DPython3_EXECUTABLE=${PYTHON:-$(command -v python3)}")

sha256sum "$SRC/CMakeLists.txt" "$SRC/op_host/launch.cpp" \
  "$SRC/op_host/nextgen_launch.cpp" "$SRC/include/api.h" \
  "$SRC/include/runtime_shape.h" \
  "$SRC/experiments/nextgen_v2_score_queue/b16_score_queue.cpp" \
  "$SRC/experiments/nextgen_v2_score_queue/CMakeLists.txt" \
  "$SRC/experiments/nextgen_v3_local_topk/b16_local_topk.cpp" \
  "$SRC/experiments/nextgen_v3_local_topk/CMakeLists.txt" \
  "$SRC/experiments/nextgen_v3_global_topk/b16_global_topk.cpp" \
  "$SRC/experiments/nextgen_v3_global_topk/CMakeLists.txt" \
  "$SRC/op_kernel/nextgen_stage_status.h" \
  "$SRC/include/context.h" \
  "$SRC/include/nextgen_prefetch_abi.h" \
  "$SRC/op_kernel/pipeline_types.h" \
  "$SRC/op_kernel/prefetch.h" \
  "$SRC/op_kernel/nextgen_prefetch_candidate.cpp" \
  "$SRC/op_kernel/staged_topk_classify.h" \
  "$SRC/op_kernel/indexer/indexer_vector.h" \
  "$KVAF_INCLUDE/kvaf_batch_get_device.h" \
  "$SRC/op_host/nextgen/mtp_planner.h" \
  "$SRC/op_host/nextgen/mtp_planner.cpp" \
  "$SRC/op_host/nextgen/planner_core.hpp" \
  "$SRC/op_host/nextgen/device_plan.h" \
  "$SRC/op_host/nextgen/device_plan.cpp" \
  "$SRC/op_kernel/nextgen_finalize.cpp" \
  "$ROOT/tests/operators/lifetch/experiments/nextgen_v3b_topk_test.py" \
  "$ROOT/tests/operators/lifetch/experiments/b16_score_queue_test.py" \
  "$ROOT/tests/operators/lifetch/experiments/nextgen_prefetch_p0_device_runtime_test.py" \
  "$ROOT/tests/operators/lifetch/experiments/nextgen_prefetch_reuse_contract_test.py" \
  "$ROOT/tests/operators/lifetch/experiments/run_nextgen_prefetch_p0c_c1.sh" \
  "$ROOT/tests/operators/lifetch/experiments/run_nextgen_v4_c2_unified_build.sh" \
  > "$OUT/source-sha256.txt"

echo "===== 1. DEFAULT-OFF CONFIGURE / TARGET GATE ====="
cmake -S "$SRC" -B "$OUT/off" "${args[@]}" -DKVIP_ENABLE_NEXTGEN_DYNAMIC=OFF
cmake --build "$OUT/off" --target help > "$OUT/off-targets.txt"
if grep -Eq 'nextgen_(score_kernel|local_topk_kernel|global_topk_kernel|finalize_kernel|host_planner)' "$OUT/off-targets.txt"; then
  echo "NEXTGEN_TARGET_LEAKED_IN_DEFAULT_OFF_BUILD" >&2
  exit 3
fi
echo "C2_DEFAULT_OFF_TARGETS_PASS"

echo "===== 2. OPT-IN UNIFIED CONFIGURE / BUILD ====="
cmake -S "$SRC" -B "$OUT/on" "${args[@]}" -DKVIP_ENABLE_NEXTGEN_DYNAMIC=ON
cmake --build "$OUT/on" --target v9_bridge --parallel 2
LIB="$OUT/on/libv9_bridge.so"
test -s "$LIB"
nm -D --defined-only "$LIB" > "$OUT/exported-symbols.txt"
for symbol in mtp_plan kvip_nextgen_prepare_shape kvip_nextgen_device_plan_bytes \
              kvip_nextgen_stage_status_bytes kvip_nextgen_pack_device_plan \
              kvip_nextgen_stage_device_plan kvip_nextgen_score_binding_count \
              kvip_nextgen_local_binding_count kvip_nextgen_global_binding_count \
              kvip_nextgen_score_queue kvip_nextgen_local_topk \
              kvip_nextgen_global_topk kvip_nextgen_finalize_and_resolve \
              kvip_nextgen_prefetch_args_bytes \
              kvip_nextgen_prefetch_workspace_header_bytes \
              kvip_nextgen_prefetch_workspace_layout \
              kvip_nextgen_init_stage_status \
              kvip_nextgen_stage_prefetch_args \
              kvip_nextgen_stage_prefetch_workspace_header \
              kvip_nextgen_stage_global_stage_status \
              kvip_nextgen_prefetch_candidates_only \
              kvip_nextgen_finalize_and_build_prefetch_candidates; do
  grep -Eq "[[:space:]]${symbol}$" "$OUT/exported-symbols.txt" || {
    echo "MISSING_UNIFIED_SYMBOL $symbol" >&2
    exit 4
  }
done
echo "C2_UNIFIED_SYMBOLS_PASS"

echo "===== 3. SCORE-ONLY HEADER OVERLAY ====="
FIXED="$OUT/on/nextgen_score_include/indexer_vector.h"
test -s "$FIXED"
grep -Fq 'scoreOnly ? info.ReleaseQuery() : info.LoadQuery()' "$FIXED"
grep -Fq 'if (info.LoadQuery())' "$SRC/op_kernel/indexer/indexer_vector.h"
echo "C2_SCORE_HEADER_ISOLATION_PASS"

echo "===== 4. SHARED LIBRARY DEPENDENCIES ====="
ldd "$LIB" | tee "$OUT/ldd.txt"
if grep -q 'not found' "$OUT/ldd.txt"; then exit 5; fi

sha256sum "$LIB" "$OUT/exported-symbols.txt" "$OUT/ldd.txt" \
  "$OUT/on/compile_commands.json" "$OUT/off-targets.txt" \
  "$OUT/on/nextgen_score_include/indexer_vector.h" \
  "$OUT/source-sha256.txt" "$OUT/test_commit.txt" "$CANN_SOURCE_LOG" \
  > "$OUT/evidence-sha256.txt"
test -z "$(git -C "$ROOT" status --porcelain)"
echo "C2_1_UNIFIED_BUILD_PASS"
echo "OUTPUT_DIR=$OUT"
