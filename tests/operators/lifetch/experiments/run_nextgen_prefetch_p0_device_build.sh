#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
SRC="$ROOT/csrc/operators/lightning_indexer_with_fetch"

CANN_ROOT="${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/cann}"
KVAF_INCLUDE="${KVAF_INCLUDE:?Set KVAF_INCLUDE to the patched KVAF aiv_batch_get/include directory}"
SOC_VERSION="${SOC_VERSION:-Ascend950DT_9582}"
JOBS="${JOBS:-8}"
OUT="${OUT:-/tmp/nextgen-prefetch-p0-device-build-$(date +%Y%m%d-%H%M%S)}"
BUILD_DIR="${BUILD_DIR:-$OUT/build}"

test ! -e "$OUT"
test -f "$CANN_ROOT/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
test -f "$KVAF_INCLUDE/kvaf_batch_get_device.h"
command -v cmake >/dev/null
command -v sha256sum >/dev/null

mkdir -p "$OUT"

echo "===== 1. HOST ABI / ORACLE TESTS ====="
CXX="${CXX:-g++}" bash \
    "$SCRIPT_DIR/run_nextgen_prefetch_p0_host_tests.sh" \
    "$OUT/host-tests" \
    2>&1 | tee "$OUT/host-tests.runner.log"

echo
echo "===== 2. CONFIGURE A5 NEXTGEN BUILD ====="
cmake -S "$SRC" -B "$BUILD_DIR" \
    -DRUN_MODE=npu \
    -DSOC_VERSION="$SOC_VERSION" \
    -DASCEND_CANN_PACKAGE_PATH="$CANN_ROOT" \
    -DKVAF_INCLUDE="$KVAF_INCLUDE" \
    -DKVIP_ENABLE_NEXTGEN_DYNAMIC=ON \
    2>&1 | tee "$OUT/cmake-configure.log"

echo
echo "===== 3. BUILD NEXTGEN THROUGH SINGLE ROOT TARGET ====="
# v9_bridge links all NextGen AscendC libraries, including Finalize and
# Prefetch Candidate. Build only this root target. Listing those libraries
# again as sibling top-level goals can re-enter their ExternalProject
# sub-builds; the CANN merge_aiv_obj_text step rewrites its input .o in place
# (REL -> EXEC), so a second invocation on the same object is not idempotent.
cmake --build "$BUILD_DIR" \
    --target v9_bridge \
    --parallel "$JOBS" \
    2>&1 | tee "$OUT/cmake-build.log"

echo
echo "===== 4. ARTIFACT INVENTORY ====="
find "$BUILD_DIR" -type f \
    \( -name '*nextgen_prefetch_candidate*' \
       -o -name '*nextgen_prefetch_service*' \
       -o -name '*nextgen_finalize*' \
       -o -name 'libv9_bridge.so' \) \
    -print | sort | tee "$OUT/artifacts.txt"

test -s "$OUT/artifacts.txt"
grep -F "nextgen_prefetch_candidate" "$OUT/artifacts.txt"
grep -F "nextgen_prefetch_service" "$OUT/artifacts.txt"
grep -F "nextgen_finalize" "$OUT/artifacts.txt"
grep -F "libv9_bridge.so" "$OUT/artifacts.txt"
find "$BUILD_DIR" -type f \
    \( -name '*nextgen_prefetch_candidate*' \
       -o -name '*nextgen_prefetch_service*' \
       -o -name '*nextgen_finalize*' \
       -o -name 'libv9_bridge.so' \) \
    -print0 | sort -z | xargs -0 -r sha256sum > "$OUT/artifacts-sha256.txt"
test -s "$OUT/artifacts-sha256.txt"
sha256sum -c "$OUT/artifacts-sha256.txt"

echo
echo "===== 5. SOURCE / LOG EVIDENCE ====="
sha256sum \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/nextgen_prefetch_abi.h" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/api.h" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/context.h" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/pipeline_types.h" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_stage_status.h" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/streaming.cpp" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_finalize.cpp" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/indexer/indexer_vector.h" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/prefetch.h" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/staged_topk_classify.h" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/compact_misses.h" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_prefetch_candidate.cpp" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_prefetch_service.cpp" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_host/nextgen_launch.cpp" \
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/CMakeLists.txt" \
    "$SCRIPT_DIR/nextgen_prefetch_workspace_layout_test.cpp" \
    "$SCRIPT_DIR/nextgen_prefetch_candidate_oracle_test.cpp" \
    "$SCRIPT_DIR/nextgen_cache_visibility_contract_test.py" \
    "$SCRIPT_DIR/run_nextgen_prefetch_p0_host_tests.sh" \
    "$SCRIPT_DIR/run_nextgen_prefetch_p0_device_build.sh" \
    "$OUT/host-tests.runner.log" \
    "$OUT/host-tests/evidence-sha256.txt" \
    "$OUT/cmake-configure.log" \
    "$OUT/cmake-build.log" \
    "$OUT/artifacts.txt" \
    "$OUT/artifacts-sha256.txt" \
    > "$OUT/evidence-sha256.txt"

sha256sum -c "$OUT/evidence-sha256.txt"
echo "NEXTGEN_PREFETCH_P0_DEVICE_BUILD_PASS"
