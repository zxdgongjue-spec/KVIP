#!/usr/bin/env bash
set -Eeuo pipefail

# Run the complete P0 build once, serially, in a fresh directory, then
# preserve the Finalize AIV object state even when the build fails.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
RUNNER="$SCRIPT_DIR/run_nextgen_prefetch_p0_device_build.sh"

OUT="${OUT:-/tmp/nextgen-prefetch-p0-aiv-serial-diag-$(date +%Y%m%d-%H%M%S)}"
BUILD_DIR="${BUILD_DIR:-$OUT/build}"

CANN_ROOT="${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/cann}"
KVAF_INCLUDE="${KVAF_INCLUDE:?Set KVAF_INCLUDE to the patched KVAF aiv_batch_get/include directory}"
SOC_VERSION="${SOC_VERSION:-Ascend950DT_9582}"

test -f "$RUNNER"
test -f "$CANN_ROOT/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
test -f "$KVAF_INCLUDE/kvaf_batch_get_device.h"
test ! -e "$OUT"
test ! -e "$BUILD_DIR"

export USER="${USER:-$(id -un)}"
export ASCEND_CANN_PACKAGE_PATH="$CANN_ROOT"
export SOC_VERSION
export KVAF_INCLUDE
export JOBS=1

echo "===== SERIAL AIV MERGE DIAGNOSTIC ====="
echo "ROOT=$ROOT"
echo "OUT=$OUT"
echo "BUILD_DIR=$BUILD_DIR"
echo "JOBS=$JOBS"
echo "CANN_ROOT=$CANN_ROOT"

set +e
OUT="$OUT" BUILD_DIR="$BUILD_DIR" JOBS=1 \
    bash "$RUNNER" 2>&1 | tee "$OUT.runner.log"
BUILD_RC=${PIPESTATUS[0]}
set -e

echo
echo "===== FINALIZE AIV OBJECT STATE ====="

FBUILD="$BUILD_DIR/nextgen_finalize_kernel_preprocess-prefix/src/nextgen_finalize_kernel_preprocess-build"
AIV_OBJ=""

if [[ -d "$FBUILD/CMakeFiles/aiv_obj.dir" ]]; then
    AIV_OBJ="$(find "$FBUILD/CMakeFiles/aiv_obj.dir" \
        -type f -name 'nextgen_finalize.cpp.o' -print -quit || true)"
fi

if [[ -n "$AIV_OBJ" && -f "$AIV_OBJ" ]]; then
    echo "AIV_OBJ=$AIV_OBJ"
    stat -c 'SIZE=%s MTIME=%y INODE=%i' "$AIV_OBJ"
    file "$AIV_OBJ"
    readelf -h "$AIV_OBJ" 2>&1 | grep -E 'Type:|Machine:|Flags:' || true
    sha256sum "$AIV_OBJ"
else
    echo "FINALIZE_AIV_OBJECT_NOT_FOUND"
fi

echo
echo "===== FINALIZE BUILD-LOG EVENTS ====="
LOG="$OUT/cmake-build.log"

if [[ -f "$LOG" ]]; then
    COMPILE_COUNT="$(grep -cE \
        'Building CXX object CMakeFiles/aiv_obj.dir.*nextgen_finalize.cpp.o' \
        "$LOG" || true)"
    AIV_MERGE_COUNT="$(grep -cE \
        'ld\.lld.*CMakeFiles/aiv_obj\.dir/.*nextgen_finalize\.cpp\.o.*-o' \
        "$LOG" || true)"
    AIC_MERGE_COUNT="$(grep -cE \
        'ld\.lld.*CMakeFiles/aic_obj\.dir/.*nextgen_finalize\.cpp\.o.*-o' \
        "$LOG" || true)"

    echo "FINALIZE_AIV_COMPILE_LINE_COUNT=$COMPILE_COUNT"
    echo "FINALIZE_AIV_LLD_MERGE_LINE_COUNT=$AIV_MERGE_COUNT"
    echo "FINALIZE_AIC_LLD_MERGE_LINE_COUNT=$AIC_MERGE_COUNT"

    grep -nE \
        'Building CXX object CMakeFiles/aiv_obj.dir.*nextgen_finalize.cpp.o|ld\.lld.*nextgen_finalize.cpp.o|extract_host_stub.py.*nextgen_finalize.cpp.o|unknown file type' \
        "$LOG" || true
else
    echo "CMAKE_BUILD_LOG_NOT_FOUND"
fi

echo
echo "===== SERIAL BUILD RESULT ====="
echo "SERIAL_BUILD_RC=$BUILD_RC"
echo "SERIAL_DIAGNOSTIC_OUT=$OUT"

if [[ "$BUILD_RC" -eq 0 ]]; then
    echo "NEXTGEN_PREFETCH_P0_SERIAL_BUILD_PASS"
else
    echo "NEXTGEN_PREFETCH_P0_SERIAL_BUILD_FAIL"
fi

exit "$BUILD_RC"
