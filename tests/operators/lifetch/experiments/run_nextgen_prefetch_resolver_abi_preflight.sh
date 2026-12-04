#!/usr/bin/env bash
# C6B-3A Host-only ABI preflight. Does not allocate NPU memory or launch kernels.
set -Eeuo pipefail
umask 077

LIB=/tmp/nextgen-prefetch-c6b3a-kvaf-c44b/build/libv9_bridge.so
OUT=/tmp/nextgen-prefetch-c6b3a-kvaf-c44b-abi-manifest
if [ "$#" -ge 1 ]; then LIB="$1"; fi
if [ "$#" -ge 2 ]; then OUT="$2"; fi
BUILD="$(dirname "$LIB")"
CACHE="$BUILD/CMakeCache.txt"
CXX=c++

echo "===== 1. INPUTS ====="
[[ -f "$LIB" ]] || { echo "STOP: LIB_NOT_FOUND=$LIB" >&2; exit 2; }
LIB="$(realpath "$LIB")"
BUILD="$(dirname "$LIB")"
CACHE="$BUILD/CMakeCache.txt"
[[ -f "$CACHE" ]] || { echo "STOP: CMAKE_CACHE_NOT_FOUND=$CACHE" >&2; exit 2; }
[[ ! -e "$OUT" ]] || { echo "STOP: OUTPUT_ALREADY_EXISTS=$OUT" >&2; exit 2; }
command -v "$CXX" >/dev/null 2>&1 || { echo "STOP: CXX_NOT_FOUND=$CXX" >&2; exit 2; }

OP_DIR="$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$CACHE" | tail -n 1)"
KVAF_INCLUDE="$(sed -n 's/^KVAF_INCLUDE:[^=]*=//p' "$CACHE" | tail -n 1)"
[[ -n "$OP_DIR" && -f "$OP_DIR/include/context.h" ]] || {
    echo "STOP: INVALID_CMAKE_HOME_DIRECTORY=$OP_DIR" >&2; exit 2;
}
[[ -n "$KVAF_INCLUDE" ]] || { echo "STOP: KVAF_INCLUDE_MISSING_IN_CMAKE_CACHE" >&2; exit 2; }
KVAF_INCLUDE="$(realpath "$KVAF_INCLUDE")"
[[ -f "$KVAF_INCLUDE/batch_get_abi.h" ]] || {
    echo "STOP: KVAF_BATCH_GET_ABI_HEADER_NOT_FOUND=$KVAF_INCLUDE/batch_get_abi.h" >&2; exit 2;
}
[[ -f "$KVAF_INCLUDE/kvaf_batch_get_device.h" ]] || {
    echo "STOP: KVAF_DEVICE_HEADER_NOT_FOUND=$KVAF_INCLUDE/kvaf_batch_get_device.h" >&2; exit 2;
}

# The ABI probe must use the exact tracked KVAF header from the KVAF c44b0d15 build.
KVAF_ROOT="$(git -C "$KVAF_INCLUDE" rev-parse --show-toplevel)"
KVAF_COMMIT="$(git -C "$KVAF_ROOT" rev-parse HEAD)"
KVAF_ABI_HEADER="$(realpath "$KVAF_INCLUDE/batch_get_abi.h")"
KVAF_ABI_REL="$(realpath --relative-to="$KVAF_ROOT" "$KVAF_ABI_HEADER")"
git -C "$KVAF_ROOT" ls-files --error-unmatch "$KVAF_ABI_REL" >/dev/null || {
    echo "STOP: KVAF_ABI_HEADER_NOT_TRACKED=$KVAF_ABI_REL" >&2; exit 3;
}
if ! git -C "$KVAF_ROOT" show "HEAD:$KVAF_ABI_REL" | cmp -s - "$KVAF_ABI_HEADER"; then
    echo "STOP: KVAF_ABI_HEADER_DIFFERS_FROM_HEAD=$KVAF_ABI_REL" >&2
    exit 3
fi
KVAF_ABI_HEADER_SHA256="$(sha256sum "$KVAF_ABI_HEADER" | awk '{print $1}')"

BUILD_REPO="$(git -C "$OP_DIR" rev-parse --show-toplevel)"
BUILD_BRANCH="$(git -C "$BUILD_REPO" branch --show-current)"
BUILD_COMMIT="$(git -C "$BUILD_REPO" rev-parse HEAD)"
PROBE_REPO="$(git -C "$(dirname "$(realpath "$0")")" rev-parse --show-toplevel)"
PROBE_BRANCH="$(git -C "$PROBE_REPO" branch --show-current)"
PROBE_COMMIT="$(git -C "$PROBE_REPO" rev-parse HEAD)"
PROBE_OP_DIR="$PROBE_REPO/csrc/operators/lightning_indexer_with_fetch"
PROBE="$(dirname "$(realpath "$0")")/nextgen_prefetch_resolver_abi_probe.cpp"
[[ -f "$PROBE" ]] || { echo "STOP: PROBE_SOURCE_NOT_FOUND=$PROBE" >&2; exit 2; }

# The rebuilt c44b0d15 library's build tree and this audit branch may be separate worktrees.
# Require byte-identical production ABI/Resolver sources before compiling the probe.
for rel in \
    include/context.h \
    include/runtime_shape.h \
    include/nextgen_prefetch_abi.h \
    op_kernel/pipeline_types.h \
    op_kernel/streaming.cpp \
    op_kernel/staged_fetch_worker.h \
    op_kernel/output_worker.h \
    op_kernel/nextgen_prefetch_service.cpp \
    op_host/nextgen_launch.cpp; do
    cmp -s "$OP_DIR/$rel" "$PROBE_OP_DIR/$rel" || {
        echo "STOP: BUILD_SOURCE_MISMATCH=$rel" >&2; exit 3;
    }
done

mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1

echo "BUILD_SOURCE_REPO=$BUILD_REPO"
echo "BUILD_SOURCE_BRANCH=$BUILD_BRANCH"
echo "BUILD_SOURCE_COMMIT=$BUILD_COMMIT"
echo "PROBE_SOURCE_REPO=$PROBE_REPO"
echo "PROBE_SOURCE_BRANCH=$PROBE_BRANCH"
echo "PROBE_SOURCE_COMMIT=$PROBE_COMMIT"
echo "OP_DIR=$OP_DIR"
echo "KVAF_INCLUDE=$KVAF_INCLUDE"
echo "KVAF_ROOT=$KVAF_ROOT"
echo "KVAF_COMMIT=$KVAF_COMMIT"
echo "KVAF_ABI_HEADER=$KVAF_ABI_HEADER"
echo "KVAF_ABI_REL=$KVAF_ABI_REL"
echo "KVAF_ABI_HEADER_SHA256=$KVAF_ABI_HEADER_SHA256"
git -C "$KVAF_ROOT" status --short -- "$KVAF_ABI_REL"
echo "CXX=$CXX"
"$CXX" -dumpmachine || true
echo "LIB=$LIB"
LIB_SHA256="$(sha256sum "$LIB" | awk '{print $1}')"
echo "LIB_SHA256=$LIB_SHA256"
sha256sum "$LIB"
echo
echo "===== 2. SOURCE WORKTREE SNAPSHOT (READ ONLY) ====="
git -C "$BUILD_REPO" status --short
git -C "$BUILD_REPO" diff --check
echo "BUILD_SOURCE_DIFF_CHECK_RC=$?"
git -C "$PROBE_REPO" status --short
git -C "$PROBE_REPO" diff --check
echo "PROBE_SOURCE_DIFF_CHECK_RC=$?"
echo
echo "===== 3. COMPILE HOST ABI PROBE ====="
sha256sum "$PROBE"
"$CXX" -std=c++17 -O0 -g -DKVIP_OUTPUT_WORKER=1 \
    -I"$OP_DIR/include" \
    -I"$OP_DIR/op_kernel" \
    -I"$KVAF_INCLUDE" \
    "$PROBE" -o "$OUT/abi_probe" \
    2>&1 | tee "$OUT/compile.log"
echo "ABI_PROBE_COMPILE_PASS"
echo
echo "===== 4. RUN HOST ABI PROBE ====="
"$OUT/abi_probe" | tee "$OUT/abi-layout.txt"
grep -Fxq "ABI_HOST_PROBE_PASS (no device allocation, no kernel launch)" "$OUT/abi-layout.txt"
echo
echo "===== 5. EVIDENCE ====="
{
    echo "BUILD_SOURCE_REPO=$BUILD_REPO"
    echo "BUILD_SOURCE_BRANCH=$BUILD_BRANCH"
    echo "BUILD_SOURCE_COMMIT=$BUILD_COMMIT"
    echo "PROBE_SOURCE_REPO=$PROBE_REPO"
    echo "PROBE_SOURCE_BRANCH=$PROBE_BRANCH"
    echo "PROBE_SOURCE_COMMIT=$PROBE_COMMIT"
    echo "KVAF_INCLUDE=$KVAF_INCLUDE"
    echo "KVAF_COMMIT=$KVAF_COMMIT"
    echo "KVAF_ABI_HEADER=$KVAF_ABI_HEADER"
    echo "KVAF_ABI_REL=$KVAF_ABI_REL"
    echo "KVAF_ABI_HEADER_SHA256=$KVAF_ABI_HEADER_SHA256"
    echo "BUILD=$BUILD"
    echo "LIB=$LIB"
    echo "LIB_SHA256=$LIB_SHA256"
} > "$OUT/source-identity.txt"
sha256sum "$LIB" "$PROBE" "$OUT/abi_probe" "$OUT/compile.log" \
    "$OUT/abi-layout.txt" "$OUT/source-identity.txt" > "$OUT/evidence-sha256.txt"
sha256sum -c "$OUT/evidence-sha256.txt"
echo "NO_DEVICE_ACTION=1"
echo "NEXTGEN_PREFETCH_RESOLVER_ABI_HOST_PREFLIGHT_PASS"
echo "OUTPUT_DIR=$OUT"
