#!/usr/bin/env bash
# C6B-3A Host-only ABI preflight. Does not allocate NPU memory or launch kernels.
set -Eeuo pipefail
umask 077

LIB=/tmp/nextgen-prefetch-c6b2-host-guard-r11/build/libv9_bridge.so
OUT=/tmp/nextgen-prefetch-c6b2-r12-abi-manifest
if [ "$#" -ge 1 ]; then LIB="$1"; fi
if [ "$#" -ge 2 ]; then OUT="$2"; fi
BUILD="$(dirname "$LIB")"
CACHE="$BUILD/CMakeCache.txt"
CXX=c++

echo "===== 1. INPUTS ====="
[[ -f "$LIB" ]] || { echo "STOP: LIB_NOT_FOUND=$LIB" >&2; exit 2; }
[[ -f "$CACHE" ]] || { echo "STOP: CMAKE_CACHE_NOT_FOUND=$CACHE" >&2; exit 2; }
[[ ! -e "$OUT" ]] || { echo "STOP: OUTPUT_ALREADY_EXISTS=$OUT" >&2; exit 2; }
command -v "$CXX" >/dev/null 2>&1 || { echo "STOP: CXX_NOT_FOUND=$CXX" >&2; exit 2; }

OP_DIR="$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$CACHE" | tail -n 1)"
KVAF_INCLUDE="$(sed -n 's/^KVAF_INCLUDE:[^=]*=//p' "$CACHE" | tail -n 1)"
[[ -n "$OP_DIR" && -f "$OP_DIR/include/context.h" ]] || {
    echo "STOP: INVALID_CMAKE_HOME_DIRECTORY=$OP_DIR" >&2; exit 2;
}
[[ -n "$KVAF_INCLUDE" ]] || { echo "STOP: KVAF_INCLUDE_MISSING_IN_CMAKE_CACHE" >&2; exit 2; }
[[ -f "$KVAF_INCLUDE/batch_get_abi.h" ]] || {
    echo "STOP: KVAF_BATCH_GET_ABI_HEADER_NOT_FOUND=$KVAF_INCLUDE/batch_get_abi.h" >&2; exit 2;
}
[[ -f "$KVAF_INCLUDE/kvaf_batch_get_device.h" ]] || {
    echo "STOP: KVAF_DEVICE_HEADER_NOT_FOUND=$KVAF_INCLUDE/kvaf_batch_get_device.h" >&2; exit 2;
}

REPO="$(git -C "$OP_DIR" rev-parse --show-toplevel)"
BRANCH="$(git -C "$REPO" branch --show-current)"
COMMIT="$(git -C "$REPO" rev-parse HEAD)"
PROBE="$(dirname "$(realpath "$0")")/nextgen_prefetch_resolver_abi_probe.cpp"
[[ -f "$PROBE" ]] || { echo "STOP: PROBE_SOURCE_NOT_FOUND=$PROBE" >&2; exit 2; }

mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1

echo "KVIP_REPO=$REPO"
echo "KVIP_BRANCH=$BRANCH"
echo "KVIP_COMMIT=$COMMIT"
echo "OP_DIR=$OP_DIR"
echo "KVAF_INCLUDE=$KVAF_INCLUDE"
echo "KVAF_ROOT=$(git -C "$KVAF_INCLUDE" rev-parse --show-toplevel 2>/dev/null || echo NOT_A_GIT_WORKTREE)"
echo "KVAF_COMMIT=$(git -C "$KVAF_INCLUDE" rev-parse HEAD 2>/dev/null || echo UNKNOWN)"
echo "CXX=$CXX"
"$CXX" -dumpmachine || true
echo "LIB=$LIB"
sha256sum "$LIB"
echo
echo "===== 2. SOURCE WORKTREE SNAPSHOT (READ ONLY) ====="
git -C "$REPO" status --short
git -C "$REPO" diff --check
echo "KVIP_DIFF_CHECK_RC=$?"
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
    echo "KVIP_REPO=$REPO"
    echo "KVIP_BRANCH=$BRANCH"
    echo "KVIP_COMMIT=$COMMIT"
    echo "KVAF_INCLUDE=$KVAF_INCLUDE"
    echo "KVAF_COMMIT=$(git -C "$KVAF_INCLUDE" rev-parse HEAD 2>/dev/null || echo UNKNOWN)"
    echo "BUILD=$BUILD"
    echo "LIB=$LIB"
} > "$OUT/source-identity.txt"
sha256sum "$PROBE" "$OUT/abi_probe" "$OUT/compile.log" \
    "$OUT/abi-layout.txt" "$OUT/source-identity.txt" > "$OUT/evidence-sha256.txt"
sha256sum -c "$OUT/evidence-sha256.txt"
echo "NO_DEVICE_ACTION=1"
echo "NEXTGEN_PREFETCH_RESOLVER_ABI_HOST_PREFLIGHT_PASS"
echo "OUTPUT_DIR=$OUT"
