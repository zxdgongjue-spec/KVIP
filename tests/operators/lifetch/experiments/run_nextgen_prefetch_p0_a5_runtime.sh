#!/usr/bin/env bash
# P0-B A5 build/runtime audit. Set PREFETCH_P0_BUILD_ONLY=1 to stop after Host + CCE build.
# Runtime covers Candidate plus Finalize upstream-gate fault injection, not the full
# real Score/Local/Global -> Finalize data path, KVAF WQE submission, Resolver, CQ, or performance.
set -Eeuo pipefail
umask 077

[[ $# == 4 ]] || {
    echo "Usage: $0 CANN_ROOT KVAF_INCLUDE PHYSICAL_NPU OUTPUT_DIR" >&2
    exit 2
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
CANN_ROOT="$(realpath "$1")"
KVAF_INCLUDE="$(realpath "$2")"
PHYSICAL_NPU="$3"
OUT="$4"
JOBS="${JOBS:-8}"
PYTHON="${PYTHON:-python3}"
CXX="${CXX:-g++}"
SOC_VERSION_INPUT="${SOC_VERSION:-Ascend950DT_9582}"
PREFETCH_P0_BUILD_ONLY="${PREFETCH_P0_BUILD_ONLY:-0}"

# Normalize the common lowercase container environment spelling to the
# canonical CANN target spelling before passing it to CMake.
case "${SOC_VERSION_INPUT,,}" in
    ascend950dt_9582) SOC_VERSION="Ascend950DT_9582" ;;
    *)
        printf 'PREFLIGHT_FAIL unsupported SOC_VERSION=%s (expected Ascend950DT_9582)\n' "$SOC_VERSION_INPUT" >&2
        exit 2
        ;;
esac
case "$PHYSICAL_NPU" in
    0|6|7) ;;
    *)
        printf 'PREFLIGHT_FAIL unsupported PHYSICAL_NPU=%s (allowed: 0, 6, 7)\n' "$PHYSICAL_NPU" >&2
        exit 2
        ;;
esac
if [[ ! "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
    printf 'PREFLIGHT_FAIL invalid JOBS=%s\n' "$JOBS" >&2
    exit 2
fi
if [[ "$PREFETCH_P0_BUILD_ONLY" != 0 && "$PREFETCH_P0_BUILD_ONLY" != 1 ]]; then
    printf 'PREFLIGHT_FAIL invalid PREFETCH_P0_BUILD_ONLY=%s\n' "$PREFETCH_P0_BUILD_ONLY" >&2
    exit 2
fi
if [[ ! -f "$CANN_ROOT/set_env.sh" ]]; then
    printf 'PREFLIGHT_FAIL missing CANN set_env.sh: %s\n' "$CANN_ROOT" >&2
    exit 2
fi
if [[ ! -f "$CANN_ROOT/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake" ]]; then
    printf 'PREFLIGHT_FAIL missing AscendC CMake module under %s\n' "$CANN_ROOT" >&2
    exit 2
fi
if [[ ! -f "$KVAF_INCLUDE/kvaf_batch_get_device.h" ]]; then
    printf 'PREFLIGHT_FAIL missing KVAF device header under %s\n' "$KVAF_INCLUDE" >&2
    exit 2
fi
if [[ -n "$(git -C "$ROOT" status --porcelain)" ]]; then
    printf 'PREFLIGHT_FAIL worktree is not clean: %s\n' "$ROOT" >&2
    git -C "$ROOT" status --short >&2
    exit 2
fi
if [[ -e "$OUT" ]]; then
    printf 'PREFLIGHT_FAIL output directory already exists: %s\n' "$OUT" >&2
    exit 2
fi
echo "PREFLIGHT_PASS soc_version_input=$SOC_VERSION_INPUT soc_version=$SOC_VERSION physical_npu=$PHYSICAL_NPU jobs=$JOBS build_only=$PREFETCH_P0_BUILD_ONLY"
mkdir -p "$OUT"
OUT="$(realpath "$OUT")"
sha256sum "$CANN_ROOT/set_env.sh" \
    "$KVAF_INCLUDE/kvaf_batch_get_device.h" \
    > "$OUT/external-dependency-sha256.txt"

COMMIT="$(git -C "$ROOT" rev-parse HEAD)"
BRANCH="$(git -C "$ROOT" branch --show-current)"
printf '%s\n' "$COMMIT" > "$OUT/test_commit.txt"
printf '%s\n' "$BRANCH" > "$OUT/test_branch.txt"
printf '%s\n' "$PHYSICAL_NPU" > "$OUT/physical_npu.txt"
printf '%s\n' "$JOBS" > "$OUT/build_jobs.txt"
printf '%s\n' "$CANN_ROOT" > "$OUT/cann_root.txt"
printf '%s\n' "$KVAF_INCLUDE" > "$OUT/kvaf_include.txt"
printf '%s\n' "$SOC_VERSION" > "$OUT/soc_version.txt"
printf '%s\n' "$SOC_VERSION_INPUT" > "$OUT/soc_version_input.txt"

export USER="${USER:-$(id -un)}"

echo "===== 0. LOAD CANN ENVIRONMENT ====="
# The runner is launched with errexit enabled. A non-zero status from a
# sourced vendor environment script would otherwise terminate this shell
# before any useful build log or failure marker is emitted. Use an if-condition
# so errexit is suppressed for the source operation, then report its status.
set +u
if source "$CANN_ROOT/set_env.sh" > "$OUT/cann_env_source.log" 2>&1; then
    CANN_ENV_RC=0
else
    CANN_ENV_RC=$?
fi
cat "$OUT/cann_env_source.log"
set -Eeuo pipefail

if [[ "$CANN_ENV_RC" != 0 ]]; then
    printf 'CANN_ENV_SETUP_FAILED rc=%s\n' "$CANN_ENV_RC" | tee "$OUT/cann_env_setup.txt" >&2
    FAILURE_EVIDENCE_FILES=(
        "$SCRIPT_DIR/run_nextgen_prefetch_p0_a5_runtime.sh"
        "$CANN_ROOT/set_env.sh"
        "$KVAF_INCLUDE/kvaf_batch_get_device.h"
        "$OUT/test_commit.txt"
        "$OUT/test_branch.txt"
        "$OUT/physical_npu.txt"
        "$OUT/build_jobs.txt"
        "$OUT/cann_root.txt"
        "$OUT/kvaf_include.txt"
        "$OUT/soc_version.txt"
        "$OUT/soc_version_input.txt"
        "$OUT/cann_env_source.log"
        "$OUT/cann_env_setup.txt"
        "$OUT/external-dependency-sha256.txt"
    )
    sha256sum "${FAILURE_EVIDENCE_FILES[@]}" > "$OUT/environment-failure-sha256.txt"
    sha256sum -c "$OUT/environment-failure-sha256.txt"
    echo "NEXTGEN_PREFETCH_P0_CANN_ENV_SETUP_FAILED rc=$CANN_ENV_RC"
    echo "OUTPUT_DIR=$OUT"
    exit "$CANN_ENV_RC"
fi
echo "CANN_ENV_SETUP_PASS"
printf '%s\n' "CANN_ENV_SETUP_PASS" > "$OUT/cann_env_setup.txt"

export ASCEND_HOME_PATH="$CANN_ROOT"
export KVAF_INCLUDE="$KVAF_INCLUDE"
export ASCEND_CANN_PACKAGE_PATH="$CANN_ROOT"
export SOC_VERSION="$SOC_VERSION"
export ASCEND_RT_VISIBLE_DEVICES="$PHYSICAL_NPU"
export DEVICE_ID=0

cmake --version > "$OUT/cmake_version.txt"
"$CXX" --version > "$OUT/compiler_version.txt"
"$PYTHON" --version > "$OUT/python_version.txt"

echo "OUTPUT_DIR=$OUT"
echo "TEST_COMMIT=$COMMIT"
echo "TEST_BRANCH=$BRANCH"
echo "PHYSICAL_NPU=$PHYSICAL_NPU JOBS=$JOBS"

echo "===== 1. BUILD CURRENT P0-B BRIDGE ====="
BUILD_OUT="$OUT/build"
JOBS="$JOBS" OUT="$BUILD_OUT" \
    bash "$SCRIPT_DIR/run_nextgen_prefetch_p0_device_build.sh" \
    2>&1 | tee "$OUT/build.runner.log"

LIB="$BUILD_OUT/build/libv9_bridge.so"
test -s "$LIB"
nm -D --defined-only "$LIB" > "$OUT/exported-symbols.txt"
grep -Eq '[[:space:]]kvip_nextgen_prefetch_candidates_only$' "$OUT/exported-symbols.txt"
grep -Eq '[[:space:]]kvip_nextgen_prepare_shape$' "$OUT/exported-symbols.txt"
grep -Eq '[[:space:]]kvip_nextgen_finalize_and_build_prefetch_candidates$' "$OUT/exported-symbols.txt"

if [[ "$PREFETCH_P0_BUILD_ONLY" == 1 ]]; then
    echo "===== 2. BUILD-ONLY EVIDENCE ====="
    BUILD_EVIDENCE_FILES=(
        "$SCRIPT_DIR/run_nextgen_prefetch_p0_a5_runtime.sh"
        "$SCRIPT_DIR/run_nextgen_prefetch_p0_device_build.sh"
        "$SCRIPT_DIR/run_nextgen_prefetch_p0_host_tests.sh"
        "$SCRIPT_DIR/nextgen_cache_visibility_contract_test.py"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/api.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/nextgen_prefetch_abi.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/context.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/runtime_shape.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_host/launch.cpp"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/pipeline_types.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_stage_status.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/streaming.cpp"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_finalize.cpp"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_prefetch_candidate.cpp"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_host/nextgen_launch.cpp"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/CMakeLists.txt"
        "$ROOT/python/kvip/operators/lifetch/workspace.py"
        "$LIB"
        "$OUT/test_commit.txt"
        "$OUT/test_branch.txt"
        "$OUT/physical_npu.txt"
        "$OUT/build_jobs.txt"
        "$OUT/build.runner.log"
        "$OUT/exported-symbols.txt"
        "$OUT/cann_env_setup.txt"
        "$OUT/cann_env_source.log"
        "$OUT/cann_root.txt"
        "$OUT/kvaf_include.txt"
        "$OUT/soc_version.txt"
        "$OUT/soc_version_input.txt"
        "$OUT/cmake_version.txt"
        "$OUT/compiler_version.txt"
        "$OUT/python_version.txt"
        "$OUT/external-dependency-sha256.txt"
        "$OUT/build/host-tests.runner.log"
        "$OUT/build/host-tests/evidence-sha256.txt"
        "$OUT/build/cmake-configure.log"
        "$OUT/build/cmake-build.log"
        "$OUT/build/artifacts.txt"
        "$OUT/build/artifacts-sha256.txt"
    )
    sha256sum "${BUILD_EVIDENCE_FILES[@]}" > "$OUT/evidence-sha256.txt"
    sha256sum -c "$OUT/evidence-sha256.txt"
    echo "NEXTGEN_PREFETCH_P0_A5_BUILD_ONLY_PASS"
    echo "OUTPUT_DIR=$OUT"
    exit 0
fi

echo "===== 2. PYTHON SYNTAX CHECK ====="
PYTHONPYCACHEPREFIX="$OUT/pycache" "$PYTHON" -m py_compile \
    "$SCRIPT_DIR/nextgen_prefetch_p0_device_runtime_test.py"

: > "$OUT/npu-smi.before.txt"
: > "$OUT/npu-smi.after.txt"
if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info > "$OUT/npu-smi.before.txt" 2>&1 || true
fi

echo "===== 3. A5 CANDIDATE + FINALIZE UPSTREAM-GATE RUNTIME TEST ====="
set +e
"$PYTHON" -u \
    "$SCRIPT_DIR/nextgen_prefetch_p0_device_runtime_test.py" \
    --library "$LIB" \
    --output "$OUT/runtime.json" \
    2>&1 | tee "$OUT/runtime.log"
RUNTIME_PIPE_STATUS=("${PIPESTATUS[@]}")
set -e
RUNTIME_RC="${RUNTIME_PIPE_STATUS[0]:-1}"
if [[ "$RUNTIME_RC" == 0 && "${RUNTIME_PIPE_STATUS[1]:-0}" != 0 ]]; then
    RUNTIME_RC="${RUNTIME_PIPE_STATUS[1]}"
fi

# Always capture the post-run device state, including on a failed assertion.
if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info > "$OUT/npu-smi.after.txt" 2>&1 || true
fi

CHECK_RC=0
if [[ "$RUNTIME_RC" == 0 ]]; then
    test "$(grep -c "PREFETCH_DEVICE_INPUT_PREFLIGHT_PASS" "$OUT/runtime.log" || true)" -eq 2 || CHECK_RC=1
    for history in 32768 524288; do
        for scenario in \
            cross_query_dedup \
            cross_request_isolation \
            resolved_and_padding \
            all_resolved \
            budget_zero \
            q0_budget_priority \
            capacity_2048 \
            invalid_after_budget \
            stale_global_epoch \
            stale_score_epoch \
            stale_local_epoch \
            empty_global_stale_topk \
            global_empty_visible_mismatch \
            global_complete_zero_visible_mismatch \
            token_beyond_visible \
            short_visible_valid \
            finalize_all_empty_rows \
            stale_finalize_epoch; do
            grep -Fq "PREFETCH_CANDIDATE_DEVICE_CASE_PASS $history $scenario" \
                "$OUT/runtime.log" || CHECK_RC=1
        done
    done
    test "$(grep -c "PREFETCH_FINALIZE_UPSTREAM_GATE_DEVICE_CASE_PASS" "$OUT/runtime.log" || true)" -eq 4 || CHECK_RC=1
    test "$(grep -c "PREFETCH_FINALIZE_EMPTY_ROW_DEVICE_CASE_PASS" "$OUT/runtime.log" || true)" -eq 2 || CHECK_RC=1
    grep -Fq "NEXTGEN_PREFETCH_P0_CANDIDATE_A5_RUNTIME_PASS" \
        "$OUT/runtime.log" || CHECK_RC=1
    if grep -Fq "PREFETCH_CANDIDATE_KERNEL_DEBUG" "$OUT/runtime.log"; then
        echo "Unexpected temporary Candidate diagnostic output remains" >&2
        CHECK_RC=1
    fi
fi

EVIDENCE_FILES=(
    "$SCRIPT_DIR/run_nextgen_prefetch_p0_a5_runtime.sh"
    "$SCRIPT_DIR/run_nextgen_prefetch_p0_device_build.sh"
    "$SCRIPT_DIR/run_nextgen_prefetch_p0_host_tests.sh"
    "$SCRIPT_DIR/nextgen_cache_visibility_contract_test.py"
    "$SCRIPT_DIR/nextgen_prefetch_p0_device_runtime_test.py"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/api.h"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/nextgen_prefetch_abi.h"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/context.h"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_stage_status.h"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/streaming.cpp"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_finalize.cpp"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_prefetch_candidate.cpp"
    "$ROOT/python/kvip/operators/lifetch/workspace.py"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_host/nextgen_launch.cpp"
    "$OUT/test_commit.txt"
    "$OUT/test_branch.txt"
    "$OUT/physical_npu.txt"
    "$OUT/build_jobs.txt"
    "$LIB"
    "$OUT/build.runner.log"
    "$OUT/runtime.log"
    "$OUT/exported-symbols.txt"
    "$OUT/cann_env_setup.txt"
    "$OUT/cann_env_source.log"
    "$OUT/cann_root.txt"
    "$OUT/kvaf_include.txt"
    "$OUT/soc_version.txt"
    "$OUT/soc_version_input.txt"
    "$OUT/cmake_version.txt"
    "$OUT/compiler_version.txt"
    "$OUT/python_version.txt"
    "$OUT/external-dependency-sha256.txt"
    "$OUT/npu-smi.before.txt"
    "$OUT/npu-smi.after.txt"
)
if [[ -f "$OUT/runtime.json" ]]; then
    EVIDENCE_FILES+=("$OUT/runtime.json")
fi
sha256sum "${EVIDENCE_FILES[@]}" > "$OUT/evidence-sha256.txt"
sha256sum -c "$OUT/evidence-sha256.txt"

if [[ "$RUNTIME_RC" != 0 ]]; then
    echo "NEXTGEN_PREFETCH_P0_A5_RUNTIME_FAILED rc=$RUNTIME_RC"
    echo "OUTPUT_DIR=$OUT"
    exit "$RUNTIME_RC"
fi
if [[ "$CHECK_RC" != 0 ]]; then
    echo "NEXTGEN_PREFETCH_P0_A5_RUNTIME_CHECKS_FAILED"
    echo "OUTPUT_DIR=$OUT"
    exit "$CHECK_RC"
fi

echo "NEXTGEN_PREFETCH_P0_A5_RUNTIME_AUDIT_PASS"
echo "OUTPUT_DIR=$OUT"
 \
    "$OUT/exported-symbols.txt"
grep -Eq '[[:space:]]kvip_nextgen_prepare_shape

if [[ "$PREFETCH_P0_BUILD_ONLY" == 1 ]]; then
    echo "===== 2. BUILD-ONLY EVIDENCE ====="
    BUILD_EVIDENCE_FILES=(
        "$SCRIPT_DIR/run_nextgen_prefetch_p0_a5_runtime.sh"
        "$SCRIPT_DIR/run_nextgen_prefetch_p0_device_build.sh"
        "$SCRIPT_DIR/run_nextgen_prefetch_p0_host_tests.sh"
        "$SCRIPT_DIR/nextgen_cache_visibility_contract_test.py"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/api.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/nextgen_prefetch_abi.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/context.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/runtime_shape.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_host/launch.cpp"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/pipeline_types.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_stage_status.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/streaming.cpp"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_finalize.cpp"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_prefetch_candidate.cpp"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_host/nextgen_launch.cpp"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/CMakeLists.txt"
        "$ROOT/python/kvip/operators/lifetch/workspace.py"
        "$LIB"
        "$OUT/test_commit.txt"
        "$OUT/test_branch.txt"
        "$OUT/physical_npu.txt"
        "$OUT/build_jobs.txt"
        "$OUT/build.runner.log"
        "$OUT/exported-symbols.txt"
        "$OUT/cann_env_setup.txt"
        "$OUT/cann_env_source.log"
        "$OUT/cann_root.txt"
        "$OUT/kvaf_include.txt"
        "$OUT/soc_version.txt"
        "$OUT/soc_version_input.txt"
        "$OUT/cmake_version.txt"
        "$OUT/compiler_version.txt"
        "$OUT/python_version.txt"
        "$OUT/external-dependency-sha256.txt"
        "$OUT/build/host-tests.runner.log"
        "$OUT/build/host-tests/evidence-sha256.txt"
        "$OUT/build/cmake-configure.log"
        "$OUT/build/cmake-build.log"
        "$OUT/build/artifacts.txt"
        "$OUT/build/artifacts-sha256.txt"
    )
    sha256sum "${BUILD_EVIDENCE_FILES[@]}" > "$OUT/evidence-sha256.txt"
    sha256sum -c "$OUT/evidence-sha256.txt"
    echo "NEXTGEN_PREFETCH_P0_A5_BUILD_ONLY_PASS"
    echo "OUTPUT_DIR=$OUT"
    exit 0
fi

echo "===== 2. PYTHON SYNTAX CHECK ====="
PYTHONPYCACHEPREFIX="$OUT/pycache" "$PYTHON" -m py_compile \
    "$SCRIPT_DIR/nextgen_prefetch_p0_device_runtime_test.py"

: > "$OUT/npu-smi.before.txt"
: > "$OUT/npu-smi.after.txt"
if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info > "$OUT/npu-smi.before.txt" 2>&1 || true
fi

echo "===== 3. A5 CANDIDATE KERNEL RUNTIME TEST ====="
set +e
"$PYTHON" -u \
    "$SCRIPT_DIR/nextgen_prefetch_p0_device_runtime_test.py" \
    --library "$LIB" \
    --output "$OUT/runtime.json" \
    2>&1 | tee "$OUT/runtime.log"
RUNTIME_PIPE_STATUS=("${PIPESTATUS[@]}")
set -e
RUNTIME_RC="${RUNTIME_PIPE_STATUS[0]:-1}"
if [[ "$RUNTIME_RC" == 0 && "${RUNTIME_PIPE_STATUS[1]:-0}" != 0 ]]; then
    RUNTIME_RC="${RUNTIME_PIPE_STATUS[1]}"
fi

# Always capture the post-run device state, including on a failed assertion.
if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info > "$OUT/npu-smi.after.txt" 2>&1 || true
fi

CHECK_RC=0
if [[ "$RUNTIME_RC" == 0 ]]; then
    test "$(grep -c "PREFETCH_DEVICE_INPUT_PREFLIGHT_PASS" "$OUT/runtime.log" || true)" -eq 2 || CHECK_RC=1
    for history in 32768 524288; do
        for scenario in \
            cross_query_dedup \
            cross_request_isolation \
            resolved_and_padding \
            all_resolved \
            budget_zero \
            q0_budget_priority \
            capacity_2048 \
            invalid_after_budget \
            stale_global_epoch \
            stale_finalize_epoch; do
            grep -Fq "PREFETCH_CANDIDATE_DEVICE_CASE_PASS $history $scenario" \
                "$OUT/runtime.log" || CHECK_RC=1
        done
    done
    grep -Fq "NEXTGEN_PREFETCH_P0_CANDIDATE_A5_RUNTIME_PASS" \
        "$OUT/runtime.log" || CHECK_RC=1
    if grep -Fq "PREFETCH_CANDIDATE_KERNEL_DEBUG" "$OUT/runtime.log"; then
        echo "Unexpected temporary Candidate diagnostic output remains" >&2
        CHECK_RC=1
    fi
fi

EVIDENCE_FILES=(
    "$SCRIPT_DIR/run_nextgen_prefetch_p0_a5_runtime.sh"
    "$SCRIPT_DIR/run_nextgen_prefetch_p0_device_build.sh"
    "$SCRIPT_DIR/run_nextgen_prefetch_p0_host_tests.sh"
    "$SCRIPT_DIR/nextgen_cache_visibility_contract_test.py"
    "$SCRIPT_DIR/nextgen_prefetch_p0_device_runtime_test.py"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/api.h"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/nextgen_prefetch_abi.h"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/context.h"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_stage_status.h"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/streaming.cpp"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_prefetch_candidate.cpp"
    "$ROOT/python/kvip/operators/lifetch/workspace.py"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_host/nextgen_launch.cpp"
    "$OUT/test_commit.txt"
    "$OUT/test_branch.txt"
    "$OUT/physical_npu.txt"
    "$OUT/build_jobs.txt"
    "$LIB"
    "$OUT/build.runner.log"
    "$OUT/runtime.log"
    "$OUT/exported-symbols.txt"
    "$OUT/cann_env_setup.txt"
    "$OUT/cann_env_source.log"
    "$OUT/cann_root.txt"
    "$OUT/kvaf_include.txt"
    "$OUT/soc_version.txt"
    "$OUT/soc_version_input.txt"
    "$OUT/cmake_version.txt"
    "$OUT/compiler_version.txt"
    "$OUT/python_version.txt"
    "$OUT/external-dependency-sha256.txt"
    "$OUT/npu-smi.before.txt"
    "$OUT/npu-smi.after.txt"
)
if [[ -f "$OUT/runtime.json" ]]; then
    EVIDENCE_FILES+=("$OUT/runtime.json")
fi
sha256sum "${EVIDENCE_FILES[@]}" > "$OUT/evidence-sha256.txt"
sha256sum -c "$OUT/evidence-sha256.txt"

if [[ "$RUNTIME_RC" != 0 ]]; then
    echo "NEXTGEN_PREFETCH_P0_A5_RUNTIME_FAILED rc=$RUNTIME_RC"
    echo "OUTPUT_DIR=$OUT"
    exit "$RUNTIME_RC"
fi
if [[ "$CHECK_RC" != 0 ]]; then
    echo "NEXTGEN_PREFETCH_P0_A5_RUNTIME_CHECKS_FAILED"
    echo "OUTPUT_DIR=$OUT"
    exit "$CHECK_RC"
fi

echo "NEXTGEN_PREFETCH_P0_A5_RUNTIME_AUDIT_PASS"
echo "OUTPUT_DIR=$OUT"
 "$OUT/exported-symbols.txt"
grep -Eq '[[:space:]]kvip_nextgen_finalize_and_build_prefetch_candidates

if [[ "$PREFETCH_P0_BUILD_ONLY" == 1 ]]; then
    echo "===== 2. BUILD-ONLY EVIDENCE ====="
    BUILD_EVIDENCE_FILES=(
        "$SCRIPT_DIR/run_nextgen_prefetch_p0_a5_runtime.sh"
        "$SCRIPT_DIR/run_nextgen_prefetch_p0_device_build.sh"
        "$SCRIPT_DIR/run_nextgen_prefetch_p0_host_tests.sh"
        "$SCRIPT_DIR/nextgen_cache_visibility_contract_test.py"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/api.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/nextgen_prefetch_abi.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/context.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/runtime_shape.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_host/launch.cpp"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/pipeline_types.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_stage_status.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/streaming.cpp"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_finalize.cpp"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_prefetch_candidate.cpp"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_host/nextgen_launch.cpp"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/CMakeLists.txt"
        "$ROOT/python/kvip/operators/lifetch/workspace.py"
        "$LIB"
        "$OUT/test_commit.txt"
        "$OUT/test_branch.txt"
        "$OUT/physical_npu.txt"
        "$OUT/build_jobs.txt"
        "$OUT/build.runner.log"
        "$OUT/exported-symbols.txt"
        "$OUT/cann_env_setup.txt"
        "$OUT/cann_env_source.log"
        "$OUT/cann_root.txt"
        "$OUT/kvaf_include.txt"
        "$OUT/soc_version.txt"
        "$OUT/soc_version_input.txt"
        "$OUT/cmake_version.txt"
        "$OUT/compiler_version.txt"
        "$OUT/python_version.txt"
        "$OUT/external-dependency-sha256.txt"
        "$OUT/build/host-tests.runner.log"
        "$OUT/build/host-tests/evidence-sha256.txt"
        "$OUT/build/cmake-configure.log"
        "$OUT/build/cmake-build.log"
        "$OUT/build/artifacts.txt"
        "$OUT/build/artifacts-sha256.txt"
    )
    sha256sum "${BUILD_EVIDENCE_FILES[@]}" > "$OUT/evidence-sha256.txt"
    sha256sum -c "$OUT/evidence-sha256.txt"
    echo "NEXTGEN_PREFETCH_P0_A5_BUILD_ONLY_PASS"
    echo "OUTPUT_DIR=$OUT"
    exit 0
fi

echo "===== 2. PYTHON SYNTAX CHECK ====="
PYTHONPYCACHEPREFIX="$OUT/pycache" "$PYTHON" -m py_compile \
    "$SCRIPT_DIR/nextgen_prefetch_p0_device_runtime_test.py"

: > "$OUT/npu-smi.before.txt"
: > "$OUT/npu-smi.after.txt"
if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info > "$OUT/npu-smi.before.txt" 2>&1 || true
fi

echo "===== 3. A5 CANDIDATE KERNEL RUNTIME TEST ====="
set +e
"$PYTHON" -u \
    "$SCRIPT_DIR/nextgen_prefetch_p0_device_runtime_test.py" \
    --library "$LIB" \
    --output "$OUT/runtime.json" \
    2>&1 | tee "$OUT/runtime.log"
RUNTIME_PIPE_STATUS=("${PIPESTATUS[@]}")
set -e
RUNTIME_RC="${RUNTIME_PIPE_STATUS[0]:-1}"
if [[ "$RUNTIME_RC" == 0 && "${RUNTIME_PIPE_STATUS[1]:-0}" != 0 ]]; then
    RUNTIME_RC="${RUNTIME_PIPE_STATUS[1]}"
fi

# Always capture the post-run device state, including on a failed assertion.
if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info > "$OUT/npu-smi.after.txt" 2>&1 || true
fi

CHECK_RC=0
if [[ "$RUNTIME_RC" == 0 ]]; then
    test "$(grep -c "PREFETCH_DEVICE_INPUT_PREFLIGHT_PASS" "$OUT/runtime.log" || true)" -eq 2 || CHECK_RC=1
    for history in 32768 524288; do
        for scenario in \
            cross_query_dedup \
            cross_request_isolation \
            resolved_and_padding \
            all_resolved \
            budget_zero \
            q0_budget_priority \
            capacity_2048 \
            invalid_after_budget \
            stale_global_epoch \
            stale_finalize_epoch; do
            grep -Fq "PREFETCH_CANDIDATE_DEVICE_CASE_PASS $history $scenario" \
                "$OUT/runtime.log" || CHECK_RC=1
        done
    done
    grep -Fq "NEXTGEN_PREFETCH_P0_CANDIDATE_A5_RUNTIME_PASS" \
        "$OUT/runtime.log" || CHECK_RC=1
    if grep -Fq "PREFETCH_CANDIDATE_KERNEL_DEBUG" "$OUT/runtime.log"; then
        echo "Unexpected temporary Candidate diagnostic output remains" >&2
        CHECK_RC=1
    fi
fi

EVIDENCE_FILES=(
    "$SCRIPT_DIR/run_nextgen_prefetch_p0_a5_runtime.sh"
    "$SCRIPT_DIR/run_nextgen_prefetch_p0_device_build.sh"
    "$SCRIPT_DIR/run_nextgen_prefetch_p0_host_tests.sh"
    "$SCRIPT_DIR/nextgen_cache_visibility_contract_test.py"
    "$SCRIPT_DIR/nextgen_prefetch_p0_device_runtime_test.py"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/api.h"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/nextgen_prefetch_abi.h"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/context.h"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_stage_status.h"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/streaming.cpp"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_prefetch_candidate.cpp"
    "$ROOT/python/kvip/operators/lifetch/workspace.py"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_host/nextgen_launch.cpp"
    "$OUT/test_commit.txt"
    "$OUT/test_branch.txt"
    "$OUT/physical_npu.txt"
    "$OUT/build_jobs.txt"
    "$LIB"
    "$OUT/build.runner.log"
    "$OUT/runtime.log"
    "$OUT/exported-symbols.txt"
    "$OUT/cann_env_setup.txt"
    "$OUT/cann_env_source.log"
    "$OUT/cann_root.txt"
    "$OUT/kvaf_include.txt"
    "$OUT/soc_version.txt"
    "$OUT/soc_version_input.txt"
    "$OUT/cmake_version.txt"
    "$OUT/compiler_version.txt"
    "$OUT/python_version.txt"
    "$OUT/external-dependency-sha256.txt"
    "$OUT/npu-smi.before.txt"
    "$OUT/npu-smi.after.txt"
)
if [[ -f "$OUT/runtime.json" ]]; then
    EVIDENCE_FILES+=("$OUT/runtime.json")
fi
sha256sum "${EVIDENCE_FILES[@]}" > "$OUT/evidence-sha256.txt"
sha256sum -c "$OUT/evidence-sha256.txt"

if [[ "$RUNTIME_RC" != 0 ]]; then
    echo "NEXTGEN_PREFETCH_P0_A5_RUNTIME_FAILED rc=$RUNTIME_RC"
    echo "OUTPUT_DIR=$OUT"
    exit "$RUNTIME_RC"
fi
if [[ "$CHECK_RC" != 0 ]]; then
    echo "NEXTGEN_PREFETCH_P0_A5_RUNTIME_CHECKS_FAILED"
    echo "OUTPUT_DIR=$OUT"
    exit "$CHECK_RC"
fi

echo "NEXTGEN_PREFETCH_P0_A5_RUNTIME_AUDIT_PASS"
echo "OUTPUT_DIR=$OUT"
 \
    "$OUT/exported-symbols.txt"

if [[ "$PREFETCH_P0_BUILD_ONLY" == 1 ]]; then
    echo "===== 2. BUILD-ONLY EVIDENCE ====="
    BUILD_EVIDENCE_FILES=(
        "$SCRIPT_DIR/run_nextgen_prefetch_p0_a5_runtime.sh"
        "$SCRIPT_DIR/run_nextgen_prefetch_p0_device_build.sh"
        "$SCRIPT_DIR/run_nextgen_prefetch_p0_host_tests.sh"
        "$SCRIPT_DIR/nextgen_cache_visibility_contract_test.py"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/api.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/nextgen_prefetch_abi.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/context.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/runtime_shape.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_host/launch.cpp"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/pipeline_types.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_stage_status.h"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/streaming.cpp"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_finalize.cpp"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_prefetch_candidate.cpp"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_host/nextgen_launch.cpp"
        "$ROOT/csrc/operators/lightning_indexer_with_fetch/CMakeLists.txt"
        "$ROOT/python/kvip/operators/lifetch/workspace.py"
        "$LIB"
        "$OUT/test_commit.txt"
        "$OUT/test_branch.txt"
        "$OUT/physical_npu.txt"
        "$OUT/build_jobs.txt"
        "$OUT/build.runner.log"
        "$OUT/exported-symbols.txt"
        "$OUT/cann_env_setup.txt"
        "$OUT/cann_env_source.log"
        "$OUT/cann_root.txt"
        "$OUT/kvaf_include.txt"
        "$OUT/soc_version.txt"
        "$OUT/soc_version_input.txt"
        "$OUT/cmake_version.txt"
        "$OUT/compiler_version.txt"
        "$OUT/python_version.txt"
        "$OUT/external-dependency-sha256.txt"
        "$OUT/build/host-tests.runner.log"
        "$OUT/build/host-tests/evidence-sha256.txt"
        "$OUT/build/cmake-configure.log"
        "$OUT/build/cmake-build.log"
        "$OUT/build/artifacts.txt"
        "$OUT/build/artifacts-sha256.txt"
    )
    sha256sum "${BUILD_EVIDENCE_FILES[@]}" > "$OUT/evidence-sha256.txt"
    sha256sum -c "$OUT/evidence-sha256.txt"
    echo "NEXTGEN_PREFETCH_P0_A5_BUILD_ONLY_PASS"
    echo "OUTPUT_DIR=$OUT"
    exit 0
fi

echo "===== 2. PYTHON SYNTAX CHECK ====="
PYTHONPYCACHEPREFIX="$OUT/pycache" "$PYTHON" -m py_compile \
    "$SCRIPT_DIR/nextgen_prefetch_p0_device_runtime_test.py"

: > "$OUT/npu-smi.before.txt"
: > "$OUT/npu-smi.after.txt"
if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info > "$OUT/npu-smi.before.txt" 2>&1 || true
fi

echo "===== 3. A5 CANDIDATE KERNEL RUNTIME TEST ====="
set +e
"$PYTHON" -u \
    "$SCRIPT_DIR/nextgen_prefetch_p0_device_runtime_test.py" \
    --library "$LIB" \
    --output "$OUT/runtime.json" \
    2>&1 | tee "$OUT/runtime.log"
RUNTIME_PIPE_STATUS=("${PIPESTATUS[@]}")
set -e
RUNTIME_RC="${RUNTIME_PIPE_STATUS[0]:-1}"
if [[ "$RUNTIME_RC" == 0 && "${RUNTIME_PIPE_STATUS[1]:-0}" != 0 ]]; then
    RUNTIME_RC="${RUNTIME_PIPE_STATUS[1]}"
fi

# Always capture the post-run device state, including on a failed assertion.
if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info > "$OUT/npu-smi.after.txt" 2>&1 || true
fi

CHECK_RC=0
if [[ "$RUNTIME_RC" == 0 ]]; then
    test "$(grep -c "PREFETCH_DEVICE_INPUT_PREFLIGHT_PASS" "$OUT/runtime.log" || true)" -eq 2 || CHECK_RC=1
    for history in 32768 524288; do
        for scenario in \
            cross_query_dedup \
            cross_request_isolation \
            resolved_and_padding \
            all_resolved \
            budget_zero \
            q0_budget_priority \
            capacity_2048 \
            invalid_after_budget \
            stale_global_epoch \
            stale_finalize_epoch; do
            grep -Fq "PREFETCH_CANDIDATE_DEVICE_CASE_PASS $history $scenario" \
                "$OUT/runtime.log" || CHECK_RC=1
        done
    done
    grep -Fq "NEXTGEN_PREFETCH_P0_CANDIDATE_A5_RUNTIME_PASS" \
        "$OUT/runtime.log" || CHECK_RC=1
    if grep -Fq "PREFETCH_CANDIDATE_KERNEL_DEBUG" "$OUT/runtime.log"; then
        echo "Unexpected temporary Candidate diagnostic output remains" >&2
        CHECK_RC=1
    fi
fi

EVIDENCE_FILES=(
    "$SCRIPT_DIR/run_nextgen_prefetch_p0_a5_runtime.sh"
    "$SCRIPT_DIR/run_nextgen_prefetch_p0_device_build.sh"
    "$SCRIPT_DIR/run_nextgen_prefetch_p0_host_tests.sh"
    "$SCRIPT_DIR/nextgen_cache_visibility_contract_test.py"
    "$SCRIPT_DIR/nextgen_prefetch_p0_device_runtime_test.py"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/api.h"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/nextgen_prefetch_abi.h"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/include/context.h"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_stage_status.h"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/streaming.cpp"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_prefetch_candidate.cpp"
    "$ROOT/python/kvip/operators/lifetch/workspace.py"
    "$ROOT/csrc/operators/lightning_indexer_with_fetch/op_host/nextgen_launch.cpp"
    "$OUT/test_commit.txt"
    "$OUT/test_branch.txt"
    "$OUT/physical_npu.txt"
    "$OUT/build_jobs.txt"
    "$LIB"
    "$OUT/build.runner.log"
    "$OUT/runtime.log"
    "$OUT/exported-symbols.txt"
    "$OUT/cann_env_setup.txt"
    "$OUT/cann_env_source.log"
    "$OUT/cann_root.txt"
    "$OUT/kvaf_include.txt"
    "$OUT/soc_version.txt"
    "$OUT/soc_version_input.txt"
    "$OUT/cmake_version.txt"
    "$OUT/compiler_version.txt"
    "$OUT/python_version.txt"
    "$OUT/external-dependency-sha256.txt"
    "$OUT/npu-smi.before.txt"
    "$OUT/npu-smi.after.txt"
)
if [[ -f "$OUT/runtime.json" ]]; then
    EVIDENCE_FILES+=("$OUT/runtime.json")
fi
sha256sum "${EVIDENCE_FILES[@]}" > "$OUT/evidence-sha256.txt"
sha256sum -c "$OUT/evidence-sha256.txt"

if [[ "$RUNTIME_RC" != 0 ]]; then
    echo "NEXTGEN_PREFETCH_P0_A5_RUNTIME_FAILED rc=$RUNTIME_RC"
    echo "OUTPUT_DIR=$OUT"
    exit "$RUNTIME_RC"
fi
if [[ "$CHECK_RC" != 0 ]]; then
    echo "NEXTGEN_PREFETCH_P0_A5_RUNTIME_CHECKS_FAILED"
    echo "OUTPUT_DIR=$OUT"
    exit "$CHECK_RC"
fi

echo "NEXTGEN_PREFETCH_P0_A5_RUNTIME_AUDIT_PASS"
echo "OUTPUT_DIR=$OUT"
