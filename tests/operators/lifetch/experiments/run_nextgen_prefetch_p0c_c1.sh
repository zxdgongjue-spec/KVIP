#!/usr/bin/env bash
# P0-C1: real Score -> Local TopK -> Global TopK with a Host gate after each stage.
# Host:   bash run_nextgen_prefetch_p0c_c1.sh host RUNTIME_MANIFEST
# Device: bash run_nextgen_prefetch_p0c_c1.sh device RUNTIME_MANIFEST BUILD_EVIDENCE UNIFIED_LIBRARY PHYSICAL_NPU CASE
set -Eeuo pipefail
umask 077

usage() {
    cat >&2 <<'EOF'
Usage:
  $0 host RUNTIME_MANIFEST
  CONFIRM_NEXTGEN_NPU_IDLE=1 $0 device RUNTIME_MANIFEST BUILD_EVIDENCE UNIFIED_LIBRARY PHYSICAL_NPU CASE

RUNTIME_MANIFEST must define VENV, VPY and (device mode) CANN.
BUILD_EVIDENCE must contain test_commit.txt and either binary-sha256.txt or evidence-sha256.txt.
CASE: smoke | smoke_q2 | v05 | v07 | v08 | v09 | v10
EOF
    exit 2
}

[[ $# -ge 2 ]] || usage
MODE="$1"
MANIFEST=$(realpath "$2")
[[ -f "$MANIFEST" ]] || usage
[[ "$MODE" == host || "$MODE" == device ]] || usage
if [[ "$MODE" == host ]]; then
    [[ $# == 2 ]] || usage
else
    [[ $# == 6 ]] || usage
fi

# shellcheck disable=SC1090
source "$MANIFEST"
: "$VENV"
: "$VPY"
[[ -x "$VPY" ]] || { echo "PYTHON_NOT_EXECUTABLE=$VPY" >&2; exit 2; }

SCRIPT=$(realpath "$0")
REPO=$(git -C "$(dirname "$SCRIPT")" rev-parse --show-toplevel)
DIR="$REPO/tests/operators/lifetch/experiments"
COMMIT=$(git -C "$REPO" rev-parse HEAD)
BASE=${NEXTGEN_P0C_OUT_BASE:-$(dirname "$VENV")}
mkdir -p "$BASE"
OUT=$(mktemp -d "$BASE/p0c-c1-${MODE}.XXXXXX")
exec > >(tee "$OUT/run.log") 2>&1
COMPLETE=0
trap 'rc=$?; if (( rc != 0 || COMPLETE != 1 )); then echo "P0C1_FAILED rc=$rc OUT=$OUT"; fi' EXIT

echo "OUTPUT_DIR=$OUT"
echo "TEST_COMMIT=$COMMIT"
echo "MODE=$MODE"
cp "$MANIFEST" "$OUT/runtime_manifest.env"
printf '%s\n' "$COMMIT" > "$OUT/test_commit.txt"
cp "$SCRIPT" "$OUT/executed.sh"
sha256sum "$OUT/executed.sh" | tee "$OUT/script-sha256.txt"

# The runner and all reused test inputs must be committed and unmodified.
for name in \
    b16_cpp_planner_fast.cpp b16_mtp_cpp_planner.cpp \
    b16_score_queue_test.py nextgen_v3b_topk_test.py \
    nextgen_v3b_resource_gate.py test_nextgen_v3b_resource_gate.py \
    run_nextgen_prefetch_p0c_c1.sh; do
    rel="tests/operators/lifetch/experiments/$name"
    [[ -f "$DIR/$name" ]]
    [[ $(git -C "$REPO" hash-object "$DIR/$name") == \
       $(git -C "$REPO" rev-parse "HEAD:$rel") ]] || {
        echo "UNCOMMITTED_OR_MISMATCHED_TEST_SOURCE=$rel" >&2
        exit 2
    }
done
sha256sum \
    "$DIR/b16_cpp_planner_fast.cpp" \
    "$DIR/b16_mtp_cpp_planner.cpp" \
    "$DIR/b16_score_queue_test.py" \
    "$DIR/nextgen_v3b_topk_test.py" \
    "$DIR/nextgen_v3b_resource_gate.py" \
    "$DIR/test_nextgen_v3b_resource_gate.py" \
    "$SCRIPT" | tee "$OUT/source-sha256.txt"
git -C "$REPO" diff --quiet HEAD -- csrc/operators/lightning_indexer_with_fetch \
    tests/operators/lifetch/experiments
git -C "$REPO" diff --cached --quiet -- csrc/operators/lightning_indexer_with_fetch \
    tests/operators/lifetch/experiments

echo '===== 1. HOST PLANNER + TEST PREFLIGHT ====='
g++ -std=c++17 -O3 -shared -fPIC -ffp-contract=off \
    "$DIR/b16_mtp_cpp_planner.cpp" -o "$OUT/libplanner.so"
sha256sum "$OUT/libplanner.so" | tee "$OUT/planner-sha256.txt"
unset PYTHONOPTIMIZE
"$VPY" -m py_compile \
    "$DIR/nextgen_v3b_topk_test.py" \
    "$DIR/b16_score_queue_test.py" \
    "$DIR/nextgen_v3b_resource_gate.py" \
    "$DIR/test_nextgen_v3b_resource_gate.py"
"$VPY" -u "$DIR/test_nextgen_v3b_resource_gate.py" \
    | tee "$OUT/resource-gate-regression.log"
grep -Fxq 'V3B_RESOURCE_GATE_REGRESSION_PASS checks=19' \
    "$OUT/resource-gate-regression.log"
"$VPY" -u "$DIR/nextgen_v3b_topk_test.py" \
    --mode host --planner "$OUT/libplanner.so" \
    | tee "$OUT/host-plan.log"
grep -Fxq V3B_HOST_PLAN_PASS "$OUT/host-plan.log"
echo P0C1_HOST_PREFLIGHT_PASS

if [[ "$MODE" == host ]]; then
    COMPLETE=1
    echo "P0C1_HOST_ONLY_PASS"
    echo "OUTPUT_DIR=$OUT"
    exit 0
fi

echo '===== 2. BUILD PROVENANCE + UNIFIED BRIDGE GATE ====='
BUILD=$(realpath "$3")
UNIFIED_LIBRARY=$(realpath "$4")
PHYSICAL="$5"
CASE="$6"
: "$CANN"
[[ -d "$BUILD" && -s "$BUILD/test_commit.txt" ]]
if [[ -s "$BUILD/binary-sha256.txt" ]]; then
    BUILD_HASH_MANIFEST="$BUILD/binary-sha256.txt"
elif [[ -s "$BUILD/evidence-sha256.txt" ]]; then
    # The canonical C2.1 unified-build runner emits evidence-sha256.txt.
    BUILD_HASH_MANIFEST="$BUILD/evidence-sha256.txt"
else
    echo "MISSING_BUILD_HASH_MANIFEST: expected binary-sha256.txt or evidence-sha256.txt" >&2
    exit 2
fi
[[ -s "$UNIFIED_LIBRARY" ]]
[[ -f "$CANN/set_env.sh" ]]
[[ "$PHYSICAL" == 0 || "$PHYSICAL" == 6 || "$PHYSICAL" == 7 ]]
case "$CASE" in
    smoke|smoke_q2|v05|v07|v08|v09|v10) ;;
    *) usage ;;
esac
[[ "${CONFIRM_NEXTGEN_NPU_IDLE:-0}" == 1 ]] || {
    echo 'Confirm the selected physical NPU is healthy, idle and exclusively allocated.' >&2
    exit 2
}

BUILD_COMMIT=$(tr -d '[:space:]' < "$BUILD/test_commit.txt")
[[ "$BUILD_COMMIT" =~ ^[0-9a-f]{40}$ ]]
git -C "$REPO" cat-file -e "$BUILD_COMMIT^{commit}"
# The prebuilt bridge may predate this test-only commit, but its operator,
# Host and Kernel source tree must be byte-for-byte identical to this checkout.
git -C "$REPO" diff --quiet "$BUILD_COMMIT" "$COMMIT" -- \
    csrc/operators/lightning_indexer_with_fetch
EXPECTED_SO_SHA=$(awk -v path="$UNIFIED_LIBRARY" '$2==path {print $1}' \
    "$BUILD_HASH_MANIFEST")
[[ "$EXPECTED_SO_SHA" =~ ^[0-9a-f]{64}$ ]] || {
    echo "UNIFIED_LIBRARY_NOT_IN_BUILD_EVIDENCE=$UNIFIED_LIBRARY" >&2
    exit 2
}
ACTUAL_SO_SHA=$(sha256sum "$UNIFIED_LIBRARY" | awk '{print $1}')
[[ "$ACTUAL_SO_SHA" == "$EXPECTED_SO_SHA" ]] || {
    echo "UNIFIED_LIBRARY_SHA_MISMATCH expected=$EXPECTED_SO_SHA actual=$ACTUAL_SO_SHA" >&2
    exit 2
}
for symbol in \
    kvip_nextgen_score_queue \
    kvip_nextgen_local_topk \
    kvip_nextgen_global_topk \
    kvip_nextgen_pack_device_plan \
    kvip_nextgen_stage_device_plan; do
    nm -D --defined-only "$UNIFIED_LIBRARY" | awk '{print $3}' \
        | grep -Fxq "$symbol" || {
            echo "MISSING_UNIFIED_BRIDGE_SYMBOL=$symbol" >&2
            exit 2
        }
done
printf '%s\n' "$BUILD_COMMIT" > "$OUT/library-build-commit.txt"
printf '%s\n' "$UNIFIED_LIBRARY" > "$OUT/unified-library-path.txt"
printf '%s\n' "$ACTUAL_SO_SHA" > "$OUT/unified-library-sha256.txt"
cp "$BUILD/test_commit.txt" "$OUT/library-test-commit.txt"
cp "$BUILD_HASH_MANIFEST" "$OUT/library-hash-manifest.txt"
echo "LIBRARY_BUILD_COMMIT=$BUILD_COMMIT"
echo "LIBRARY_SHA256=$ACTUAL_SO_SHA"

echo '===== 3. PHYSICAL DEVICE RESOURCE GATE ====='
# CANN 9.2.1 may return non-zero from optional Driver Metadata probes.
# Run vendor initialization in a conditional context, capture its real status,
# then explicitly restore the runner's strict shell policy.
export USER="${USER:-$(id -un)}"
CANN_SOURCE_LOG="$OUT/cann-set-env.log"
set +u
if source "$CANN/set_env.sh" > >(tee "$CANN_SOURCE_LOG") 2>&1; then
    CANN_SOURCE_RC=0
else
    CANN_SOURCE_RC=$?
fi
set -Eeuo pipefail
if [[ "$CANN_SOURCE_RC" -ne 0 ]]; then
    echo "CANN_ENV_SOURCE_FAILED rc=$CANN_SOURCE_RC log=$CANN_SOURCE_LOG" >&2
    exit 6
fi
if [[ -z "${ASCEND_HOME_PATH:-}" || ! -d "$ASCEND_HOME_PATH" ]]; then
    echo "CANN_ENV_INVALID_ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-UNSET}" >&2
    exit 6
fi
export ASCEND_HOME_PATH="$CANN" ASCEND_CANN_PACKAGE_PATH="$CANN"
export ASCEND_RT_VISIBLE_DEVICES="$PHYSICAL" DEVICE_ID=0 PYTHONNOUSERSITE=1
export PATH="$VENV/bin:$PATH" PYTHON="$VPY"
echo "SELECTED_PHYSICAL_DEVICE=$PHYSICAL"
echo "CASE=$CASE"
npu-smi info | tee "$OUT/npu-before.txt"

# This lock serializes this validation entry only. The resource gate still
# requires the physical device to be idle; it does not reserve the NPU globally.
exec 9>"$BASE/p0c-c1-npu${PHYSICAL}.lock"
flock -n 9 || { echo "P0C1_VALIDATION_LOCK_BUSY npu=$PHYSICAL" >&2; exit 2; }
"$VPY" -u "$DIR/nextgen_v3b_resource_gate.py" \
    --physical "$PHYSICAL" --log "$OUT/npu-resource-gate.log"

echo '===== 4. STRICT STAGE-GATED SCORE / LOCAL / GLOBAL ====='
timeout --signal=TERM --kill-after=30s 1800s \
    "$VPY" -u "$DIR/nextgen_v3b_topk_test.py" \
    --mode device \
    --planner "$OUT/libplanner.so" \
    --unified-library "$UNIFIED_LIBRARY" \
    --cann "$CANN" \
    --case "$CASE" \
    --output "$OUT/$CASE.json" \
    --device-plan \
    --correctness-only \
    2>&1 | tee "$OUT/device-test.log"

grep -q "^V3B_P0C1_POLICY_PASS $CASE count " "$OUT/device-test.log"
grep -q "^V3B_P0C1_POLICY_PASS $CASE adaptive " "$OUT/device-test.log"
grep -q "^V3B_P0C1_CORRECTNESS_PASS $CASE " "$OUT/device-test.log"

"$VPY" - "$OUT/$CASE.json" "$ACTUAL_SO_SHA" "$PHYSICAL" <<'PY'
import json, sys
from pathlib import Path
path, library_sha, physical = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
result = json.loads(path.read_text())
assert result["status"] == "PASS"
assert result["physical_npu"] == physical
assert result["device_plan_staged"] is True
assert result["library_sha256"]["unified"] == library_sha
assert "strict host-gated Score -> Local TopK -> Global TopK" in result["scope"]
assert set(result["policies"]) == {"count", "adaptive"}
for name, policy in result["policies"].items():
    assert policy["stage_status_records"] == 64, (name, policy)
    assert policy["stage_status_payload_verified"] is True, name
    assert policy["separate_stage_status_buffers"] is True, name
    assert policy["score_exact"] is True, name
    assert policy["local_exact_membership"] is True, name
    assert policy["global_exact_membership"] is True, name
    assert policy["device_plan_sha256"], name
    assert name + "_local" in result["order_exact"], name
    assert name + "_merge" in result["order_exact"], name
print("P0C1_RESULT_JSON_PASS", json.dumps({
    "case": result["case"], "history": result["history"],
    "policies": list(result["policies"]),
    "order_exact": result["order_exact"]
}, sort_keys=True))
PY

npu-smi info | tee "$OUT/npu-after.txt"
sha256sum "$OUT/$CASE.json" "$OUT/device-test.log" \
    "$OUT/cann-set-env.log" "$OUT/unified-library-sha256.txt" \
    | tee "$OUT/final-evidence-sha256.txt"
COMPLETE=1
echo "NEXTGEN_PREFETCH_P0C1_DEVICE_PASS case=$CASE npu=$PHYSICAL"
echo "OUTPUT_DIR=$OUT"
