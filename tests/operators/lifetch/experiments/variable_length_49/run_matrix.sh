#!/usr/bin/env bash
set +e
set +u
set +o pipefail

MODE=${1:-smoke}
if [ "$MODE" != "smoke" ] && [ "$MODE" != "full" ]; then
    echo "USAGE: $0 [smoke|full]"
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MANIFEST="$SCRIPT_DIR/dataset.csv"

MAIN_WT=${MAIN_WT:-/tmp/lifetchv2-off-baseline-20261208/main}
NEXTGEN_WT=${NEXTGEN_WT:-/tmp/lifetchv2-off-baseline-20261208/main-nextgen}
KVAF_ROOT=${KVAF_ROOT:-/tmp/KVAF-prefetch-p1-pinned-54b5fd0-20261205}
PY=${PY:-/usr/local/python3.12.13/bin/python3}
CANN=${CANN:-/usr/local/Ascend/cann-9.2.1}
DEVICE=${DEVICE:-4}
SERVER=${SERVER:-127.0.0.1:54735}
RESIDENT=16384
BATCH_PER_ROUND=9
POST_AIV=16
EXPECTED_MAIN=4f2624d87b174312e00cb8306eb0a09da1f9ddeb
EXPECTED_NEXTGEN=b95ba431f88dc2128ae4e95800a2a317e5ab23c9
EXPECTED_KVAF=54b5fd0b4703ed849467f357cfaca9f499236798
OUT_BASE=${OUT_BASE:-/tmp/lifetchv2-variable-49-20261208-$MODE}

check_worktree() {
    NAME=$1
    WT=$2
    BASE_SHA=$3
    ALLOW_HARNESS_PATCH=$4

    if [ ! -d "$WT" ]; then
        echo "STOP: MISSING_WORKTREE=$WT"
        return 2
    fi

    HEAD=$(git -C "$WT" rev-parse HEAD 2>/dev/null)
    MERGE_BASE=$(git -C "$WT" merge-base "$BASE_SHA" HEAD 2>/dev/null)
    echo "$NAME HEAD=$HEAD BASE=$BASE_SHA MERGE_BASE=$MERGE_BASE"

    if [ "$MERGE_BASE" != "$BASE_SHA" ]; then
        echo "STOP: BASELINE_ANCESTRY_MISMATCH=$NAME"
        return 3
    fi

    STATUS=$(git -C "$WT" status --porcelain)
    if [ -n "$STATUS" ]; then
        echo "STOP: DIRTY_WORKTREE=$NAME"
        echo "$STATUS"
        return 4
    fi

    BAD=""
    while IFS= read -r F; do
        [ -z "$F" ] && continue
        case "$F" in
            tests/operators/lifetch/experiments/variable_length_49/*)
                ;;
            tests/operators/lifetch/support/v2_bench.py)
                # The shared LIFetchV2 benchmark accepts tuple-valued miss percentages
                # on both baselines; this one-line compatibility change is expected.
                ;;
            tests/operators/lifetch/support/workloads.py)
                # Only MAIN needs the per-request --key-lengths CLI extension.
                if [ "$ALLOW_HARNESS_PATCH" != "yes" ]; then BAD="$BAD $F"; fi
                ;;
            *)
                BAD="$BAD $F"
                ;;
        esac
    done <<EOF
$(git -C "$WT" diff --name-only "$BASE_SHA"..HEAD)
EOF
    if [ -n "$BAD" ]; then
        echo "STOP: UNEXPECTED_DIFFS=$NAME:$BAD"
        return 5
    fi

    if ! grep -q -- '--key-lengths' "$WT/tests/operators/lifetch/support/workloads.py"; then
        echo "STOP: KEY_LENGTHS_CLI_MISSING=$NAME"
        return 6
    fi
    return 0
}

echo "===== 1. VERIFY SOURCE WORKTREES ====="
check_worktree MAIN "$MAIN_WT" "$EXPECTED_MAIN" yes || exit $?
check_worktree NEXTGEN "$NEXTGEN_WT" "$EXPECTED_NEXTGEN" no || exit $?

echo
echo "===== 2. VERIFY KVAF PIN AND ARTIFACTS ====="
ACTUAL_KVAF=$(git -C "$KVAF_ROOT" rev-parse HEAD 2>/dev/null)
echo "KVAF_HEAD=$ACTUAL_KVAF"
if [ "$ACTUAL_KVAF" != "$EXPECTED_KVAF" ]; then
    echo "STOP: KVAF_REVISION_MISMATCH"
    exit 7
fi
for F in \
    "$KVAF_ROOT/build-npu/python/kvaf/__init__.py" \
    "$KVAF_ROOT/build-npu/bin/kvaf_execute_batch_get_kernels.o" \
    "$KVAF_ROOT/build-npu/bin/kvaf_execute_batch_put_kernels.o"
do
    if [ ! -f "$F" ]; then
        echo "STOP: KVAF_ARTIFACT_MISSING=$F"
        exit 8
    fi
done

echo
echo "===== 3. VERIFY MANIFEST AND HOST CLI ====="
"$PY" "$SCRIPT_DIR/validate_manifest.py" || exit $?
"$PY" -m pytest -q "$MAIN_WT/tests/operators/lifetch/experiments/variable_length_49/test_variable_length_manifest.py" || exit $?
"$PY" -m pytest -q "$NEXTGEN_WT/tests/operators/lifetch/experiments/variable_length_49/test_variable_length_manifest.py" || exit $?

echo
echo "===== 4. NPU4 AND KVAF SERVICE PREFLIGHT ====="
(
    unset PYTHONPATH LD_LIBRARY_PATH ASCEND_CUSTOM_OPP_PATH ASCEND_OPP_PATH ASCEND_RT_VISIBLE_DEVICES PYTHONHOME
    export PATH="$(dirname "$PY"):$PATH"
    source "$CANN/set_env.sh" || exit 11
    source "$NEXTGEN_WT/scripts/env.sh" || exit 12
    export PYTHONPATH="$KVAF_ROOT/build-npu/python:$NEXTGEN_WT/python:$NEXTGEN_WT/csrc/operators/lidu/torch_extension:$NEXTGEN_WT/tests/operators/lifetch/support:${PYTHONPATH:-}"
    export KVAF_BATCH_GET_KERNEL="$KVAF_ROOT/build-npu/bin/kvaf_execute_batch_get_kernels.o"
    export KVAF_BATCH_PUT_KERNEL="$KVAF_ROOT/build-npu/bin/kvaf_execute_batch_put_kernels.o"
    export KVAF_SERVER_ADDR="$SERVER"
    export KVAF_TEST_DEVICE="$DEVICE"
    "$PY" - <<'PY'
import os
import socket
import torch
import torch_npu
import kvaf

print("KVAF_MODULE:", kvaf.__file__)
print("NPU_COUNT:", torch.npu.device_count())
device = int(os.environ["KVAF_TEST_DEVICE"])
if torch.npu.device_count() <= device:
    raise RuntimeError(f"NPU{device} unavailable")
torch.npu.set_device(device)
torch.npu.synchronize()
host, port = os.environ["KVAF_SERVER_ADDR"].rsplit(":", 1)
with socket.create_connection((host, int(port)), timeout=5):
    pass
print(f"NPU{device}_PASS")
print("KVAF_CPU_SERVICE_PASS")
PY
) || exit $?

if [ -e "$OUT_BASE" ]; then
    echo "STOP: OUTPUT_ALREADY_EXISTS=$OUT_BASE"
    exit 9
fi
mkdir -p "$OUT_BASE"

get_group_geometry() {
    G=$1
    "$PY" - "$MANIFEST" "$G" <<'PY'
import csv
import sys
from pathlib import Path
path = Path(sys.argv[1])
group = int(sys.argv[2])
with path.open(newline="") as stream:
    rows = [r for r in csv.DictReader(stream) if int(r["group_id"]) == group]
lengths = [int(r["length_tokens"]) for r in rows]
if not lengths:
    raise SystemExit(f"missing group {group}")
history = max(16384, max(lengths))
print(len(lengths), history, ",".join(map(str, lengths)))
PY
}

run_one() {
    NAME=$1
    WT=$2
    G=$3
    MISSES=$4
    BATCH=$5
    HISTORY=$6
    LENGTHS=$7

    OUT="$OUT_BASE/$NAME/group$G"
    if [ -e "$OUT" ]; then
        echo "STOP: OUTPUT_ALREADY_EXISTS=$OUT"
        return 10
    fi

    (
        set +e
        set +u
        set +o pipefail

        unset PYTHONPATH LD_LIBRARY_PATH ASCEND_CUSTOM_OPP_PATH ASCEND_OPP_PATH ASCEND_RT_VISIBLE_DEVICES PYTHONHOME
        export PATH="$(dirname "$PY"):$PATH"
        source "$CANN/set_env.sh"
        CANN_RC=$?
        if [ "$CANN_RC" -ne 0 ]; then
            echo "STOP: CANN_ENV_FAILED=$NAME"
            exit 11
        fi

        source "$WT/scripts/env.sh"
        ENV_RC=$?
        if [ "$ENV_RC" -ne 0 ]; then
            echo "STOP: KVIP_ENV_FAILED=$NAME"
            exit 12
        fi

        export PYTHONPATH="$KVAF_ROOT/build-npu/python:$WT/python:$WT/csrc/operators/lidu/torch_extension:$WT/tests/operators/lifetch/support:${PYTHONPATH:-}"
        export KVAF_BATCH_GET_KERNEL="$KVAF_ROOT/build-npu/bin/kvaf_execute_batch_get_kernels.o"
        export KVAF_BATCH_PUT_KERNEL="$KVAF_ROOT/build-npu/bin/kvaf_execute_batch_put_kernels.o"
        if [ -d "$WT/csrc/operators/lidu/_custom_opp/vendors/customize" ]; then
            export ASCEND_CUSTOM_OPP_PATH="$WT/csrc/operators/lidu/_custom_opp/vendors/customize"
        fi

        PREFETCH_ARGS=()
        if [ "$NAME" = "NEXTGEN" ]; then
            PREFETCH_ARGS=(--prefetch-tokens 0 --prefetch-rank-start 1024)
        fi

        echo
        echo "===== RUN $NAME GROUP=$G MISS=$MISSES ====="
        echo "BATCH=$BATCH HISTORY=$HISTORY RESIDENT=$RESIDENT"
        echo "KEY_LENGTHS=$LENGTHS"
        echo "PREFETCH=$([ "$NAME" = "NEXTGEN" ] && echo OFF || echo OFF_BASELINE)"

        "$PY" -u "$WT/tests/operators/lifetch/test_lifetch.py" bench \
            --operator lifetchv2 \
            --transport urma \
            --device "$DEVICE" \
            --kvaf-root "$KVAF_ROOT" \
            --kvaf-server "$SERVER" \
            --input synthetic \
            --miss-percent "$MISSES" \
            --batches "$BATCH" \
            --queries 4 \
            --history "$HISTORY" \
            --resident "$RESIDENT" \
            --index-heads 32 \
            --batch-per-round "$BATCH_PER_ROUND" \
            --post-aiv-count "$POST_AIV" \
            --key-lengths "$LENGTHS" \
            --warmup 4 \
            --iterations 20 \
            --timeout-seconds 900 \
            --output "$OUT" \
            "${PREFETCH_ARGS[@]}"
        RC=$?
        echo "${NAME}_GROUP${G}_RC=$RC"
        exit "$RC"
    )
    return $?
}

if [ "$MODE" = "smoke" ]; then
    SELECTED_GROUPS=(1)
    MISSES=10
else
    SELECTED_GROUPS=(1 2 3 4 5 6)
    MISSES=5,10,20
fi

for G in "${SELECTED_GROUPS[@]}"; do
    GEOMETRY=$(get_group_geometry "$G")
    GEOMETRY_RC=$?
    if [ "$GEOMETRY_RC" -ne 0 ]; then
        echo "STOP: GROUP_GEOMETRY_FAILED=$G"
        exit 13
    fi
    read -r BATCH HISTORY LENGTHS <<< "$GEOMETRY"
    echo
    echo "===== DATASET GROUP $G: BS=$BATCH HISTORY=$HISTORY ====="

    run_one MAIN "$MAIN_WT" "$G" "$MISSES" "$BATCH" "$HISTORY" "$LENGTHS"
    RC=$?
    if [ "$RC" -ne 0 ]; then
        echo "STOP: MAIN_FAILED_GROUP=$G RC=$RC"
        exit "$RC"
    fi

    run_one NEXTGEN "$NEXTGEN_WT" "$G" "$MISSES" "$BATCH" "$HISTORY" "$LENGTHS"
    RC=$?
    if [ "$RC" -ne 0 ]; then
        echo "STOP: NEXTGEN_FAILED_GROUP=$G RC=$RC"
        exit "$RC"
    fi
done

echo
if [ "$MODE" = "smoke" ]; then
    echo "VARIABLE_LENGTH_49_SMOKE_BOTH_BASELINES_PASS"
else
    echo "VARIABLE_LENGTH_49_FULL_CORPUS_PASS"
fi
echo "RESULT_ROOT=$OUT_BASE"
