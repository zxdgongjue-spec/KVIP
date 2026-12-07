#!/usr/bin/env bash
# R6 A5 experiment: single-pass Prefetch address + slot validation.
# This script intentionally avoids errexit/nounset/pipefail and reports each RC.
set +e
set +u
set +o pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel 2>/dev/null)"
ROOT_RC=$?
if [ "$ROOT_RC" -ne 0 ] || [ -z "$ROOT" ]; then
  echo "STOP: REPOSITORY_ROOT_RESOLUTION_FAILED rc=$ROOT_RC" >&2
  exit 2
fi

EXPECTED_BRANCH="${EXPECTED_BRANCH:-experiment/lifetchv2-prefetch-address-slot-validation-fusion}"
EXPECTED_CODE_COMMIT="${EXPECTED_CODE_COMMIT:-3ab3819b88b4016e2710dd7125cdfe03320a1326}"
ACTUAL_BRANCH="$(git -C "$ROOT" branch --show-current)"
HEAD="$(git -C "$ROOT" rev-parse HEAD)"
echo "ROOT=$ROOT"
echo "BRANCH=$ACTUAL_BRANCH"
echo "HEAD=$HEAD"
if [ "$ACTUAL_BRANCH" != "$EXPECTED_BRANCH" ]; then
  echo "STOP: WRONG_BRANCH expected=$EXPECTED_BRANCH actual=$ACTUAL_BRANCH" >&2
  exit 2
fi
git -C "$ROOT" merge-base --is-ancestor "$EXPECTED_CODE_COMMIT" HEAD
CODE_ANCESTOR_RC=$?
echo "R6_CODE_COMMIT_ANCESTOR_RC=$CODE_ANCESTOR_RC"
if [ "$CODE_ANCESTOR_RC" -ne 0 ]; then
  echo "STOP: R6_CODE_COMMIT_NOT_IN_HEAD" >&2
  exit 2
fi
if [ -n "$(git -C "$ROOT" status --porcelain)" ]; then
  echo "STOP: KVIP_WORKTREE_DIRTY" >&2
  git -C "$ROOT" status --short
  exit 2
fi

CANN_ROOT="${CANN_ROOT:-/usr/local/Ascend/cann-9.2.1}"
SOC_VERSION="${SOC_VERSION:-Ascend950DT_9582}"
PYTHON="${PYTHON:-/usr/local/python3.12.13/bin/python3}"
JOBS="${JOBS:-8}"
KVAF_ROOT="${KVAF_ROOT:-/tmp/KVAF-prefetch-p1-pinned-54b5fd0-20261205}"
KVAF_EXPECTED_REV="${KVAF_EXPECTED_REV:-54b5fd0b4703ed849467f357cfaca9f499236798}"
KVAF_SOURCE_SNAPSHOT="${KVAF_SOURCE_SNAPSHOT:-/tmp/kvaf-prefetch-r5-source-snapshot-20261207}"
KVAF_SNAPSHOT_HEAD_SHA="285260b6ebfacf28d4bad017cc1fecdd9483b9bcfcf7d2fd2e374b06a9fc5e6c"
KVAF_SNAPSHOT_STATUS_SHA="c853b4589217f89db8ef715510939a9cf5f46deffe0cf4861079151ecaeff42c"
KVAF_SNAPSHOT_TRACKED_PATCH_SHA="240b8396613ae0a662fc4e3fb09d9c729e2500bb7bdde4d0baffe7635156034e"
KVAF_SNAPSHOT_STAGED_PATCH_SHA="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
KVAF_SNAPSHOT_DEVICE_HEADER_SHA="91361114a30283d411ba8cdfe78703c45ba3b6563f6de811e197f16f94b3eb7f"
KVAF_SERVER="${KVAF_SERVER:-127.0.0.1:54735}"

sha256_of_file() {
  sha256sum "$1" 2>/dev/null | awk '{print $1}'
}

# KVAF R5 is intentionally a pinned source snapshot with known local adapter
# changes. Validate that exact snapshot instead of requiring a clean worktree.
# This does not modify KVAF and the build below always uses --skip-kvaf-build.
verify_kvaf_source_snapshot() {
  local phase="$1"
  local snapshot_head_sha snapshot_status_sha snapshot_tracked_sha
  local snapshot_staged_sha snapshot_header_sha
  local actual_head actual_status_sha actual_tracked_sha actual_staged_sha
  local actual_header_sha header_path

  header_path="$KVAF_ROOT/access_operator/algorithms/get/direct/urma_aiv/include/kvaf_batch_get_device.h"

  if [ ! -f "$KVAF_SOURCE_SNAPSHOT/HEAD" ] ||
     [ ! -f "$KVAF_SOURCE_SNAPSHOT/status.txt" ] ||
     [ ! -f "$KVAF_SOURCE_SNAPSHOT/tracked.patch" ] ||
     [ ! -f "$KVAF_SOURCE_SNAPSHOT/staged.patch" ] ||
     [ ! -f "$KVAF_SOURCE_SNAPSHOT/kvaf_batch_get_device.h" ]; then
    echo "STOP: KVAF_SOURCE_SNAPSHOT_INCOMPLETE phase=$phase path=$KVAF_SOURCE_SNAPSHOT" >&2
    return 1
  fi

  snapshot_head_sha="$(sha256_of_file "$KVAF_SOURCE_SNAPSHOT/HEAD")"
  snapshot_status_sha="$(sha256_of_file "$KVAF_SOURCE_SNAPSHOT/status.txt")"
  snapshot_tracked_sha="$(sha256_of_file "$KVAF_SOURCE_SNAPSHOT/tracked.patch")"
  snapshot_staged_sha="$(sha256_of_file "$KVAF_SOURCE_SNAPSHOT/staged.patch")"
  snapshot_header_sha="$(sha256_of_file "$KVAF_SOURCE_SNAPSHOT/kvaf_batch_get_device.h")"

  if [ "$snapshot_head_sha" != "$KVAF_SNAPSHOT_HEAD_SHA" ] ||
     [ "$snapshot_status_sha" != "$KVAF_SNAPSHOT_STATUS_SHA" ] ||
     [ "$snapshot_tracked_sha" != "$KVAF_SNAPSHOT_TRACKED_PATCH_SHA" ] ||
     [ "$snapshot_staged_sha" != "$KVAF_SNAPSHOT_STAGED_PATCH_SHA" ] ||
     [ "$snapshot_header_sha" != "$KVAF_SNAPSHOT_DEVICE_HEADER_SHA" ]; then
    echo "STOP: KVAF_SOURCE_SNAPSHOT_FINGERPRINT_INVALID phase=$phase" >&2
    echo "SNAPSHOT_HEAD_SHA=$snapshot_head_sha" >&2
    echo "SNAPSHOT_STATUS_SHA=$snapshot_status_sha" >&2
    echo "SNAPSHOT_TRACKED_PATCH_SHA=$snapshot_tracked_sha" >&2
    echo "SNAPSHOT_STAGED_PATCH_SHA=$snapshot_staged_sha" >&2
    echo "SNAPSHOT_DEVICE_HEADER_SHA=$snapshot_header_sha" >&2
    return 1
  fi

  if [ "$(cat "$KVAF_SOURCE_SNAPSHOT/HEAD")" != "$KVAF_EXPECTED_REV" ]; then
    echo "STOP: KVAF_SNAPSHOT_HEAD_CONTENT_MISMATCH phase=$phase" >&2
    return 1
  fi

  actual_head="$(git -C "$KVAF_ROOT" rev-parse HEAD 2>/dev/null)"
  actual_status_sha="$(git -C "$KVAF_ROOT" status --porcelain 2>/dev/null | sha256sum | awk '{print $1}')"
  actual_tracked_sha="$(git -C "$KVAF_ROOT" diff --binary 2>/dev/null | sha256sum | awk '{print $1}')"
  actual_staged_sha="$(git -C "$KVAF_ROOT" diff --cached --binary 2>/dev/null | sha256sum | awk '{print $1}')"
  actual_header_sha="$(sha256_of_file "$header_path")"

  echo "KVAF_SNAPSHOT_PHASE=$phase"
  echo "KVAF_HEAD=$actual_head"
  echo "KVAF_STATUS_SHA=$actual_status_sha"
  echo "KVAF_TRACKED_PATCH_SHA=$actual_tracked_sha"
  echo "KVAF_STAGED_PATCH_SHA=$actual_staged_sha"
  echo "KVAF_DEVICE_HEADER_SHA=$actual_header_sha"

  if [ "$actual_head" != "$KVAF_EXPECTED_REV" ] ||
     [ "$actual_status_sha" != "$KVAF_SNAPSHOT_STATUS_SHA" ] ||
     [ "$actual_tracked_sha" != "$KVAF_SNAPSHOT_TRACKED_PATCH_SHA" ] ||
     [ "$actual_staged_sha" != "$KVAF_SNAPSHOT_STAGED_PATCH_SHA" ] ||
     [ "$actual_header_sha" != "$KVAF_SNAPSHOT_DEVICE_HEADER_SHA" ]; then
    echo "STOP: KVAF_SOURCE_SNAPSHOT_MISMATCH phase=$phase" >&2
    return 1
  fi

  git -C "$KVAF_ROOT" diff --check
  local diff_check_rc=$?
  echo "KVAF_DIFF_CHECK_RC=$diff_check_rc"
  if [ "$diff_check_rc" -ne 0 ]; then
    echo "STOP: KVAF_DIFF_CHECK_FAILED phase=$phase" >&2
    return 1
  fi

  echo "KVAF_SOURCE_SNAPSHOT_VERIFY_PASS phase=$phase"
  return 0
}

# scripts/build.py calls prepare_dependency() even with --skip-kvaf-build.
# Require its URMA source patches to be already applied so that this R6 run
# cannot mutate the pinned KVAF checkout while preparing the KVIP build.
verify_kvaf_prepare_is_noop() {
  local patch patch_rc
  for patch in \
    "$ROOT/scripts/patches/kvaf-main-fused-device.patch" \
    "$ROOT/scripts/patches/kvaf-prepared-get-lease.patch"
  do
    if [ ! -f "$patch" ]; then
      echo "STOP: KVAF_PREPARE_PATCH_MISSING=$patch" >&2
      return 1
    fi
    git -C "$KVAF_ROOT" apply --reverse --check "$patch"
    patch_rc=$?
    echo "KVAF_PATCH_ALREADY_APPLIED=$patch RC=$patch_rc"
    if [ "$patch_rc" -ne 0 ]; then
      echo "STOP: KVAF_PREPARE_WOULD_MUTATE_SOURCE patch=$patch" >&2
      return 1
    fi
  done
  echo "KVAF_PREPARE_NOOP_PASS"
  return 0
}

DEVICE="${DEVICE:-4}"
FLA="${FLA:-/usr/local/python3.12.13/lib/python3.12/site-packages/fla_npu/opp/vendors/fla_npu_transformer}"
OUT_ROOT="${OUT_ROOT:-$(mktemp -d /tmp/lifetchv2-prefetch-reserve-fusion-r6.XXXXXX)}"
OUT_RC=$?
if [ "$OUT_RC" -ne 0 ] || [ -z "$OUT_ROOT" ]; then
  echo "STOP: OUTPUT_ROOT_ALLOCATION_FAILED rc=$OUT_RC" >&2
  exit 2
fi
if [ -e "$OUT_ROOT/run1" ] || [ -e "$OUT_ROOT/run2" ] || [ -e "$OUT_ROOT/run3" ]; then
  echo "STOP: R6_OUTPUT_ALREADY_EXISTS=$OUT_ROOT" >&2
  exit 2
fi

echo "CANN_ROOT=$CANN_ROOT"
echo "PYTHON=$PYTHON"
echo "KVAF_ROOT=$KVAF_ROOT"
echo "KVAF_SERVER=$KVAF_SERVER"
echo "DEVICE=$DEVICE"
echo "JOBS=$JOBS"
echo "OUT_ROOT=$OUT_ROOT"

if [ ! -x "$PYTHON" ]; then
  echo "STOP: PYTHON_NOT_EXECUTABLE=$PYTHON" >&2
  exit 3
fi
if [ ! -f "$CANN_ROOT/set_env.sh" ]; then
  echo "STOP: CANN_ENV_SCRIPT_MISSING=$CANN_ROOT/set_env.sh" >&2
  exit 3
fi
if [ ! -d "$KVAF_ROOT/.git" ] && [ ! -f "$KVAF_ROOT/.git" ]; then
  echo "STOP: KVAF_GIT_ROOT_MISSING=$KVAF_ROOT" >&2
  exit 3
fi

KVAF_HEAD_BEFORE="$(git -C "$KVAF_ROOT" rev-parse HEAD 2>/dev/null)"
echo "KVAF_HEAD_BEFORE=$KVAF_HEAD_BEFORE"
if [ "$KVAF_HEAD_BEFORE" != "$KVAF_EXPECTED_REV" ]; then
  echo "STOP: KVAF_REVISION_MISMATCH" >&2
  exit 4
fi
echo "KVAF_SOURCE_SNAPSHOT=$KVAF_SOURCE_SNAPSHOT"
verify_kvaf_source_snapshot "pre-build"
KVAF_SOURCE_PRE_RC=$?
echo "KVAF_SOURCE_PRE_RC=$KVAF_SOURCE_PRE_RC"
if [ "$KVAF_SOURCE_PRE_RC" -ne 0 ]; then
  exit 4
fi
verify_kvaf_prepare_is_noop
KVAF_PREPARE_NOOP_RC=$?
echo "KVAF_PREPARE_NOOP_RC=$KVAF_PREPARE_NOOP_RC"
if [ "$KVAF_PREPARE_NOOP_RC" -ne 0 ]; then
  exit 4
fi

source "$CANN_ROOT/set_env.sh"
CANN_RC=$?
echo "CANN_ENV_RC=$CANN_RC"
if [ "$CANN_RC" -ne 0 ] || [ -z "${ASCEND_HOME_PATH:-}" ] || [ ! -d "$ASCEND_HOME_PATH" ]; then
  echo "STOP: CANN_ENV_INVALID" >&2
  exit 5
fi

echo
echo "===== 1. HOST AND SOURCE CONTRACTS ====="
bash "$ROOT/tests/operators/lifetch/experiments/run_prefetch_host_contract.sh"
HOST_RC=$?
echo "HOST_CONTRACT_RC=$HOST_RC"

"$PYTHON" "$ROOT/tests/operators/lifetch/experiments/nextgen_prefetch_reserve_fusion_contract_test.py" "$ROOT"
FUSION_CONTRACT_RC=$?
echo "FUSION_SOURCE_CONTRACT_RC=$FUSION_CONTRACT_RC"

"$PYTHON" -m py_compile \
  "$ROOT/tests/operators/lifetch/experiments/nextgen_prefetch_reserve_fusion_contract_test.py" \
  "$ROOT/tests/operators/lifetch/support/workloads.py" \
  "$ROOT/tests/operators/lifetch/support/v2_bench.py"
PYTHON_RC=$?
echo "PYTHON_SYNTAX_RC=$PYTHON_RC"

if [ "$HOST_RC" -ne 0 ] || [ "$FUSION_CONTRACT_RC" -ne 0 ] || [ "$PYTHON_RC" -ne 0 ]; then
  echo "STOP: HOST_OR_SOURCE_GATE_FAILED"
  exit 6
fi

echo
echo "===== 2. KVIP-ONLY BUILD; KVAF BUILD DISABLED ====="
export PATH="$(dirname "$PYTHON"):$PATH"
export ASCEND_CUSTOM_OPP_PATH="$FLA:$FLA/op_api/lib"
PYTHON="$PYTHON" "$PYTHON" "$ROOT/scripts/build.py" \
  --kvaf-root "$KVAF_ROOT" \
  --skip-kvaf-build \
  --transport urma \
  --cann "$CANN_ROOT" \
  --soc "$SOC_VERSION" \
  --jobs "$JOBS"
BUILD_RC=$?
echo "KVIP_BUILD_RC=$BUILD_RC"
if [ "$BUILD_RC" -ne 0 ]; then
  echo "STOP: KVIP_BUILD_FAILED"
  exit 7
fi

echo
echo "===== 3. BUILD ARTIFACTS ====="
OPP_DIR="$ROOT/csrc/operators/lidu/_custom_opp/vendors"
OPP_FILES="$(find "$OPP_DIR" -type f -path '*/op_api/lib/libcust_opapi.so' -print 2>/dev/null)"
OPP_RC=$?
printf '%s\n' "$OPP_FILES"
OPP_COUNT="$(printf '%s\n' "$OPP_FILES" | sed '/^$/d' | wc -l)"
echo "RUNTIME_OPP_COUNT=$OPP_COUNT"
if [ "$OPP_RC" -ne 0 ] || [ "$OPP_COUNT" -ne 1 ]; then
  echo "STOP: RUNTIME_OPP_ARTIFACT_COUNT_INVALID"
  exit 8
fi
printf '%s\n' "$OPP_FILES" | while IFS= read -r F; do
  [ -n "$F" ] && sha256sum "$F"
done

BRIDGE_FILES="$(find "$ROOT/build/lifetch" -type f -name 'liblifetchv2_bridge.so' -print 2>/dev/null)"
BRIDGE_RC=$?
printf '%s\n' "$BRIDGE_FILES"
if [ "$BRIDGE_RC" -ne 0 ] || [ -z "$BRIDGE_FILES" ]; then
  echo "STOP: LIFETCHV2_BRIDGE_NOT_FOUND"
  exit 9
fi
printf '%s\n' "$BRIDGE_FILES" | while IFS= read -r F; do
  [ -n "$F" ] && sha256sum "$F"
done

echo
echo "===== 4. THREE SAME-GEOMETRY R6 DEVICE RUNS ====="
DIAG_FAIL=0
for REP in 1 2 3; do
  OUT="$OUT_ROOT/run$REP"
  CONSOLE="$OUT_ROOT/run$REP.console.log"

  if [ -e "$OUT" ] || [ -e "$CONSOLE" ]; then
    echo "STOP: OUTPUT_ALREADY_EXISTS=$OUT"
    DIAG_FAIL=1
    continue
  fi

  echo "--- R6 REP=$REP OUT=$OUT ---"
  cd "$ROOT"
  PYTHONUNBUFFERED=1 "$PYTHON" \
    tests/operators/lifetch/test_lifetch.py diagnose \
    --operator lifetchv2 \
    --transport urma \
    --input synthetic \
    --kvaf-root "$KVAF_ROOT" \
    --kvaf-server "$KVAF_SERVER" \
    --device "$DEVICE" \
    --batches 1 \
    --batch-per-round 8 \
    --post-aiv-count 8 \
    --queries 4 \
    --index-heads 32 \
    --history 131072 \
    --resident 16384 \
    --miss-percent 100 \
    --prefetch-tokens 128 \
    --prefetch-rank-start 1024 \
    --warmup 1 \
    --iterations 3 \
    --level 1 \
    --output "$OUT" \
    --timeout-seconds 900 \
    > "$CONSOLE" 2>&1
  DIAG_RC=$?
  echo "R6_REP=$REP DIAG_RC=$DIAG_RC"
  tail -n 70 "$CONSOLE"
  if [ "$DIAG_RC" -ne 0 ]; then
    DIAG_FAIL=1
  fi
done

echo
echo "===== 5. PREFETCH TIMING AND FULL RUNTIME PROVENANCE ====="
"$PYTHON" - "$OUT_ROOT" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
for path in sorted(root.rglob("v2_timeline.json")):
    print("TIMELINE", path)
    try:
        data = json.loads(path.read_text())
    except Exception as exc:
        print("TIMELINE_READ_ERROR", repr(exc))
        continue
    for row in data.get("prefetch_timing", []):
        keys = (
            "candidates", "admitted", "completed",
            "candidate_build_ticks", "address_reserve_ticks",
            "address_slot_validation_ticks", "slot_publish_ticks",
            "slot_flush_ticks", "wqe_build_submit_ticks",
        )
        print({key: row.get(key) for key in keys})

for path in sorted(root.rglob("worker.log")):
    print("WORKER_LOG", path)
    lines = path.read_text(errors="replace").splitlines()
    for line in lines:
        if any(key in line for key in (
            "RUNTIME_PROVENANCE", "LOADED_RUNTIME_MAPS",
            "KVIP_RUNTIME_PATH_SANITIZE", "liblifetchv2_bridge.so",
            "Running LIFetchV2",
        )):
            print(line)
PY

echo
echo "===== 6. REPORT CORRECTNESS SUMMARY ====="
grep -R -nE '"candidates"|"admitted"|"completed"|"scan_limited"|unique misses|correctness PASS' \
  "$OUT_ROOT" --include='report.json' --include='summary.log' 2>/dev/null

echo
echo "===== 7. KVAF IMMUTABILITY CHECK ====="
KVAF_HEAD_AFTER="$(git -C "$KVAF_ROOT" rev-parse HEAD 2>/dev/null)"
echo "KVAF_HEAD_AFTER=$KVAF_HEAD_AFTER"
verify_kvaf_source_snapshot "post-run"
KVAF_SOURCE_POST_RC=$?
echo "KVAF_SOURCE_POST_RC=$KVAF_SOURCE_POST_RC"
if [ "$KVAF_HEAD_AFTER" != "$KVAF_EXPECTED_REV" ] ||
   [ "$KVAF_SOURCE_POST_RC" -ne 0 ]; then
  echo "ERROR: KVAF_SOURCE_STATE_CHANGED"
  DIAG_FAIL=1
fi

echo
echo "===== 8. R6 RESULT ====="
if [ "$DIAG_FAIL" -eq 0 ]; then
  echo "R6_DIAGNOSTIC_RUNS_COMPLETED"
  exit 0
else
  echo "R6_DIAGNOSTIC_RUNS_FAILED"
  exit 10
fi
