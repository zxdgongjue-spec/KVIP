#!/usr/bin/env bash
# Deliberately avoid errexit/nounset/pipefail: report each stage explicitly.
set +e
set +u
set +o pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
ROOT_RC=$?
if [ "$ROOT_RC" -ne 0 ] || [ -z "$ROOT" ]; then
  echo "STOP: REPOSITORY_ROOT_RESOLUTION_FAILED rc=$ROOT_RC" >&2
  exit 2
fi

CXX="${CXX:-c++}"
OUT="${OUT:-$(mktemp -d /tmp/lifetchv2-prefetch-host-contract.XXXXXX)}"
OUT_RC=$?
if [ "$OUT_RC" -ne 0 ] || [ -z "$OUT" ]; then
  echo "STOP: OUTPUT_DIRECTORY_ALLOCATION_FAILED rc=$OUT_RC" >&2
  exit 2
fi

if [ -e "$OUT" ]; then
  EXISTING="$(find "$OUT" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)"
  FIND_RC=$?
  if [ "$FIND_RC" -ne 0 ]; then
    echo "STOP: OUTPUT_DIRECTORY_INSPECTION_FAILED rc=$FIND_RC" >&2
    exit 2
  fi
  if [ -n "$EXISTING" ]; then
    echo "STOP: OUTPUT_ALREADY_EXISTS=$OUT" >&2
    exit 2
  fi
else
  mkdir -p "$OUT"
  MKDIR_RC=$?
  if [ "$MKDIR_RC" -ne 0 ]; then
    echo "STOP: OUTPUT_DIRECTORY_CREATE_FAILED rc=$MKDIR_RC" >&2
    exit 2
  fi
fi

echo "ROOT=$ROOT"
echo "CXX=$CXX"
echo "OUT=$OUT"

"$CXX" -std=c++17 -Wall -Wextra -Werror \
  -I "$ROOT/csrc/operators/lifetchv2/include" \
  "$ROOT/tests/operators/lifetch/lifetchv2_prefetch_contract_test.cpp" \
  -o "$OUT/prefetch_contract"
RC=$?
if [ "$RC" -ne 0 ]; then
  echo "STOP: PREFETCH_ABI_CONTRACT_COMPILE_FAILED rc=$RC" >&2
  exit "$RC"
fi

"$CXX" -std=c++17 -Wall -Wextra -Werror \
  -I "$ROOT/csrc/operators/lifetchv2/include" \
  -I "$ROOT/csrc/operators/lifetchv2/op_kernel" \
  "$ROOT/tests/operators/lifetch/lifetchv2_prefetch_queue_ledger_model_test.cpp" \
  -o "$OUT/prefetch_queue_model"
RC=$?
if [ "$RC" -ne 0 ]; then
  echo "STOP: PREFETCH_QUEUE_MODEL_COMPILE_FAILED rc=$RC" >&2
  exit "$RC"
fi

"$CXX" -std=c++17 -Wall -Wextra -Werror \
  -I "$ROOT/csrc/operators/lifetchv2/op_kernel" \
  "$ROOT/tests/operators/lifetch/lifetchv2_queue_ledger_namespace_test.cpp" \
  -o "$OUT/queue_ledger_namespace"
RC=$?
if [ "$RC" -ne 0 ]; then
  echo "STOP: PREFETCH_QUEUE_NAMESPACE_COMPILE_FAILED rc=$RC" >&2
  exit "$RC"
fi

"$CXX" -std=c++17 -Wall -Wextra -Werror \
  -I "$ROOT/csrc/operators/lifetchv2/include" \
  -I "$ROOT/tests/operators/lifetch/support" \
  "$ROOT/tests/operators/lifetch/lifetchv2_prefetch_policy_model_test.cpp" \
  -o "$OUT/prefetch_policy_model"
RC=$?
if [ "$RC" -ne 0 ]; then
  echo "STOP: PREFETCH_POLICY_MODEL_COMPILE_FAILED rc=$RC" >&2
  exit "$RC"
fi

"$CXX" -std=c++17 -Wall -Wextra -Werror \
  -I "$ROOT/csrc/operators/lifetchv2/include" \
  "$ROOT/tests/operators/lifetch/experiments/lifetchv2_weighted_score_planner_oracle.cpp" \
  -o "$OUT/weighted_score_oracle"
RC=$?
if [ "$RC" -ne 0 ]; then
  echo "STOP: WEIGHTED_SCORE_PLANNER_COMPILE_FAILED rc=$RC" >&2
  exit "$RC"
fi

"$OUT/prefetch_contract"
RC=$?
if [ "$RC" -ne 0 ]; then
  echo "STOP: PREFETCH_ABI_CONTRACT_TEST_FAILED rc=$RC" >&2
  exit "$RC"
fi
echo "PREFETCH_ABI_CONTRACT_PASS"

"$OUT/prefetch_queue_model"
RC=$?
if [ "$RC" -ne 0 ]; then
  echo "STOP: PREFETCH_QUEUE_LEDGER_MODEL_TEST_FAILED rc=$RC" >&2
  exit "$RC"
fi
echo "PREFETCH_QUEUE_LEDGER_MODEL_PASS"

"$OUT/queue_ledger_namespace"
RC=$?
if [ "$RC" -ne 0 ]; then
  echo "STOP: PREFETCH_QUEUE_LEDGER_NAMESPACE_TEST_FAILED rc=$RC" >&2
  exit "$RC"
fi
echo "PREFETCH_QUEUE_LEDGER_NAMESPACE_PASS"

"$OUT/prefetch_policy_model"
RC=$?
if [ "$RC" -ne 0 ]; then
  echo "STOP: PREFETCH_POLICY_MODEL_TEST_FAILED rc=$RC" >&2
  exit "$RC"
fi
echo "PREFETCH_POLICY_MODEL_PASS"

"$OUT/weighted_score_oracle"
RC=$?
if [ "$RC" -ne 0 ]; then
  echo "STOP: WEIGHTED_SCORE_PLANNER_TEST_FAILED rc=$RC" >&2
  exit "$RC"
fi
echo "LIFETCHV2_WEIGHTED_SCORE_PLANNER_PASS"

echo "PREFETCH_P0_P3_HOST_CONTRACT_ALL_PASS"
