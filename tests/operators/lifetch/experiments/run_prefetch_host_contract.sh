#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
CXX="${CXX:-c++}"
OUT="${OUT:-$(mktemp -d /tmp/lifetchv2-prefetch-host-contract.XXXXXX)}"

if [[ -e "$OUT" ]] && [[ -n "$(find "$OUT" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "STOP: OUTPUT_ALREADY_EXISTS=$OUT" >&2
  exit 2
fi
mkdir -p "$OUT"

echo "ROOT=$ROOT"
echo "CXX=$CXX"
echo "OUT=$OUT"

"$CXX" -std=c++17 -Wall -Wextra -Werror \
  -I "$ROOT/csrc/operators/lifetchv2/include" \
  "$ROOT/tests/operators/lifetch/lifetchv2_prefetch_contract_test.cpp" \
  -o "$OUT/prefetch_contract"

"$CXX" -std=c++17 -Wall -Wextra -Werror \
  -I "$ROOT/csrc/operators/lifetchv2/include" \
  -I "$ROOT/csrc/operators/lifetchv2/op_kernel" \
  "$ROOT/tests/operators/lifetch/lifetchv2_prefetch_queue_ledger_model_test.cpp" \
  -o "$OUT/prefetch_queue_model"

"$CXX" -std=c++17 -Wall -Wextra -Werror \
  -I "$ROOT/csrc/operators/lifetchv2/op_kernel" \
  "$ROOT/tests/operators/lifetch/lifetchv2_queue_ledger_namespace_test.cpp" \
  -o "$OUT/queue_ledger_namespace"

"$CXX" -std=c++17 -Wall -Wextra -Werror \
  -I "$ROOT/csrc/operators/lifetchv2/include" \
  -I "$ROOT/tests/operators/lifetch/support" \
  "$ROOT/tests/operators/lifetch/lifetchv2_prefetch_policy_model_test.cpp" \
  -o "$OUT/prefetch_policy_model"

"$OUT/prefetch_contract"
echo "PREFETCH_ABI_CONTRACT_PASS"

"$OUT/prefetch_queue_model"
echo "PREFETCH_QUEUE_LEDGER_MODEL_PASS"

"$OUT/queue_ledger_namespace"
echo "PREFETCH_QUEUE_LEDGER_NAMESPACE_PASS"

"$OUT/prefetch_policy_model"
echo "PREFETCH_POLICY_MODEL_PASS"

echo "PREFETCH_P0_P2_HOST_CONTRACT_ALL_PASS"
