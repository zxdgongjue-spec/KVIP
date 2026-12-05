#!/usr/bin/env bash
# A5 gate for the LIFetchV2 PostScoreChunk Prefetch Device Runtime.
# Deliberately avoid errexit/nounset/pipefail; each stage reports its own RC.
set +e
set +u
set +o pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
RC=$?
if [ "$RC" -ne 0 ] || [ -z "$ROOT" ]; then
  echo "STOP: REPOSITORY_ROOT_RESOLUTION_FAILED rc=$RC" >&2
  exit 2
fi

CANN_ROOT="${CANN_ROOT:-/usr/local/Ascend/cann-9.2.1}"
SOC_VERSION="${SOC_VERSION:-Ascend950DT_9582}"
JOBS="${JOBS:-8}"
OUT="${OUT:-$(mktemp -d /tmp/lifetchv2-prefetch-runtime-a5.XXXXXX)}"
RC=$?
if [ "$RC" -ne 0 ] || [ -z "$OUT" ]; then
  echo "STOP: OUTPUT_DIRECTORY_ALLOCATION_FAILED rc=$RC" >&2
  exit 2
fi

if [ -e "$OUT" ]; then
  EXISTING="$(find "$OUT" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)"
  RC=$?
  if [ "$RC" -ne 0 ]; then
    echo "STOP: OUTPUT_DIRECTORY_INSPECTION_FAILED rc=$RC" >&2
    exit 2
  fi
  if [ -n "$EXISTING" ]; then
    echo "STOP: OUTPUT_ALREADY_EXISTS=$OUT" >&2
    exit 2
  fi
else
  mkdir -p "$OUT"
  RC=$?
  if [ "$RC" -ne 0 ]; then
    echo "STOP: OUTPUT_DIRECTORY_CREATE_FAILED rc=$RC" >&2
    exit 2
  fi
fi

echo "ROOT=$ROOT"
echo "CANN_ROOT=$CANN_ROOT"
echo "SOC_VERSION=$SOC_VERSION"
echo "JOBS=$JOBS"
echo "OUT=$OUT"

if [ ! -f "$CANN_ROOT/set_env.sh" ]; then
  echo "STOP: CANN_ENV_SCRIPT_MISSING=$CANN_ROOT/set_env.sh" >&2
  exit 3
fi

source "$CANN_ROOT/set_env.sh"
RC=$?
if [ "$RC" -ne 0 ]; then
  echo "STOP: CANN_ENV_SOURCE_FAILED rc=$RC" >&2
  exit "$RC"
fi

if [ -z "${ASCEND_HOME_PATH:-}" ] || [ ! -d "$ASCEND_HOME_PATH" ]; then
  echo "STOP: ASCEND_HOME_PATH_INVALID value=${ASCEND_HOME_PATH:-UNSET}" >&2
  exit 3
fi

bash "$ROOT/tests/operators/lifetch/experiments/run_prefetch_host_contract.sh"
RC=$?
if [ "$RC" -ne 0 ]; then
  echo "STOP: HOST_CONTRACT_GATE_FAILED rc=$RC" >&2
  exit "$RC"
fi
echo "PREFETCH_HOST_CONTRACT_PASS"

python3 -m py_compile \
  "$ROOT/tests/operators/lifetch/support/workloads.py" \
  "$ROOT/tests/operators/lifetch/support/v2_bench.py"
RC=$?
if [ "$RC" -ne 0 ]; then
  echo "STOP: PYTHON_SYNTAX_GATE_FAILED rc=$RC" >&2
  exit "$RC"
fi
echo "PREFETCH_BENCH_PYTHON_SYNTAX_PASS"

BUILD_DIR="$OUT/build"
cmake -S "$ROOT/csrc/operators/lifetchv2" -B "$BUILD_DIR" \
  -DASCEND_CANN_PACKAGE_PATH="$CANN_ROOT" \
  -DSOC_VERSION="$SOC_VERSION" \
  -DRUN_MODE=npu \
  -DCMAKE_BUILD_TYPE=Release
RC=$?
if [ "$RC" -ne 0 ]; then
  echo "STOP: CMAKE_CONFIGURE_FAILED rc=$RC" >&2
  exit "$RC"
fi

# lifetchv2_bridge links lifetchv2 and therefore builds it as a dependency.
# Requesting both targets explicitly made the AscendC preprocess target run twice;
# its in-place AIC/AIV merge outputs are not safe to feed through that merge again.
cmake --build "$BUILD_DIR" --target lifetchv2_bridge --parallel "$JOBS"
RC=$?
if [ "$RC" -ne 0 ]; then
  echo "STOP: LIFETCHV2_PREFETCH_DEVICE_OR_BRIDGE_BUILD_FAILED rc=$RC" >&2
  exit "$RC"
fi

BRIDGE="$(find "$BUILD_DIR" -type f -name 'liblifetchv2_bridge.so' -print -quit 2>/dev/null)"
RC=$?
if [ "$RC" -ne 0 ] || [ -z "$BRIDGE" ]; then
  echo "STOP: LIFETCHV2_BRIDGE_LIBRARY_NOT_FOUND rc=$RC" >&2
  exit 5
fi

nm -D "$BRIDGE" | grep -q 'lifetch_v2_prefetch_launch'
RC=$?
if [ "$RC" -ne 0 ]; then
  echo "STOP: PREFETCH_LAUNCH_SYMBOL_MISSING library=$BRIDGE" >&2
  exit 6
fi

echo "LIFETCHV2_PREFETCH_DEVICE_BUILD_PASS"
echo "LIFETCHV2_PREFETCH_BRIDGE_SYMBOL_PASS"
echo "PREFETCH_RUNTIME_A5_COMPILE_GATE_PASS"
echo "BUILD_DIR=$BUILD_DIR"
echo "BRIDGE=$BRIDGE"
