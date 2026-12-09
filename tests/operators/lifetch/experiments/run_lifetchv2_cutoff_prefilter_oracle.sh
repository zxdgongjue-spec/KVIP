#!/usr/bin/env bash
# CPU-only Cutoff Prefilter exact-index contract test.
# Deliberately avoid errexit/nounset/pipefail; report each stage explicitly.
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

CXX="${CXX:-c++}"
OUT="${OUT:-$(mktemp -d /tmp/lifetchv2-cutoff-prefilter-oracle.XXXXXX)}"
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

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror \
  "$ROOT/tests/operators/lifetch/experiments/lifetchv2_cutoff_prefilter_oracle.cpp" \
  -o "$OUT/cutoff_prefilter_oracle"
COMPILE_RC=$?
if [ "$COMPILE_RC" -ne 0 ]; then
  echo "STOP: CUTOFF_PREFILTER_ORACLE_COMPILE_FAILED rc=$COMPILE_RC" >&2
  exit "$COMPILE_RC"
fi

echo "CUTOFF_PREFILTER_ORACLE_COMPILE_PASS"

"$OUT/cutoff_prefilter_oracle"
RUN_RC=$?
if [ "$RUN_RC" -ne 0 ]; then
  echo "STOP: CUTOFF_PREFILTER_ORACLE_FAILED rc=$RUN_RC" >&2
  exit "$RUN_RC"
fi

echo "CUTOFF_PREFILTER_ORACLE_ALL_PASS"
