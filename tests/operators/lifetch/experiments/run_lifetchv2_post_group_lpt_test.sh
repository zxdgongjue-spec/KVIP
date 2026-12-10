#!/usr/bin/env bash
# CPU-only frozen PostGroup LPT estimator test; no CANN/NPU build.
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
if [ -z "${OUT:-}" ]; then
  OUT="$(mktemp -d /tmp/lifetchv2-postgroup-lpt.XXXXXX)"
  OUT_RC=$?
  if [ "$OUT_RC" -ne 0 ] || [ -z "$OUT" ]; then
    echo "STOP: OUTPUT_DIRECTORY_ALLOCATION_FAILED rc=$OUT_RC" >&2
    exit 2
  fi
else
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
fi

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror \
  -I "$ROOT/csrc/operators/lifetchv2/include" \
  "$SCRIPT_DIR/lifetchv2_post_group_lpt_test.cpp" \
  -o "$OUT/post_group_lpt_test"
COMPILE_RC=$?
if [ "$COMPILE_RC" -ne 0 ]; then
  echo "STOP: POSTGROUP_LPT_TEST_COMPILE_FAILED rc=$COMPILE_RC" >&2
  exit "$COMPILE_RC"
fi
echo "POSTGROUP_LPT_TEST_COMPILE=PASS"

"$OUT/post_group_lpt_test"
RUN_RC=$?
if [ "$RUN_RC" -ne 0 ]; then
  echo "STOP: POSTGROUP_LPT_TEST_FAILED rc=$RUN_RC" >&2
  exit "$RUN_RC"
fi
echo "POSTGROUP_LPT_TEST_RUN=PASS"
