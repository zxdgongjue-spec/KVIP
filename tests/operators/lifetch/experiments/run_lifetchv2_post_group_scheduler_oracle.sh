#!/usr/bin/env bash
# CPU-only PostGroup scheduling oracle. No device build or runtime required.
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
POST_GROUPS="${POST_GROUPS:-4}"
BATCH_PER_ROUND="${BATCH_PER_ROUND:-8}"
CQ_DRAIN_TICKS="${CQ_DRAIN_TICKS:-0}"

if [ -z "${OUT:-}" ]; then
  OUT="$(mktemp -d /tmp/lifetchv2-postgroup-oracle.XXXXXX)"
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

echo "SESSION=host16"
echo "TASK=PostGroup Dynamic Scheduling"
echo "MODE=CPU_HOST_ORACLE_ONLY"
echo "ROOT=$ROOT"
echo "HEAD=$(git -C "$ROOT" rev-parse HEAD 2>/dev/null)"
echo "CXX=$CXX"
echo "POST_GROUPS=$POST_GROUPS"
echo "BATCH_PER_ROUND=$BATCH_PER_ROUND"
echo "CQ_DRAIN_TICKS=$CQ_DRAIN_TICKS"
echo "OUT=$OUT"

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror \
  "$ROOT/tests/operators/lifetch/experiments/lifetchv2_post_group_scheduler_oracle.cpp" \
  -o "$OUT/post_group_scheduler_oracle"
COMPILE_RC=$?
if [ "$COMPILE_RC" -ne 0 ]; then
  echo "STOP: POSTGROUP_ORACLE_COMPILE_FAILED rc=$COMPILE_RC" >&2
  exit "$COMPILE_RC"
fi
echo "POSTGROUP_ORACLE_COMPILE=PASS"

ARGS=(--groups "$POST_GROUPS"
      --batch-per-round "$BATCH_PER_ROUND"
      --cq-drain-ticks "$CQ_DRAIN_TICKS")

if [ -n "${INPUT:-}" ]; then
  if [ ! -f "$INPUT" ]; then
    echo "STOP: INPUT_CSV_NOT_FOUND=$INPUT" >&2
    exit 2
  fi
  ARGS+=(--input "$INPUT")
fi

"$OUT/post_group_scheduler_oracle" "${ARGS[@]}"
RUN_RC=$?
if [ "$RUN_RC" -ne 0 ]; then
  echo "STOP: POSTGROUP_ORACLE_RUN_FAILED rc=$RUN_RC" >&2
  exit "$RUN_RC"
fi

echo "POSTGROUP_ORACLE_RUN=PASS"
echo "NOTE: This validates the Host model only; it does not compile or modify the NPU kernel."
