#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run all QK pipeline arms inside one A5 container on a fixed visible device.
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
options=(--batch 32 --fused-only)
trace=false
dry=false
serial_compare=false
export KVIP_PIPE_A5_SHORT=0
for argument in "$@"; do
  case "$argument" in
    --short) KVIP_PIPE_A5_SHORT=1 ;;
    --trace) trace=true ;;
    --serial-compare) serial_compare=true ;;
    --dry-run) dry=true ;;
    --help|-h) echo "Usage: $0 [--short] [--trace] [--serial-compare] [--dry-run]"; exit 0 ;;
    *) echo "Usage: $0 [--short] [--trace] [--serial-compare] [--dry-run]" >&2; exit 2 ;;
  esac
done

mode=timing
arms=(native q-resident q-k2 q-k2 q-resident native)
if "$trace"; then
  mode=trace
  options+=(--business-trace)
  arms=(native q-resident q-k2)
fi
if "$serial_compare"; then
  arms=(serial native q-k2)
  if ! "$trace"; then arms+=(q-k2 native serial); fi
fi
if [[ -z ${KVAF_SERVER:-} ]]; then options+=(--local-kvaf); fi

run_arm() {
  local arm=$1 q=0 k2=0
  local arm_options=("${options[@]}")
  if [[ "$arm" == serial ]]; then
    arm_options=(--batch 32)
    if [[ -z ${KVAF_SERVER:-} ]]; then arm_options+=(--local-kvaf); fi
  fi
  shift
  case "$arm" in
    q-resident) q=1 ;;
    q-k2) q=1; k2=1 ;;
  esac
  KVIP_PIPE_A5_ARM="$arm" KVIP_PIPE_A5_SERIAL_TRACE="$trace" KVIP_WIDE_Q_RESIDENT="$q" KVIP_WIDE_ASYNC_K2="$k2" \
    bash "$here/run_mr49_msprof_a5.sh" "${arm_options[@]}" "$@"
}

if "$dry"; then
  for arm in "${arms[@]}"; do run_arm "$arm" --dry-run; done
  exit 0
fi

: "${KVIP_A5_DEVICE:?Set KVIP_A5_DEVICE to a fixed container-visible device}"
[[ "$KVIP_A5_DEVICE" =~ ^[0-9]+$ ]] || { echo 'KVIP_A5_DEVICE must be a numeric ordinal.' >&2; exit 2; }
results=${KVIP_A5_RESULTS:-$here/../../results/lifetch}
mkdir -p "$results"
out=$(mktemp -d "$(cd "$results" && pwd -P)/bs32-qk-$mode-device$KVIP_A5_DEVICE.XXXXXX")
echo "AB_ROOT=$out"
compare_cases=()
for i in "${!arms[@]}"; do
  arm=${arms[$i]}
  log="$out/$((i+1))-$arm.log"
  KVIP_A5_RESULTS="$out" run_arm "$arm" 2>&1 | tee "$log"
  trace_root=$(sed -n 's/^TRACE_ROOT=//p' "$log")
  if [[ -z "$trace_root" || ! -d "$trace_root/bs32" ]]; then
    printf 'Missing BS32 result directory for %s. See %s\n' "$arm" "$log" >&2
    exit 1
  fi
  compare_cases+=("$trace_root/bs32")
done
"${KVIP_PYTHON:-python3}" -B "$here/support/qk_pipeline_ab.py" compare "$out/summary.json" "${compare_cases[@]}"
