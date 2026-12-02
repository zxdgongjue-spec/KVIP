#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run inside the A5 container on one fixed device. Prefer a separate trace run.
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export KVIP_W1_AB_FULL=0
mode=timing
dry=false
while (($#)); do
  case "$1" in
    --full) export KVIP_W1_AB_FULL=1 ;;
    --trace) mode=trace ;;
    --dry-run) dry=true ;;
    *) echo "Usage: $0 [--full] [--trace] [--dry-run]" >&2; exit 2 ;;
  esac
  shift
done
options=(--batch 32 --fused-only)
arms=(baseline prefill prefill baseline)
if [[ "$mode" == trace ]]; then
  options+=(--business-trace)
  arms=(baseline prefill)
fi
# Reuse the same external server when supplied, otherwise use the checked
# per-arm temporary server from the existing msprof runner.
if [[ -z ${KVAF_SERVER:-} ]]; then
  options+=(--local-kvaf)
fi
if "$dry"; then
  for arm in "${arms[@]}"; do
    KVIP_W1_AB_ARM=$arm bash "$here/run_mr49_msprof_a5.sh" "${options[@]}" --dry-run
  done
  exit 0
fi

: "${KVIP_A5_DEVICE:?Set KVIP_A5_DEVICE to a fixed container-visible device}"
root=${KVIP_A5_RESULTS:-$here/../../results/lifetch}
mkdir -p "$root"
out=$(mktemp -d "$root/w1-l1-ab-device${KVIP_A5_DEVICE}.XXXXXX")
echo "AB_ROOT=$out"
cases=()
for i in "${!arms[@]}"; do
  arm=${arms[$i]}
  log="$out/$((i+1))-$arm.log"
  KVIP_W1_AB_ARM=$arm bash "$here/run_mr49_msprof_a5.sh" "${options[@]}" 2>&1 | tee "$log"
  trace_root=$(sed -n 's/^TRACE_ROOT=//p' "$log")
  test -n "$trace_root"
  cases+=("$trace_root/bs32")
done
"${KVIP_PYTHON:-python3}" -B "$here/support/w1_l1_ab.py" compare "$out/summary.json" "${cases[@]}"
