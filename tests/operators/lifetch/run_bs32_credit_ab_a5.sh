#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run inside the A5 container with one fixed visible device.
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export KVIP_CREDIT_AB_SHORT=0 KVIP_CREDIT_AB_PMU=0
mode=timing
dry=false
for option in "$@"; do
  case "$option" in
    --short) KVIP_CREDIT_AB_SHORT=1 ;;
    --pmu) mode=pmu ;;
    --trace) mode=trace ;;
    --dry-run) dry=true ;;
    *) echo "Usage: $0 [--short] [--pmu | --trace] [--dry-run]" >&2; exit 2 ;;
  esac
done

options=(--batch 32 --fused-only)
arms=(native early early native)
case "$mode" in
  pmu) KVIP_CREDIT_AB_PMU=1; arms=(native early) ;;
  trace) options+=(--business-trace); arms=(native early) ;;
esac
if [[ -z ${KVAF_SERVER:-} ]]; then options+=(--local-kvaf); fi
if "$dry"; then
  for arm in "${arms[@]}"; do
    KVIP_CREDIT_AB_ARM=$arm bash "$here/run_mr49_msprof_a5.sh" "${options[@]}" --dry-run
  done
  exit 0
fi

: "${KVIP_A5_DEVICE:?Set KVIP_A5_DEVICE to a fixed container-visible device}"
root=${KVIP_A5_RESULTS:-$here/../../results/lifetch}
mkdir -p "$root"
out=$(mktemp -d "$(cd "$root" && pwd -P)/bs32-credit-$mode-device${KVIP_A5_DEVICE}.XXXXXX")
echo "AB_ROOT=$out"
cases=()
for i in "${!arms[@]}"; do
  arm=${arms[$i]}
  log="$out/$((i+1))-$arm.log"
  KVIP_A5_RESULTS="$out" KVIP_CREDIT_AB_ARM=$arm \
    bash "$here/run_mr49_msprof_a5.sh" "${options[@]}" 2>&1 | tee "$log"
  trace_root=$(sed -n 's/^TRACE_ROOT=//p' "$log")
  test -n "$trace_root"
  cases+=("$trace_root/bs32")
done
"${KVIP_PYTHON:-python3}" -B "$here/support/credit_ab.py" compare "$out/summary.json" "${cases[@]}"
