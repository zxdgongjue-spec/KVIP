#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run inside the A5 container with one fixed visible device.
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export KVIP_CREDIT_AB_SHORT=0 KVIP_CREDIT_AB_PMU=0
mode=timing
experiment=credit
dry=false
for option in "$@"; do
  case "$option" in
    --short) KVIP_CREDIT_AB_SHORT=1 ;;
    --pmu) mode=pmu ;;
    --trace) mode=trace ;;
    --rotate-w2) [[ "$experiment" == credit ]] || exit 2; experiment=rotate-w2 ;;
    --window-sweep) [[ "$experiment" == credit ]] || exit 2; experiment=windows ;;
    --dry-run) dry=true ;;
    *) echo "Usage: $0 [--rotate-w2 | --window-sweep] [--short] [--pmu | --trace] [--dry-run]" >&2; exit 2 ;;
  esac
done

options=(--batch 32 --fused-only)
case "$mode" in
  pmu) KVIP_CREDIT_AB_PMU=1 ;;
  trace) options+=(--business-trace) ;;
esac
compare=compare
if [[ "$experiment" == windows ]]; then
  if [[ "$mode" == trace ]]; then
    echo 'Use timing or --pmu with --window-sweep.' >&2
    exit 2
  fi
  legs=(native:3 native:4 native:8)
  compare=compare-windows
else
  candidate=early
  if [[ "$experiment" == rotate-w2 ]]; then candidate=rotate_w2; fi
  legs=(native:4 "$candidate:4")
  if [[ "$mode" == timing ]]; then legs+=("$candidate:4" native:4); fi
fi
if [[ -z ${KVAF_SERVER:-} ]]; then options+=(--local-kvaf); fi
if "$dry"; then
  for leg in "${legs[@]}"; do
    KVIP_CREDIT_AB_ARM=${leg%:*} KVIP_CREDIT_AB_WINDOWS=${leg#*:} \
      bash "$here/run_mr49_msprof_a5.sh" "${options[@]}" --dry-run
  done
  exit 0
fi

: "${KVIP_A5_DEVICE:?Set KVIP_A5_DEVICE to a fixed container-visible device}"
root=${KVIP_A5_RESULTS:-$here/../../results/lifetch}
mkdir -p "$root"
out=$(mktemp -d "$(cd "$root" && pwd -P)/bs32-$experiment-$mode-device${KVIP_A5_DEVICE}.XXXXXX")
echo "AB_ROOT=$out"
cases=()
for i in "${!legs[@]}"; do
  leg=${legs[$i]}
  arm=${leg%:*}
  windows=${leg#*:}
  log="$out/$((i+1))-$arm-w$windows.log"
  KVIP_A5_RESULTS="$out" KVIP_CREDIT_AB_ARM=$arm KVIP_CREDIT_AB_WINDOWS=$windows \
    bash "$here/run_mr49_msprof_a5.sh" "${options[@]}" 2>&1 | tee "$log"
  trace_root=$(sed -n 's/^TRACE_ROOT=//p' "$log")
  test -n "$trace_root"
  cases+=("$trace_root/bs32")
done
"${KVIP_PYTHON:-python3}" -B "$here/support/credit_ab.py" "$compare" "$out/summary.json" "${cases[@]}"
