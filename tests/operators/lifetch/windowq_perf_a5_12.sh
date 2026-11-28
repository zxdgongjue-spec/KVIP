#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run inside kvaf_vllm_ascend with the experiment checkout already synced.
set -euo pipefail

usage() { echo 'Usage: windowq_perf_a5_12.sh [--quick] [--dry-run]'; }
quick=false
dry=()
for option in "$@"; do
  case "$option" in
    --quick) quick=true ;;
    --dry-run) dry=(--dry-run) ;;
    --help|-h) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done

export KVIP_A5_ROOT=${KVIP_A5_ROOT:-/home/w00568585/li-aligned-a5}
export KVIP_KVAF_ROOT=${KVIP_KVAF_ROOT:-"$KVIP_A5_ROOT/KVAF-unified-813f1750"}
export KVIP_LIDU_ROOT=${KVIP_LIDU_ROOT:-"$KVIP_A5_ROOT/KVIP-mr28/csrc/operators/lidu"}
export KVIP_PYTHON=${KVIP_PYTHON:-/usr/local/python3.12.13/bin/python3}
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
git -C "$repo" diff --quiet HEAD --
runner="$repo/tests/operators/lifetch/run_fixed_q4_a5_12.sh"

small=(--batch 1 --batch 2 --batch 4 --batch 8 --batch 16)
large=(--batch 20 --batch 24 --batch 28 --batch 32)
if "$quick"; then
  small=(--batch 8 --batch 16)
  large=(--batch 20 --batch 32)
fi
if (( ${#dry[@]} )); then
  bash "$runner" packed-q1-switch "${dry[@]}" "${small[@]}" --with-bs16-q2 --with-small-reassign
  bash "$runner" packed-large-q-policy "${dry[@]}" "${large[@]}" --q-policy q2 q4
  exit
fi

: "${KVIP_A5_PHYSICAL_NPU:?Set KVIP_A5_PHYSICAL_NPU to an idle physical card}"
results=${KVIP_A5_RESULTS:-"$KVIP_A5_ROOT/results"}
mkdir -p "$results"
logs=$(mktemp -d "$results/windowq-perf-card${KVIP_A5_PHYSICAL_NPU}.XXXXXX")
printf 'PERF_LOG_ROOT=%s\n' "$logs"
bash "$runner" packed-q1-switch "${small[@]}" --with-bs16-q2 --with-small-reassign | tee "$logs/small.log"
bash "$runner" packed-large-q-policy "${large[@]}" --q-policy q2 q4 | tee "$logs/large.log"
small_root=$(sed -n 's/^RESULT_ROOT=//p' "$logs/small.log")
large_root=$(sed -n 's/^RESULT_ROOT=//p' "$logs/large.log")
test -s "$small_root/summary.csv"
test -s "$large_root/summary.csv"
printf 'SMALL_RESULT_ROOT=%s\nLARGE_RESULT_ROOT=%s\n' "$small_root" "$large_root" | tee "$logs/results.txt"
