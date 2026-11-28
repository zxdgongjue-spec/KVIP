#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run on a single mapped card in the a5-12 kvaf_vllm_ascend container.
set -euo pipefail

runner="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/run_fixed_q4_a5_12.sh"
case "${1:-}" in
  --dry-run)
    bash "$runner" packed-early-q1 --dry-run
    exec bash "$runner" early-q1-msprof --dry-run
    ;;
  --trace-only)
    exec bash "$runner" early-q1-msprof "${2:?Pass the completed performance RESULT_ROOT}"
    ;;
  --perf-only)
    exec bash "$runner" packed-early-q1
    ;;
  "") ;;
  *) printf '%s\n' 'Usage: early_q1_a5_12.sh [--dry-run | --perf-only | --trace-only RESULT_ROOT]' >&2; exit 2 ;;
esac

log=$(mktemp /tmp/kvip-early-q1.XXXXXX)
trap 'command rm -f -- "$log"' EXIT
bash "$runner" packed-early-q1 | tee "$log"
result=$(sed -n 's/^RESULT_ROOT=//p' "$log")
test -s "$result/summary.csv"
bash "$runner" early-q1-msprof "$result"
