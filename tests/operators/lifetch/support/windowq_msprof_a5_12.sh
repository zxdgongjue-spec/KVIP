#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run in kvaf_vllm_ascend with the matching packed performance results.
set -eo pipefail

cases=('16 native' '16 q1' '16 q2' '32 native' '32 q2' '32 q4')
early_q1=false
if [[ "${!#}" == --early-q1 ]]; then
  early_q1=true
  set -- "${@:1:$#-1}"
fi
if [[ "${!#}" == --with-small-reassign ]]; then
  cases+=('4 q1' '4 reassign' '8 q1' '8 reassign')
  set -- "${@:1:$#-1}"
fi
if [[ "${1:-}" == --dry-run ]]; then
  if "$early_q1"; then
    printf '%s\n' 'BS1 W0 and BS2 selected W1/W2 | baseline Q1 + independent Service Q1 | 4 checked msprof replays'
    exit 0
  fi
  for cell in "${cases[@]}"; do
    read -r batch route <<< "$cell"
    printf 'BS%s %-6s | one checked graph replay | msprof --task-time=l1 --ai-core=on --task-block=on\n' "$batch" "$route"
  done
  exit 0
fi
if { "$early_q1" && (( $# != 7 )); } || { ! "$early_q1" && (( $# != 8 )); }; then
  echo 'Use run_fixed_q4_a5_12.sh windowq-msprof SMALL_RESULT_ROOT LARGE_RESULT_ROOT' >&2
  exit 2
fi
repo=$1
card=$2
device=$3
kvaf=$4
py=$5
results=$6
small=$7
large=${8:-$small}
support="$repo/tests/operators/lifetch/support"
worker="$support/windowq_msprof_worker.py"
revision=$(git -C "$repo" rev-parse HEAD)
host=$("$py" -B -c 'import os; print(os.uname().nodename)')
for result in "$small" "$large"; do
  test "$(cat "$result/native.txt")" = "$revision"
  test "$(cat "$result/physical_npu.txt")" = "$card"
  test "$(cat "$result/host.txt")" = "$host"
done
if "$early_q1"; then
  epoch=$("$py" -B - "$small/packed_summary.json" <<'PY'
import json
from pathlib import Path
import sys

data = json.loads(Path(sys.argv[1]).read_text())
cells = {row["batch"]: row["selected_early_window"] for row in data["cells"]}
if not data["complete"] or cells.get(1) != 0 or cells.get(2) not in (1, 2):
    raise SystemExit("Expected checked BS1/BS2 early-Q1 performance results")
print(cells[2])
PY
)
  cases=('1 q1 0' '1 early_q1 0' "2 q1 $epoch" "2 early_q1 $epoch")
fi
export PYTHONPATH="$repo/python:$support:$PYTHONPATH"

profiler=$(command -v msprof)
# Some versions print help with a nonzero status. Check the supported switch.
help=$("$profiler" --help 2>&1 || true)
if [[ "$help" != *--task-block* ]]; then
  echo 'This msprof does not advertise --task-block; check the A5 CANN toolkit.' >&2
  exit 2
fi
mstx=()
if grep -Eq -- '--msproftx([=[:space:],]|$)' <<< "$help"; then
  mstx=(--msproftx=on)
elif grep -Eq -- '--mstx([=[:space:],]|$)' <<< "$help"; then
  mstx=(--mstx=on)
fi
out=$(mktemp -d "$results/windowq-msprof-card${card}.XXXXXX")
printf 'TRACE_ROOT=%s\n' "$out"

for cell in "${cases[@]}"; do
  read -r batch route target <<< "$cell"
  target_option=()
  if [[ -n "$target" ]]; then target_option=(--target-epoch "$target"); fi
  result=$small
  if (( batch > 16 )); then result=$large; fi
  oracle="$result/synthetic/bs$batch/cohort0/oracle/serial"
  trace_dir="$out/bs$batch/$route"
  mkdir -p "$trace_dir"
  read -r cpus adapter < <("$py" -B - "$oracle" <<'PY'
from pathlib import Path
import sys

from fixed_q4_a5_12 import cpu_affinity
from large_batch_placement import placement

node, adapter = placement(Path(sys.argv[1]) / "thp.json")
actual_node, cpus = cpu_affinity(int(node))
if str(actual_node) != node:
    raise SystemExit("Unable to use the serial oracle's NUMA node")
print(cpus, adapter)
PY
  )
  port=$("$py" -B -c 'from fixed_q4_a5_12 import free_tcp_port; print(free_tcp_port())')
  echo "PROFILE BS$batch $route"
  (
    taskset -c "$cpus" "$kvaf/build-cpu/runtime/kvaf_cpu_service" \
      --listen 127.0.0.1 --port "$port" --memory-page-mode thp --ub-device "$adapter" \
      </dev/null >"$trace_dir/cpu.log" 2>&1 &
    cpu_pid=$!
    trap 'kill "$cpu_pid" 2>/dev/null || true; wait "$cpu_pid" 2>/dev/null || true' EXIT
    ready=false
    for _ in {1..20}; do
      if grep -Fq "LISTEN address=127.0.0.1 port=$port" "$trace_dir/cpu.log"; then
        ready=true
        break
      fi
      kill -0 "$cpu_pid" 2>/dev/null || break
      sleep 1
    done
    if ! "$ready"; then tail -30 "$trace_dir/cpu.log" >&2; exit 1; fi

    timeout "${KVIP_WINDOWQ_TRACE_TIMEOUT:-1800}" "$profiler" --output="$trace_dir/msprof" \
      --task-time=l1 --ai-core=on --aic-mode=task-based --aic-metrics=PipeUtilization \
      --task-block=on "${mstx[@]}" "$py" -B "$worker" \
      --repo "$repo" --revision "$revision" --device "$device" --physical-npu "$card" --batch "$batch" --route "$route" \
      "${target_option[@]}" \
      --fixture "$result/fixture" --oracle "$oracle" --kvaf-root "$kvaf" --kvaf-server "127.0.0.1:$port" \
      --output "$trace_dir/checked" 2>&1 | tee "$trace_dir/worker.log"
    grep -q 'WINDOWQ_TRACE_PASS' "$trace_dir/worker.log"
    find "$trace_dir/msprof" -type f -name 'msprof_[0-9]*.json' -print | sort | tee "$trace_dir/timelines.txt"
    test -s "$trace_dir/timelines.txt"
  )
done
if "$early_q1"; then
  "$py" -B "$support/early_q1_trace_report.py" "$out"
fi
