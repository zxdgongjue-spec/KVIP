#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd "$here/../../.." && pwd -P)
main=d7be9215060a81410d6348fac84a30099e5fba34
wide=8b0468a3ba772c1ee2b7827533449f76b15aeea3
mode=timing
dry=false
for arg in "$@"; do
  case "$arg" in
    --trace) mode=trace ;;
    --dry-run) dry=true ;;
    *) echo "Usage: $0 [--trace] [--dry-run]" >&2; exit 2 ;;
  esac
done
arms=(serial main_split native)
if [[ "$mode" == timing ]]; then arms+=(native main_split serial); fi
printf 'MAIN_OPERATOR=%s\nWIDE_REVISION=%s\nMODE=%s\n' "$main" "$wide" "$mode"
printf 'BS32 Q4 H128K R16K W4 miss10 seed43 prefetch1024 rank1024\n'
printf 'ARM=%s\n' "${arms[@]}"
if "$dry"; then exit 0; fi

: "${KVIP_A5_DEVICE:?Set the fixed container-visible A5 device}"
: "${KVIP_WIDE_ROOT:?Set the path of the pinned wide benchmark checkout}"
: "${KVIP_KVAF_ROOT:?Set the built KVAF checkout path}"
: "${KVIP_LIDU_ROOT:?Set the built LIDU operator path for the serial arm}"
[[ "$KVIP_A5_DEVICE" =~ ^[0-9]+$ ]]
test "$(git -C "$KVIP_WIDE_ROOT" rev-parse HEAD)" = "$wide"
test -z "$(git -C "$KVIP_WIDE_ROOT" status --porcelain --untracked-files=no)"
for path in csrc python; do git -C "$repo" diff --exit-code "$main" -- "$path"; done
python=${KVIP_PYTHON:-python3}
timeout_seconds=${KVIP_A5_TRACE_TIMEOUT:-1800}
results=${KVIP_A5_RESULTS:-$repo/tests/results/lifetch}
mkdir -p "$results"
out=$(mktemp -d "$(cd "$results" && pwd -P)/bs32-main-$mode.XXXXXX")
printf 'AB_ROOT=%s\n' "$out"
printf '%s\n' "$(git -C "$repo" rev-parse HEAD)" > "$out/revision.txt"
export PYTHONPATH="$repo/python:$here/support:$KVIP_KVAF_ROOT/build-npu/python${PYTHONPATH:+:$PYTHONPATH}"

if [[ -z ${KVAF_SERVER:-} ]]; then
  port=$("$python" -B -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  export KVAF_SERVER="127.0.0.1:$port"
  cpu_service="$KVIP_KVAF_ROOT/build-cpu/runtime/kvaf_cpu_service"
  test -x "$cpu_service"
  service=("$cpu_service" --listen 127.0.0.1 --port "$port" --memory-page-mode thp)
  if [[ -n ${KVIP_KVAF_UB_DEVICE:-} ]]; then service+=(--ub-device "$KVIP_KVAF_UB_DEVICE"); fi
  if [[ -n ${KVIP_KVAF_CPU_LIST:-} ]]; then service=(taskset -c "$KVIP_KVAF_CPU_LIST" "${service[@]}"); fi
  "${service[@]}" </dev/null >"$out/kvaf_cpu.log" 2>&1 &
  service_pid=$!
  trap 'kill "$service_pid" 2>/dev/null || true; wait "$service_pid" 2>/dev/null || true' EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  for _ in {1..20}; do
    if grep -Fq "LISTEN address=127.0.0.1 port=$port" "$out/kvaf_cpu.log"; then break; fi
    kill -0 "$service_pid"
    sleep 1
  done
  grep -Fq "LISTEN address=127.0.0.1 port=$port" "$out/kvaf_cpu.log"
fi

if [[ "$mode" == trace ]]; then
  msprof=$(command -v msprof)
  help=$("$msprof" --help 2>&1 || true)
  if grep -Eq -- '--msproftx([=[:space:],]|$)' <<<"$help"; then mstx=--msproftx=on; else mstx=--mstx=on; fi
fi

cases=()
for i in "${!arms[@]}"; do
  arm=${arms[$i]}
  leg="$out/$((i+1))-$arm"
  mkdir "$leg"
  if [[ "$arm" == main_split ]]; then
    "$python" -B "$here/support/main_split_ab.py" init "$leg" "$mode" "$KVIP_A5_DEVICE" "$KVIP_KVAF_ROOT" "$KVAF_SERVER"
    command=("$python" -B -u "$here/support/execution.py" "$leg/config.json")
    if [[ "$mode" == trace ]]; then
      command=("$msprof" --output="$leg/msprof" --task-time=l1 --task-block=on --ai-core=on \
               --aic-mode=task-based --aic-metrics=PipeUtilization "$mstx" "${command[@]}")
    fi
    timeout --kill-after=30s "$timeout_seconds" "${command[@]}" 2>&1 | tee "$leg/worker.log"
    cases+=("$leg")
  else
    options=(--batch 32)
    serial_trace=false
    if [[ "$arm" == native ]]; then
      options+=(--fused-only)
      if [[ "$mode" == trace ]]; then options+=(--business-trace); fi
    elif [[ "$mode" == trace ]]; then
      serial_trace=true
    fi
    KVIP_A5_RESULTS="$leg" KVIP_PIPE_A5_ARM="$arm" KVIP_PIPE_A5_SHORT=0 \
      KVIP_PIPE_A5_SERIAL_TRACE="$serial_trace" KVIP_WIDE_Q_RESIDENT=0 KVIP_WIDE_ASYNC_K2=0 \
      bash "$KVIP_WIDE_ROOT/tests/operators/lifetch/run_mr49_msprof_a5.sh" "${options[@]}" 2>&1 | tee "$leg/worker.log"
    trace_root=$(sed -n 's/^TRACE_ROOT=//p' "$leg/worker.log")
    test -d "$trace_root/bs32"
    cases+=("$trace_root/bs32")
  fi
done
"$python" -B "$here/support/main_split_ab.py" compare "$out/summary.json" "$mode" "${cases[@]}"
