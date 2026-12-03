#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd "$here/../../.." && pwd -P)
main=d7be9215060a81410d6348fac84a30099e5fba34
wide=8b0468a3ba772c1ee2b7827533449f76b15aeea3
mode=timing
dry=false
grouped=false
overlap=false
pair=""
for arg in "$@"; do
  case "$arg" in
    --trace) mode=trace ;;
    --dry-run) dry=true ;;
    --group16) grouped=true ;;
    --overlap) overlap=true ;;
    --w0-ab|--overlap-ab)
      if [[ -n "$pair" ]]; then echo 'Choose one Group16 pair' >&2; exit 2; fi
      pair=${arg#--}; pair=${pair%-ab} ;;
    *) echo "Usage: $0 [--trace] [--dry-run] [--group16 [--overlap|--w0-ab|--overlap-ab]]" >&2; exit 2 ;;
  esac
done
arms=(serial main_split native)
if "$grouped"; then
  arms=(native group_window group_exact)
  if "$overlap"; then arms+=(group_exact_overlap); fi
elif "$overlap"; then
  echo '--overlap requires the group16 runner' >&2
  exit 2
fi
if [[ -n "$pair" ]]; then
  if ! "$grouped" || "$overlap"; then
    echo 'Pair mode requires --group16 and cannot be combined with --overlap' >&2
    exit 2
  fi
  case "$pair" in
    w0) arms=(group_window group_window_w0) ;;
    overlap) arms=(group_exact group_exact_overlap) ;;
  esac
fi
if [[ "$mode" == timing ]]; then
  for ((i=${#arms[@]}-1; i>=0; i--)); do arms+=("${arms[i]}"); done
fi
printf 'MAIN_OPERATOR=%s\nWIDE_REVISION=%s\nMODE=%s\n' "$main" "$wide" "$mode"
if "$grouped"; then
  printf 'BS32 Q4 H128K R16K miss10 seed43\n'
  printf 'REQUEST_GROUPS=0..15,16..31\nW4_PREFETCH_TOKENS=1024 rank_start=1024\nEXACT_PREFETCH_WINDOWS=0\n'
  if [[ -z "$pair" ]]; then
    printf 'GET_TOPOLOGY native=32x5 grouped=40x2\n'
  else
    printf 'PAIR=%s\nGET_TOPOLOGY grouped=40x2\n' "$pair"
  fi
else
  printf 'BS32 Q4 H128K R16K W4 miss10 seed43 prefetch1024 rank1024\n'
fi
printf 'ARM=%s\n' "${arms[@]}"
if "$dry"; then exit 0; fi

: "${KVIP_A5_DEVICE:?Set the fixed container-visible A5 device}"
: "${KVIP_KVAF_ROOT:?Set the built KVAF checkout path}"
if ! "$grouped"; then
  : "${KVIP_LIDU_ROOT:?Set the built LIDU operator path for the serial arm}"
fi
[[ "$KVIP_A5_DEVICE" =~ ^[0-9]+$ ]]
if [[ -z "$pair" ]]; then
  : "${KVIP_WIDE_ROOT:?Set the path of the pinned wide benchmark checkout}"
  test "$(git -C "$KVIP_WIDE_ROOT" rev-parse HEAD)" = "$wide"
  test -z "$(git -C "$KVIP_WIDE_ROOT" status --porcelain --untracked-files=no)"
  if "$grouped"; then
    git -C "$repo" diff --exit-code "$main" -- csrc python \
      ':(exclude)csrc/operators/lightning_indexer_with_fetch/op_host/launch.cpp'
  else
    for path in csrc python; do git -C "$repo" diff --exit-code "$main" -- "$path"; done
  fi
fi
if [[ -f "$repo/.kvip-source-revision" ]]; then
  revision_file="$repo/.kvip-source-revision"
else
  revision=$(git -C "$repo" rev-parse HEAD)
  revision_file=""
fi
python=${KVIP_PYTHON:-python3}
timeout_seconds=${KVIP_A5_TRACE_TIMEOUT:-1800}
results=${KVIP_A5_RESULTS:-$repo/tests/results/lifetch}
mkdir -p "$results"
label=bs32-main
if "$grouped"; then label=bs32-group16; fi
if [[ -n "$pair" ]]; then label="$label-$pair"; fi
out=$(mktemp -d "$(cd "$results" && pwd -P)/$label-$mode.XXXXXX")
printf 'AB_ROOT=%s\n' "$out"
if [[ -n "$revision_file" ]]; then
  cp "$revision_file" "$out/revision.txt"
else
  printf '%s\n' "$revision" > "$out/revision.txt"
fi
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
  if [[ "$arm" == main_split || "$arm" == group_* ]]; then
    if "$grouped"; then
      "$python" -B "$here/support/group16_ab.py" init "$leg" "$mode" "$arm" \
        "$KVIP_A5_DEVICE" "$KVIP_KVAF_ROOT" "$KVAF_SERVER"
    else
      "$python" -B "$here/support/main_split_ab.py" init "$leg" "$mode" \
        "$KVIP_A5_DEVICE" "$KVIP_KVAF_ROOT" "$KVAF_SERVER"
    fi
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
      KVIP_BS32_EARLY_CREDIT=0 \
      bash "$KVIP_WIDE_ROOT/tests/operators/lifetch/run_mr49_msprof_a5.sh" "${options[@]}" 2>&1 | tee "$leg/worker.log"
    trace_root=$(sed -n 's/^TRACE_ROOT=//p' "$leg/worker.log")
    test -d "$trace_root/bs32"
    cases+=("$trace_root/bs32")
  fi
done
if [[ -n "$pair" ]]; then
  "$python" -B "$here/support/group16_ab.py" compare-pair "$out/summary.json" "$mode" "$pair" "${cases[@]}"
elif "$grouped"; then
  "$python" -B "$here/support/group16_ab.py" compare "$out/summary.json" "$mode" "$overlap" "${cases[@]}"
else
  "$python" -B "$here/support/main_split_ab.py" compare "$out/summary.json" "$mode" "${cases[@]}"
fi
