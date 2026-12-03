#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
before_rev=fcfd921f38b0dda2c8a59cf6b2e0ce06bed2f917
after_rev=4cf47e95d8df6d9e62a4fc96c8e50fe4fe6a2618
if (( $# > 1 )) || [[ $# == 1 && $1 != --dry-run ]]; then
  echo "Usage: $0 [--dry-run]" >&2
  exit 2
fi
printf 'BEFORE=%s\nAFTER=%s\nBS32 Q4 H128K R16K heads32 miss10 seed43 round4 post_aiv16\n' "$before_rev" "$after_rev"
if [[ ${1:-} == --dry-run ]]; then exit 0; fi

: "${KVIP_MR55_ROOT:?Set the shared checkout pinned to 4cf47e9}"
: "${KVIP_A5_DEVICE:?Set the fixed container-visible A5 device}"
: "${KVIP_KVAF_ROOT:?Set the built KVAF checkout}"
: "${KVIP_LIDU_ROOT:?Set the built native LIDU operator directory csrc/operators/lidu}"
[[ $KVIP_A5_DEVICE =~ ^[0-9]+$ ]]
python=${KVIP_PYTHON:-python3}
deadline=${KVIP_A5_TRACE_TIMEOUT:-900}
ticks=${KVIP_A5_TRACE_TICKS_PER_US:-1000}
after=$(cd -- "$KVIP_MR55_ROOT" && pwd -P)
before=$(cd -- "${KVIP_MR55_BEFORE_ROOT:-${after}-before}" && pwd -P)
kvaf=$(cd -- "$KVIP_KVAF_ROOT" && pwd -P)
lidu=$(cd -- "$KVIP_LIDU_ROOT" && pwd -P)
check_source() {
  if [[ $(git -C "$1" rev-parse HEAD) != "$2" ]] ||
     [[ -n $(git -C "$1" status --porcelain --untracked-files=no) ]]; then
    printf 'Expected clean checkout at %s: %s\n' "$2" "$1" >&2
    exit 2
  fi
  "$python" -B "$here/support/mr55_capture.py" "$1"
}
check_source "$before" "$before_rev"
check_source "$after" "$after_rev"
if [[ ! -f "$kvaf/build-npu/python/kvaf/__init__.py" ||
      ! -f "$lidu/_custom_opp/vendors/customize/op_api/lib/libcust_opapi.so" ]] ||
   ! compgen -G "$lidu/torch_extension/nanovllm_dsa_lidu_fused_batch_get_prepare_mtp/_C*.so" >/dev/null; then
  echo 'A built KVAF NPU package, LIDU custom OPP and LIDU torch extension are required' >&2
  exit 2
fi
export ASCEND_CUSTOM_OPP_PATH="$lidu/_custom_opp/vendors/customize${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export PYTHONPATH="$kvaf/build-npu/python:$lidu/torch_extension${PYTHONPATH:+:$PYTHONPATH}"

msprof=$(command -v msprof)
help=$("$msprof" --help 2>&1 || true)
if [[ $help == *--msproftx* ]]; then mstx=--msproftx=on; else mstx=--mstx=on; fi
results=${KVIP_A5_RESULTS:-$here/../../results/lifetch}
mkdir -p "$results"
out=$(mktemp -d "$(cd "$results" && pwd -P)/mr55-bs32-trace.XXXXXX")
printf 'AB_ROOT=%s\n' "$out"

if [[ -z ${KVAF_SERVER:-} ]]; then
  port=$("$python" -B -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  KVAF_SERVER="127.0.0.1:$port"
  service=("$kvaf/build-cpu/runtime/kvaf_cpu_service" --listen 127.0.0.1 --port "$port" --memory-page-mode thp)
  test -x "${service[0]}"
  if [[ -n ${KVIP_KVAF_UB_DEVICE:-} ]]; then service+=(--ub-device "$KVIP_KVAF_UB_DEVICE"); fi
  if [[ -n ${KVIP_KVAF_CPU_LIST:-} ]]; then service=(taskset -c "$KVIP_KVAF_CPU_LIST" "${service[@]}"); fi
  service_log="$out/kvaf_cpu.log"
  "${service[@]}" </dev/null >"$service_log" 2>&1 &
  service_pid=$!
  trap 'kill "$service_pid" 2>/dev/null || true; wait "$service_pid" 2>/dev/null || true' EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  ready="LISTEN address=127.0.0.1 port=$port"
  for ((i=0; i<20; i++)); do
    if ! kill -0 "$service_pid" 2>/dev/null; then
      status=0
      wait "$service_pid" || status=$?
      printf 'KVAF service exited before readiness (exit %s): %s\n' "$status" "$service_log" >&2
      tail -n 40 "$service_log" >&2
      exit "$((status == 0 ? 1 : status))"
    fi
    if grep -Fq "$ready" "$service_log"; then break; fi
    sleep 1
  done
  if ! grep -Fq "$ready" "$service_log"; then
    printf 'Timed out waiting for KVAF service %s: %s\n' "$KVAF_SERVER" "$service_log" >&2
    tail -n 40 "$service_log" >&2
    exit 1
  fi
  printf 'KVAF_READY=%s\n' "$KVAF_SERVER"
fi

capture() {
  local arm=$1 checkout=$2 rev=$3 leg
  leg="$out/$arm"
  mkdir "$leg"
  printf '%s\n' "$rev" >"$leg/revision.txt"
  printf 'PROFILE %s device=%s\n' "$arm" "$KVIP_A5_DEVICE"
  timeout --kill-after=30s "$deadline" "$msprof" --output="$leg/msprof" \
    --task-time=l1 --task-block=on --ai-core=on --aic-mode=task-based \
    --aic-metrics=PipeUtilization "$mstx" \
    "$python" -B -u "$here/support/mr55_capture.py" "$checkout" "$leg" \
    --device "$KVIP_A5_DEVICE" --kvaf-root "$kvaf" --kvaf-server "$KVAF_SERVER" \
    --timeout "$deadline" 2>&1 | tee "$leg/worker.log"
  test -s "$leg/miss10/case-b32/report.json"
  test -s "$leg/miss10/case-b32/v2_timeline.json"
}

capture before "$before" "$before_rev"
capture after "$after" "$after_rev"
"$python" -B "$here/support/mr55_business_trace.py" "$out" --ticks-per-us "$ticks"
