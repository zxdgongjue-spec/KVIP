#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run inside the A5 container with CANN and an existing or temporary KVAF service.
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)
support="$repo/tests/operators/lifetch/support"
batches=()
selected_batches=
fused_only=false
business_trace=false
dry_run=false
local_kvaf=false
auto_devices=false
jobs=
usage() {
  echo "Usage: $0 [--batch 16|20|32 ...] [--auto] [--jobs N] [--fused-only] [--business-trace] [--local-kvaf] [--dry-run]" >&2
}
while (( $# )); do
  case "$1" in
    --batch)
      case "${2:-}" in
        16|20|32)
          case " $selected_batches " in *" $2 "*) usage; exit 2 ;; esac
          selected_batches+=" $2"
          batches+=("$2"); shift ;;
        *) usage; exit 2 ;;
      esac
      ;;
    --fused-only) fused_only=true ;;
    --business-trace) business_trace=true; fused_only=true ;;
    --local-kvaf) local_kvaf=true ;;
    --auto) auto_devices=true ;;
    --jobs)
      [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || { usage; exit 2; }
      jobs=$2; shift ;;
    --help|-h) usage; exit 0 ;;
    --dry-run) dry_run=true ;;
    *) usage; exit 2 ;;
  esac
  shift
done
if (( ${#batches[@]} == 0 )); then batches=(16 32); fi
if "$business_trace" && [[ " ${batches[*]} " == *" 20 "* ]]; then
  echo 'Business source trace supports BS16 and BS32.' >&2
  exit 2
fi

pipeline_arm=${KVIP_PIPE_A5_ARM:-}
tile_dependency=${KVIP_PIPE_A5_DEPENDENCY:-0}
history=131072
resident=16384
iterations=1
warmup=0
timing_only=false
if [[ -n "$pipeline_arm" ]]; then
  case "$pipeline_arm" in native|q-resident|q-k2) ;; *) usage; exit 2 ;; esac
  if ! "$fused_only" || [[ "${batches[*]}" != 32 ]] || "$auto_devices"; then
    echo 'The QK pipeline experiment requires BS32 fused-only on a fixed device.' >&2
    exit 2
  fi
  if [[ ${KVIP_PIPE_A5_SHORT:-0} == 1 ]]; then
    history=16384
    resident=4096
  fi
  if ! "$business_trace"; then
    timing_only=true
    iterations=4
    warmup=2
  fi
fi
if [[ "$tile_dependency" != 0 ]]; then
  if [[ "$tile_dependency" != 1 || -z "$pipeline_arm" || $history != 131072 ]] || ! "$business_trace"; then
    echo 'Tile dependency tracing requires the fixed BS32/H128K QK business-trace replay.' >&2
    exit 2
  fi
fi

if "$dry_run"; then
  for batch in "${batches[@]}"; do
    printf 'BS%s Q4 H%s R%s miss=10 seed=43 windows=4 prefetch=1024 rank=1024\n' "$batch" "$history" "$resident"
    if [[ -n "$pipeline_arm" ]]; then
      printf '  arm=%s q_resident=%s async_k2=%s timing_only=%s graph_calls=%s warmup=%s\n' \
        "$pipeline_arm" "${KVIP_WIDE_Q_RESIDENT:-}" "${KVIP_WIDE_ASYNC_K2:-}" "$timing_only" "$iterations" "$warmup"
    fi
    if ! "$fused_only"; then printf '  LIFETCH_BS%s_SERIAL_REPLAY\n' "$batch"; fi
    printf '  LIFETCH_BS%s_FUSED_REPLAY\n' "$batch"
    if "$business_trace"; then printf '  bs%s/lifetch_business_trace.json\n' "$batch"; fi
    if [[ "$tile_dependency" == 1 ]]; then printf '  tile_dependencies=4_to_5,6_to_7\n'; fi
    if [[ $batch == 16 ]]; then
      printf '  v9_li_kernel -> v9_li_kernel_1 -> v9_li_kernel_2 -> v9_parallel_terminal\n'
    else
      printf '  v9_li_large_hot -> v9_li_large_threshold_cold -> v9_parallel_terminal_large\n'
    fi
  done
  exit 0
fi

python=${KVIP_PYTHON:-python3}
results=${KVIP_A5_RESULTS:-$repo/tests/results/lifetch}
deadline=${KVIP_A5_TRACE_TIMEOUT:-1800}
if [[ -n "$pipeline_arm" ]]; then
  : "${KVIP_A5_DEVICE:?Set KVIP_A5_DEVICE to a fixed container-visible device}"
fi
if "$auto_devices" || [[ -z ${KVIP_A5_DEVICE:-} ]]; then
  options=(--runner "$repo/tests/operators/lifetch/run_mr49_msprof_a5.sh"
           --results "$results" --jobs "${jobs:-${#batches[@]}}" --timeout "$deadline")
  if "$fused_only"; then options+=(--fused-only); fi
  if "$business_trace"; then options+=(--business-trace); fi
  if "$local_kvaf" || [[ -z ${KVAF_SERVER:-} ]]; then options+=(--local-kvaf); fi
  exec "$python" -B "$support/mr49_msprof_devices.py" "${options[@]}" --batch "${batches[@]}"
fi
device=$KVIP_A5_DEVICE
kvaf=$(cd -- "${KVIP_KVAF_ROOT:-$repo/third_party/KVAF}" && pwd -P)
test -f "$kvaf/build-npu/python/kvaf/__init__.py"
export PYTHONPATH="$repo/python:$support:$kvaf/build-npu/python${PYTHONPATH:+:$PYTHONPATH}"
if ! "$fused_only"; then
  lidu=$(cd -- "${KVIP_LIDU_ROOT:-$repo/csrc/operators/lidu}" && pwd -P)
  test -f "$lidu/_custom_opp/vendors/customize/op_api/lib/libcust_opapi.so"
  export PYTHONPATH="$PYTHONPATH:$lidu/torch_extension"
  export ASCEND_CUSTOM_OPP_PATH="$lidu/_custom_opp/vendors/customize${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
fi

if "$local_kvaf"; then
  cpu_service="$kvaf/build-cpu/runtime/kvaf_cpu_service"
  if [[ ! -x "$cpu_service" ]]; then
    printf 'Missing KVAF CPU service executable %s\n' "$cpu_service" >&2
    exit 2
  fi
else
  : "${KVAF_SERVER:?Set KVAF_SERVER to the running URMA service address or pass --local-kvaf}"
  "$python" -B - "$KVAF_SERVER" <<'PYTHON'
import socket
import sys

address = sys.argv[1]
host, _, port = address.rpartition(':')
try:
    with socket.create_connection((host.strip('[]'), int(port)), timeout=3):
        pass
except (OSError, ValueError) as error:
    raise SystemExit(f'Cannot connect to KVAF at {address} ({error}). '
                     'Set KVAF_SERVER to an active service or use --local-kvaf.')
PYTHON
fi

if ! "$timing_only"; then
  msprof=$(command -v msprof)
  help=$("$msprof" --help 2>&1 || true)
  if [[ "$help" != *--task-block* ]]; then
    echo "CANN msprof must support --task-block for per-core tracks." >&2
    exit 2
  fi
  if grep -Eq -- '--msproftx([=[:space:],]|$)' <<< "$help"; then
    mstx=--msproftx=on
  elif grep -Eq -- '--mstx([=[:space:],]|$)' <<< "$help"; then
    mstx=--mstx=on
  else
    echo "CANN msprof must support MSTX markers." >&2
    exit 2
  fi
fi

cd "$repo"
mkdir -p "$results"
out=$(mktemp -d "$(cd "$results" && pwd -P)/mr49-msprof-device${device}.XXXXXX")
git rev-parse HEAD >"$out/revision.txt"
printf 'TRACE_ROOT=%s\n' "$out"

for batch in "${batches[@]}"; do (
  case_dir="$out/bs$batch"
  mkdir "$case_dir"
  server=${KVAF_SERVER:-}
  if "$local_kvaf"; then
    port=$("$python" -B - <<'PYTHON'
import socket

with socket.socket() as listener:
    listener.bind(('127.0.0.1', 0))
    print(listener.getsockname()[1])
PYTHON
)
    server="127.0.0.1:$port"
    command=("$cpu_service" --listen 127.0.0.1 --port "$port" --memory-page-mode thp)
    if [[ -n "${KVIP_KVAF_UB_DEVICE:-}" ]]; then
      command+=(--ub-device "$KVIP_KVAF_UB_DEVICE")
    fi
    if [[ -n "${KVIP_KVAF_CPU_LIST:-}" ]]; then
      command=(taskset -c "$KVIP_KVAF_CPU_LIST" "${command[@]}")
    fi
    "${command[@]}" </dev/null >"$case_dir/kvaf_cpu.log" 2>&1 &
    service_pid=$!
    trap 'kill "$service_pid" 2>/dev/null || true; wait "$service_pid" 2>/dev/null || true' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    ready=false
    for _ in {1..20}; do
      kill -0 "$service_pid" 2>/dev/null || break
      if grep -Fq "LISTEN address=127.0.0.1 port=$port" "$case_dir/kvaf_cpu.log"; then
        ready=true
        break
      fi
      sleep 1
    done
    if ! "$ready"; then
      printf 'KVAF CPU service did not become ready at %s. See %s\n' "$server" "$case_dir/kvaf_cpu.log" >&2
      tail -20 "$case_dir/kvaf_cpu.log" >&2
      exit 1
    fi
  fi
  "$python" -B - "$case_dir" "$batch" "$device" "$kvaf" "$server" "$fused_only" "$business_trace" \
      "$pipeline_arm" "$history" "$resident" "$iterations" "$warmup" "$timing_only" "$tile_dependency" <<'PY'
import json
from pathlib import Path
import sys

from workloads import configuration

directory, batch, device, kvaf, server, fused_only, business_trace, arm, history, resident, iterations, warmup, timing_only, tile_dependency = sys.argv[1:]
config = configuration([
    'bench', '--input', 'synthetic', '--transport', 'urma', '--device', device,
    '--kvaf-root', kvaf, '--kvaf-server', server, '--output', directory,
    '--batches', batch, '--queries', '4', '--history', history, '--resident', resident,
    '--index-heads', '32', '--miss-percent', '10', '--seed', '43',
    '--intermediate-fetches', '4', '--prefetch-tokens', '1024', '--prefetch-rank-start', '1024',
    '--warmup', warmup, '--iterations', iterations,
])
job = vars(config) | dict(external_msprof=timing_only != 'true', external_msprof_fused_only=fused_only == 'true')
if arm:
    job['qk_pipeline_arm'] = arm
if business_trace == 'true':
    job['business_trace_output'] = str(Path(directory) / 'lifetch_business_trace.json')
if tile_dependency == '1':
    job['qk_tile_dependency'] = True
(Path(directory) / 'config.json').write_text(json.dumps(job, default=str, indent=2) + '\n')
PY
  if "$timing_only"; then
    printf 'TIMING BS%s arm=%s | KVAF %s\n' "$batch" "$pipeline_arm" "$server"
    timeout --kill-after=30s "$deadline" "$python" -B -u "$support/execution.py" "$case_dir/config.json" \
      2>&1 | tee "$case_dir/worker.log"
    "$python" -B "$support/qk_pipeline_ab.py" check "$case_dir"
    exit 0
  fi
  printf 'PROFILE BS%s fused_only=%s | KVAF %s\n' "$batch" "$fused_only" "$server"
  profiler=("$msprof")
  if [[ ${KVIP_A5_TRACE_DISPATCHED:-} != 1 ]]; then
    profiler=(timeout --kill-after=30s "$deadline" "$msprof")
  fi
  if ! "${profiler[@]}" --output="$case_dir/msprof" \
    --task-time=l1 --ai-core=on --aic-mode=task-based --aic-metrics=PipeUtilization \
    --task-block=on "$mstx" "$python" -B -u "$support/execution.py" "$case_dir/config.json" \
    2>&1 | tee "$case_dir/worker.log"; then
    printf 'BS%s profiling command failed. See %s\n' "$batch" "$case_dir/worker.log" >&2
    exit 1
  fi

  "$python" -B - "$case_dir" "$batch" "$fused_only" <<'PY' | tee "$case_dir/timelines.txt"
import json
from pathlib import Path
import re
import sys

directory, batch = Path(sys.argv[1]), sys.argv[2]
case = directory / 'miss10' / f'case-b{batch}'
receipt = directory / 'worker-result.json'
report = case / 'report.json'
if (not receipt.is_file() or json.loads(receipt.read_text())['exit_code'] != 0
        or not report.is_file()):
    raise SystemExit(f'BS{batch} replay worker did not complete. See {directory / "worker.log"}.')
if json.loads(report.read_text())['correctness'] != 'PASS':
    raise SystemExit(f'KV/Index validation failed: {case}')
routes = ('FUSED',) if sys.argv[3] == 'true' else ('SERIAL', 'FUSED')
markers = {f'LIFETCH_BS{batch}_{route}_REPLAY' for route in routes}
fused_kernels = (
    ('v9_li_kernel', 'v9_li_kernel_1', 'v9_li_kernel_2', 'v9_parallel_terminal')
    if batch == '16' else ('v9_li_large_hot', 'v9_li_large_threshold_cold', 'v9_parallel_terminal_large')
)
names = set()
timelines = sorted((directory / 'msprof').rglob('msprof_[0-9]*.json'))
for path in timelines:
    trace = json.loads(path.read_text())
    events = trace['traceEvents'] if isinstance(trace, dict) else trace
    names.update(event.get('name') or '' for event in events if event.get('ph') != 'M')
missing = sorted(markers - names)
kernel_suffix = r'(?:_(?:mix_ai[cv]|ai[cv]|[0-9]+))*'
kernel_names = {name.lower() for name in names}
missing.extend(kernel for kernel in fused_kernels
               if not any(re.fullmatch(re.escape(kernel) + kernel_suffix, name)
                          for name in kernel_names))
if 'SERIAL' in routes:
    normalized = {re.sub(r'[^a-z0-9]', '', name) for name in kernel_names}
    serial_kernels = (
        ('quantlightningindexer',), ('a5lidufusedbatchgetpreparemtp',),
        ('kvafexecutebatchgetaivkernelv3', 'kvafexecutebatchgetaivkernelv2'),
    )
    missing.extend(group[0] for group in serial_kernels
                   if not any(alias in name for name in normalized for alias in group))
if missing:
    raise SystemExit(f'BS{batch} missing replay markers or kernels: {", ".join(missing)}; see {directory}')
for path in timelines:
    print(path)
PY
  if "$business_trace"; then
    test -s "$case_dir/lifetch_business_trace.json"
    printf 'BUSINESS_TRACE=%s\n' "$case_dir/lifetch_business_trace.json"
  fi
); done
printf 'TRACE_COMPLETE=%s\n' "$out"
