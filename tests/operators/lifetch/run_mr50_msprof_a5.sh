#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run inside the A5 container with CANN and the existing KVAF service.
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)
support="$repo/tests/operators/lifetch/support"
batches=(20 32)
dry_run=false
if [[ "${1:-}" == --batch && $# -ge 2 && ( "$2" == 20 || "$2" == 32 ) ]]; then
  batches=("$2")
  shift 2
fi
case "${1:-}" in
  --dry-run) dry_run=true; shift ;;
  '') ;;
  *) echo "Usage: $0 [--batch 20|32] [--dry-run]" >&2; exit 2 ;;
esac
if (( $# )); then
  echo "Usage: $0 [--batch 20|32] [--dry-run]" >&2
  exit 2
fi

export KVIP_LIFETCH_EXPERIMENT_FINAL_INFLIGHT="${KVIP_LIFETCH_EXPERIMENT_FINAL_INFLIGHT:-0}"
if "$dry_run"; then
  for batch in "${batches[@]}"; do
    printf 'BS%s Q4 H131072 R16384 miss=10 seed=43 windows=4 prefetch=1024 rank=1024 final_inflight=%s\n' \
      "$batch" "$KVIP_LIFETCH_EXPERIMENT_FINAL_INFLIGHT"
    printf '  LIFETCH_BS%s_SERIAL_REPLAY\n  LIFETCH_BS%s_FUSED_REPLAY\n' "$batch" "$batch"
  done
  exit 0
fi

: "${KVAF_SERVER:?Set KVAF_SERVER to the running URMA service address}"
python=${KVIP_PYTHON:-python3}
device=${KVIP_A5_DEVICE:-0}
kvaf=$(cd -- "${KVIP_KVAF_ROOT:-$repo/third_party/KVAF}" && pwd -P)
lidu=$(cd -- "${KVIP_LIDU_ROOT:-$repo/csrc/operators/lidu}" && pwd -P)
results=${KVIP_A5_RESULTS:-$repo/tests/results/lifetch}
deadline=${KVIP_A5_TRACE_TIMEOUT:-1800}
test -f "$kvaf/build-npu/python/kvaf/__init__.py"
test -f "$lidu/_custom_opp/vendors/customize/op_api/lib/libcust_opapi.so"
export PYTHONPATH="$repo/python:$support:$kvaf/build-npu/python:$lidu/torch_extension${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_CUSTOM_OPP_PATH="$lidu/_custom_opp/vendors/customize${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"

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

cd "$repo"
mkdir -p "$results"
out=$(mktemp -d "$(cd "$results" && pwd -P)/mr50-msprof-device${device}.XXXXXX")
git rev-parse HEAD >"$out/revision.txt"
printf 'TRACE_ROOT=%s\n' "$out"

for batch in "${batches[@]}"; do
  case_dir="$out/bs$batch"
  mkdir "$case_dir"
  "$python" -B - "$case_dir" "$batch" "$device" "$kvaf" "$KVAF_SERVER" <<'PY'
import json
import os
from pathlib import Path
import sys

from workloads import configuration

directory, batch, device, kvaf, server = sys.argv[1:]
config = configuration([
    'bench', '--input', 'synthetic', '--transport', 'urma', '--device', device,
    '--kvaf-root', kvaf, '--kvaf-server', server, '--output', directory,
    '--batches', batch, '--queries', '4', '--history', '131072', '--resident', '16384',
    '--index-heads', '32', '--miss-percent', '10', '--seed', '43',
    '--intermediate-fetches', '4', '--prefetch-tokens', '1024', '--prefetch-rank-start', '1024',
    '--warmup', '0', '--iterations', '1',
])
job = vars(config) | dict(external_msprof=True, final_inflight=os.environ['KVIP_LIFETCH_EXPERIMENT_FINAL_INFLIGHT'])
(Path(directory) / 'config.json').write_text(json.dumps(job, default=str, indent=2) + '\n')
PY
  printf 'PROFILE BS%s serial and fused\n' "$batch"
  timeout "$deadline" "$msprof" --output="$case_dir/msprof" \
    --task-time=l1 --ai-core=on --aic-mode=task-based --aic-metrics=PipeUtilization \
    --task-block=on "$mstx" "$python" -B -u "$support/execution.py" "$case_dir/config.json" \
    2>&1 | tee "$case_dir/worker.log"

  "$python" -B - "$case_dir" "$batch" <<'PY' | tee "$case_dir/timelines.txt"
import json
from pathlib import Path
import re
import sys

directory, batch = Path(sys.argv[1]), sys.argv[2]
case = directory / 'miss10' / f'case-b{batch}'
if json.loads((case / 'report.json').read_text())['correctness'] != 'PASS':
    raise SystemExit(f'KV/Index validation failed: {case}')
markers = {f'LIFETCH_BS{batch}_{route}_REPLAY' for route in ('SERIAL', 'FUSED')}
kernel_groups = [
    ('quantlightningindexer',),
    ('a5lidufusedbatchgetpreparemtp',),
    ('kvafexecutebatchgetaivkernelv3', 'kvafexecutebatchgetaivkernelv2'),
    ('v9lilargehot',),
    ('v9lilargethresholdcold',),
    ('v9parallelterminallarge',),
]
names = set()
timelines = sorted((directory / 'msprof').rglob('msprof_[0-9]*.json'))
for path in timelines:
    trace = json.loads(path.read_text())
    events = trace['traceEvents'] if isinstance(trace, dict) else trace
    names.update(event.get('name') or '' for event in events if event.get('ph') != 'M')
normalized = {re.sub(r'[^a-z0-9]', '', name.lower()) for name in names}
missing = sorted(markers - names)
missing.extend(group[0] for group in kernel_groups
               if not any(alias in name for name in normalized for alias in group))
if missing:
    raise SystemExit(f'BS{batch} missing replay markers or kernels: {", ".join(missing)}; see {directory}')
for path in timelines:
    print(path)
PY
done
printf 'TRACE_COMPLETE=%s\n' "$out"
