#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run on the A5-12 host. The temporary container runs the existing credit A/B.
set -euo pipefail

usage() {
  printf 'Usage: %s [--select-only]\n' "$0"
}
if (( $# > 1 )); then
  usage >&2
  exit 2
fi
case "${1:-}" in
  ''|--select-only) ;;
  -h|--help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac

# A card can be mapped by another container without a running NPU process.
# Inspect the device declarations before asking Ascend Runtime to map the card.
card=$(python3 - "${KVIP_A5_PHYSICAL_NPU:-}" <<'PYTHON'
import json
import os
import re
import subprocess
import sys
from collections import defaultdict

snapshot = subprocess.check_output(["npu-smi", "info"], text=True,
                                   env={**os.environ, "LC_ALL": "C"})
healthy = set(map(int, re.findall(
    r"^\|\s*(\d+)\s*\|\s*Ascend950(?:DT|PR)\s*\|\s*OK\s*\|",
    snapshot, re.M)))
idle = set(map(int, re.findall(r"No running processes found in NPU\s+(\d+)\b", snapshot)))
cards = healthy & idle
owners = defaultdict(set)
containers = subprocess.check_output(["docker", "ps", "-q"], text=True).split()
if containers:
    records = json.loads(subprocess.check_output(["docker", "inspect", *containers], text=True))
    for record in records:
        name = record["Name"].lstrip("/")
        mapped = set()
        devices = record["HostConfig"].get("Devices") or []
        mounts = record.get("Mounts") or []
        sources = [device["PathOnHost"] for device in devices]
        sources.extend(mount.get("Source", "") for mount in mounts)
        for source in sources:
            match = re.fullmatch(r"/dev/davinci(\d+)", source)
            if match:
                mapped.add(int(match[1]))
            elif source.rstrip("/") == "/dev":
                mapped.update(cards)
        for item in record["Config"].get("Env") or []:
            key, _, value = item.partition("=")
            if key != "ASCEND_VISIBLE_DEVICES":
                continue
            for token in value.split(","):
                token = token.strip()
                if token == "all":
                    mapped.update(cards)
                match = re.fullmatch(r"(\d+)(?:-(\d+))?", token)
                if match:
                    start = int(match[1])
                    end = int(match[2] or match[1])
                    mapped.update(card for card in cards if start <= card <= end)
        for card in mapped & cards:
            owners[card].add(name)

for card in sorted(cards & owners.keys()):
    print(f"物理卡 {card} 仍在运行中容器的映射配置内 ({', '.join(sorted(owners[card]))})",
          file=sys.stderr)
requested = sys.argv[1]
available = cards - owners.keys()
if requested:
    if not requested.isdecimal() or int(requested) not in available:
        raise SystemExit(f"物理卡 {requested} 未通过健康、空闲和容器映射检查")
    available = {int(requested)}
if not available:
    raise SystemExit("没有找到健康、无 NPU 进程且未在运行中容器声明映射的 A5 卡")
print(min(available))
PYTHON
)
printf 'PHYSICAL_CARD=%s\n' "$card"
if [[ ${1:-} == --select-only ]]; then
  exit 0
fi
root=$(cd -- "${KVIP_A5_ROOT:-/home/w00568585/li-aligned-a5}" && pwd -P)
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)
if [[ "$repo" != "$root/"* ]]; then
  printf '请使用共享目录 %s 下的 KVIP checkout，或设置 KVIP_A5_ROOT。\n' "$root" >&2
  exit 1
fi
test -r "$repo/tests/operators/lifetch/run_bs32_credit_ab_a5.sh"
image=${KVIP_A5_IMAGE:-$(docker inspect -f '{{.Image}}' lifetch-aligned-a5)}

mkdir -p "$root/results"
logdir=$(mktemp -d "$root/results/mr52-a5-12-card$card.XXXXXX")
mkdir "$logdir/ascend"
printf 'LOG_ROOT=%s\n' "$logdir"

docker run --rm -i --runtime=ascend --network=host \
  --name "kvip-mr52-card$card-${logdir##*.}" \
  -e "ASCEND_VISIBLE_DEVICES=$card" \
  -e "ASCEND_PROCESS_LOG_PATH=$logdir/ascend" \
  -v "$root:$root" --entrypoint /bin/bash "$image" -s -- "$root" "$repo" <<'SH' 2>&1 | tee "$logdir/console.log"
set -eo pipefail
root=$1
cd "$2"
printf 'ASCEND_VISIBLE_DEVICES=%s ASCEND_RT_VISIBLE_DEVICES=%s\n' \
  "${ASCEND_VISIBLE_DEVICES:-unset}" "${ASCEND_RT_VISIBLE_DEVICES:-unset}"
ls -ld /dev/davinci[0-9]* /dev/ummu /dev/uburma 2>&1 || true

export KVIP_KVAF_ROOT="$root/KVAF-unified-813f1750"
export KVIP_A5_RESULTS="$root/results"
export KVIP_A5_DEVICE=0
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"

py=/usr/local/python3.12.13/bin/python3
[[ -x "$py" ]] || py=python3
export KVIP_PYTHON="$py"
cann=$(sed -n 's/^ASCEND_CANN_PACKAGE_PATH:[^=]*=//p' \
  "$KVIP_KVAF_ROOT/build-npu/CMakeCache.txt")
[[ -n "$cann" && -r "$cann/set_env.sh" ]] || {
  printf '镜像中缺少 KVAF 构建所用 CANN (%s)\n' "$cann" >&2
  exit 1
}
source "$cann/set_env.sh"
unset KVAF_SERVER

"$py" -B -u - "$cann" <<'PY'
import sys
import torch
import torch_npu
from kvip.runtime.device import query_device_resources

count = torch.npu.device_count()
if count != 1:
    raise SystemExit(f"Expected one container-visible NPU, got {count}")
torch.npu.set_device(0)
cores = query_device_resources(sys.argv[1], 0)
print(cores, flush=True)
if cores["aic"] < 32 or cores["aiv"] < 64:
    raise SystemExit("BS32 requires at least 32 AIC / 64 AIV")
value = torch.ones(1, device="npu:0")
torch.npu.synchronize()
print("NPU_SMOKE_PASS", value.item(), flush=True)
PY

runner=tests/operators/lifetch/run_bs32_credit_ab_a5.sh
bash "$runner" --short
bash "$runner" --short --trace
SH
