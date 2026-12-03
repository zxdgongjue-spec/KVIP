#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run on the A5 host. Reuse the running container and its NPU mapping.
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: run_bs32_qk_pipeline_host.sh [--sync-only | --skip-sync] [--short] [--trace | --dependency] [--dry-run]
  --sync-only  Update the shared checkout on the host.
  --skip-sync  Run the existing shared checkout without Git network access.
  --short      Pass the short A5 fixture option to the container runner.
  --trace      Collect business traces instead of the default timing comparison.
  --dependency Run uninstrumented timing plus separate BS32/H128K dependencies on one fixed card.
  --dry-run    Print the host plan without contacting Git, Docker, or the NPU.
Environment: KVIP_A5_ROOT, KVIP_A5_REPO, KVIP_A5_REVISION, KVIP_A5_CONTAINER,
             KVIP_A5_DEVICE (container-visible ordinal), KVIP_A5_RESULTS,
             KVIP_KVAF_ROOT, KVIP_PYTHON, KVAF_SERVER.
USAGE
}

mode=sync-and-run
dry=false
short=false
trace=false
dependency=false
for flag in "$@"; do
  case "$flag" in
    --sync-only|--skip-sync)
      [[ "$mode" == sync-and-run ]] || { usage >&2; exit 2; }
      mode=${flag#--}
      ;;
    --short) short=true ;;
    --trace) trace=true ;;
    --dependency) dependency=true ;;
    --dry-run) dry=true ;;
    --help|-h) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done
if [[ "$mode" == sync-only ]] && { "$short" || "$trace" || "$dependency"; }; then
  printf '%s\n' 'Use --short, --trace or --dependency with an execution mode.' >&2
  exit 2
fi
if "$dependency" && { "$trace" || "$short"; }; then
  printf '%s\n' 'Use --dependency with the full-length fixture and without --trace.' >&2
  exit 2
fi

origin=https://gitcode.com/CacheOS/KVIP.git
branch=codex/lifetch-bs32-async-k2-a5
root=${KVIP_A5_ROOT:-/home/w00568585/li-aligned-a5}
repo=${KVIP_A5_REPO:-$root/KVIP-bs32-async-k2}
container=${KVIP_A5_CONTAINER:-lifetch-aligned-a5}
device=${KVIP_A5_DEVICE:-0}
kvaf=${KVIP_KVAF_ROOT:-$root/KVAF-unified-813f1750}
results=${KVIP_A5_RESULTS:-$root/results}
revision=${KVIP_A5_REVISION:-}
python=${KVIP_PYTHON:-/usr/local/python3.12.13/bin/python3}
runner=tests/operators/lifetch/run_bs32_qk_pipeline_a5.sh

[[ "$device" =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'Set KVIP_A5_DEVICE to a container-visible device ordinal.' >&2; exit 2; }
[[ -z "$revision" || "$revision" =~ ^[0-9a-f]{40}$ ]] || { echo 'KVIP_A5_REVISION must be a full Git commit SHA.' >&2; exit 2; }
for path in "$root" "$repo" "$kvaf" "$results"; do
  [[ "$path" == /* ]] || { printf 'Expected an absolute host/container path: %s\n' "$path" >&2; exit 2; }
done

printf 'MODE=%s\nORIGIN=%s\nBRANCH=%s\nREPO=%s\n' "$mode" "$origin" "$branch" "$repo"
printf 'CONTAINER=%s\nLOGICAL_NPU=%s\nRESULTS=%s\n' "$container" "$device" "$results"
printf 'REQUESTED_REVISION=%s\nSHORT=%s\nTRACE=%s\n' "${revision:-branch tip for sync}" "$short" "$trace"
printf 'DEPENDENCY=%s\n' "$dependency"
if "$dry"; then
  printf 'CONTAINER_RUNNER=%s/%s\n' "$repo" "$runner"
  exit 0
fi

if [[ ! -d "$root" ]]; then
  printf 'Shared root does not exist: %s\n' "$root" >&2
  exit 1
fi
if [[ "$mode" != sync-only ]]; then
  if [[ $(docker inspect --format '{{.State.Running}}' -- "$container") != true ]]; then
    printf 'Expected a running Docker container: %s\n' "$container" >&2
    exit 1
  fi
  if ! docker exec "$container" test -r "$kvaf/build-npu/CMakeCache.txt"; then
    printf 'The container cannot read %s/build-npu/CMakeCache.txt. Check its shared mount and KVAF build.\n' "$kvaf" >&2
    exit 1
  fi
fi

# New checkouts fetch to an empty repository first, so a revision mismatch
# cannot switch the worktree or leave a checked-out branch at the wrong tip.
if [[ "$mode" != skip-sync && ! -e "$repo/.git" ]]; then
  if [[ -e "$repo" ]]; then
    printf 'Path already exists without its own Git metadata: %s\n' "$repo" >&2
    exit 1
  fi
  git init --quiet "$repo"
  git -C "$repo" remote add origin "$origin"
fi
if [[ ! -e "$repo/.git" ]]; then
  printf 'Shared checkout is missing: %s\n' "$repo" >&2
  exit 1
fi
if [[ -n $(git -C "$repo" status --porcelain --untracked-files=normal) ]]; then
  printf 'Shared checkout has local changes: %s\n' "$repo" >&2
  exit 1
fi

if [[ "$mode" != skip-sync ]]; then
  git -C "$repo" fetch --no-tags "$origin" "refs/heads/$branch"
  fetched=$(git -C "$repo" rev-parse --verify FETCH_HEAD)
  if [[ -n "$revision" && "$fetched" != "$revision" ]]; then
    printf 'Fetched %s but expected %s. Shared worktree retained.\n' "$fetched" "$revision" >&2
    exit 1
  fi
  git -C "$repo" switch --detach "$fetched"
fi
head=$(git -C "$repo" rev-parse --verify HEAD)
if [[ -n "$revision" && "$head" != "$revision" ]]; then
  printf 'Shared checkout HEAD is %s, expected %s.\n' "$head" "$revision" >&2
  exit 1
fi
test -f "$repo/$runner"
printf 'KVIP_HEAD=%s\n' "$head"
[[ "$mode" != sync-only ]] || exit 0

mkdir -p "$results"
log=$(mktemp "$results/bs32-qk-host-device$device.XXXXXX")
printf 'HOST_LOG=%s\n' "$log"
docker exec -i "$container" bash -s -- "$repo" "$head" "$kvaf" "$results" "$device" "$python" \
  "${KVAF_SERVER:-}" "$short" "$trace" "$runner" "$dependency" <<'CONTAINER' 2>&1 | tee "$log"
set -eo pipefail
repo=$1
head=$2
export KVIP_KVAF_ROOT=$3 KVIP_A5_RESULTS=$4 KVIP_A5_DEVICE=$5
python=$6
server=$7
short=$8
trace=$9
runner=${10}
dependency=${11}

if [[ ! -r "$repo/$runner" || $(git -C "$repo" rev-parse --verify HEAD) != "$head" ]]; then
  printf 'Container checkout at %s does not match host HEAD %s. Check the shared mount.\n' "$repo" "$head" >&2
  exit 1
fi
cd "$repo"
export PYTHONPATH="$repo/python${PYTHONPATH:+:$PYTHONPATH}"
if [[ ! -x "$python" ]] && ! command -v "$python" >/dev/null; then
  if [[ "$python" == /usr/local/python3.12.13/bin/python3 ]]; then
    python=python3
  else
    printf 'Requested Python is unavailable in the container: %s\n' "$python" >&2
    exit 1
  fi
fi
export KVIP_PYTHON=$python
if [[ -n "$server" ]]; then export KVAF_SERVER=$server; else unset KVAF_SERVER; fi

cann=$(sed -n 's/^ASCEND_CANN_PACKAGE_PATH:[^=]*=//p' "$KVIP_KVAF_ROOT/build-npu/CMakeCache.txt")
if [[ -z "$cann" || ! -r "$cann/set_env.sh" ]]; then
  printf 'Cannot source the CANN used to build KVAF: %s\n' "${cann:-missing in CMakeCache.txt}" >&2
  exit 1
fi
source "$cann/set_env.sh"
printf 'CANN=%s\nASCEND_VISIBLE_DEVICES=%s\nASCEND_RT_VISIBLE_DEVICES=%s\n' \
  "$cann" "${ASCEND_VISIBLE_DEVICES:-unset}" "${ASCEND_RT_VISIBLE_DEVICES:-unset}"

if ! timeout --kill-after=5s 60s "$KVIP_PYTHON" -B -u - "$cann" "$KVIP_A5_DEVICE" <<'PYTHON'
import sys

import torch
import torch_npu  # Registers the NPU backend and initializes its ACL integration.

from kvip.runtime.device import query_device_resources

cann, ordinal = sys.argv[1:]
device = int(ordinal)
count = torch.npu.device_count()
print(f"NPU_VISIBLE={count} LOGICAL_NPU={device}", flush=True)
if not 0 <= device < count:
    raise SystemExit(f"Container-visible device {device} is outside the range 0..{count - 1}")

torch.npu.set_device(device)
resources = query_device_resources(cann, device, requested=32)
print(f"NPU_AIC={resources['aic']} NPU_AIV={resources['aiv']}", flush=True)
value = torch.ones(1, device=f"npu:{device}")
torch.npu.synchronize()
if value.item() != 1:
    raise SystemExit("NPU computation returned an unexpected value")
print("NPU_SMOKE_PASS", flush=True)
PYTHON
then
  echo 'NPU preflight failed. See the ACL/torch error above. The benchmark was not started.' >&2
  exit 1
fi

options=()
if "$short"; then options+=(--short); fi
if "$trace"; then options+=(--trace); fi
if "$dependency"; then options+=(--dependency); fi
exec bash "$runner" "${options[@]}"
CONTAINER
