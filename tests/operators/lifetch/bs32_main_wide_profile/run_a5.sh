#!/usr/bin/env bash
# Fixed-card BS32 serial/fused comparison. Run only on the A5 host or its existing container.
set -eo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
root=${KVIP_A5_ROOT:-/home/w00568585/li-aligned-a5}
main="$root/KVIP-main-d7be921-bs32"
wide="$root/KVIP-wide-8b0468a-bs32"
container=${KVIP_A5_CONTAINER:-lifetch-aligned-a5}
main_rev=d7be9215060a81410d6348fac84a30099e5fba34
wide_rev=8b0468a3ba772c1ee2b7827533449f76b15aeea3
origin=https://gitcode.com/CacheOS/KVIP.git

sync_checkout() {
    local repo=$1 ref=$2 rev=$3
    if [[ ! -e $repo ]]; then
        git init -q "$repo"
        git -C "$repo" remote add origin "$origin"
    fi
    test -e "$repo/.git"
    test -z "$(git -C "$repo" status --porcelain)"
    if [[ $(git -C "$repo" rev-parse --verify HEAD 2>/dev/null || true) != "$rev" ]]; then
        git -C "$repo" fetch --depth 1 --no-tags "$origin" "$ref"
        if [[ $(git -C "$repo" rev-parse FETCH_HEAD) != "$rev" ]]; then
            echo "$ref has advanced. Fetching the pinned revision $rev."
            git -C "$repo" fetch --no-tags "$origin" "$rev"
        fi
        test "$(git -C "$repo" rev-parse FETCH_HEAD)" = "$rev"
        git -C "$repo" switch --detach "$rev"
    fi
    git -C "$repo" log -1 --oneline
}

original=
li_mode=
case ${1:-} in
    host)
        test -d "$root"
        test "$(docker inspect -f '{{.State.Running}}' "$container")" = true
        sync_checkout "$main" refs/heads/main "$main_rev"
        sync_checkout "$wide" refs/heads/codex/lifetch-bs32-serial-fused-ab "$wide_rev"
        docker exec "$container" test -r "$here/run_a5.sh"
        docker exec "$container" test -r "$here/report.py"
        docker exec "$container" test -r "$wide/tests/operators/lifetch/run_mr49_msprof_a5.sh"
        printf 'Synced both revisions. Run in the container: bash %q container\n' "$here/run_a5.sh"
        exit 0
        ;;
    plan)
        printf 'main=%s\nwide=%s\n' "$main_rev" "$wide_rev"
        printf 'BS32 Q4 H131072 R16384 heads32 miss10 seed43 requested W4 prefetch1024 rank1024\n'
        printf 'Timing: main_serial wide_fused wide_fused main_serial on one card; trace: one replay per arm\n'
        exit 0
        ;;
    container) ;;
    serial-recapture)
        test "$#" -eq 2
        original=$(cd -- "$2" && pwd -P)
        ;;
    serial-li)
        test "$#" -ge 2 && test "$#" -le 3
        original=$(cd -- "$2" && pwd -P)
        li_mode=${3:-blocks}
        case $li_mode in
            blocks|pipes|instructions) ;;
            *) echo 'Choose blocks, pipes or instructions.' >&2; exit 2 ;;
        esac
        ;;
    *) echo "Usage: bash $0 {host|container|plan|serial-recapture AB_ROOT|serial-li AB_ROOT [blocks|pipes|instructions]}" >&2; exit 2 ;;
esac

test "$(git -C "$main" rev-parse HEAD)" = "$main_rev"
test "$(git -C "$wide" rev-parse HEAD)" = "$wide_rev"
test -z "$(git -C "$main" status --porcelain)"
test -z "$(git -C "$wide" status --porcelain)"
export KVIP_PYTHON=${KVIP_PYTHON:-/usr/local/python3.12.13/bin/python3}
export KVIP_A5_DEVICE=${KVIP_A5_DEVICE:-0}
export KVIP_KVAF_ROOT=${KVIP_KVAF_ROOT:-$root/KVAF-unified-813f1750}
results=${KVIP_A5_RESULTS:-$root/results}
[[ $KVIP_A5_DEVICE =~ ^[0-9]+$ ]]
mkdir -p "$results"
exec 9>"$results/.bs32-main-ab-$container-device$KVIP_A5_DEVICE.lock"
flock -n 9 || { echo 'A BS32 A/B already holds the fixed-card runner lock.' >&2; exit 1; }
if [[ -n $li_mode ]]; then
    out=$(mktemp -d "$original/serial-li-$li_mode.XXXXXX")
elif [[ -n $original ]]; then
    out=$(mktemp -d "$original/serial-recapture.XXXXXX")
else
    out=$(mktemp -d "$results/bs32-main-ab-device$KVIP_A5_DEVICE.XXXXXX")
fi
printf 'AB_ROOT=%s\n' "$out"

cann=$(sed -n 's/^ASCEND_CANN_PACKAGE_PATH:[^=]*=//p' "$KVIP_KVAF_ROOT/build-npu/CMakeCache.txt")
test -n "$cann"
test -r "$cann/set_env.sh"
source "$cann/set_env.sh"
if [[ -n $li_mode ]]; then
    exec "$KVIP_PYTHON" -B "$here/qli_profile.py" "$main" "$original" "$out" "$li_mode" "$cann" "$KVIP_A5_DEVICE"
fi
test -x "$KVIP_KVAF_ROOT/build-cpu/runtime/kvaf_cpu_service"
test -f "$KVIP_KVAF_ROOT/build-npu/python/kvaf/__init__.py"
command -v msprof >/dev/null
export PYTHONPATH="$wide/python${PYTHONPATH:+:$PYTHONPATH}"
timeout --kill-after=5s 60s "$KVIP_PYTHON" -B -u - "$cann" "$KVIP_A5_DEVICE" <<'PY'
import sys
import torch
import torch_npu
from kvip.runtime.device import query_device_resources

cann, ordinal = sys.argv[1:]
device = int(ordinal)
torch.npu.set_device(device)
resources = query_device_resources(cann, device, requested=32)
if (resources['aic'], resources['aiv']) != (32, 64):
    raise SystemExit(f'Expected 32 AIC/64 AIV, got {resources}')
if torch.ones(1, device=f'npu:{device}').item() != 1:
    raise SystemExit('NPU smoke failed')
print(f'NPU_SMOKE_PASS device={device} resources={resources}')
PY

if [[ -n $original ]]; then
    stage="$original/wide-harness"
    "$KVIP_PYTHON" -B "$here/report.py" check-recapture "$original" "$KVIP_KVAF_ROOT" "$cann" "$KVIP_A5_DEVICE"
    export KVIP_LIDU_ROOT="$original/main-lidu"
    export KVIP_PYTHON="$original/lidu-env/bin/python"
else
    stage="$out/wide-harness"
    git clone -q --local --shared "$wide" "$stage"
    "$KVIP_PYTHON" -B "$here/report.py" prepare "$main" "$stage" "$out" "$KVIP_KVAF_ROOT" "$cann"

    # The LIDU script registers its extension via a .pth file. Confine it to this run's venv.
    export KVIP_LIDU_ROOT="$out/main-lidu"
    mkdir "$KVIP_LIDU_ROOT"
    git -C "$main" archive HEAD:csrc/operators/lidu | tar -x -C "$KVIP_LIDU_ROOT"
    "$KVIP_PYTHON" -m venv --without-pip --system-site-packages "$out/lidu-env"
    export KVIP_PYTHON="$out/lidu-env/bin/python"
    NANOVLLM_A5_OPS_PYTHON="$KVIP_PYTHON" NANOVLLM_A5_OPS_BUILD_JOBS=2 \
        bash "$KVIP_LIDU_ROOT/build_lidu_fused_batch_get_prepare_mtp.sh" 2>&1 | tee "$out/lidu-build.log"
fi
test -x "$KVIP_PYTHON"
test -s "$KVIP_LIDU_ROOT/_custom_opp/vendors/customize/op_api/lib/libcust_opapi.so"
export PYTHONPATH="$KVIP_LIDU_ROOT/torch_extension${PYTHONPATH:+:$PYTHONPATH}"

unset KVAF_SERVER KVIP_LIFETCH_WINDOW_Q
export KVIP_PIPE_A5_SHORT=0 KVIP_WIDE_Q_RESIDENT=0 KVIP_WIDE_ASYNC_K2=0
export KVIP_BS32_SERIAL_WORKERS=40
runner="$stage/tests/operators/lifetch/run_mr49_msprof_a5.sh"
run_arm() {
    local id=$1 arm=$2 mode=$3 trace=false trace_root
    local options=(--batch 32 --local-kvaf)
    if [[ $arm == native ]]; then options+=(--fused-only); fi
    if [[ $mode == trace ]]; then
        trace=true
        if [[ $arm == native ]]; then options+=(--business-trace); fi
    fi
    KVIP_A5_RESULTS="$out" KVIP_PIPE_A5_ARM="$arm" KVIP_PIPE_A5_SERIAL_TRACE="$trace" \
        bash "$runner" "${options[@]}" 2>&1 | tee "$out/$id.log"
    trace_root=$(sed -n 's/^TRACE_ROOT=//p' "$out/$id.log")
    test -d "$trace_root/bs32"
    printf '%s\n' "$trace_root/bs32" > "$out/$id.path"
}

if [[ -n $original ]]; then
    run_arm trace-serial serial trace
    exec "$KVIP_PYTHON" -B "$here/report.py" serial "$original" "$out"
fi

run_arm timing-1 serial timing
run_arm timing-2 native timing
run_arm timing-3 native timing
run_arm timing-4 serial timing
"$KVIP_PYTHON" -B "$here/report.py" timing "$out" "$stage"
run_arm trace-serial serial trace
run_arm trace-fused native trace
"$KVIP_PYTHON" -B "$here/report.py" trace "$out" "$stage"
