#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

usage() {
    cat <<'EOF'
Host:      KVIP_MR59_REVISION=<commit> bash run_a5_full.sh --host [stock|w8|both]
Host:      KVIP_MR59_REVISION=<commit> bash run_a5_full.sh --sync-only
Container: KVIP_REPO=/path/to/KVIP bash run_a5_full.sh [stock|w8|both]
EOF
}

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

root=${KVIP_A5_ROOT:-/home/w00568585/li-aligned-a5}
revision=${KVIP_MR59_REVISION:-}
branch=codex/lifetchv2-bs32-w8
origin=https://gitcode.com/CacheOS/KVIP.git
entry=tests/operators/lifetch/test_lifetch.py
runner=tests/operators/lifetch/run_a5_full.sh
mode=${1:-both}

case "$mode" in
    --help|-h) usage; exit 0 ;;
    --host) route=${2:-both}; [[ $# -le 2 ]] || fail 'Usage: --host [stock|w8|both]' ;;
    --sync-only) [[ $# -eq 1 ]] || fail 'Usage: --sync-only' ;;
    *) [[ $# -le 1 ]] || fail 'Usage: [stock|w8|both]' ;;
esac

if [[ $mode == --host || $mode == --sync-only ]]; then
    if [[ $mode == --host ]]; then
        case "$route" in stock|w8|both) ;; *) fail 'Usage: --host [stock|w8|both]' ;; esac
        command -v docker >/dev/null || fail 'Run --host on the A5-20 host, where Docker is available.'
    fi
    command -v git >/dev/null || fail 'Git is required on the host.'
    [[ $revision =~ ^[0-9a-f]{40}$ ]] || fail 'Set KVIP_MR59_REVISION to the full MR59 commit ID.'
    [[ -d $root ]] || fail "Shared root does not exist: $root"
    repo=${KVIP_MR59_REPO:-$root/KVIP-mr59}
    mkdir -p -- "$repo"
    repo=$(cd -- "$repo" && pwd -P)
    if [[ ! -d $repo/.git ]]; then
        [[ -z $(find "$repo" -mindepth 1 -maxdepth 1 -print -quit) ]] ||
            fail "Expected an empty directory or standalone KVIP checkout: $repo"
        git init "$repo"
        git -C "$repo" remote add origin "$origin"
    fi
    [[ $(git -C "$repo" rev-parse --show-toplevel) == "$repo" ]] ||
        fail "KVIP repository root does not match: $repo"
    [[ $(git -C "$repo" config --local --get remote.origin.url) == "$origin" ]] ||
        fail "Unexpected Git origin for $repo"
    [[ -z $(git -C "$repo" status --porcelain) ]] ||
        fail "KVIP checkout has local changes: $repo"

    if [[ $(git -C "$repo" rev-parse --verify HEAD 2>/dev/null || true) != "$revision" ]]; then
        printf 'SYNC %s %s -> %s\n' "$origin" "$branch" "$repo"
        git -C "$repo" fetch --no-tags origin "refs/heads/$branch"
        git -C "$repo" merge-base --is-ancestor "$revision" FETCH_HEAD ||
            fail "Expected MR59 revision is absent from $branch: $revision"
        git -C "$repo" -c advice.detachedHead=false switch --detach "$revision"
    fi
    [[ $(git -C "$repo" rev-parse HEAD) == "$revision" && -r $repo/$entry && -r $repo/$runner ]] ||
        fail "Could not verify the pinned KVIP checkout: $repo"
    printf 'SYNC_COMPLETE repo=%s revision=%s\n' "$repo" "$revision"
    if [[ $mode == --sync-only ]]; then exit 0; fi

    container=${KVIP_A5_CONTAINER:-lifetch-aligned-a5}
    state=$(docker inspect -f '{{.State.Status}}' "$container") ||
        fail "Docker container not found: $container"
    case "$state" in
        running) ;;
        created|exited) docker start "$container" ;;
        *) fail "Docker container $container is $state" ;;
    esac
    if ! docker exec "$container" test -r "$repo/$runner"; then
        docker inspect -f '{{range .Mounts}}{{println .Source "->" .Destination}}{{end}}' "$container"
        fail "Container cannot read the checkout at $repo. Use its shared host directory."
    fi
    container_head=$(docker exec "$container" git -C "$repo" rev-parse HEAD)
    [[ $container_head == "$revision" ]] ||
        fail "Container checkout revision differs: $container_head"
    docker_env=(-e "KVIP_A5_ROOT=$root" -e "KVIP_REPO=$repo" -e "KVIP_EXPECTED_HEAD=$revision")
    for key in KVIP_A5_DEVICE KVIP_PYTHON KVIP_KVAF_ROOT KVIP_LIDU_ROOT KVIP_A5_RESULTS \
        KVAF_SERVER KVIP_KVAF_UB_DEVICE KVIP_KVAF_CPU_LIST KVIP_BS_VALUES KVIP_MISS_VALUES \
        KVIP_ITERATIONS KVIP_TIMEOUT_SECONDS; do
        if [[ -n ${!key-} ]]; then docker_env+=(-e "$key=${!key}"); fi
    done
    printf 'CONTAINER=%s DEVICE=%s ARM=%s\n' "$container" "${KVIP_A5_DEVICE:-0}" "$route"
    exec docker exec "${docker_env[@]}" "$container" bash "$repo/$runner" "$route"
fi

case "$mode" in
    stock) routes=(stock) ;;
    w8) routes=(bs32-w8) ;;
    both) routes=(stock bs32-w8) ;;
    *) usage >&2; exit 2 ;;
esac

repo=${KVIP_REPO:-$PWD}
python=${KVIP_PYTHON:-/usr/local/python3.12.13/bin/python3}
kvaf=${KVIP_KVAF_ROOT:-$root/KVAF-unified-813f1750}
results=${KVIP_A5_RESULTS:-$root/results}
device=${KVIP_A5_DEVICE:-0}
batches=${KVIP_BS_VALUES:-1,2,4,8,16,24,32}
misses=${KVIP_MISS_VALUES:-3,5,10,15,20,50}
IFS=, read -r -a miss_values <<<"$misses"

cd -- "$repo"
bench=$entry
head=$(git rev-parse HEAD)
[[ -z ${KVIP_EXPECTED_HEAD:-} || $head == "$KVIP_EXPECTED_HEAD" ]] ||
    fail "Unexpected benchmark revision: $head"
[[ -r $bench ]] || fail "Cannot read $repo/$bench"
[[ -x $python ]] || fail "Cannot execute $python"
[[ -s $kvaf/build-npu/CMakeCache.txt ]] || fail "Missing built KVAF CMake cache: $kvaf/build-npu/CMakeCache.txt"
cann=$(sed -n 's/^ASCEND_CANN_PACKAGE_PATH:[^=]*=//p' "$kvaf/build-npu/CMakeCache.txt")
[[ -n $cann && -r $cann/set_env.sh ]] || fail "Cannot source CANN from KVAF cache: $cann"
set +u
source "$cann/set_env.sh"
set -u

lidu_ready() {
    [[ -n $1 && -s $1/_custom_opp/vendors/customize/op_api/lib/libcust_opapi.so ]] &&
        compgen -G "$1/torch_extension/nanovllm_dsa_lidu_fused_batch_get_prepare_mtp/_C*.so" >/dev/null
}
lidu=${KVIP_LIDU_ROOT:-$PWD/csrc/operators/lidu}
if ! lidu_ready "$lidu"; then
    lidu=''
    for candidate in "$root"/KVIP*/csrc/operators/lidu \
                     "$root"/vLLM-DSA/third_party/KVIP*/csrc/operators/lidu; do
        if lidu_ready "$candidate"; then lidu=$candidate; break; fi
    done
fi
: "${lidu:?Set KVIP_LIDU_ROOT to the prebuilt native LIDU directory}"
export ASCEND_CUSTOM_OPP_PATH="$lidu/_custom_opp/vendors/customize${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export PYTHONPATH="$lidu/torch_extension${PYTHONPATH:+:$PYTHONPATH}"

if [[ " ${routes[*]} " == *" bs32-w8 "* ]]; then
    help=$("$python" -B "$bench" bench --help)
    if [[ "$help" != *--v2-schedule* ]]; then
        echo 'The bs32-w8 route requires the optimized checkout. Use stock for main.' >&2
        exit 2
    fi
fi

mkdir -p "$results"
out=$(mktemp -d "$(cd "$results" && pwd -P)/lifetchv2-full-device$device.XXXXXX")
printf '%s\n' "$head" >"$out/revision.txt"
printf 'RESULT_ROOT=%s\n' "$out"
if [[ -z ${KVAF_SERVER:-} ]]; then
    port=$("$python" -B -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
    KVAF_SERVER=127.0.0.1:$port
    service=("$kvaf/build-cpu/runtime/kvaf_cpu_service" --listen 127.0.0.1 --port "$port" --memory-page-mode thp)
    if [[ -n ${KVIP_KVAF_UB_DEVICE:-} ]]; then service+=(--ub-device "$KVIP_KVAF_UB_DEVICE"); fi
    if [[ -n ${KVIP_KVAF_CPU_LIST:-} ]]; then service=(taskset -c "$KVIP_KVAF_CPU_LIST" "${service[@]}"); fi
    "${service[@]}" </dev/null >"$out/kvaf_cpu.log" 2>&1 &
    service_pid=$!
    trap 'kill "$service_pid" 2>/dev/null || true; wait "$service_pid" 2>/dev/null || true' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    for ((i=0; i<20; i++)); do
        if grep -Fq "LISTEN address=127.0.0.1 port=$port" "$out/kvaf_cpu.log"; then break; fi
        if ! kill -0 "$service_pid" 2>/dev/null; then break; fi
        sleep 1
    done
    if ! grep -Fq "LISTEN address=127.0.0.1 port=$port" "$out/kvaf_cpu.log"; then
        printf 'KVAF service not ready; inspect %s\n' "$out/kvaf_cpu.log" >&2
        exit 1
    fi
fi

failures=0
for miss in "${miss_values[@]}"; do
    for route in "${routes[@]}"; do
        folder="$out/$route/miss$miss"
        mkdir -p "$folder"
        command=("$python" -B "$bench" bench --operator lifetchv2 --transport urma --input synthetic \
            --device "$device" --kvaf-root "$kvaf" --kvaf-server "$KVAF_SERVER" \
            --batches "$batches" --miss-percent "$miss" --queries 4 --index-heads 32 \
            --history 131072 --resident 16384 --seed 43 --batch-per-round 4 --post-aiv-count 16 \
            --warmup 4 --iterations "${KVIP_ITERATIONS:-20}" --timeout-seconds "${KVIP_TIMEOUT_SECONDS:-3600}" \
            --output "$folder")
        if [[ $route == bs32-w8 ]]; then command+=(--v2-schedule bs32-w8); fi
        printf 'RUN route=%s miss=%s batches=%s\n' "$route" "$miss" "$batches"
        if ! "${command[@]}" 2>&1 | tee "$folder/run.log"; then
            failures=$((failures + 1))
        fi
    done
done

"$python" -B - "$out" "$batches" "$misses" "${routes[@]}" <<'PY'
import csv
import itertools
import json
import sys
from pathlib import Path

root, batches, misses, *routes = sys.argv[1:]
root = Path(root)
summary = root / "full-results.csv"
fields = ("case", "miss_percent", "batch", "execution", "correctness",
          "schedule", "batch_per_round", "post_aiv_count", "serial_p50_us", "fused_p50_us", "unique_get")
missing = 0
measured = {}
with summary.open("w", newline="") as stream:
    output = csv.DictWriter(stream, fieldnames=("arm", *fields, "report"))
    output.writeheader()
    for route, miss, batch in itertools.product(routes, misses.split(","), batches.split(",")):
        paths = list((root / route / f"miss{miss}").glob(
            f"*/cases/bench/miss{float(miss):g}/case-b{batch}/report.json"))
        if len(paths) != 1:
            missing += 1
            output.writerow(dict(arm=route, case=f"miss{miss}/case-b{batch}", miss_percent=miss,
                                 batch=batch, execution="MISSING"))
            continue
        path, = paths
        data = json.loads(path.read_text())
        perf = data.get("timing", {})
        row = {key: data.get(key) for key in
               ("batch", "miss_percent", "execution", "correctness", "batch_per_round", "post_aiv_count")}
        gets = data.get("v2_misses")
        schedule = data.get("v2_schedule", "stock")
        fused_p50 = perf.get("prototype_with_update", {}).get("p50_us")
        serial_p50 = perf.get("native_chain", {}).get("p50_us")
        if route == "bs32-w8" and batch == "32" and schedule != "bs32-w8":
            print(f"Expected W8 for miss {miss} BS32, got {schedule}: {path}", file=sys.stderr)
            missing += 1
        elif ((row["execution"], row["correctness"]) != ("COMPLETED", "PASS")
                or not fused_p50 or not serial_p50 or gets is None):
            missing += 1
        else:
            measured[route, miss, batch] = (data, fused_p50, sum(gets))
        output.writerow(dict(arm=route, case=f"miss{miss}/case-b{batch}", **row,
                             schedule=schedule, serial_p50_us=serial_p50,
                             fused_p50_us=fused_p50, unique_get=sum(gets) if gets is not None else None,
                             report=path))
print(f"SUMMARY={summary} incomplete={missing}")
invalid = 0
if len(routes) == 2:
    comparison = root / "comparison.csv"
    with comparison.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("miss_percent", "batch", "actual_schedule", "stock_fused_p50_us",
                         "candidate_fused_p50_us", "gain_pct", "stock_get", "candidate_get",
                         "per_request_counts_match", "topk_tokens_match", "get_tokens_match"))
        for miss, batch in itertools.product(misses.split(","), batches.split(",")):
            baseline = measured.get(("stock", miss, batch))
            candidate = measured.get(("bs32-w8", miss, batch))
            if baseline is None or candidate is None:
                writer.writerow((miss, batch, "INCOMPLETE"))
                continue
            base, base_p50, base_get = baseline
            opt, opt_p50, opt_get = candidate
            schedule = opt.get("v2_schedule", "stock")
            counts_match = base["v2_misses"] == opt["v2_misses"]
            checks = []
            for key in ("v2_topk_sha256", "v2_get_token_sha256"):
                checks.append(base[key] == opt[key] if key in base and key in opt else None)
            comparable = counts_match and (schedule != "bs32-w8" or checks == [True, True])
            gain = 100 * (1 - opt_p50 / base_p50) if comparable and schedule == "bs32-w8" else ""
            invalid += not comparable or (batch == "32" and schedule != "bs32-w8")
            writer.writerow((miss, batch, schedule, base_p50, opt_p50, gain, base_get, opt_get,
                             counts_match, *checks))
    print(f"COMPARISON={comparison} invalid_pairs={invalid}")
raise SystemExit(bool(missing or invalid))
PY
test "$failures" -eq 0
