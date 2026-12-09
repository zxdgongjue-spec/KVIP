#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(git -C "$here" rev-parse --show-toplevel)
base=4f2624d87b174312e00cb8306eb0a09da1f9ddeb
revision=$(git -C "$repo" rev-parse HEAD)
python=${KVIP_PYTHON:-python3}
iterations=${KVIP_WAVE_ITERATIONS:-20}
timeout_seconds=${KVIP_WAVE_TIMEOUT_SECONDS:-900}
device=${KVIP_A5_DEVICE:-0}
cases=()
all=false
reverse=()
dry=false
trace=false
profile=false

fail() {
    printf '%s\n' "$*" >&2
    exit 2
}

while (( $# )); do
    case "$1" in
        --case)
            (( $# >= 2 )) || fail '--case requires a name'
            cases+=("$2")
            shift ;;
        --all) all=true ;;
        --reverse) reverse=(--reverse) ;;
        --dry-run) dry=true ;;
        --trace) trace=true ;;
        --msprof) profile=true; trace=true ;;
        --help|-h)
            printf '%s\n' 'Usage: run_a5.sh [--case NAME ... | --all] [--dry-run] [--reverse] [--trace] [--msprof]'
            "$python" -B "$here/prior_trial_plan.py" --list all
            exit 0 ;;
        *) fail "Unknown option $1" ;;
    esac
    shift
done

[[ $iterations =~ ^[1-9][0-9]*$ && $timeout_seconds =~ ^[1-9][0-9]*$ && $device =~ ^[0-9]+$ ]] ||
    fail 'Set positive iterations/timeout and a numeric container-visible device'
[[ ${KVIP_EXPECTED_HEAD:-$revision} == "$revision" ]] || fail "Unexpected MR checkout $revision"
if "$all" || (( ${#cases[@]} == 0 )); then
    (( ${#cases[@]} == 0 )) || fail 'Choose --all or --case'
    names=default
    if "$all"; then names=all; fi
    listing=$("$python" -B "$here/prior_trial_plan.py" --list "$names")
    while IFS= read -r name; do cases+=("$name"); done <<<"$listing"
fi
mode=bench
diag=()
if "$trace"; then mode=diagnose; diag=(--level 3); fi
fixture=("$mode" --operator lifetchv2 --transport urma --input synthetic --device "$device"
    --batches 32 --queries 4 --index-heads 32 --history 131072 --resident 16384
    --seed 43 --batch-per-round 4 --warmup 4 --iterations "$iterations" --timeout-seconds "$timeout_seconds"
    ${diag[@]+"${diag[@]}"})

printf 'EXPERIMENT_REVISION=%s\nKERNEL_BASE=%s\n' "$revision" "$base"
for name in "${cases[@]}"; do
    rows=$("$python" -B "$here/prior_trial_plan.py" --case "$name" --arms ${reverse[@]+"${reverse[@]}"})
    printf 'CASE=%s\n' "$name"
    while IFS='|' read -r arm miss post_aivs score owners order misses; do
        printf 'PLAN arm=%s miss=%s post_aivs=%s score=%s owners=%s row_order=%s\n' \
            "$arm" "$miss" "$post_aivs" "${score:-stock}" "${owners:-implicit}" "$order"
        if "$dry"; then
            printf '%q ' "$python" -B tests/operators/lifetch/test_lifetch.py "${fixture[@]}" \
                --miss-percent "$miss" --post-aiv-count "$post_aivs"
            printf '\n'
        fi
    done <<<"$rows"
done
if "$dry"; then exit 0; fi

root=${KVIP_A5_ROOT:-/home/w00568585/li-aligned-a5}
kvaf=$(cd -- "${KVIP_KVAF_ROOT:-$root/KVAF-unified-813f1750}" && pwd -P)
results=${KVIP_A5_RESULTS:-$root/results}
lidu_ready() {
    [[ -n $1 && -s $1/_custom_opp/vendors/customize/op_api/lib/libcust_opapi.so ]] &&
        compgen -G "$1/torch_extension/nanovllm_dsa_lidu_fused_batch_get_prepare_mtp/_C*.so" >/dev/null
}
lidu=${KVIP_LIDU_ROOT:-}
if [[ -z $lidu ]]; then
    for candidate in "$root"/KVIP*/csrc/operators/lidu "$root"/vLLM-DSA/third_party/KVIP*/csrc/operators/lidu; do
        if lidu_ready "$candidate"; then lidu=$candidate; break; fi
    done
fi
lidu_ready "$lidu" || fail 'Set KVIP_LIDU_ROOT to a compiled LIDU with op API and the torch extension'
lidu=$(cd -- "$lidu" && pwd -P)
git -C "$repo" cat-file -e "$base^{commit}" || fail "Fetch baseline $base on the A5 host first"
[[ -s $kvaf/build-npu/CMakeCache.txt && -s $kvaf/build-npu/python/kvaf/__init__.py ]] ||
    fail "Build KVAF in $kvaf before running this experiment"
cann=$(sed -n 's/^ASCEND_CANN_PACKAGE_PATH:[^=]*=//p' "$kvaf/build-npu/CMakeCache.txt")
[[ -n $cann && -r $cann/set_env.sh ]] || fail "CANN environment missing from KVAF build at $kvaf"
set +u
source "$cann/set_env.sh"
set -u
export ASCEND_CUSTOM_OPP_PATH="$lidu/_custom_opp/vendors/customize${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export PYTHONPATH="$lidu/torch_extension${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p -- "$results"
out=$(mktemp -d "$(cd "$results" && pwd -P)/lifetch-wave-stagger-device$device.XXXXXX")
printf 'RESULT_ROOT=%s\n' "$out"
printf '%s\n' "$revision" >"$out/experiment-revision.txt"
printf '%s\n' "$base" >"$out/kernel-base.txt"
source_tree="$out/source"
mkdir -p "$source_tree"
git -C "$repo" archive "$base" | tar -xf - -C "$source_tree"
cp -R "$here/source_overlay/." "$source_tree/"
ln -s "$lidu/_custom_opp" "$source_tree/csrc/operators/lidu/_custom_opp"
if "$profile"; then
    msprof=$(command -v msprof) || fail 'msprof is unavailable in this CANN environment'
    profiler_help=$("$msprof" --help 2>&1 || true)
    [[ $profiler_help == *--task-block* ]] || fail 'msprof cannot collect block-level events'
    mstx=--mstx=on
    if [[ $profiler_help == *--msproftx* ]]; then mstx=--msproftx=on; fi
    "$python" -B "$here/capture.py" --check "$source_tree"
fi

if [[ -z ${KVAF_SERVER:-} ]]; then
    port=$("$python" -B -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
    KVAF_SERVER="127.0.0.1:$port"
    service=("$kvaf/build-cpu/runtime/kvaf_cpu_service" --listen 127.0.0.1 --port "$port" --memory-page-mode thp)
    [[ -x ${service[0]} ]] || fail 'Build the KVAF CPU service or export KVAF_SERVER'
    if [[ -n ${KVIP_KVAF_UB_DEVICE:-} ]]; then service+=(--ub-device "$KVIP_KVAF_UB_DEVICE"); fi
    if [[ -n ${KVIP_KVAF_CPU_LIST:-} ]]; then service=(taskset -c "$KVIP_KVAF_CPU_LIST" "${service[@]}"); fi
    log="$out/kvaf_cpu.log"
    "${service[@]}" </dev/null >"$log" 2>&1 &
    service_pid=$!
    trap 'kill "$service_pid" 2>/dev/null || true; wait "$service_pid" 2>/dev/null || true' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    ready="LISTEN address=127.0.0.1 port=$port"
    for ((i=0; i<20; i++)); do
        if grep -Fq "$ready" "$log"; then break; fi
        if ! kill -0 "$service_pid" 2>/dev/null; then break; fi
        sleep 1
    done
    if ! grep -Fq "$ready" "$log"; then
        tail -n 40 "$log" >&2
        fail "KVAF service did not become ready at $KVAF_SERVER"
    fi
fi
printf 'KVAF_READY=%s\n' "$KVAF_SERVER"

run_arm() (
    unset KVIP_V2_WAVE_PLAN KVIP_V2_POST_OWNERS KVIP_V2_TERMINAL_MODE
    export KVIP_V2_ROW_ORDER="$order" KVIP_V2_ROW_MISSES="$misses"
    if [[ -n $owners ]]; then
        export KVIP_V2_WAVE_PLAN="$score" KVIP_V2_POST_OWNERS="$owners"
    fi
    cd "$source_tree"
    exec "$@"
)

for name in "${cases[@]}"; do
    case_root="$out/$name"
    mkdir "$case_root"
    printf 'AB_ROOT=%s\n' "$case_root"
    "$python" -B "$here/prior_trial_plan.py" --case "$name" >"$case_root/terminal_ab_plans.json"
    rows=$("$python" -B "$here/prior_trial_plan.py" --case "$name" --arms ${reverse[@]+"${reverse[@]}"})
    profile_record=''
    while IFS='|' read -r arm miss post_aivs score owners order misses; do
        folder="$case_root/$arm"
        mkdir "$folder"
        printf 'RUN %s %s\n' "$name" "$arm"
        common=(--miss-percent "$miss" --post-aiv-count "$post_aivs" --kvaf-root "$kvaf" --kvaf-server "$KVAF_SERVER")
        run_arm "$python" -B "$source_tree/tests/operators/lifetch/test_lifetch.py" "${fixture[@]}" \
            "${common[@]}" --output "$folder" 2>&1 | tee "$folder/runner.log"
        if "$profile" && [[ $arm == prior_c20 || $arm == prior_p4_limited || $arm == prior_width ]]; then
            profile_record="$arm|$miss|$post_aivs|$score|$owners|$order|$misses"
        fi
    done <<<"$rows"
    if [[ -n $profile_record ]]; then
        IFS='|' read -r arm miss post_aivs score owners order misses <<<"$profile_record"
        folder="$case_root/$arm"
        common=(--miss-percent "$miss" --post-aiv-count "$post_aivs" --kvaf-root "$kvaf" --kvaf-server "$KVAF_SERVER")
        printf '%s\n' "$arm" >"$case_root/msprof_arms.txt"
        PYTHONPATH="$kvaf/build-npu/python${PYTHONPATH:+:$PYTHONPATH}" \
            run_arm timeout --kill-after=30s "$timeout_seconds" "$msprof" \
            --output="$folder/msprof" --task-time=l1 --task-block=on --ai-core=on \
            --aic-mode=task-based --aic-metrics=PipeUtilization "$mstx" \
            "$python" -B -u "$here/capture.py" "$source_tree" "${fixture[@]}" "${common[@]}" \
            --warmup 0 --iterations 1 --output "$folder/msprof_capture" 2>&1 | tee "$folder/msprof.log"
    fi
    report=("$case_root")
    if "$trace"; then report+=(--require-trace); fi
    if "$profile"; then report+=(--require-msprof); fi
    "$python" -B "$here/report.py" "${report[@]}"
done
