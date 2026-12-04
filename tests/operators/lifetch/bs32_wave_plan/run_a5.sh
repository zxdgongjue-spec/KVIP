#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
base=4f2624d87b174312e00cb8306eb0a09da1f9ddeb
repo=$(git -C "$here" rev-parse --show-toplevel)
dry=false
diagnose=false
reverse=false
late_heavy=false
joint=false
late_release=false
post_groups_ab=false
terminal_ab=false
post_tail_ab=false
standard_ab=false
profile=false
requested_profiles=()
while (( $# )); do
    case "$1" in
        --dry-run) dry=true ;;
        --trace) diagnose=true ;;
        --reverse) reverse=true ;;
        --late-heavy) late_heavy=true ;;
        --joint) joint=true ;;
        --late-release) joint=true; late_release=true ;;
        --post-groups-ab) post_groups_ab=true ;;
        --terminal-ab) terminal_ab=true ;;
        --post-tail-ab) post_tail_ab=true ;;
        --standard-ab) standard_ab=true; diagnose=true; profile=true ;;
        --msprof) profile=true; diagnose=true ;;
        --profile-arm)
            if (( $# < 2 )) || [[ -z $2 || $2 == --* ]]; then
                printf '%s\n' '--profile-arm requires an A/B arm name' >&2
                exit 2
            fi
            requested_profiles+=("$2")
            shift
            ;;
        *) printf 'Unknown option %s\n' "$1" >&2; exit 2 ;;
    esac
    shift
done
if "$post_tail_ab"; then
    if "$terminal_ab"; then
        printf '%s\n' 'Choose --post-tail-ab or --terminal-ab' >&2
        exit 2
    fi
    terminal_ab=true
fi

python=${KVIP_PYTHON:-python3}
device=${KVIP_A5_DEVICE:-0}
miss=${KVIP_WAVE_MISS_PERCENT:-10}
if "$standard_ab"; then
    if "$post_groups_ab" || "$terminal_ab" || "$joint" || "$late_heavy" ||
       [[ -n ${KVIP_WAVE_DECISION:-} || -n ${KVIP_WAVE_JOINT_PLAN:-} ]]; then
        printf '%s\n' '--standard-ab uses the pinned stock and W8 plans' >&2
        exit 2
    fi
    miss=${KVIP_WAVE_MISS_PERCENT:-5}
fi
if { "$post_groups_ab" || "$terminal_ab"; } &&
   { "$joint" || "$late_heavy" || [[ "$miss" != 10 || -n ${KVIP_WAVE_DECISION:-} || -n ${KVIP_WAVE_JOINT_PLAN:-} ]]; }; then
    printf '%s\n' 'Pinned A/B trials provide their own miss fixtures and plans' >&2
    exit 2
fi
if "$post_groups_ab" && "$terminal_ab"; then
    printf '%s\n' 'Choose one pinned A/B trial' >&2
    exit 2
fi
row_misses=''
if "$late_heavy"; then
    if [[ "$miss" != 10 ]]; then
        printf '%s\n' '--late-heavy uses nominal 10% overall (24×5%, 8×25%)' >&2
        exit 2
    fi
    row_misses=$("$python" -B -c 'print(",".join(["5"]*24+["25"]*8))')
fi
fixed_plan=32,24,24,24,24,24,24,24
stage_plan=${KVIP_WAVE_STAGE_PLAN:-32,28,28,24,24,24,24,24}
row_order=''
if [[ -n ${KVIP_WAVE_DECISION:-} ]]; then
    decision=$("$python" -B - "$KVIP_WAVE_DECISION" <<'PY'
import json, sys
from pathlib import Path
d = json.loads(Path(sys.argv[1]).read_text())
widths, rows = d["score_aics"], d["row_order"]
assert len(widths) == 8 and widths[0] == 32 and all(c in (24, 26, 28) for c in widths[1:])
assert all(a >= b for a, b in zip(widths, widths[1:]))
assert sorted(rows) == list(range(32))
print(",".join(map(str, widths)))
print(",".join(map(str, rows)))
PY
    )
    stage_plan=${decision%%$'\n'*}
    row_order=${decision#*$'\n'}
fi
arms=(main fixed staged)
if [[ -n "$row_order" ]]; then arms+=(bucket); fi
if "$reverse"; then
    if [[ -n "$row_order" ]]; then arms=(bucket staged fixed main)
    else arms=(staged fixed main)
    fi
fi
joint_plan_fields() {
    "$python" -B -c '
import json, sys
plan = json.load(sys.stdin)
if len(sys.argv) == 2:
    plan = plan[sys.argv[1]]
widths, owners = plan["score_aics"], plan["post_owners"]
if (len(widths) != 8 or widths[0] != 32 or any(type(width) is not int or width not in range(16, 29, 2)
                                                for width in widths[1:])
        or any(a < b for a, b in zip(widths, widths[1:]))):
    raise ValueError("Expected eight nonincreasing Score widths starting at 32")
post_aivs = 64 - 2 * widths[-1]
if (len(owners) != 32 or any(type(owner) is not int or not 0 <= owner < post_aivs // 4 for owner in owners)
        or plan.get("post_aivs", post_aivs) != post_aivs
        or plan.get("row_order", list(range(32))) != list(range(32))):
    raise ValueError("Expected 32 Post owners within the final Post pool and identity request order")
print(",".join(map(str, widths)))
print(",".join(map(str, owners)))
print(post_aivs)
' "$@"
}
if "$joint"; then
    if "$late_heavy" || [[ -n "$row_order" ]]; then
        printf '%s\n' '--joint compares the same request order. Use a separate --late-heavy run.' >&2
        exit 2
    fi
    if [[ -n ${KVIP_WAVE_JOINT_PLAN:-} ]]; then
        joint_json=$(cat -- "$KVIP_WAVE_JOINT_PLAN")
    else
        if [[ "$miss" != 10 ]]; then
            printf '%s\n' 'Built-in calibration is for miss 10%. Set KVIP_WAVE_JOINT_PLAN for another fixture.' >&2
            exit 2
        fi
        if "$late_release"; then
            joint_json=$("$python" -B "$here/joint_plan.py" --experimental-late)
        else
            joint_json=$("$python" -B "$here/joint_plan.py")
        fi
    fi
    joint_fields=$(joint_plan_fields <<<"$joint_json")
    arms=(main staged joint)
    if "$reverse"; then arms=(joint staged main); fi
fi
if "$post_groups_ab"; then
    group_plans="$here/post_group_ab_plans.json"
    g7_fields=$(joint_plan_fields g7_w8 <"$group_plans")
    g5_fields=$(joint_plan_fields g5_w4 <"$group_plans")
    arms=(main g5_w4 g7_w8)
    if "$reverse"; then arms=(g7_w8 g5_w4 main); fi
fi
if "$terminal_ab"; then
    if "$post_tail_ab"; then
        terminal_json=$("$python" -B "$here/post_tail_plan.py")
        arms=(heavy_first heavy_balanced heavy_combined)
        if "$reverse"; then arms=(heavy_combined heavy_balanced heavy_first); fi
    else
        terminal_json=$("$python" -B "$here/terminal_trial_plan.py")
        arms=(global_posted independent_cq late_heavy heavy_first packet_1024 packet_2048)
        if "$reverse"; then
            arms=(packet_2048 packet_1024 heavy_first late_heavy independent_cq global_posted)
        fi
    fi
fi
if "$standard_ab"; then
    standard_json=$("$python" -B "$here/standard_trial_plan.py" -- "$miss")
    arms=(main standard_p4 standard_w8)
    if "$reverse"; then arms=(standard_w8 standard_p4 main); fi
fi
profile_arms=()
if [[ -n ${requested_profiles[0]:-} ]]; then
    if ! "$profile"; then
        printf '%s\n' '--profile-arm requires --msprof' >&2
        exit 2
    fi
    for name in "${requested_profiles[@]}"; do
        if [[ ! $name =~ ^[a-z0-9_]+$ || " ${arms[*]} " != *" $name "* ]]; then
            printf 'Unknown MSProf arm %s for selected A/B experiment\n' "$name" >&2
            exit 2
        fi
    done
    for name in "${arms[@]}"; do
        if [[ " ${requested_profiles[*]} " == *" $name "* ]]; then profile_arms+=("$name"); fi
    done
elif "$profile"; then
    if "$post_tail_ab"; then profile_arms=(heavy_combined)
    elif "$terminal_ab"; then profile_arms=(independent_cq)
    else profile_arms=("${arms[@]}")
    fi
fi

select_arm() {
    plan=''
    order=''
    owners=''
    post_aivs=16
    batch_per_round=4
    arm_miss=$miss
    arm_row_misses=$row_misses
    terminal_mode=0
    if "$standard_ab"; then
        local settings
        settings=$("$python" -B -c '
import json, sys
arm = json.load(sys.stdin)["arms"][sys.argv[1]]
owners = arm["post_owners"]
csv = lambda seq: ",".join(map(str, seq))
print("|".join((str(arm["batch_per_round"]), str(arm["post_aivs"]),
                format(arm["fixture_miss_percent"], "g"), csv(arm["score_aics"]) if owners else "",
                csv(owners) if owners else "")))
' "$1" <<<"$standard_json")
        IFS='|' read -r batch_per_round post_aivs arm_miss plan owners <<<"$settings"
        return
    fi
    local fields=''
    case "$1" in
        fixed) plan=$fixed_plan ;;
        staged) plan=$stage_plan ;;
        bucket) plan=$stage_plan; order=$row_order ;;
        joint) fields=$joint_fields ;;
        g5_w4) fields=$g5_fields ;;
        g7_w8) fields=$g7_fields ;;
        global_posted|independent_cq|late_heavy|heavy_first|packet_1024|packet_2048|heavy_balanced|heavy_combined)
            local settings
            settings=$("$python" -B -c '
import json, sys
arm = json.load(sys.stdin)["arms"][sys.argv[1]]
widths, owners, order = (arm[key] for key in ("score_aics", "post_owners", "row_order"))
if (widths != [32, 28, 28, 24, 24, 24, 24, 18] or sorted(order) != list(range(32))
        or len(owners) != 32 or any(type(owner) is not int or not 0 <= owner < 7 for owner in owners)):
    raise ValueError("Expected the fixed W8 seven-group template and a valid assignment")
csv = lambda seq: ",".join(map(str, seq))
print("|".join((csv(order), csv(arm["row_misses"] or ()),
                str(arm["fixture_miss_percent"]), str(arm["terminal_mode"]))))
print(csv(widths) + "\n" + csv(owners) + "\n28")
' "$1" <<<"$terminal_json")
            IFS='|' read -r order arm_row_misses arm_miss terminal_mode <<<"${settings%%$'\n'*}"
            fields=${settings#*$'\n'}
            ;;
    esac
    if [[ -n "$fields" ]]; then
        { read -r plan; read -r owners; read -r post_aivs; } <<<"$fields"
    fi
}

mode=bench
if "$diagnose"; then mode=diagnose; fi
fixture=("$mode" --operator lifetchv2 --transport urma --input synthetic --device "$device"
    --batches 32 --queries 4 --index-heads 32
    --history 131072 --resident 16384 --seed 43
    --warmup 4 --iterations "${KVIP_WAVE_ITERATIONS:-20}"
    --timeout-seconds "${KVIP_WAVE_TIMEOUT_SECONDS:-900}")
if "$diagnose"; then fixture+=(--level 3); fi

printf 'BASE=%s\nARMS=%s\n' "$base" "${arms[*]}"
if "$standard_ab"; then
    printf 'FIXTURE=BS32 Q4 H128K R16K heads32 seed43 uniform miss=%s%%\n' "$miss"
else
    printf 'FIXED=%s\n' "$fixed_plan"
fi
if "$profile"; then printf 'MSPROF_ARMS=%s\n' "${profile_arms[*]}"; fi
if ! "$post_groups_ab" && ! "$terminal_ab" && ! "$standard_ab"; then
    printf 'STAGED=%s\nSTAGED_ROW_ORDER=%s\n' "$stage_plan" "${row_order:-identity}"
fi
if "$late_heavy"; then printf 'CANONICAL_NOMINAL_MISS=%s\n' "$row_misses"; fi
if "$joint"; then
    select_arm joint
    printf 'JOINT=%s\nJOINT_POST_AIVS=%s\nJOINT_POST_OWNERS=%s\n' "$plan" "$post_aivs" "$owners"
elif "$post_groups_ab" || "$terminal_ab" || "$standard_ab"; then
    for name in "${arms[@]}"; do
        select_arm "$name"
        if [[ -n "$owners" ]] || "$standard_ab"; then
            printf 'PLAN arm=%s score_aics=%s post_aivs=%s terminal_mode=%s owners=%s batch_per_round=%s miss=%s\n' \
                "$name" "${plan:-stock}" "$post_aivs" "$terminal_mode" "${owners:-implicit}" \
                "$batch_per_round" "$arm_miss"
        fi
    done
fi
if "$dry"; then
    for name in "${arms[@]}"; do
        select_arm "$name"
        printf '%s ' "$name"
        printf '%q ' "$python" tests/operators/lifetch/test_lifetch.py "${fixture[@]}" \
            --batch-per-round "$batch_per_round" --miss-percent "$arm_miss" --post-aiv-count "$post_aivs"
        printf '\n'
    done
    exit 0
fi

: "${KVIP_KVAF_ROOT:?Set the already-built KVAF directory}"
: "${KVIP_LIDU_ROOT:?Set the already-built native LIDU operator directory}"
: "${KVIP_A5_RESULTS:?Set the shared results directory}"
kvaf=$(cd -- "$KVIP_KVAF_ROOT" && pwd -P)
lidu=$(cd -- "$KVIP_LIDU_ROOT" && pwd -P)
if ! git -C "$repo" cat-file -e "$base^{commit}"; then
    printf 'Baseline %s missing in %s. Fetch main from the A5 host.\n' "$base" "$repo" >&2
    exit 2
fi
for required in "$here/wave-plan.patch" "$kvaf/build-npu/CMakeCache.txt" \
                "$kvaf/build-npu/python/kvaf/__init__.py" \
                "$lidu/_custom_opp/vendors/customize/op_api/lib/libcust_opapi.so"; do
    if [[ ! -s "$required" ]]; then
        printf 'Missing or empty dependency %s\n' "$required" >&2
        exit 2
    fi
done
if ! compgen -G "$lidu/torch_extension/nanovllm_dsa_lidu_fused_batch_get_prepare_mtp/_C*.so" >/dev/null; then
    printf 'LIDU torch extension missing under %s\n' "$lidu" >&2
    exit 2
fi
cann=$(sed -n 's/^ASCEND_CANN_PACKAGE_PATH:[^=]*=//p' "$kvaf/build-npu/CMakeCache.txt")
test -n "$cann"
test -r "$cann/set_env.sh"
set +u
source "$cann/set_env.sh"
set -u
export ASCEND_CUSTOM_OPP_PATH="$lidu/_custom_opp/vendors/customize${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export PYTHONPATH="$lidu/torch_extension${PYTHONPATH:+:$PYTHONPATH}"
if "$profile"; then
    msprof=$(command -v msprof) || { printf '%s\n' 'msprof is missing from the CANN environment' >&2; exit 2; }
    msprof_help=$("$msprof" --help 2>&1 || true)
    if ! grep -Eq -- '--task-block([=[:space:],]|$)' <<<"$msprof_help"; then
        printf '%s\n' 'The installed msprof does not advertise block-level collection (--task-block)' >&2
        exit 2
    fi
    mstx=--mstx=on
    if grep -Eq -- '--msproftx([=[:space:],]|$)' <<<"$msprof_help"; then mstx=--msproftx=on; fi
fi

mkdir -p -- "$KVIP_A5_RESULTS"
result_root=$(cd -- "$KVIP_A5_RESULTS" && pwd -P)
out=$(mktemp -d "$result_root/mr55-wave-plan.XXXXXX")
printf 'AB_ROOT=%s\n' "$out"
if "$profile"; then printf '%s\n' "${profile_arms[@]}" >"$out/msprof_arms.txt"; fi
source_main="$out/source/main"
source_candidate="$out/source/candidate"
source_joint="$out/source/joint"
source_terminal="$out/source/terminal"
materialize() {
    local target=$1
    shift
    mkdir -p "$target"
    git -C "$repo" archive "$base" | tar -xf - -C "$target"
    if (( $# )); then
        git -C "$target" init --quiet
        for delta in "$@"; do git -C "$target" apply "$delta"; done
    fi
    ln -s "$lidu/_custom_opp" "$target/csrc/operators/lidu/_custom_opp"
}
# Build pristine main and staged binaries. All arms share the fixture,
# reporting and correctness instrumentation for the selected experiment.
test_support=tests/operators/lifetch/support/v2_bench.py
if "$standard_ab"; then
    materialize "$source_main"
    materialize "$source_joint" "$here/wave-plan.patch" "$here/joint-plan.patch" "$here/standard-fixture.patch"
    cp "$source_joint/$test_support" "$source_main/$test_support"
    printf '%s\n' "$standard_json" > "$out/terminal_ab_plans.json"
    cp "$here/joint-plan.patch" "$here/standard-fixture.patch" "$out/"
elif "$terminal_ab"; then
    terminal_patches=("$here/wave-plan.patch" "$here/joint-plan.patch" "$here/terminal-trial.patch")
    if "$post_tail_ab"; then
        terminal_patches+=("$here/post-tail.patch")
        cp "$here/post-tail.patch" "$out/"
    fi
    materialize "$source_terminal" "${terminal_patches[@]}"
    if ! "$post_tail_ab"; then
        materialize "$source_joint" "$here/wave-plan.patch" "$here/joint-plan.patch"
        cp "$source_terminal/$test_support" "$source_joint/$test_support"
    fi
    printf '%s\n' "$terminal_json" > "$out/terminal_ab_plans.json"
    cp "$here/joint-plan.patch" "$here/terminal-trial.patch" "$out/"
else
    materialize "$source_main"
    if ! "$post_groups_ab"; then
        materialize "$source_candidate" "$here/wave-plan.patch"
    fi
    fixture_source=$source_candidate
    if "$joint" || "$post_groups_ab"; then
        materialize "$source_joint" "$here/wave-plan.patch" "$here/joint-plan.patch"
        fixture_source=$source_joint
        cp "$here/joint-plan.patch" "$out/applied-joint.patch"
        if "$post_groups_ab"; then
            cp "$group_plans" "$out/post_group_ab_plans.json"
        else
            cp "$source_joint/$test_support" "$source_candidate/$test_support"
            printf '%s\n' "$joint_json" > "$out/joint_plan.json"
        fi
    fi
    cp "$fixture_source/$test_support" "$source_main/$test_support"
fi
printf '%s\n' "$base" > "$out/base.txt"
git -C "$repo" rev-parse HEAD > "$out/experiment-revision.txt"
cp "$here/wave-plan.patch" "$out/applied.patch"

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

run_arm_command() (
    unset KVIP_V2_WAVE_PLAN KVIP_V2_ROW_ORDER KVIP_V2_ROW_MISSES KVIP_V2_POST_OWNERS KVIP_V2_TERMINAL_MODE
    if [[ -n "$plan" ]]; then export KVIP_V2_WAVE_PLAN="$plan"; fi
    if [[ -n "$order" ]]; then export KVIP_V2_ROW_ORDER="$order"; fi
    if [[ -n "$arm_row_misses" ]]; then export KVIP_V2_ROW_MISSES="$arm_row_misses"; fi
    if [[ -n "$owners" ]]; then export KVIP_V2_POST_OWNERS="$owners"; fi
    if (( terminal_mode )); then export KVIP_V2_TERMINAL_MODE="$terminal_mode"; fi
    exec "$@"
)

select_run_arm() {
    local arm=$1
    select_arm "$arm"
    stage=$source_candidate
    case "$arm" in
        main|standard_p4) stage=$source_main ;;
        joint|g5_w4|g7_w8|global_posted|standard_w8) stage=$source_joint ;;
        independent_cq|late_heavy|heavy_first|packet_1024|packet_2048|heavy_balanced|heavy_combined)
            stage=$source_terminal ;;
    esac
    run="$out/$arm"
    common=(--batch-per-round "$batch_per_round" --miss-percent "$arm_miss" --post-aiv-count "$post_aivs"
        --kvaf-root "$kvaf" --kvaf-server "$KVAF_SERVER")
}

for name in "${arms[@]}"; do
    select_run_arm "$name"
    mkdir "$run"
    printf 'arm=%s plan=%s row_order=%s post_aivs=%s owners=%s miss=%s terminal_mode=%s\n' \
        "$name" "${plan:-main}" "${order:-identity}" "$post_aivs" "${owners:-implicit}" \
        "$arm_miss" "$terminal_mode" | tee "$run/arm.txt"
    run_arm_command "$python" -B "$stage/tests/operators/lifetch/test_lifetch.py" "${fixture[@]}" \
        "${common[@]}" --output "$run" 2>&1 | tee "$run/runner.log"
done
if "$standard_ab"; then
    if "$python" -B "$here/report.py" "$out" --require-trace --business-only >"$out/business_report.log" 2>&1; then
        printf 'BUSINESS_REPORT=%s\n' "$out/summary.json"
    else
        printf 'Business report check failed. See %s\n' "$out/business_report.log" >&2
    fi
fi
if "$profile"; then
    for name in "${profile_arms[@]}"; do
        select_run_arm "$name"
        printf 'MSPROF arm=%s output=%s\n' "$name" "$run/msprof"
        if ! PYTHONPATH="$kvaf/build-npu/python${PYTHONPATH:+:$PYTHONPATH}" \
            run_arm_command timeout --kill-after=30s "${KVIP_WAVE_TIMEOUT_SECONDS:-900}" "$msprof" \
                --output="$run/msprof" --task-time=l1 --task-block=on --ai-core=on \
                --aic-mode=task-based --aic-metrics=PipeUtilization "$mstx" \
                "$python" -B -u "$here/capture.py" "$stage" "${fixture[@]}" "${common[@]}" \
                --warmup 0 --iterations 1 --output "$run/msprof_capture" 2>&1 | tee "$run/msprof.log"; then
            printf 'MSProf capture failed for %s. See %s\n' "$name" "$run/msprof.log" >&2
            printf '%s\n' 'Capture process failed; see msprof.log' >"$run/msprof_capture_error.txt"
        fi
        if "$standard_ab"; then
            if ! "$python" -B "$here/report.py" "$out" --export-msprof-arm "$name"; then
                printf 'MSProf export incomplete for %s. Native capture: %s\n' "$name" "$run/msprof" >&2
            fi
        fi
    done
fi
report_args=("$out")
if "$diagnose"; then report_args+=(--require-trace); fi
if "$profile"; then report_args+=(--require-msprof); fi
"$python" -B "$here/report.py" "${report_args[@]}"
