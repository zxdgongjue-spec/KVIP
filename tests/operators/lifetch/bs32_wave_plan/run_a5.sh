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
for option in "$@"; do
    case "$option" in
        --dry-run) dry=true ;;
        --trace) diagnose=true ;;
        --reverse) reverse=true ;;
        --late-heavy) late_heavy=true ;;
        *) printf 'Unknown option %s\n' "$option" >&2; exit 2 ;;
    esac
done

python=${KVIP_PYTHON:-python3}
device=${KVIP_A5_DEVICE:-0}
miss=${KVIP_WAVE_MISS_PERCENT:-10}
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

mode=bench
if "$diagnose"; then mode=diagnose; fi
fixture=("$mode" --operator lifetchv2 --transport urma --input synthetic --device "$device"
    --batches 32 --batch-per-round 4 --post-aiv-count 16 --queries 4 --index-heads 32
    --history 131072 --resident 16384 --seed 43 --miss-percent "$miss"
    --warmup 4 --iterations "${KVIP_WAVE_ITERATIONS:-20}"
    --timeout-seconds "${KVIP_WAVE_TIMEOUT_SECONDS:-900}")
if "$diagnose"; then fixture+=(--level 3); fi

printf 'BASE=%s\nARMS=%s\nFIXED=%s\nSTAGED=%s\nSTAGED_ROW_ORDER=%s\n' \
    "$base" "${arms[*]}" "$fixed_plan" "$stage_plan" "${row_order:-identity}"
if "$late_heavy"; then printf 'CANONICAL_NOMINAL_MISS=%s\n' "$row_misses"; fi
if "$dry"; then
    printf '%q ' "$python" tests/operators/lifetch/test_lifetch.py "${fixture[@]}"
    printf '\n'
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

mkdir -p -- "$KVIP_A5_RESULTS"
result_root=$(cd -- "$KVIP_A5_RESULTS" && pwd -P)
out=$(mktemp -d "$result_root/mr55-wave-plan.XXXXXX")
printf 'AB_ROOT=%s\n' "$out"
source_main="$out/source/main"
source_candidate="$out/source/candidate"
mkdir -p "$source_main" "$source_candidate"
git -C "$repo" archive "$base" | tar -xf - -C "$source_main"
git -C "$repo" archive "$base" | tar -xf - -C "$source_candidate"
git -C "$source_candidate" init --quiet
git -C "$source_candidate" apply --check "$here/wave-plan.patch"
git -C "$source_candidate" apply "$here/wave-plan.patch"

# Both arms use the same fixture/fingerprint instrumentation. Build original
# main device sources on the main arm and the amended kernel on candidate arms.
test_support=tests/operators/lifetch/support/v2_bench.py
cp "$source_candidate/$test_support" "$source_main/$test_support"
for checkout in "$source_main" "$source_candidate"; do
    ln -s "$lidu/_custom_opp" "$checkout/csrc/operators/lidu/_custom_opp"
done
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

for name in "${arms[@]}"; do
    plan=''
    order=''
    stage=$source_candidate
    case "$name" in
        main) stage=$source_main ;;
        fixed) plan=$fixed_plan ;;
        staged) plan=$stage_plan ;;
        bucket) plan=$stage_plan; order=$row_order ;;
    esac
    run="$out/$name"
    mkdir "$run"
    printf 'arm=%s plan=%s row_order=%s\n' "$name" "${plan:-main}" "${order:-identity}" | tee "$run/arm.txt"
    (
        unset KVIP_V2_WAVE_PLAN KVIP_V2_ROW_ORDER KVIP_V2_ROW_MISSES
        if [[ -n "$plan" ]]; then export KVIP_V2_WAVE_PLAN="$plan"; fi
        if [[ -n "$order" ]]; then export KVIP_V2_ROW_ORDER="$order"; fi
        if [[ -n "$row_misses" ]]; then export KVIP_V2_ROW_MISSES="$row_misses"; fi
        exec "$python" -B "$stage/tests/operators/lifetch/test_lifetch.py" "${fixture[@]}" \
            --kvaf-root "$kvaf" --kvaf-server "$KVAF_SERVER" --output "$run"
    ) 2>&1 | tee "$run/runner.log"
done
report_args=("$out")
if "$diagnose"; then report_args+=(--require-trace); fi
"$python" -B "$here/report.py" "${report_args[@]}"
