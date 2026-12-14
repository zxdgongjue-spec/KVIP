#!/usr/bin/env bash
# Compare embedded AIV GET with a device-produced CCU gather in one LIFetch graph.
set -Eeuo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
support="$repo/tests/operators/lifetch/support"
work=${PEER_G2_WORK:-/home/c00982601/CacheOS/ubmem-validation/recent-index-threshold}
probe="$support/b16_ccu_probe.py"
source "$support/b16_seed_guard.sh"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
usage() {
    echo "Usage: bash $0 PHYSICAL_NPU | --optimize PHYSICAL_NPU | --audit PHYSICAL_NPU | --root-cause PHYSICAL_NPU | --persistent PHYSICAL_NPU | --optimized PHYSICAL_NPU | --targeted PHYSICAL_NPU | --split-first PHYSICAL_NPU | --mix-ccu PHYSICAL_NPU | --post-ccu PHYSICAL_NPU | --flow-ccu PHYSICAL_NPU | --scale-ccu PHYSICAL_NPU | --stream-ccu PHYSICAL_NPU | --stripe-ccu PHYSICAL_NPU | --bank-ccu PHYSICAL_NPU | --fast-ccu PHYSICAL_NPU | --official-ccu PHYSICAL_NPU | --pipeline-ccu PHYSICAL_NPU | --hybrid-ccu PHYSICAL_NPU | --unified-ccu PHYSICAL_NPU | --tail-ccu PHYSICAL_NPU | --compare RUN_DIR | --resume RUN_DIR | --archive RUN_DIR" >&2
    exit 2
}
find_python() {
    local modules=$1 candidate
    for candidate in "${PEER_REPLAY_PYTHON:-}" "$work/peer-baseline/python-da318bdb/bin/python" /usr/local/python3.12.13/bin/python3 "$(command -v python3 || true)"; do
        if [[ -x "$candidate" ]] && "$candidate" -c "$modules" >/dev/null 2>&1; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

# Export only completed Post results. Recovery reads the original files
# without rebuilding, initializing a device or rerunning comparison.
b16_archive_post() (
    local folder=$1 parent=${1%/*} archive scratch file
    local files=(run.log compare.json post-ccu "${post_ccu_arms[@]/%/.json}")
    if [[ -f $folder/hybrid-ccu ]]; then
        local prefix name key count columns=5
        if grep -Eq 'ccu-hybrid-(dual|flat)' "$folder/hybrid-ccu"; then columns=4; fi
        local -a row
        files=(run.log compare.json results.csv screening.csv selection.json)
        for prefix in "" "confirm/"; do
            files+=("${prefix}hybrid-ccu")
            count=0
            while read -r -a row; do
                name=${row[0]}
                [[ $name =~ ^miss(5|10|20)-bs(16|24|32)$ &&
                   ( ( -z $prefix && ${#row[@]} == "$columns" ) || ( -n $prefix && ${#row[@]} == 3 ) ) ]] || return 1
                for key in "${row[@]:1}"; do
                    [[ $key == historical-aiv || $key =~ ^ccu-hybrid-(t[123]|dual|lead|flat|fanin)$ ]] || return 1
                    files+=("$prefix$name/$key.json" "$prefix$name/$key.log")
                done
                count=$((count + 1))
            done <"$folder/${prefix}hybrid-ccu" || return 1
            [[ $count == 9 ]] || return 1
        done
    elif [[ -f $folder/official-ccu || -f $folder/pipeline-ccu ]]; then
        local batch miss key
        local variants=(historical-aiv ccu-post7-fast896-c16-a15)
        files=(run.log compare.json results.csv official-ccu)
        if [[ -f $folder/pipeline-ccu ]]; then
            variants=(historical-aiv ccu-post7-local-c16-a15 ccu-post7-fast448-c16-a15)
            files=(run.log compare.json results.csv pipeline-ccu pipeline.html stages.csv)
            [[ -s $folder/trace.json ]] || return 1
        fi
        for miss in 5 10 20; do
            for batch in 16 24 32; do
                for key in "${variants[@]}"; do
                    files+=("miss$miss-bs$batch/$key.json" "miss$miss-bs$batch/$key.log")
                done
            done
        done
    elif [[ -f $folder/stream-ccu || -f $folder/stripe-ccu || -f $folder/bank-ccu || -f $folder/fast-ccu ]]; then
        local suite=stream-ccu
        local candidates=("${stream_ccu_arms[@]}")
        if [[ -f $folder/fast-ccu ]]; then
            suite=fast-ccu
            candidates=("${fast_ccu_arms[@]}")
        elif [[ -f $folder/bank-ccu ]]; then
            suite=bank-ccu
            candidates=("${bank_ccu_arms[@]}")
        elif [[ -f $folder/stripe-ccu ]]; then
            suite=stripe-ccu
            candidates=("${stripe_ccu_arms[@]}")
        fi
        files=(run.log compare.json "$suite" "${candidates[@]/%/.json}")
        if [[ -d $folder/confirm ]]; then
            local choice
            choice=$(cat "$folder/confirm/selected") || return 1
            [[ $choice == ccu-post7-* && " ${candidates[*]} " == *" $choice "* ]] || return 1
            files+=(confirm/selected "confirm/$choice.json" confirm/historical-aiv.json)
        fi
    elif [[ -f $folder/scale-ccu ]]; then
        files=(run.log compare.json scale-ccu "${scale_ccu_arms[@]/%/.json}")
    elif [[ -f $folder/flow-ccu ]]; then
        files=(run.log compare.json flow-ccu "${flow_ccu_arms[@]/%/.json}")
    fi
    if [[ -s "$folder/trace.json" ]]; then files+=(trace.json); fi
    if [[ -s "$folder/fast-ccu" && -s "$folder/post.html" ]]; then files+=(post.html); fi
    for file in "${files[@]}"; do
        if [[ ! -f $folder/$file || -L $folder/$file || ( $file != post-ccu && ! -s $folder/$file ) ]]; then
            echo "Missing or invalid Post result: $folder/$file" >&2
            return 1
        fi
    done
    if [[ $parent == /home/c00982601/CacheOS/ubmem-validation/recent-index-threshold ]]; then
        parent=/home/c00982601/CacheOS
    fi
    archive="$parent/ccu-perf-analysis-${folder##*.}.tar.gz"
    if [[ -e $archive || -L $archive ]]; then
        echo "Archive already exists, keeping $archive" >&2
        return 1
    fi
    # Publish a verified complete file without replacing an existing archive.
    scratch=$(mktemp -d "$parent/.ccu-export.XXXXXX") || return 1
    trap 'rm -f -- "$scratch/results.tar.gz"; rmdir -- "$scratch"' EXIT
    COPYFILE_DISABLE=1 tar -C "$folder" -czf "$scratch/results.tar.gz" "${files[@]}" || return 1
    tar -tzf "$scratch/results.tar.gz" >/dev/null || return 1
    ln "$scratch/results.tar.gz" "$archive" || return 1
    echo "RESULT_ARCHIVE=$archive"
)

standard_arms=(aiv ccu-fixed ccu)
optimization_arms=(aiv ccu ccu-serial4 ccu-overlap4 ccu-overlap8 ccu-overlap4-prime2 ccu-overlap4-resolver2)
audit_arms=(historical-aiv aiv historical-ccu ccu historical-ccu-overlap4 ccu-overlap4
            ccu-serial4 ccu-overlap8 ccu-overlap4-prime2 ccu-overlap4-resolver2)
cause_arms=(historical-aiv aiv historical-ccu ccu-fixed ccu historical-ccu-overlap4 ccu-overlap4
            ccu-serial4 ccu-overlap4-local ccu-overlap4-unordered ccu-wave32)
persistent_arms=(historical-aiv aiv historical-ccu ccu historical-ccu-overlap4 ccu-overlap4
                 ccu-overlap4-resolver2 ccu-stagger4-8-8 ccu-persistent4 ccu-persistent4-w6)
optimized_arms=("${persistent_arms[@]}" ccu-persistent4-8-8 ccu-persistent4-16 ccu-persistent8-12
                ccu-lookahead4 ccu-lookahead4-8-8 ccu-prepared4 ccu-prepared4-8-8)
targeted_arms=(historical-aiv historical-ccu ccu-lookahead4 ccu-early4 ccu-worker4 ccu-early-worker4 ccu-early-worker4-wide)
split_first_arms=(historical-aiv historical-ccu ccu-lookahead4 ccu-split-first4 ccu-rolling4 ccu-split-first4-rolling)
mix_ccu_arms=(historical-aiv historical-ccu ccu-lookahead4 ccu-split-first4 ccu-mix4 ccu-mix4-tail ccu-mix4-tail-rolling)
fast_ccu_arms=(historical-aiv ccu-post7-bank896-c16-a15 ccu-post7-fast896-c16-a15 ccu-post7-fast128-c16-a15)
bank_ccu_arms=(historical-aiv historical-ccu ccu-lookahead4 ccu-post7-join-full ccu-post7-full-c16-a8 ccu-post7-early ccu-post7-early-c16-a8 ccu-post7-bank64 ccu-post7-bank64-c16-a8 ccu-post7-bank448 ccu-post7-bank448-c16-a8 ccu-post7-bank896 ccu-post7-bank896-c16-a8 ccu-post7-early896 ccu-post7-early896-c16-a8 ccu-post7-bank896-c16-a0 ccu-post7-bank896-c8-a0 ccu-post7-bank896-c8-a8 ccu-post7-bank896-c16-a15)
stripe_ccu_arms=(historical-aiv historical-ccu ccu-lookahead4 ccu-post7-stripe1 ccu-post7-ragged ccu-post7-fused ccu-post7-fused-ragged ccu-post7-stream1 ccu-post7-join ccu-post7-join-ragged ccu-post7-join-fused ccu-post7-join-full ccu-post7-full-c16-a0 ccu-post7-full-c8-a0 ccu-post7-full-c32-a0 ccu-post7-full-c32-a4 ccu-post7-full-c16-a8)
stream_ccu_arms=(historical-aiv historical-ccu ccu-lookahead4 ccu-post7-balance ccu-post7-stripe1 ccu-post7-stripe8 ccu-post7-rolling ccu-post7-stream ccu-post7-stream1 ccu-post7-stream8 ccu-post7-c8-a0 ccu-post7-c8-a4 ccu-post7-c8-a8 ccu-post7-c16-a4 ccu-post7-c16-a8 ccu-post7-c16-a15 ccu-post7-c32-a0 ccu-post7-c32-a4 ccu-post7-c32-a8 ccu-post7-c32-a15)
scale_ccu_arms=(historical-aiv historical-ccu ccu-lookahead4 ccu-post6-overlap ccu-post6-balance ccu-post7-overlap ccu-post7-balance ccu-post7-pivot)
flow_ccu_arms=(historical-aiv historical-ccu ccu-lookahead4 ccu-post6-publish ccu-post6-fastchain ccu-post6-overlap ccu-post6-gsa8 ccu-post6-flow ccu-post6-credit16)
post_ccu_arms=(historical-aiv historical-ccu ccu-lookahead4 ccu-mix4-tail ccu-mix4-tail-rolling ccu-post4-tail ccu-post4-tail-rolling ccu-post4-stripe ccu-post4-stream ccu-post6-stream ccu-post6-chain ccu-post6-reset ccu-post6-rotate ccu-post6-publish ccu-post6-fastchain ccu-post6-align)
mode=
hybrid_plan=--hybrid
case ${1:-} in
    --unified-ccu) [[ $# == 2 && $2 =~ ^[0-7]$ ]] || usage; mode=--hybrid-ccu; hybrid_plan=--unified; card=$2 ;;
    --tail-ccu) [[ $# == 2 && $2 =~ ^[0-7]$ ]] || usage; mode=--hybrid-ccu; hybrid_plan=--tail; card=$2 ;;
    --compare|--resume|--archive)
        [[ $# == 2 ]] || usage
        mode=$1
        if [[ $2 == /* ]]; then
            prior=$2
        elif [[ $2 =~ ^b16-lifetch-ccu-npu[0-7]\.[[:alnum:]]+$ ]]; then
            prior="$work/$2"
        else
            echo "Specify an absolute run directory or its exact b16-lifetch-ccu-npuN.* basename" >&2
            exit 2
        fi
        [[ -d "$prior" ]] || { echo "Run directory missing: $prior" >&2; exit 1; }
        prior=$(cd "$prior" && pwd)
        if [[ -f $prior/official-ccu || -f $prior/pipeline-ccu || -f $prior/hybrid-ccu ]]; then
            if [[ ( -e $prior/official-ccu && -e $prior/pipeline-ccu ) ||
                  ( -e $prior/hybrid-ccu && ( -e $prior/official-ccu || -e $prior/pipeline-ccu ) ) ]]; then
                echo "Ambiguous official suite markers" >&2; exit 1
            fi
            case $mode in
                --archive) b16_archive_post "$prior" ;;
                --compare)
                    py=$(find_python 'import numpy') || { echo "Comparison requires Python with NumPy" >&2; exit 1; }
                    "$py" "$support/b16_official.py" compare "$prior" ;;
                *) echo "Official synthetic cases do not use snapshot resume" >&2; exit 2 ;;
            esac
            exit 0
        fi
        if [[ -e $prior/fast-ccu && ( ! -s $prior/fast-ccu || -e $prior/bank-ccu || -e $prior/stripe-ccu || -e $prior/stream-ccu || -e $prior/scale-ccu || -e $prior/post-ccu || -e $prior/flow-ccu ) ]]; then
            echo "Missing or ambiguous fast suite marker" >&2
            exit 1
        fi
        if [[ -e $prior/bank-ccu && ( ! -s $prior/bank-ccu || -e $prior/stripe-ccu || -e $prior/stream-ccu || -e $prior/scale-ccu || -e $prior/post-ccu || -e $prior/flow-ccu ) ]]; then
            echo "Missing or ambiguous bank suite marker" >&2
            exit 1
        fi
        if [[ -e $prior/stripe-ccu && ( ! -s $prior/stripe-ccu || -e $prior/stream-ccu || -e $prior/scale-ccu || -e $prior/post-ccu || -e $prior/flow-ccu ) ]]; then
            echo "Missing or ambiguous stripe suite marker" >&2
            exit 1
        fi
        if [[ -e $prior/stream-ccu && ( ! -s $prior/stream-ccu || -e $prior/scale-ccu || -e $prior/post-ccu || -e $prior/flow-ccu ) ]]; then
            echo "Missing or ambiguous stream suite marker" >&2
            exit 1
        fi
        if [[ -e $prior/scale-ccu && ( ! -s $prior/scale-ccu || -e $prior/post-ccu || -e $prior/flow-ccu ) ]]; then
            echo "Missing or ambiguous scale suite marker" >&2
            exit 1
        fi
        if [[ -e $prior/flow-ccu && ( ! -s $prior/flow-ccu || -e $prior/post-ccu ) ]]; then
            echo "Missing or ambiguous flow suite marker" >&2
            exit 1
        fi
        # Legacy 14-arm runs have an empty marker. Never downgrade a new
        # comparison to a smaller suite when its last two records are lost.
        if [[ -f $prior/post-ccu && ! -s $prior/post-ccu && ! -e $prior/ccu-post6-fastchain.json && ! -e $prior/ccu-post6-align.json ]]; then
            post_ccu_arms=("${post_ccu_arms[@]:0:14}")
        fi
        if [[ $mode == --archive ]]; then
            [[ ${prior##*/} =~ ^b16-lifetch-ccu-npu[0-7]\.[[:alnum:]]+$ ]] || usage
            b16_archive_post "$prior"
            exit 0
        fi
        archived_arms=("${standard_arms[@]}")
        report=compare
        if [[ -f "$prior/fast-ccu" ]]; then
            archived_arms=("${fast_ccu_arms[@]}")
            report=compare-fast-ccu
        elif [[ -f "$prior/bank-ccu" ]]; then
            archived_arms=("${bank_ccu_arms[@]}")
            report=compare-bank-ccu
        elif [[ -f "$prior/stripe-ccu" ]]; then
            archived_arms=("${stripe_ccu_arms[@]}")
            report=compare-stripe-ccu
        elif [[ -f "$prior/stream-ccu" ]]; then
            archived_arms=("${stream_ccu_arms[@]}")
            report=compare-stream-ccu
        elif [[ -f "$prior/scale-ccu" ]]; then
            archived_arms=("${scale_ccu_arms[@]}")
            report=compare-scale-ccu
        elif [[ -f "$prior/flow-ccu" ]]; then
            archived_arms=("${flow_ccu_arms[@]}")
            report=compare-flow-ccu
        elif [[ -f "$prior/post-ccu" ]]; then
            archived_arms=("${post_ccu_arms[@]}")
            report=compare-post-ccu
        elif [[ -f "$prior/mix-ccu" ]]; then
            archived_arms=("${mix_ccu_arms[@]}")
            report=compare-mix-ccu
        elif [[ -f "$prior/split-first" ]]; then
            archived_arms=("${split_first_arms[@]}")
            report=compare-split-first
        elif [[ -f "$prior/targeted" ]]; then
            archived_arms=("${targeted_arms[@]}")
            report=compare-targeted
        elif [[ -f "$prior/optimized" ]]; then
            archived_arms=("${optimized_arms[@]}")
            report=compare-optimized
        elif [[ -f "$prior/persistent" ]]; then
            archived_arms=("${persistent_arms[@]}")
            report=compare-persistent
        elif [[ -f "$prior/root-cause" ]]; then
            archived_arms=("${cause_arms[@]}")
            report=compare-root-cause
        elif [[ -e "$prior/historical-aiv.log" || -e "$prior/historical-aiv.json" ]]; then
            archived_arms=("${audit_arms[@]}")
            report=compare-audit
        elif [[ -e "$prior/ccu-serial4.log" || -e "$prior/ccu-serial4.json" ]]; then
            archived_arms=("${optimization_arms[@]}")
            report=compare-optimization
        fi
        compare_args=("$report")
        for arm in "${archived_arms[@]}"; do
            [[ -s "$prior/$arm.json" ]] || { echo "Missing result: $prior/$arm.json" >&2; exit 1; }
            compare_args+=("$prior/$arm.json")
        done
        py=$(find_python 'import numpy') || { echo "Comparison requires Python with NumPy; set PEER_REPLAY_PYTHON" >&2; exit 1; }
        compare_args+=(--out "$prior/compare.json")
        if [[ $mode == --resume && $report == compare ]]; then compare_args+=(--require-logical-match); fi
        if "$py" "$probe" "${compare_args[@]}"; then
            echo "COMPARE_JSON=$prior/compare.json"
            exit 0
        else
            rc=$?
            if [[ $mode != --resume || $rc != 3 ]]; then exit "$rc"; fi
        fi

        # Only incomplete legacy comparison evidence can fall through to a new measurement.
        [[ -r "$prior/run.log" ]] || { echo "Cannot resume without $prior/run.log" >&2; exit 1; }
        card=$(awk '/^PHYSICAL_NPU=/ { n++; print $1 } END { if (n != 1) exit 1 }' "$prior/run.log") ||
            { echo "Expected one PHYSICAL_NPU record in $prior/run.log" >&2; exit 1; }
        card=${card#PHYSICAL_NPU=}
        [[ "$card" =~ ^[0-7]$ ]] || { echo "Invalid recorded physical NPU: $card" >&2; exit 1; }
        archived_card=$("$py" -c 'import json, sys; print(json.load(open(sys.argv[1]))["identity"]["physical_npu"])' "$prior/aiv.json")
        [[ "$archived_card" == "$card" ]] || { echo "Archived NPU $archived_card differs from log NPU $card" >&2; exit 1; }
        snapshot=$(awk '/^INPUT G7 Q4 BS20 donor_phase=2 snapshot=/ {
            sub(/^INPUT G7 Q4 BS20 donor_phase=2 snapshot=/, ""); print; n++
        } END { if (n != 1) exit 1 }' "$prior/run.log") ||
            { echo "Expected one G7 BS20 donor_phase=2 snapshot in $prior/run.log" >&2; exit 1; }
        [[ -n "$snapshot" && -e "$snapshot" ]] || { echo "Recorded snapshot is missing: $snapshot" >&2; exit 1; }
        export CCU_LIFETCH_INPUT="$snapshot"
        echo "RESUME previous=$prior physical_NPU=$card snapshot=$snapshot"
        ;;
    --optimize|--audit|--root-cause|--persistent|--optimized|--targeted|--split-first|--mix-ccu|--post-ccu|--flow-ccu|--scale-ccu|--stream-ccu|--stripe-ccu|--bank-ccu|--fast-ccu|--official-ccu|--pipeline-ccu|--hybrid-ccu) [[ $# == 2 && $2 =~ ^[0-7]$ ]] || usage; mode=$1; card=$2 ;;
    [0-7]) [[ $# == 1 ]] || usage; card=$1 ;;
    *) usage ;;
esac
gated_run=0
official_run=0
if [[ $mode == --official-ccu || $mode == --pipeline-ccu || $mode == --hybrid-ccu ]]; then official_run=1; fi
tuning_run=0
if [[ $mode == --stream-ccu || $mode == --stripe-ccu || $mode == --bank-ccu || $mode == --fast-ccu || $official_run == 1 ]]; then tuning_run=1; fi
post_run=0
if [[ $mode == --flow-ccu || $mode == --scale-ccu || $tuning_run == 1 ]]; then gated_run=1; fi
if [[ $mode == --post-ccu || $gated_run == 1 ]]; then post_run=1; fi
mkdir -p "$work"
run=$(mktemp -d "$work/b16-lifetch-ccu-npu$card.XXXXXX")
echo "RUN_LOG=$run/run.log"
if [[ $post_run == 1 ]]; then
    exec 8>&1 9>&2
    exec > >(tee "$run/run.log" && touch "$run/.logged") 2>&1
    archive_run=1
else
    exec > >(tee "$run/run.log") 2>&1
fi
stage=setup
trap 'rc=$?; echo "FAILED stage=$stage rc=$rc RUN_LOG=$run/run.log" >&2' ERR
if [[ $mode == --optimized || $mode == --targeted || $mode == --split-first || $mode == --*-ccu ]]; then
    git -C "$repo" status --short --branch
    [[ -z $(git -C "$repo" status --porcelain) ]] || { echo "Require a clean KVIP checkout" >&2; exit 1; }
    echo "KVIP_REVISION=$(git -C "$repo" rev-parse HEAD)"
fi

for root in "${ASCEND_HOME_PATH:-}" "${ASCEND_CANN_PACKAGE_PATH:-}" /usr/local/Ascend/cann-9.2.0 /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/cann; do
    if [[ -n "$root" && -f "$root/include/acl/acl.h" ]]; then break; fi
done
[[ -f "$root/include/acl/acl.h" ]] || { echo "Missing CANN headers; run inside the serving container" >&2; exit 1; }
if [[ -r "$root/set_env.sh" ]]; then
    set +u
    source "$root/set_env.sh"
    set -u
fi
export ASCEND_HOME_PATH="$root" ASCEND_CANN_PACKAGE_PATH="$root"
py=$(find_python 'from hashlib import file_digest; import numpy, torch, torch_npu, acl') ||
    { echo "Need serving Python 3.11+ with numpy, torch, torch_npu and acl; set PEER_REPLAY_PYTHON" >&2; exit 1; }

export PYTHONPATH="$repo/python:$support${PYTHONPATH:+:$PYTHONPATH}"
stage=input
if [[ $official_run == 1 ]]; then
    [[ -z ${KVAF_CPU_SERVICE_ADDR:-} ]] || { echo "Unset KVAF_CPU_SERVICE_ADDR for local CPU Pull" >&2; exit 1; }
    snapshot=
else
snapshot=${CCU_LIFETCH_INPUT:-}
if [[ -z "$snapshot" ]]; then
    data=$(dirname "$work")
    for p in "$work"/peer-inputs/case*-r2-g7 "$work"/lifetch-real-suite/case*-r2-g7 \
            "${PEER_SUITE_ROOT:-$data/lifetch-real-suite}"/case*-r2-g7 \
            /home/x00965276/KVIP/lifetch-real-suite/case*-r2-g7; do
        if [[ -s "$p/dp0/series.json" && -s "$p/dp7/round0001/group007/scores.npz" ]]; then snapshot=$p; break; fi
    done
fi
if [[ -z "$snapshot" ]]; then
    for p in "$work"/skip-results.*/g7-input "$work"/peer-baseline/fixed-q4-four-ranks-one-block.*/g7/donors; do
        if [[ -s "$p/manifest.json" || -s "$p/source.json" ]]; then snapshot=$p; break; fi
    done
fi
if [[ -z "$snapshot" ]]; then
    snapshot=$(PEER_TRACE_SOURCE_HOST="${PEER_TRACE_SOURCE_HOST:-${B20_SSH_HOST:-a5-20}}" \
        PYTHON="$py" bash "$support/b16_g7_capture.sh" "$work" "$run")
fi
[[ -e "$snapshot" ]] || { echo "Missing G7 capture: $snapshot" >&2; exit 1; }
echo "INPUT G7 Q4 BS20 donor_phase=2 snapshot=$snapshot"
if [[ -f "$snapshot/dp0/series.json" ]]; then
    "$py" - "$snapshot" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
from workloads import select_series

refs = select_series(Path(sys.argv[1]), 7, (1, 1))
if [r.dp_rank for r in refs] != list(range(8)):
    raise ValueError("G7 needs the original eight DP ranks")
requests = [(r.dp_rank, request, owner) for r in refs for request, owner in r.request_signature]
archives = [json.loads(r.manifest_path.read_text())["archive"]["sha256"] for r in refs]
source_id = hashlib.sha256(json.dumps([7, 2, requests, archives], separators=(",", ":")).encode()).hexdigest()
if source_id != "e444e32559b4b59e98d41ea2e2ff31965441706c9d9f75ab8e1fab9b357f0989":
    raise ValueError(f"G7 requests or archives differ from the B16 reference: {source_id}")
print(f"INPUT_MANIFEST_SHA256={source_id} captured_rows={len(requests)}")
PY
fi
fi
export TASK_QUEUE_ENABLE=0
stage=card
export ASCEND_RT_VISIBLE_DEVICES="$card"
if [[ $post_run == 1 ]]; then
    "$py" "$support/b16_card_probe.py" "$card" "$run/soc"
else
    "$py" "$support/b16_card_probe.py" "$card"
fi

audit_operator=0
if [[ $mode == --audit || $mode == --root-cause || $mode == --persistent || $mode == --optimized || $mode == --targeted || $mode == --split-first || $mode == --*-ccu ]]; then
    audit_operator=1
    stage=operator_sources
    if [[ $official_run == 1 ]]; then
        if [[ $mode == --hybrid-ccu ]]; then
            "$py" "$support/b16_official.py" prepare "$run" "$hybrid_plan"
        elif [[ $mode == --pipeline-ccu ]]; then
            "$py" "$support/b16_official.py" prepare "$run" --pipeline
        else
            "$py" "$support/b16_official.py" prepare "$run"
        fi
    elif [[ $mode == --fast-ccu ]]; then
        "$py" "$probe" prepare-audit "$run/operators" --targeted --fast-ccu
    elif [[ $mode == --targeted || $mode == --split-first || $mode == --*-ccu ]]; then
        "$py" "$probe" prepare-audit "$run/operators" --targeted
    else
        "$py" "$probe" prepare-audit "$run/operators"
    fi
fi

stage=kvaf_source
revision=612aac3610ab2e957fa9a0b9e2fbd80edd907218
src="$run/KVAF"
git -c http.version=HTTP/1.1 clone --quiet --depth 1 -b test/b16-get656-v1 https://gitcode.com/CacheOS/KVAF.git "$src"
actual=$(git -C "$src" rev-parse HEAD)
[[ "$actual" == "$revision" ]] || { echo "KVAF expected $revision, got $actual" >&2; exit 1; }
if [[ $tuning_run == 1 ]]; then
    stage=stream_preflight
    git -C "$src" status --short --branch
    [[ -z $(git -C "$src" status --porcelain=v1 --untracked-files=all) ]] ||
        { echo "Expected clean KVAF sources before applying the pinned patches" >&2; exit 1; }
    # Minimal serving images have Bash's HOSTNAME but no hostname executable.
    # A failed substitution inside echo would trigger the ERR trap and continue.
    echo "STREAM_BUILD host=${HOSTNAME:-unknown} soc=$(<"$run/soc") cann=$(cd "$root" && pwd -P) kvaf=$actual"
    cmake --version | sed -n '1p'
    "${CXX:-c++}" --version | sed -n '1p' || true
    if [[ -r /usr/local/Ascend/driver/version.info ]]; then
        sed -n '1s/^/STREAM_DRIVER /p' /usr/local/Ascend/driver/version.info
    fi
    "$py" - <<'PY'
from importlib.metadata import PackageNotFoundError, version
import sys

print(f"STREAM_PYTHON version={sys.version.split()[0]} executable={sys.executable}")
for package in ("numpy", "torch", "torch-npu"):
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "unknown"
    print(f"STREAM_PACKAGE name={package} version={installed}")
PY
    stage=kvaf_source
fi
for patch in kvaf-main-fused-device kvaf-main-fused-resources kvaf-prepared-get-lease kvaf-live-descriptors; do
    git -C "$src" apply "$repo/scripts/patches/$patch.patch"
done
if [[ $mode == --optimized || $mode == --targeted || $mode == --split-first || $mode == --*-ccu ]]; then
    stage=ccu_sdk
    patch="$repo/scripts/patches/kvaf-ccu-lookahead.patch"
    git -C "$src" apply --check "$patch"
    git -C "$src" apply "$patch"
    echo "KVAF_BASE=$revision LOOKAHEAD_PATCH_SHA256=$(sha256sum "$patch" | cut -d' ' -f1)"
fi
if [[ $mode == --targeted || $mode == --split-first || $mode == --*-ccu ]]; then
    ccu_patches=(kvaf-ccu-ready-wait kvaf-ccu-worker-lookahead)
    if [[ $mode == --split-first || $mode == --*-ccu ]]; then ccu_patches+=(kvaf-ccu-rolling-cke); fi
    if [[ $mode == --*-ccu ]]; then
        ccu_patches+=(kvaf-ccu-tail kvaf-ccu-mix-device kvaf-ccu-mix-host kvaf-ccu-die-init kvaf-ccu-split-entry kvaf-ccu-post-stripe kvaf-ccu-post-chain)
    fi
    if [[ $gated_run == 1 ]]; then ccu_patches+=(kvaf-ccu-post-flow); fi
    if [[ $mode == --scale-ccu || $tuning_run == 1 ]]; then ccu_patches+=(kvaf-ccu-post-scale); fi
    if [[ $tuning_run == 1 ]]; then ccu_patches+=(kvaf-ccu-post-stream kvaf-ccu-post-tune); fi
    if [[ $mode == --fast-ccu || $official_run == 1 ]]; then ccu_patches+=(kvaf-ccu-post-prefetch); fi
    if [[ $official_run == 1 ]]; then ccu_patches+=(kvaf-ccu-post-official); fi
    if [[ $hybrid_plan == --tail ]]; then ccu_patches+=(kvaf-ccu-worker-fanin); fi
    for name in "${ccu_patches[@]}"; do
        patch="$repo/scripts/patches/$name.patch"
        git -C "$src" apply "$patch"
        echo "TARGETED_SDK patch=$name sha256=$(sha256sum "$patch" | cut -d' ' -f1)"
    done
fi
git -C "$src" apply "$repo/scripts/patches/kvaf-aiv-put-teardown.patch"
cpu_pull_seed=OFF
if [[ ( $mode == --optimized || $mode == --targeted || $mode == --split-first || $mode == --*-ccu ) && -z ${KVAF_CPU_SERVICE_ADDR:-} ]]; then
    cpu_pull_seed=ON
    patch="$repo/scripts/patches/kvaf-cpu-pull-target-teardown.patch"
    git -C "$src" apply "$patch"
    echo "CPU_PULL_TEARDOWN_PATCH_SHA256=$(sha256sum "$patch" | cut -d' ' -f1)"
fi

stage=build
# Build a single package containing both direct GET backends and the common PUT path.
build="$src/build-npu"
echo "BUILD_LOG=$run/build.log"
if [[ $cpu_pull_seed == ON ]]; then
    BOOST_INCLUDEDIR=$(PYTHON="$py" bash "$repo/tests/operators/lifetch/pr55_boost_headers.sh" \
        "$work/fused-scan-sources" "$src" "$root" "$repo" "$(git -C "$repo" rev-parse HEAD)") || exit $?
    export BOOST_INCLUDEDIR
fi
options=(-DKVAF_ENABLE_AIV_BATCH_GET=ON -DKVAF_ENABLE_AIV_BATCH_PUT=ON -DKVAF_ENABLE_CCU_BATCH_GET=ON
         -DKVAF_ENABLE_NPU_PULL=OFF "-DKVAF_ENABLE_CPU_OFFLOAD=$cpu_pull_seed" -DKVAF_ENABLE_AICPU_URMA=OFF
         -DKVAF_BUILD_REMOTE_CPU_SERVICE=OFF -DBUILD_TESTING=OFF -DKVAF_BUILD_PYTHON=ON)
if ! "$py" -m pybind11 --cmakedir >/dev/null 2>&1; then
    for wheel in "$work"/peer-baseline/*/pybind11-*.whl "$work"/wheels/pybind11-*.whl; do
        [[ -r "$wheel" ]] || continue
        "$py" -m pip install --no-deps --no-index --target "$run/build-python" "$wheel" >>"$run/build.log" 2>&1
        break
    done
    export PYTHONPATH="$run/build-python:$PYTHONPATH"
    if ! "$py" -m pybind11 --cmakedir >/dev/null 2>&1; then
        "$py" -m pip install --no-deps --target "$run/build-python" pybind11 >>"$run/build.log" 2>&1 ||
            { tail -20 "$run/build.log" >&2; exit 1; }
    fi
fi
if ! cmake -S "$src" -B "$build" "-DCMAKE_BUILD_TYPE=Release" "-DPython_EXECUTABLE=$py" \
        "-DASCEND_CANN_PACKAGE_PATH=$root" "${options[@]}" >>"$run/build.log" 2>&1 ||
   ! cmake --build "$build" --parallel 4 >>"$run/build.log" 2>&1; then
    tail -40 "$run/build.log" >&2; exit 1
fi
export PYTHONPATH="$build/python:$PYTHONPATH"

if [[ $post_run == 1 ]]; then
    # The compiler and donor expansion must finish before a peer or a worker
    # holding a torch.npu context starts. Neither stage is part of graph timing.
    b16_prepare_post() {
        local status=0
        local memory="$run/$stage.memory.json"
        "$py" -S "$support/b16_memory.py" before "$memory" || true
        "$py" "$@" || status=$?
        "$py" -S "$support/b16_memory.py" after "$memory" || true
        return "$status"
    }
    stage=prebuild_post
    prebuild_args=(prebuild-post "$run/operators" "$build" "$(cat "$run/soc")")
    if [[ $mode == --fast-ccu || $official_run == 1 ]]; then prebuild_args+=(--fast-ccu); fi
    b16_prepare_post "$probe" "${prebuild_args[@]}"
    if [[ $official_run != 1 ]]; then
        stage=prepare_post_inputs
        b16_prepare_post "$support/b16_post_inputs.py" "$snapshot" "$run/operators/post-inputs"
    fi
fi

stage=peer
peer=${KVAF_CPU_SERVICE_ADDR:-}
if [[ -z "$peer" ]]; then
    # Reuse the UMDK headers/lib path from a local validated CPU build when available.
    for cache in "$work"/peer-baseline/KVAF-*/build-cpu/CMakeCache.txt "$work"/fused-scan-sources/unified-sdk-*/build-cpu/CMakeCache.txt; do
        [[ -r "$cache" ]] || continue
        u=$(sed -n 's/^KVAF_URMA_ROOT:[^=]*=//p' "$cache")
        lib=$(sed -n 's/^KVAF_URMA_LIBRARY:[^=]*=//p' "$cache")
        [[ -r "$u/include/urma_api.h" ]] || continue
        export KVAF_UMDK_ROOT="${KVAF_UMDK_ROOT:-$u}"
        if [[ -r "$lib" ]]; then export KVAF_URMA_LIBRARY="${KVAF_URMA_LIBRARY:-$lib}"; fi
        break
    done
    export KVAF_UMDK_ROOT="${KVAF_UMDK_ROOT:-$run/umdk}"
    bash "$src/build.sh" cpu --jobs 4 >>"$run/build.log" 2>&1 || { tail -40 "$run/build.log" >&2; exit 1; }
    port=$("$py" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
    service="$src/build-cpu/runtime/kvaf_cpu_service"
    peer="127.0.0.1:$port"
    pid=
    b16_worker_pid=
    trap b16_stop_children EXIT
    if [[ $cpu_pull_seed == ON ]]; then
        echo "PEER_SETUP scope=per_arm address=$peer"
    else
        echo "PEER_SETUP scope=shared_run address=$peer"
        b16_start_owned_peer "$service" "$port" "$run/peer.log" shared
    fi
else
    echo "PEER_SETUP scope=external address=$peer"
fi
export KVAF_CCU_EXEC_MODE=loop KVAF_CCU_RESOLVER=aiv KVAF_CCU_PIPELINE=1 KVAF_CCU_AIV_CORES=2 KVAF_CCU_WORKERS=0
export KVAF_CCU_VERBOSE=1

args=(--snapshot "$snapshot" --group 7 --batch 20 --donor-phase 2 --kvaf-root "$src" --peer "$peer" --device 0 --physical-device "$card")
echo "TEST kvip=$(git -C "$repo" rev-parse HEAD) kvaf=$revision peer=$peer physical_NPU=$card"
arms=("${standard_arms[@]}")
if [[ $official_run == 1 ]]; then
    probe="$support/b16_official.py"
    args=(--kvaf-root "$src" --peer "$peer" --physical-device "$card" --audit-root "$run/operators")
    echo "FIXTURE_SETUP backend=cpu_pull peer=local"
elif [[ $mode == --optimize ]]; then
    arms=("${optimization_arms[@]}")
    args+=(--diagnostics)
elif [[ $mode == --optimized || $mode == --targeted || $mode == --split-first || $mode == --*-ccu ]]; then
    touch "$run/${mode#--}"
    if [[ $mode == --fast-ccu ]]; then
        arms=("${fast_ccu_arms[@]}")
        printf '%s\n' "${arms[@]}" >"$run/fast-ccu"
        args+=(--fast-ccu)
    elif [[ $mode == --bank-ccu ]]; then
        arms=("${bank_ccu_arms[@]}")
        printf '%s\n' "${arms[@]}" >"$run/bank-ccu"
        args+=(--bank-ccu)
    elif [[ $mode == --stripe-ccu ]]; then
        arms=("${stripe_ccu_arms[@]}")
        printf '%s\n' "${arms[@]}" >"$run/stripe-ccu"
        args+=(--stripe-ccu)
    elif [[ $tuning_run == 1 ]]; then
        arms=("${stream_ccu_arms[@]}")
        printf '%s\n' "${arms[@]}" >"$run/stream-ccu"
        args+=(--stream-ccu)
    elif [[ $mode == --scale-ccu ]]; then
        arms=("${scale_ccu_arms[@]}")
        printf '%s\n' "${arms[@]}" >"$run/scale-ccu"
        args+=(--scale-ccu)
    elif [[ $mode == --flow-ccu ]]; then
        arms=("${flow_ccu_arms[@]}")
        printf '%s\n' "${arms[@]}" >"$run/flow-ccu"
        args+=(--flow-ccu)
    elif [[ $mode == --post-ccu ]]; then
        arms=("${post_ccu_arms[@]}")
        printf '%s\n' "${arms[@]}" >"$run/post-ccu"
        args+=(--post-ccu)
    elif [[ $mode == --mix-ccu ]]; then
        arms=("${mix_ccu_arms[@]}")
        args+=(--mix-ccu)
    elif [[ $mode == --split-first ]]; then
        arms=("${split_first_arms[@]}")
        args+=(--split-first)
    elif [[ $mode == --targeted ]]; then
        arms=("${targeted_arms[@]}")
        args+=(--targeted)
    else
        arms=("${optimized_arms[@]}")
    fi
    args+=(--persistent-suite --audit-root "$run/operators")
    if [[ $cpu_pull_seed == ON ]]; then
        args+=(--cpu-pull-seed)
        echo "FIXTURE_SETUP backend=cpu_pull peer=local"
    else
        echo "FIXTURE_SETUP backend=aiv_put peer=external"
    fi
elif [[ $mode == --persistent ]]; then
    touch "$run/persistent"
    arms=("${persistent_arms[@]}")
    args+=(--persistent-suite --audit-root "$run/operators")
elif [[ $mode == --root-cause ]]; then
    touch "$run/root-cause"
    arms=("${cause_arms[@]}")
    args+=(--root-cause --audit-root "$run/operators")
elif [[ $mode == --audit ]]; then
    arms=("${audit_arms[@]}")
    args+=(--audit-root "$run/operators")
fi
b16_measure_arm() {
    local run=$1 key=$2 arm arm_args peer_log runner deadline probe_args rc
    arm=${key#historical-}
    arm_args=("${args[@]}")
    if ((audit_operator)); then arm_args+=(--audit-log "$run/$key.log"); fi
    if [[ $key != "$arm" ]]; then arm_args+=(--historical); fi
    if [[ $post_run == 1 ]]; then
        "$py" -S "$support/b16_memory.py" before "$run/$key.memory.json" || true
    fi
    if [[ $cpu_pull_seed == ON ]]; then
        stage="peer_$key"
        peer_log="$run/$key.peer.log"
        b16_start_owned_peer "$service" "$port" "$peer_log" "$key"
    fi
    stage=$key
    echo "RUN arm=$key LOG=$run/$key.log"
    runner=("$py")
    deadline=0
    # A stalled device memory wait has no per-wait timeout on the 950.
    if [[ $gated_run == 1 || $arm == ccu-persistent* || $arm == ccu-lookahead* || $arm == ccu-prepared* || $arm == ccu-early* || $arm == ccu-worker* || $arm == ccu-split-first* || $arm == ccu-rolling* || $arm == ccu-mix* || $arm == ccu-post* ]]; then
        deadline=900
        if [[ $cpu_pull_seed == OFF ]]; then runner=(timeout --kill-after=10s 15m "$py"); fi
    fi
    probe_args=(-X faulthandler "$probe" run --arm "$arm" "${arm_args[@]}" --out "$run/$key.json")
    rc=0
    if [[ $cpu_pull_seed == ON && $post_run == 1 && $arm == ccu* ]]; then
        b16_run_ccu_worker "$run" "$deadline" "$key" "$service" "$port" "$py" "${probe_args[@]}" || rc=$?
    else
        if [[ $cpu_pull_seed == ON ]]; then runner=(b16_run_seed_worker "$run" "$deadline" "$py"); fi
        "${runner[@]}" "${probe_args[@]}" >"$run/$key.log" 2>&1 || rc=$?
    fi
    if ((rc != 0)) && [[ $cpu_pull_seed == ON ]]; then b16_stop_owned_peer; fi
    if [[ $post_run == 1 ]]; then
        "$py" -S "$support/b16_memory.py" after "$run/$key.memory.json" || true
    fi
    if ((rc == 0)); then
        if [[ $cpu_pull_seed == ON ]]; then
            b16_finish_owned_peer "$key" "$peer_log"
            grep '^FIXTURE_DDR_READY backend=cpu_pull .*source_closed=1$' "$run/$key.log"
        fi
        grep '^ACTIVE_NPU=' "$run/$key.log"
        if [[ $tuning_run == 1 ]]; then
            grep -E '^\[KVAF\] (PEER_LINK_EID_SELECTED|GET_FE_SELECTION) |^STREAM_PEER_NUMA ' "$run/$key.log" || true
        fi
        grep -E '^\[KVAF_CCU\] (DRIVER_API|INIT_CKE|MISSION|READY) ' "$run/$key.log" || true
        if ((audit_operator)); then grep '^OPERATOR ' "$run/$key.log"; fi
        grep '^RESULT ' "$run/$key.log"
        if [[ $mode == --optimize ]]; then grep '^STAGE ' "$run/$key.log" || true; fi
        if [[ $mode == --root-cause || $mode == --persistent || $mode == --optimized || $mode == --targeted || $mode == --split-first || $mode == --*-ccu ]]; then
            grep '^LIFetchV2 library=' "$run/$key.log"
            grep '^TRANSPORT ' "$run/$key.log" || true
        fi
        if [[ $mode == --persistent || $mode == --optimized || $mode == --targeted || $mode == --split-first || $mode == --*-ccu ]]; then grep '^CAPTURE ' "$run/$key.log"; fi
    else
        if [[ $cpu_pull_seed == ON ]]; then
            echo "PEER_LOG arm=$key LOG=$peer_log" >&2
            if [[ -r "$peer_log" ]]; then tail -30 "$peer_log" >&2; fi
        fi
        if [[ -r "$run/$key.log" ]]; then tail -60 "$run/$key.log" >&2; fi
        if [[ $post_run == 1 ]]; then b16_ccu_driver_detail "$run/$key.log" "$run/${mode#--}" >&2 || true; fi
        echo "FAILED arm=$key rc=$rc LOG=$run/$key.log RUN_LOG=$run/run.log" >&2
        exit "$rc"
    fi
}

b16_hybrid_pass() {
    local folder=$1 phase=$2 name key
    local -a row
    while read -r -a row <&6; do
        name=${row[0]}
        mkdir "$folder/$name"
        echo "HYBRID_CASE phase=$phase case=$name arms=${row[*]:1}"
        for key in "${row[@]:1}"; do
            b16_measure_arm "$folder/$name" "$key"
        done
    done 6<"$folder/hybrid-ccu"
}

if [[ $mode == --hybrid-ccu ]]; then
    b16_hybrid_pass "$run" screen
    stage=select
    "$py" "$probe" select "$run"
    b16_hybrid_pass "$run/confirm" confirm
    stage=compare
    "$py" "$probe" compare "$run"
elif [[ $official_run == 1 ]]; then
    while read -r name first second third <&6; do
        mkdir "$run/$name"
        echo "OFFICIAL_CASE case=$name first=$first second=$second"
        b16_measure_arm "$run/$name" "$first"
        b16_measure_arm "$run/$name" "$second"
        if [[ -n $third ]]; then b16_measure_arm "$run/$name" "$third"; fi
        stage=pair
        "$py" "$probe" pair "$run/$name"
    done 6<"$run/${mode#--}"
    stage=compare
    "$py" "$probe" compare "$run"
else
records=()
for key in "${arms[@]}"; do
    records+=("$run/$key.json")
    b16_measure_arm "$run" "$key"
done
stage=compare
if [[ $mode == --targeted || $mode == --split-first || $mode == --*-ccu ]]; then
    compare_args=("compare-${mode#--}" "${records[@]}" --out "$run/compare.json")
elif [[ $mode == --optimized ]]; then
    compare_args=(compare-optimized "${records[@]}" --out "$run/compare.json")
elif [[ $mode == --persistent ]]; then
    compare_args=(compare-persistent "${records[@]}" --out "$run/compare.json")
elif [[ $mode == --root-cause ]]; then
    compare_args=(compare-root-cause "${records[@]}" --out "$run/compare.json")
elif [[ $mode == --audit ]]; then
    compare_args=(compare-audit "${records[@]}" --out "$run/compare.json")
elif [[ $mode == --optimize ]]; then
    compare_args=(compare-optimization "${records[@]}" --out "$run/compare.json")
else
    compare_args=(compare "${records[@]}" --out "$run/compare.json")
fi
if [[ ${mode:-} == --resume ]]; then
    "$py" - "$prior/aiv.json" "$run/aiv.json" <<'PYTHON'
import json
import sys

with open(sys.argv[1]) as old, open(sys.argv[2]) as new:
    old_input = json.load(old)["identity"]["operands_sha256"]
    new_input = json.load(new)["identity"]["operands_sha256"]
if old_input != new_input:
    raise SystemExit("Resumed snapshot operands differ from the archived run")
PYTHON
    compare_args+=(--require-logical-match)
fi
"$py" "$probe" "${compare_args[@]}"
if [[ $tuning_run == 1 ]]; then
    stage=select
    suite=${mode#--}
    choice=$("$py" -S -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["tuning"]["selected"])' "$run/compare.json" "${suite//-/_}")
    [[ $choice == ccu-post7-* && " ${arms[*]} " == *" $choice "* ]] || { echo "Invalid tuning selection" >&2; exit 1; }
    # Fresh processes in reverse order. Keep all original measurements.
    mkdir "$run/confirm"
    printf '%s\n' "$choice" >"$run/confirm/selected"
    if [[ $mode != --fast-ccu ]]; then cp "$run/post6-get.npz" "$run/confirm/post6-get.npz"; fi
    echo "STREAM_CCU_REPEAT arm=$choice order=ccu,aiv"
    b16_measure_arm "$run/confirm" "$choice"
    b16_measure_arm "$run/confirm" historical-aiv
    stage=confirm
    "$py" "$probe" "${compare_args[@]}" >"$run/confirm/compare.log"
    grep -E '^(STREAM_CCU_CONFIRM |STRIPE_CCU_PHASE round=confirm )' "$run/confirm/compare.log"
fi
stage=trace
if [[ $post_run == 1 && -s $run/compare.json ]]; then
    trace_records=("$run/historical-aiv.json" "$run/ccu-post6-stream.json" "$run/ccu-post6-publish.json"
                   "$run/ccu-post6-fastchain.json" "$run/ccu-post6-align.json")
    if [[ $gated_run == 1 ]]; then trace_records=("${records[@]}"); fi
    if "$py" -S "$support/b16_trace_export.py" --out "$run/trace.json" "${trace_records[@]}"; then
        echo "PROFILE_TRACE=$run/trace.json replay=3 first_score_aligned=1 display_ticks_per_us=1000"
    else
        echo "WARNING trace export failed, device events retained in arm JSON" >&2
    fi
    if [[ $mode == --fast-ccu ]]; then
        if "$py" -S "$support/b16_post_view.py" --out "$run/post.html" "${records[@]}" \
                "$run/confirm/$choice.json" "$run/confirm/historical-aiv.json"; then
            echo "PROFILE_HTML=$run/post.html replays=5"
        else
            echo "WARNING Post view failed, device events retained in arm JSON" >&2
        fi
    fi
fi
fi
echo "COMPLETE RUN_LOG=$run/run.log"
if [[ ${archive_run:-0} == 1 && $post_run == 1 ]]; then
    stage=archive
    # Flush the final comparison before packaging. Keep the large snapshots,
    # live ledger, peer files and build trees out of the result bundle.
    exec >&8 2>&9 8>&- 9>&-
    for ((attempt=0; attempt<100; attempt++)); do
        if [[ -f $run/.logged ]]; then break; fi
        sleep .05
    done
    if [[ ! -f $run/.logged ]]; then echo "WARNING incomplete log at $run/run.log" >&2; fi
    if ! b16_archive_post "$run"; then
        echo "WARNING results retained in $run. To retry: bash $0 --archive $run" >&2
    fi
fi
