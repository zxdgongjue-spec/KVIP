#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Shared helpers for selective collection and a small, JSON-only export.

bs20_tail_pair_complete() {
    [[ -f $1/placement_verified && -s $1/tail-diagnostic.json && -s $1/thp.json && -s $1/hbm.txt ]]
}

bs20_tail_pair_package() {
    local source=$1 workdir=$2 python=$3 support=$4 bundle_dir bundle group arm
    local -a files=()
    bundle_dir=$(mktemp -d "$workdir/bs20-tail-packed.XXXXXX")
    bundle="$bundle_dir/bs20-tail-clock-pure-get-npu${PEER_PHYSICAL_NPU}.tar.gz"
    for group in 4 7; do
        "$python" -B "$support/bs20_tail_graph_report.py" \
            "$source/g$group/fixed/tail-diagnostic.json" "$source/g$group/rolling/tail-diagnostic.json" \
            --output "$bundle_dir/g$group-summary.json"
        "$python" -B "$support/bs20_pure_get_report.py" \
            "$source/g$group/fixed/tail-diagnostic.json" "$source/g$group/rolling/tail-diagnostic.json" \
            --output "$bundle_dir/g$group-pure-get.json"
        for arm in fixed rolling; do
            files+=("g$group/$arm/tail-diagnostic.json" "g$group/$arm/hbm.txt" "g$group/$arm/thp.json")
        done
    done
    tar -czf "$bundle" -C "$source" "${files[@]}" -C "$bundle_dir" \
        g4-summary.json g7-summary.json g4-pure-get.json g7-pure-get.json
    "$python" -B - "$bundle" <<'PY'
import hashlib
from pathlib import Path
import sys

path = Path(sys.argv[1])
with path.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
print(f"RETURN_FILE={path} bytes={path.stat().st_size} sha256={digest}")
PY
}

bs20_tail_pair_collect() {
    local group arm ref pair dir trace backup prep reference_placement prepared_bank node adapter
    local requested=0 reused=0 cell_start
    for group in 4 7; do
        trace=
        pair="$out/g$group"
        prepared_bank="$pair/donors"
        mkdir -p "$pair"
        for arm in fixed rolling; do
            case $arm in
                fixed) ref=$BS20_TAIL_PAIR_FIXED_ROOT ;;
                rolling) ref=$BS20_TAIL_PAIR_ROLLING_ROOT ;;
            esac
            dir="$pair/$arm"
            reference_placement="$ref/g$group/bs20/block1/fused/thp.json"
            if bs20_tail_pair_complete "$dir"; then
                "$PYTHON" -B "$workers/large_batch_placement.py" compare "$reference_placement" "$dir/thp.json"
                echo "DIAGNOSTIC_REUSED G$group BS20 arm=$arm source=$dir" >&3
                reused=$((reused+1))
                continue
            fi
            if [[ -z $trace ]]; then
                trace=$(bash "$helpers/peer_g2_input.sh" "$work" "$group")
                if [[ ! -s $prepared_bank/source.json ]]; then
                    if [[ -e $prepared_bank ]]; then
                        backup=$(mktemp -d "$pair/incomplete-donors.XXXXXX")
                        mv -- "$prepared_bank" "$backup/"
                    fi
                    prep=$(mktemp -d "$pair/prepare.XXXXXX")
                    "$PYTHON" -B "$workers/large_batch_input.py" "$trace" "$group" "$prep/bank"
                    mv -- "$prep/bank" "$prepared_bank"
                    rmdir "$prep"
                fi
            fi
            if [[ -e $dir ]]; then
                backup=$(mktemp -d "$pair/incomplete.XXXXXX")
                mv -- "$dir" "$backup/"
            fi
            placement=$("$PYTHON" -B "$workers/large_batch_placement.py" get "$reference_placement")
            read -r node adapter <<<"$placement"
            set_cpu_placement "$node" "$adapter" archived
            echo "DIAGNOSTIC_BEGIN G$group BS20 arm=$arm physical_NPU=$peer_physical_npu" >&3
            cell_start=$SECONDS
            (
                export BS20_TAIL_PAIR_ARCHIVE="$ref" BS20_ROSTER_ARM="$arm" BS20_SCORE_HELPERS=1
                export BS20_SCORE_DONOR_PHASE=2 BS20_ROSTER_PHASE=0
                export BS20_ROSTER_FIXED_ROOT="$BS20_TAIL_PAIR_NATURAL_ROOT"
                run_arm "$group" 20 "$trace" "$arm" "$pair"
            )
            [[ -s $dir/tail-diagnostic.json ]]
            "$PYTHON" -B "$workers/large_batch_placement.py" compare "$reference_placement" "$dir/thp.json"
            touch "$dir/placement_verified"
            echo "DIAGNOSTIC_DONE G$group BS20 arm=$arm elapsed_s=$((SECONDS-cell_start))" >&3
            requested=$((requested+1))
        done
        if [[ -d $prepared_bank ]]; then rm -rf -- "$prepared_bank"; fi
    done
    bs20_tail_pair_package "$out" "$work" "$PYTHON" "$controller_root/tests/operators/lifetch/support" >&3
    echo "DIAGNOSTICS_COMPLETE new_cells=$requested reused_cells=$reused RESULT_ROOT=$out" >&3
}
