#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Shared helpers for selective collection and a small, JSON-only export.

bs20_tail_pair_complete() {
    [[ -f $1/placement_verified && -s $1/tail-diagnostic.json && -s $1/thp.json && -s $1/hbm.txt ]]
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
    "$PYTHON" -B "$controller_root/tests/operators/lifetch/support/publish_bs20_tail.py" --source "$out" >&3
    echo "DIAGNOSTICS_COMPLETE new_cells=$requested reused_cells=$reused RESULT_ROOT=$out" >&3
}
