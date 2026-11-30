#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Shared helpers for selective collection and a small, JSON-only export.

bs20_tail_pair_complete() {
    [[ -f $1/placement_verified && -s $1/${2:-tail-diagnostic.json} && -s $1/thp.json && -s $1/hbm.txt ]]
}

bs20_tail_pair_collect() {
    local group arm ref pair dir trace backup prep reference_placement prepared_bank node adapter
    local requested=0 reused=0 cell_start phase artifact=tail-diagnostic.json dest
    local recovery_tool="$controller_root/tests/operators/lifetch/support/bs20_tail_recovery.py"
    local -a phases=(fixed rolling)
    if [[ ${BS20_TAIL_RECOVERY:-0} == 1 ]]; then
        phases=(guarded natural)
        if [[ ${BS20_TAIL_INDEX:-0} == 1 ]]; then phases=(guarded); fi
        artifact=candidate.json
    fi
    for group in "${groups[@]}"; do
        trace=
        pair="$out/g$group"
        prepared_bank="$pair/donors"
        mkdir -p "$pair"
        for phase in "${phases[@]}"; do
            arm=$phase
            dest=$pair
            case $phase in
                guarded) arm=rolling; ref=$BS20_TAIL_PAIR_ROLLING_ROOT ;;
                natural)
                    arm=rolling
                    ref=$("$PYTHON" -B "$recovery_tool" promote "$pair/rolling/candidate.json")
                    if [[ -z $ref ]]; then
                        if [[ ${BS20_TAIL_COMBINED:-0} == 1 ]]; then
                            echo "Missing matched natural performance archive for G$group" >&2
                            return 1
                        fi
                        continue
                    fi
                    dest="$pair/natural"
                    mkdir -p "$dest"
                    ;;
                fixed) ref=$BS20_TAIL_PAIR_FIXED_ROOT ;;
                rolling) ref=$BS20_TAIL_PAIR_ROLLING_ROOT ;;
            esac
            dir="$dest/$arm"
            reference_placement="$ref/g$group/bs20/block1/fused/thp.json"
            if bs20_tail_pair_complete "$dir" "$artifact"; then
                "$PYTHON" -B "$workers/large_batch_placement.py" compare "$reference_placement" "$dir/thp.json"
                echo "DIAGNOSTIC_REUSED G$group BS20 arm=$arm source=$dir" >&3
                if [[ $artifact == candidate.json ]]; then
                    "$PYTHON" -B "$recovery_tool" describe "$dir/$artifact" >&3
                fi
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
            echo "CELL_BEGIN G$group BS20 arm=$arm phase=$phase physical_NPU=$peer_physical_npu" >&3
            cell_start=$SECONDS
            (
                export BS20_TAIL_PAIR_ARCHIVE="$ref" BS20_ROSTER_ARM="$arm" BS20_SCORE_HELPERS=1
                export BS20_SCORE_DONOR_PHASE=2 BS20_ROSTER_PHASE=0
                export BS20_ROSTER_FIXED_ROOT="$BS20_TAIL_PAIR_NATURAL_ROOT"
                if [[ $artifact == candidate.json ]]; then
                    export BS20_TAIL_RECOVERY_SCOPE=$phase
                    if [[ $phase == natural ]]; then unset BS20_ROSTER_FIXED_ROOT; fi
                fi
                run_arm "$group" 20 "$trace" "$arm" "$dest"
            )
            [[ -s $dir/$artifact ]]
            "$PYTHON" -B "$workers/large_batch_placement.py" compare "$reference_placement" "$dir/thp.json"
            touch "$dir/placement_verified"
            if [[ $artifact == candidate.json ]]; then
                "$PYTHON" -B "$recovery_tool" describe "$dir/$artifact" >&3
            fi
            echo "CELL_DONE G$group BS20 arm=$arm phase=$phase elapsed_s=$((SECONDS-cell_start))" >&3
            requested=$((requested+1))
        done
        if [[ -d $prepared_bank ]]; then rm -rf -- "$prepared_bank"; fi
    done
    if [[ $artifact == candidate.json ]]; then
        local target="$work/$BS20_TAIL_SITE-NPU$peer_physical_npu-BS20-tail-${BS20_TAIL_EXPERIMENT:-recovery}-${BS20_TAIL_CONTROLLER_REV:0:8}.json"
        if [[ ${BS20_TAIL_COMBINED:-0} == 1 ]]; then
            "$PYTHON" -B "$controller_root/tests/operators/lifetch/support/bs20_combined_result.py" "$out" "$target" >&3
        else
            "$PYTHON" -B "$recovery_tool" publish "$out" "$target" >&3
        fi
        echo "RECOVERY_COMPLETE new_cells=$requested reused_cells=$reused RESULT_ROOT=$out" >&3
        return
    fi
    "$PYTHON" -B "$controller_root/tests/operators/lifetch/support/publish_bs20_tail.py" --source "$out" >&3
    echo "DIAGNOSTICS_COMPLETE new_cells=$requested reused_cells=$reused RESULT_ROOT=$out" >&3
}
