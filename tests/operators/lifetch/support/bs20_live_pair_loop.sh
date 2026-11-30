#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

bs20_live_pair_collect() {
    local group pair dir trace prepared_bank stage backup measured node adapter
    local placement_tool="$workers/large_batch_placement.py" cells=0 reused=0
    local first_placement=
    for group in "${groups[@]}"; do
        pair="$out/g$group/natural"
        dir="$pair/rolling"
        prepared_bank="$out/g$group/donors"
        mkdir -p "$pair"
        if [[ -f $dir/placement_verified && -s $dir/candidate.json && -s $dir/hbm.txt && -s $dir/thp.json ]]; then
            echo "CELL_REUSED G$group BS20 physical_NPU=$peer_physical_npu source=$dir" >&3
            reused=$((reused + 1))
        else
            trace=$(bash "$helpers/peer_g2_input.sh" "$work" "$group")
            if [[ ! -s $prepared_bank/source.json ]]; then
                if [[ -e $prepared_bank ]]; then
                    backup=$(mktemp -d "$out/g$group/incomplete-donors.XXXXXX")
                    mv -- "$prepared_bank" "$backup/"
                fi
                stage=$(mktemp -d "$out/g$group/prepare.XXXXXX")
                "$PYTHON" -B "$workers/large_batch_input.py" "$trace" "$group" "$stage/bank"
                mv -- "$stage/bank" "$prepared_bank"
                rmdir "$stage"
            fi
            if [[ -e $dir ]]; then
                backup=$(mktemp -d "$pair/incomplete.XXXXXX")
                mv -- "$dir" "$backup/"
            fi
            echo "CELL_BEGIN G$group BS20 physical_NPU=$peer_physical_npu scope=live_pair" >&3
            (
                export BS20_ROSTER_ARM=rolling BS20_SCORE_HELPERS=1 BS20_SCORE_DONOR_PHASE=2 BS20_ROSTER_PHASE=0
                export BS20_TAIL_RECOVERY_SCOPE=natural
                unset BS20_ROSTER_FIXED_ROOT
                run_arm "$group" 20 "$trace" rolling "$pair"
            )
            [[ -s $dir/candidate.json && -s $dir/hbm.txt ]] || { echo "Missing live pair result: $dir" >&2; return 1; }
            cells=$((cells + 1))
        fi
        # Both arms shared this registered CPU allocation. Pin later traces to
        # the same measured node and adapter, including when resuming.
        measured=$("$PYTHON" -B "$placement_tool" get "$dir/thp.json")
        read -r node adapter <<<"$measured"
        if [[ ( $planned_node != auto && $planned_node != "$node" ) ||
              ( $planned_adapter != auto && $planned_adapter != "$adapter" ) ]]; then
            echo "Unexpected NUMA/UB for G$group: $measured, expected $planned_node $planned_adapter" >&2
            return 1
        fi
        if [[ -z $first_placement ]]; then
            first_placement=$dir/thp.json
            planned_node=$node
            planned_adapter=$adapter
            set_cpu_placement "$node" "$adapter" archived
        else
            "$PYTHON" -B "$placement_tool" compare "$first_placement" "$dir/thp.json"
        fi
        touch "$dir/placement_verified"
        if [[ -d $prepared_bank ]]; then rm -rf -- "$prepared_bank"; fi
        "$PYTHON" -B "$controller_root/tests/operators/lifetch/support/bs20_tail_recovery.py" describe "$dir/candidate.json" >&3
        echo "CELL_DONE G$group BS20 physical_NPU=$peer_physical_npu NUMA=$node UB=$adapter source=$dir" >&3
    done
    local target="$work/$BS20_TAIL_SITE-NPU$peer_physical_npu-BS20-tail-combined-${BS20_TAIL_CONTROLLER_REV:0:8}.json"
    "$PYTHON" -B "$controller_root/tests/operators/lifetch/support/bs20_combined_result.py" "$out" "$target" >&3
    echo "RECOVERY_COMPLETE new_cells=$cells reused_cells=$reused RESULT_ROOT=$out" >&3
}
