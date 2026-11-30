# SPDX-License-Identifier: Apache-2.0
# Run the current LI with two alternative terminal schedules on one card.
run_large_matrix_tail_pair() {
    local group=7 trace prepared_bank batch block receipt basis placement policy pair cell backup
    local -a order
    matrix_prepare_group "$group"
    for batch in "${batches[@]}"; do
        if [[ -d $matrix_archive ]]; then
            basis="$matrix_archive/g$group/bs$batch/block1/fused/thp.json"
        else
            basis=$(matrix_local_placement "$group" "$batch" 1)
        fi
        for block in 1 2; do
            order=(fine_order dynamic)
            if [[ $block == 2 ]]; then order=(dynamic fine_order); fi
            for policy in "${order[@]}"; do
                pair="$out/$policy/g$group/bs$batch/block$block"
                cell="$pair/fused"
                receipt="$basis"
                if [[ -z $receipt && -f $out/fine_order/g$group/bs$batch/block1/fused/placement_verified ]]; then
                    receipt="$out/fine_order/g$group/bs$batch/block1/fused/thp.json"
                fi
                if [[ ! -f $cell/placement_verified || ! -s $cell/packed_result.json ]]; then
                    planned_node=auto
                    planned_adapter=auto
                    if [[ -n $receipt ]]; then
                        placement=$("$PYTHON" -B "$workers/large_batch_placement.py" get "$receipt")
                        read -r planned_node planned_adapter <<<"$placement"
                        set_cpu_placement "$planned_node" "$planned_adapter" archived
                    else
                        set_cpu_placement auto auto
                    fi
                    mkdir -p "$pair"
                    if [[ -e $cell ]]; then
                        backup=$(mktemp -d "$pair/incomplete.XXXXXX")
                        mv -- "$cell" "$backup/fused"
                    fi
                    echo "CASE_BEGIN G$group BS$batch block=$block tail=$policy physical_NPU=$peer_physical_npu" >&3
                    PEER_MATRIX_TAIL="$policy" run_arm "$group" "$batch" "$trace" fused "$pair"
                    if [[ -n $receipt ]]; then
                        "$PYTHON" -B "$workers/large_batch_placement.py" compare "$receipt" "$cell/thp.json"
                    else
                        "$PYTHON" -B "$workers/large_batch_placement.py" get "$cell/thp.json" >/dev/null
                    fi
                    touch "$cell/placement_verified"
                fi
            done
            "$PYTHON" -B "$workers/large_matrix_tail_report.py" "$out" "$batch" "$block" >&3
        done
    done
    echo "TAIL_PAIR_COMPLETE RESULT_ROOT=$out" >&3
}
