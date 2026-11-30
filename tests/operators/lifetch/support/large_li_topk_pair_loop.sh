# SPDX-License-Identifier: Apache-2.0

run_large_li_topk_pair() {
    local arm flag group batch block trace pair cell backup receipt placement prepared_bank marker
    local -a order
    for arm in control candidate; do
        mkdir -p "$out/$arm"
        for marker in native host physical_npu boot_id kvaf kvaf_tree; do
            cp "$out/$marker.txt" "$out/$arm/$marker.txt"
        done
    done
    for batch in "${batches[@]}"; do
        for group in "${groups[@]}"; do
            trace=$(bash "$helpers/peer_g2_input.sh" "$work" "$group")
            matrix_prepare_bank "$group" "$trace"
            receipt=$(matrix_b20_placement "$group" "$batch" 1)
            for block in 1 2; do
                if [[ $block == 1 ]]; then
                    order=(control candidate)
                else
                    order=(candidate control)
                fi
                for arm in "${order[@]}"; do
                    pair="$out/$arm/g$group/bs$batch/block$block"
                    cell="$pair/fused"
                    if [[ -s $cell/packed_result.json && -f $cell/placement_verified ]]; then
                        echo "REUSED G$group BS$batch $arm block=$block" >&3
                    else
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
                        flag=0
                        if [[ $arm == candidate ]]; then flag=1; fi
                        echo "CASE_BEGIN G$group BS$batch $arm block=$block physical_NPU=$peer_physical_npu" >&3
                        KVIP_MATRIX_SKIP_UNCHANGED_TOPK="$flag" run_arm "$group" "$batch" "$trace" fused "$pair"
                        "$PYTHON" -B "$workers/large_batch_placement.py" get "$cell/thp.json" >/dev/null
                        if [[ -n $receipt ]]; then
                            "$PYTHON" -B "$workers/large_batch_placement.py" compare "$receipt" "$cell/thp.json"
                        fi
                        touch "$cell/placement_verified"
                    fi
                    receipt="$cell/thp.json"
                done
            done
            "$PYTHON" -B "$workers/large_li_topk_pair_report.py" "$out" --cell "$group" "$batch" >&3
        done
    done
    "$PYTHON" -B "$workers/large_li_topk_pair_report.py" "$out" >&3
}
