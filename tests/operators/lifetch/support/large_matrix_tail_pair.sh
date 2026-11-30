# SPDX-License-Identifier: Apache-2.0
# Paired production graphs. Preserve each study's directories and reverse arm order in block 2.
run_large_matrix_natural_pair() {
    local group trace prepared_bank batch block receipt basis placement arm pair cell backup
    local w2_study=0 first_arm=fine_order second_arm=dynamic
    local -a order
    if [[ ${PEER_MATRIX_STUDY:-} == window-w2-natural ]]; then
        w2_study=1
        first_arm=off
        second_arm=w2
    fi
    for group in "${groups[@]}"; do
        matrix_prepare_group "$group"
        for batch in "${batches[@]}"; do
            if [[ -d $matrix_archive ]]; then
                basis="$matrix_archive/g$group/bs$batch/block1/fused/thp.json"
            else
                basis=$(matrix_local_placement "$group" "$batch" 1)
            fi
            for block in 1 2; do
                order=("$first_arm" "$second_arm")
                if [[ $block == 2 ]]; then order=("$second_arm" "$first_arm"); fi
                for arm in "${order[@]}"; do
                    pair="$out/$arm/g$group/bs$batch/block$block"
                    cell="$pair/fused"
                    if [[ -f $cell/placement_verified && -s $cell/packed_result.json ]]; then
                        echo "REUSED G$group BS$batch block=$block arm=$arm" >&3
                        continue
                    fi
                    receipt="$basis"
                    if [[ -z $receipt && -f $out/$first_arm/g$group/bs$batch/block1/fused/placement_verified ]]; then
                        receipt="$out/$first_arm/g$group/bs$batch/block1/fused/thp.json"
                    fi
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
                    echo "CASE_BEGIN G$group BS$batch block=$block arm=$arm physical_NPU=$peer_physical_npu" >&3
                    if (( w2_study )); then
                        PEER_MATRIX_TAIL=fine_order PEER_MATRIX_PHASE_ARM="$arm" run_arm "$group" "$batch" "$trace" fused "$pair"
                    else
                        PEER_MATRIX_TAIL="$arm" run_arm "$group" "$batch" "$trace" fused "$pair"
                    fi
                    test -s "$cell/packed_result.json"
                    if [[ -n $receipt ]]; then
                        "$PYTHON" -B "$workers/large_batch_placement.py" compare "$receipt" "$cell/thp.json"
                    else
                        "$PYTHON" -B "$workers/large_batch_placement.py" get "$cell/thp.json" >/dev/null
                    fi
                    touch "$cell/placement_verified"
                done
                if (( ! w2_study )); then
                    "$PYTHON" -B "$workers/large_matrix_tail_report.py" "$out" "$batch" "$block" >&3
                fi
            done
            if (( w2_study )); then
                "$PYTHON" -B "$workers/window_w2_natural_report.py" "$out" "$group" >&3
            fi
        done
    done
    if (( w2_study )); then
        "$PYTHON" -B "$workers/window_w2_natural_report.py" "$out" >&3
    else
        echo "TAIL_PAIR_COMPLETE RESULT_ROOT=$out" >&3
    fi
}
