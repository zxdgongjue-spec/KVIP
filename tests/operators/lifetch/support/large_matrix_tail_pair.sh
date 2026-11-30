# SPDX-License-Identifier: Apache-2.0
# Paired production graphs. Preserve each study's directories and reverse arm order in block 2.
natural_pair_basis() {
    if [[ -d $matrix_archive ]]; then
        printf '%s\n' "$matrix_archive/g$1/bs$2/block1/fused/thp.json"
    else
        matrix_local_placement "$1" "$2" 1
    fi
}

# Called only before starting new work. The caller preserves valid receipts so
# that a fully measured cell can still be reported after the deadline.
pause_credit_shard_if_due() {
    local end=$1 mark=$2 group=$3 batch=$4 block=$5 arm=$6 now temp
    now=$(date +%s) || exit 1
    (( now >= end )) || return 1
    temp=$(mktemp "${mark}.XXXXXX") || exit 1
    printf 'PAUSE group=%s batch=%s block=%s arm=%s\n' "$group" "$batch" "$block" "$arm" > "$temp" || exit 1
    mv -- "$temp" "$mark" || exit 1
    printf 'SHARD_PAUSED G%s BS%s block=%s arm=%s marker=%s\n' "$group" "$batch" "$block" "$arm" "$mark" >&3
}

run_large_matrix_natural_pair() {
    local group trace prepared_bank batch block receipt basis placement arm pair cell backup
    local deadline=0 pause_file= group_ready basis_ready
    local w2_study=0 first_arm=fine_order second_arm=dynamic
    local factorial=0 credit=0 credit_spec pool final_batches shape entry i
    local -a order report_args=() forward_order=()
    local scope=${PEER_CREDIT_CLOCK_SCOPE:-focus}
    if [[ ${PEER_MATRIX_STUDY:-} == window-w2-natural ]]; then
        w2_study=1
        first_arm=off
        second_arm=w2
    elif [[ ${PEER_MATRIX_STUDY:-} == window-tail-factorial || ${PEER_MATRIX_STUDY:-} == cq-credit-flow ]]; then
        factorial=1
        first_arm=off
        if [[ $PEER_MATRIX_STUDY == cq-credit-flow ]]; then
            credit=1
            deadline=${PEER_SHARD_END_EPOCH:-0}
            if [[ ! $deadline =~ ^(0|[1-9][0-9]{0,10})$ ]]; then
                echo "PEER_SHARD_END_EPOCH must be an epoch second or 0" >&2
                return 2
            fi
            if (( deadline )); then
                pause_file=${PEER_SHARD_PAUSE_FILE:?Set PEER_SHARD_PAUSE_FILE for a time-limited shard}
            fi
            [[ $scope == focus || $scope == all ]] || { echo "PEER_CREDIT_CLOCK_SCOPE must be focus or all" >&2; return 2; }
            report_args=(--cq-credit)
            credit_spec=$("$PYTHON" -B "$workers/cq_credit_arms.py")
            while read -r arm pool final_batches shape; do
                forward_order+=("$arm:$final_batches:$shape")
            done <<< "$credit_spec"
        else
            forward_order=(off w2 three both)
        fi
    fi
    for group in "${groups[@]}"; do
        group_ready=0
        if (( !deadline )); then
            matrix_prepare_group "$group"
            group_ready=1
        fi
        for batch in "${batches[@]}"; do
            basis_ready=0
            if (( !deadline )); then
                basis=$(natural_pair_basis "$group" "$batch")
                basis_ready=1
            fi
            for block in 1 2; do
                order=("$first_arm" "$second_arm")
                if [[ $block == 2 ]]; then order=("$second_arm" "$first_arm"); fi
                if (( factorial )); then
                    order=("${forward_order[@]}")
                    if [[ $block == 2 ]]; then
                        order=()
                        for ((i=${#forward_order[@]}-1; i>=0; --i)); do order+=("${forward_order[i]}"); done
                    fi
                fi
                for entry in "${order[@]}"; do
                    arm=$entry
                    if (( credit )); then
                        IFS=: read -r arm final_batches shape <<< "$entry"
                    fi
                    pair="$out/$arm/g$group/bs$batch/block$block"
                    cell="$pair/fused"
                    local clock_file="$cell/flow_bandwidth_diagnostic.json"
                    local needs_clock=0
                    if (( factorial && block == 1 )) && [[ ${PEER_FLOW_CLOCKS:-0} == 1 && ( $credit == 1 || $arm == off || $arm == both ) ]]; then
                        needs_clock=1
                    fi
                    if (( credit )) && [[ $scope == focus && ( $group != 7 || $batch != 32 ) ]]; then
                        needs_clock=0
                    fi
                    if [[ -f $cell/placement_verified && -s $cell/packed_result.json ]] && { (( ! needs_clock )) || [[ -s $clock_file ]]; }; then
                        echo "REUSED G$group BS$batch block=$block arm=$arm" >&3
                        continue
                    fi
                    if (( deadline )); then
                        if pause_credit_shard_if_due "$deadline" "$pause_file" "$group" "$batch" "$block" "$arm"; then return 0; fi
                        if (( !basis_ready )); then
                            if (( !group_ready )); then
                                matrix_prepare_group "$group"
                                group_ready=1
                            fi
                            basis=$(natural_pair_basis "$group" "$batch")
                            basis_ready=1
                            if pause_credit_shard_if_due "$deadline" "$pause_file" "$group" "$batch" "$block" "$arm"; then return 0; fi
                        fi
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
                    if (( credit )); then
                        KVIP_CQ_FLOW_CLOCK=$needs_clock KVIP_LARGE_MATRIX_FINAL_BATCHES=$final_batches KVIP_LARGE_MATRIX_FINAL_SHAPE=$shape PEER_MATRIX_TAIL=fine_order PEER_MATRIX_PHASE_ARM="$arm" run_arm "$group" "$batch" "$trace" fused "$pair"
                    elif (( factorial )); then
                        local three=0
                        if [[ $arm == three || $arm == both ]]; then three=1; fi
                        KVIP_LARGE_MATRIX_THREE_BATCH=$three PEER_MATRIX_TAIL=fine_order PEER_MATRIX_PHASE_ARM="$arm" run_arm "$group" "$batch" "$trace" fused "$pair"
                    elif (( w2_study )); then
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
                if (( ! w2_study && ! factorial )); then
                    "$PYTHON" -B "$workers/large_matrix_tail_report.py" "$out" "$batch" "$block" >&3
                fi
            done
            if (( factorial )); then
                "$PYTHON" -B "$workers/window_tail_factorial_report.py" "$out" "$group" "$batch" "${report_args[@]}" >&3
                if (( credit )); then
                    echo "CELL_COMPLETE G$group BS$batch arms=${#forward_order[@]} blocks=2 report=$out/g$group-bs$batch-cq-credit-flow.json" >&3
                fi
            elif (( w2_study )); then
                "$PYTHON" -B "$workers/window_w2_natural_report.py" "$out" "$group" >&3
            fi
        done
    done
    if (( factorial )); then
        echo "FACTORIAL_COMPLETE RESULT_ROOT=$out" >&3
    elif (( w2_study )); then
        "$PYTHON" -B "$workers/window_w2_natural_report.py" "$out" >&3
    else
        echo "TAIL_PAIR_COMPLETE RESULT_ROOT=$out" >&3
    fi
}
