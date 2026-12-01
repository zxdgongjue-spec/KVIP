# SPDX-License-Identifier: Apache-2.0
run_dedicated_post() {
    local tool="$workers/dedicated_post_report.py"
    local group trace prepared_bank block post pair cell original basis placement backup
    local check=check report=report seed=reuse-plan first=16
    if [[ ${PEER_MATRIX_STUDY:-} == dedicated-post-natural ]]; then
        check=check-natural
        report=report-natural
    elif [[ ${PEER_MATRIX_STUDY:-} == dedicated-post-row-cq ]]; then
        check=check-row-cq
        report=report-row-cq
        seed=reuse-row-plan
        first=8
    elif [[ ${PEER_MATRIX_STUDY:-} == dedicated-post-progress || ${PEER_MATRIX_STUDY:-} == dedicated-post-credit || ${PEER_MATRIX_STUDY:-} == dedicated-post-pipeline ]]; then
        local suffix=${PEER_MATRIX_STUDY#dedicated-post-}
        check="check-$suffix"
        report="report-$suffix"
        seed="reuse-$suffix-plan"
        first=8
    fi
    local -a order
    "$PYTHON" -B "$tool" select "$out" >&3
    for group in 7 2; do
        matrix_prepare_group "$group"
        "$PYTHON" -B "$tool" "$seed" "$out" "$group" >&3
        export PEER_DEDICATED_JOURNAL="$out/g$group/frozen-plan.npz"
        for block in 1 2; do
            original=$("$PYTHON" -B "$tool" original "$out" "$group" "$block")
            export PEER_DEDICATED_ORIGINAL="$original"
            basis=
            if [[ -n $original ]]; then
                basis="$original/thp.json"
            elif [[ -f $out/p$first/g$group/bs32/block1/fused/placement_verified ]]; then
                basis="$out/p$first/g$group/bs32/block1/fused/thp.json"
            else
                basis=$(matrix_local_placement "$group" 32 "$block")
            fi
            order=(16 8 4)
            if [[ $first == 8 ]]; then
                order=(8)
            elif [[ $block == 2 ]]; then
                order=(4 8 16)
            fi
            for post in "${order[@]}"; do
                pair="$out/p$post/g$group/bs32/block$block"
                cell="$pair/fused"
                if [[ -f $cell/placement_verified && -s $cell/packed_result.json ]]; then
                    "$PYTHON" -B "$tool" "$check" "$out" "$group" "$block" "$post"
                    echo "REUSED G$group BS32 Post/CQ=$post block=$block" >&3
                    continue
                fi
                if [[ $check != check ]]; then
                    PEER_DEDICATED_PREVIOUS_CELL=$("$PYTHON" -B "$workers/dedicated_post_previous.py" \
                        "$out" "$group" "$block" "$post" "$basis")
                    export PEER_DEDICATED_PREVIOUS_CELL
                    if [[ -n $PEER_DEDICATED_PREVIOUS_CELL && -z $basis ]]; then
                        basis="$PEER_DEDICATED_PREVIOUS_CELL/thp.json"
                    fi
                fi
                if [[ -n $basis ]]; then
                    placement=$("$PYTHON" -B "$workers/large_batch_placement.py" get "$basis")
                    read -r planned_node planned_adapter <<< "$placement"
                    set_cpu_placement "$planned_node" "$planned_adapter" archived
                else
                    set_cpu_placement auto auto
                fi
                mkdir -p "$pair"
                if [[ -e $cell ]]; then
                    backup=$(mktemp -d "$pair/incomplete.XXXXXX")
                    mv -- "$cell" "$backup/fused"
                fi
                echo "CASE_BEGIN G$group BS32 Post/CQ=$post Index=$((64-post)) block=$block NPU=$peer_physical_npu" >&3
                PEER_DEDICATED_POST=$post PEER_MATRIX_TAIL=fine_order KVIP_LARGE_MATRIX_FINAL_BATCHES=4 KVIP_LARGE_MATRIX_FINAL_SHAPE=original run_arm "$group" 32 "$trace" fused "$pair"
                if [[ -n $basis ]]; then
                    "$PYTHON" -B "$workers/large_batch_placement.py" compare "$basis" "$cell/thp.json"
                else
                    "$PYTHON" -B "$workers/large_batch_placement.py" get "$cell/thp.json" >/dev/null
                    basis="$cell/thp.json"
                fi
                touch "$cell/placement_verified"
                "$PYTHON" -B "$tool" "$check" "$out" "$group" "$block" "$post" >&3
            done
        done
        "$PYTHON" -B "$tool" "$report" "$out" "$group" >&3
    done
    echo "DEDICATED_POST_COMPLETE RESULT_ROOT=$out" >&3
}
