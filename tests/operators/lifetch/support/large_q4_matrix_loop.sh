# SPDX-License-Identifier: Apache-2.0
# Prefer the selected card's local reference placement. The completed same-card tail experiment
# is also a usable NUMA/UB receipt, even though its donor inputs differ.
matrix_local_placement() {
    local group=$1 batch=$2 block=$3 chosen last known
    chosen=$("$PYTHON" -B "$matrix_tool" placement "$out" "$matrix_archive" "$group" "$batch" "$block") || return
    if [[ -n $chosen ]]; then
        printf '%s\n' "$chosen"
        return
    fi
    last="$out/g$group/bs$batch/block1/fused"
    if [[ $block == 2 && -f $last/placement_verified && -s $last/thp.json ]]; then
        printf '%s\n' "$last/thp.json"
        return
    fi
    if [[ $matrix_site != B20 ]]; then return 0; fi
    if [[ $peer_physical_npu == 0 ]]; then
        known="$area/bs20-tail-packed-combined-B20-NPU0-41d8af3ab1137ba0cfec121ea2ce1934f914cacc-live"
    elif [[ $peer_physical_npu == 7 ]]; then
        known="$area/bs20-tail-packed-combined-B20-db13b33ab494fb57c5f6d63c645b9a6fcb3b0c70"
    else
        return 0
    fi
    if [[ -s $known/g$group/natural/rolling/thp.json && -s $known/host.txt && -s $known/physical_npu.txt &&
          $(<"$known/physical_npu.txt") == "$peer_physical_npu" ]] && cmp -s "$out/host.txt" "$known/host.txt" &&
       { { [[ -s $out/machine_id.txt && -s $known/machine_id.txt ]] && cmp -s "$out/machine_id.txt" "$known/machine_id.txt"; } ||
         cmp -s "$out/boot_id.txt" "$known/boot_id.txt"; }; then
        printf '%s\n' "$known/g$group/natural/rolling/thp.json"
    fi
    return 0
}

# The caller owns trace and prepared_bank, which run_arm also consumes.
matrix_prepare_group() {
    local group=$1 stage backup
    if [[ $matrix_site == B12 ]]; then
        { IFS= read -r trace && IFS= read -r prepared_bank; } < "${PEER_B12_INPUTS:?}/g$group.paths" || return 1
        [[ -s $prepared_bank/source.json ]] || return 1
        mkdir -p "$out/g$group"
        return
    fi
    trace=$(bash "$helpers/peer_g2_input.sh" "$work" "$group")
    mkdir -p "$out/g$group"
    prepared_bank="$out/g$group/donors"
    if [[ -d $matrix_archive && -s $matrix_archive/g$group/donors/source.json ]]; then
        prepared_bank="$matrix_archive/g$group/donors"
    elif [[ ! -s $prepared_bank/source.json ]]; then
        stage=$(mktemp -d "$out/g$group/prepare.XXXXXX")
        "$PYTHON" -B "$workers/large_batch_input.py" "$trace" "$group" "$stage/bank"
        if [[ -e $prepared_bank ]]; then
            backup=$(mktemp -d "$out/g$group/incomplete-bank.XXXXXX")
            mv -- "$prepared_bank" "$backup/donors"
        fi
        mv -- "$stage/bank" "$prepared_bank"
        rmdir "$stage"
    fi
}

run_large_q4_matrix() {
    local group batch block trace stage pair cell receipt dir placement prepared_bank backup
    for group in "${groups[@]}"; do
        matrix_prepare_group "$group"
        for batch in "${batches[@]}"; do
            for block in 1 2; do
                pair="$out/g$group/bs$batch/block$block"
                cell="$pair/fused"
                if [[ -f $cell/placement_verified && -s $cell/packed_result.json ]]; then
                    "$PYTHON" -B "$matrix_tool" check-block "$out" "$matrix_archive" "$group" "$batch" "$block" >&3
                    echo "REUSED G$group BS$batch block=$block" >&3
                    continue
                fi
                if [[ -d $matrix_archive ]]; then
                    receipt="$matrix_archive/g$group/bs$batch/block$block/fused/thp.json"
                else
                    receipt=$(matrix_local_placement "$group" "$batch" "$block")
                fi
                if [[ -n $receipt ]]; then
                    placement=$("$PYTHON" -B "$workers/large_batch_placement.py" get "$receipt")
                    read -r planned_node planned_adapter <<<"$placement"
                    set_cpu_placement "$planned_node" "$planned_adapter" archived
                else
                    planned_node=auto
                    planned_adapter=auto
                    set_cpu_placement auto auto
                fi
                mkdir -p "$pair"
                if [[ -e $cell ]]; then
                    backup=$(mktemp -d "$pair/incomplete.XXXXXX")
                    mv -- "$cell" "$backup/fused"
                fi
                echo "CASE_BEGIN G$group BS$batch block=$block physical_NPU=$peer_physical_npu" >&3
                run_arm "$group" "$batch" "$trace" fused "$pair"
                if [[ -n $receipt ]]; then
                    "$PYTHON" -B "$workers/large_batch_placement.py" compare "$receipt" "$cell/thp.json"
                else
                    "$PYTHON" -B "$workers/large_batch_placement.py" get "$cell/thp.json" >/dev/null
                fi
                touch "$cell/placement_verified"
                "$PYTHON" -B "$matrix_tool" check-block "$out" "$matrix_archive" "$group" "$batch" "$block" >&3
            done
            "$PYTHON" -B "$matrix_tool" cell "$out" "$matrix_archive" "$group" "$batch" >&3
        done
    done
    "$PYTHON" -B "$matrix_tool" summary "$out" "$matrix_archive" >&3
}
