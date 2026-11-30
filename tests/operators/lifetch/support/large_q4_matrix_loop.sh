# SPDX-License-Identifier: Apache-2.0
# The archived serial and fused measurements were made on this same card.
run_large_q4_matrix() {
    local group batch block trace stage pair cell baseline dir placement prepared_bank backup
    for group in "${groups[@]}"; do
        trace=$(bash "$helpers/peer_g2_input.sh" "$work" "$group")
        mkdir -p "$out/g$group"
        prepared_bank="$matrix_archive/g$group/donors"
        if [[ ! -s $prepared_bank/source.json ]]; then
            prepared_bank="$out/g$group/donors"
            if [[ ! -s $prepared_bank/source.json ]]; then
                stage=$(mktemp -d "$out/g$group/prepare.XXXXXX")
                "$PYTHON" -B "$workers/large_batch_input.py" "$trace" "$group" "$stage/bank"
                if [[ -e $prepared_bank ]]; then
                    backup=$(mktemp -d "$out/g$group/incomplete-bank.XXXXXX")
                    mv -- "$prepared_bank" "$backup/donors"
                fi
                mv -- "$stage/bank" "$prepared_bank"
                rmdir "$stage"
            fi
        fi
        for batch in "${batches[@]}"; do
            for block in 1 2; do
                pair="$out/g$group/bs$batch/block$block"
                cell="$pair/fused"
                baseline="$matrix_archive/g$group/bs$batch/block$block/fused"
                if [[ -f $cell/placement_verified && -s $cell/packed_result.json ]]; then
                    "$PYTHON" -B "$matrix_tool" check-block "$out" "$matrix_archive" "$group" "$batch" "$block" >&3
                    echo "REUSED G$group BS$batch block=$block" >&3
                    continue
                fi
                placement=$("$PYTHON" -B "$workers/large_batch_placement.py" get "$baseline/thp.json")
                read -r planned_node planned_adapter <<<"$placement"
                set_cpu_placement "$planned_node" "$planned_adapter" archived
                mkdir -p "$pair"
                if [[ -e $cell ]]; then
                    backup=$(mktemp -d "$pair/incomplete.XXXXXX")
                    mv -- "$cell" "$backup/fused"
                fi
                echo "CASE_BEGIN G$group BS$batch block=$block physical_NPU=3" >&3
                run_arm "$group" "$batch" "$trace" fused "$pair"
                "$PYTHON" -B "$workers/large_batch_placement.py" compare "$baseline/thp.json" "$cell/thp.json"
                touch "$cell/placement_verified"
                "$PYTHON" -B "$matrix_tool" check-block "$out" "$matrix_archive" "$group" "$batch" "$block" >&3
            done
            "$PYTHON" -B "$matrix_tool" cell "$out" "$matrix_archive" "$group" "$batch" >&3
        done
    done
    "$PYTHON" -B "$matrix_tool" summary "$out" "$matrix_archive" >&3
}
