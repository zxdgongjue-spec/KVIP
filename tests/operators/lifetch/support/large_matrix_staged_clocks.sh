# SPDX-License-Identifier: Apache-2.0
# One diagnostic graph per batch with the fixed two-row schedule and natural GETs.
run_large_matrix_staged_clocks() {
    local group=7 batch trace prepared_bank pair cell receipt placement backup
    local first_batch=${batches[0]}
    local first="$out/g7/bs$first_batch/block1/fused"
    local receipt_file=staged_clocks.json
    case ${PEER_MATRIX_STUDY:-} in
        last-window-pair) receipt_file=last_window_gate.json ;;
        window-flow) receipt_file=window_flow.json ;;
        window-phase) receipt_file=window_phase.json ;;
        ready-cq-prefix) receipt_file=ready_prefix.json ;;
    esac
    matrix_prepare_group "$group"
    for batch in "${batches[@]}"; do
        pair="$out/g7/bs$batch/block1"
        cell="$pair/fused"
        if [[ -f $cell/placement_verified && -s $cell/$receipt_file ]]; then
            echo "REUSED G7 BS$batch ${PEER_MATRIX_STUDY:-staged-clocks}" >&3
            continue
        fi
        if [[ $batch != "$first_batch" ]]; then
            receipt="$first/thp.json"
        elif [[ ${PEER_MATRIX_STUDY:-} == last-window-pair || ${PEER_MATRIX_STUDY:-} == ready-cq-prefix || ${PEER_MATRIX_STUDY:-} == window-flow || ${PEER_MATRIX_STUDY:-} == window-phase ]]; then
            receipt=$("$PYTHON" -B "$workers/large_matrix_staged_report.py" placement "$out" --batch "$batch" --prefer-visibility)
            if [[ -z $receipt ]]; then
                if [[ -d $matrix_archive ]]; then
                    receipt="$matrix_archive/g7/bs$batch/block1/fused/thp.json"
                else
                    receipt=$(matrix_local_placement 7 "$batch" 1)
                fi
            fi
        elif [[ -d $matrix_archive ]]; then
            receipt="$matrix_archive/g7/bs$batch/block1/fused/thp.json"
        else
            receipt=$("$PYTHON" -B "$workers/large_matrix_staged_report.py" placement "$out" --batch "$batch")
            if [[ -z $receipt ]]; then receipt=$(matrix_local_placement 7 "$batch" 1); fi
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
        echo "CASE_BEGIN G7 BS$batch fixed_two_row inherited_four_windows physical_NPU=$peer_physical_npu" >&3
        PEER_MATRIX_TAIL=fine_order run_arm "$group" "$batch" "$trace" fused "$pair"
        [[ -s $cell/$receipt_file ]]
        "$PYTHON" -B "$workers/large_batch_placement.py" get "$cell/thp.json" >/dev/null
        if [[ -n $receipt ]]; then
            "$PYTHON" -B "$workers/large_batch_placement.py" compare "$receipt" "$cell/thp.json"
        fi
        touch "$cell/placement_verified"
    done
    if [[ ${PEER_MATRIX_STUDY:-} == window-phase ]]; then
        "$PYTHON" -B "$workers/window_phase_report.py" "$out" >&3
    elif [[ ${PEER_MATRIX_STUDY:-} == window-flow ]]; then
        "$PYTHON" -B "$workers/window_flow_report.py" "$out" >&3
    elif [[ ${PEER_MATRIX_STUDY:-} == ready-cq-prefix ]]; then
        "$PYTHON" -B "$workers/ready_prefix_report.py" "$out" >&3
    elif [[ ${PEER_MATRIX_STUDY:-} == last-window-pair ]]; then
        "$PYTHON" -B "$workers/last_window_gate_report.py" "$out" >&3
    elif [[ ${PEER_MATRIX_STUDY:-} == first-wave-visibility ]]; then
        "$PYTHON" -B "$workers/first_wave_visibility_report.py" "$out" >&3
    else
        "$PYTHON" -B "$workers/large_matrix_staged_report.py" report "$out" >&3
    fi
}
