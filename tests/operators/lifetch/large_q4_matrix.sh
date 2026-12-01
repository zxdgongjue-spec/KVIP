#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
repo=${1:?KVIP repository}
rev=${2:?controller revision}
mode=${3:-b24}
[[ $rev =~ ^[0-9a-f]{40}$ && $# -le 5 ]] || exit 2
[[ $(git -C "$repo" rev-parse --verify "$rev^{commit}") == "$rev" ]]
work=${PEER_G2_WORK:-/home/c00982601/CacheOS/ubmem-validation/recent-index-threshold}
case "$mode" in
    b20-review)
        [[ $# == 3 ]] || exit 2
        # Standard library only. Read both finished sessions on their original host.
        python=/usr/local/python3.12.13/bin/python3
        if [[ ! -x $python ]]; then python=python3; fi
        git -C "$repo" show "${rev}:tests/operators/lifetch/support/bs20_gate_recheck.py" |
            "$python" -B - "$work"
        exit
        ;;
    auto) [[ ${5:-} == dedicated-post || ${5:-} == dedicated-post-natural || ${5:-} == dedicated-post-row-cq || ${5:-} == dedicated-post-progress || ${5:-} == dedicated-post-credit || ${5:-} == dedicated-post-pipeline ]] || { echo 'auto site is supported for the dedicated Post studies only' >&2; exit 2; }
          site=AUTO; card=$4 ;;
    b12) site=B12; card=${4-4} ;;
    b16) site=B16; card=${4-0} ;;
    b20) site=B20; card=${4-7} ;;
    b20-npu0) [[ $# == 3 ]] || exit 2; site=B20; card=0 ;;
    b24) site=B24; card=${4-3} ;;
    *) echo "Usage: large_q4_matrix.sh REPOSITORY REVISION b12|b16|b20|b24|auto PHYSICAL_CARD [tail-pair|staged-clocks|first-wave-visibility|last-window-pair|ready-cq-prefix|window-flow|window-phase|window-w2-natural|window-tail-factorial|cq-credit-flow|dedicated-post|dedicated-post-natural|dedicated-post-row-cq|dedicated-post-progress|dedicated-post-credit|dedicated-post-pipeline]" >&2; exit 2 ;;
esac
[[ $card =~ ^[0-7]$ ]] || { echo "Select one physical NPU, 0 through 7: $card" >&2; exit 2; }
unset PEER_MATRIX_TAIL PEER_MATRIX_STUDY PEER_MATRIX_PHASE_ARM KVIP_LARGE_MATRIX_THREE_BATCH KVIP_LARGE_MATRIX_FINAL_BATCHES KVIP_LARGE_MATRIX_FINAL_SHAPE
if (( $# == 5 )); then
    [[ $5 == tail-pair || $5 == staged-clocks || $5 == first-wave-visibility || $5 == last-window-pair || $5 == ready-cq-prefix || $5 == window-flow || $5 == window-phase || $5 == window-w2-natural || $5 == window-tail-factorial || $5 == cq-credit-flow || $5 == dedicated-post || $5 == dedicated-post-natural || $5 == dedicated-post-row-cq || $5 == dedicated-post-progress || $5 == dedicated-post-credit || $5 == dedicated-post-pipeline ]] || { echo "Unknown matrix study: $5" >&2; exit 2; }
    export PEER_MATRIX_STUDY="$5"
fi
if [[ ${PEER_MATRIX_STUDY:-} == dedicated-post || ${PEER_MATRIX_STUDY:-} == dedicated-post-natural || ${PEER_MATRIX_STUDY:-} == dedicated-post-row-cq || ${PEER_MATRIX_STUDY:-} == dedicated-post-progress || ${PEER_MATRIX_STUDY:-} == dedicated-post-credit || ${PEER_MATRIX_STUDY:-} == dedicated-post-pipeline ]]; then
    python=/usr/local/python3.12.13/bin/python3
    [[ -x $python ]] || python=python3
    site=$(git -C "$repo" show "${rev}:tests/operators/lifetch/support/large_batch_placement.py" |
        "$python" -B - dedicated-site "$work/peer-baseline" "$site" "$card")
fi
archive=
if [[ $site == B24 && $card == 3 ]]; then
    source_archive="$work/peer-baseline/fixed-q4-packed.IWXS7N"
    if [[ -s $source_archive/packed_summary.json && $(<"$source_archive/physical_npu.txt") == 3 &&
          $(<"$source_archive/host.txt") == "$(uname -n)" ]]; then
        archive=$source_archive
    elif (( $# < 4 )); then
        echo "Missing B24 NPU3 two-block archive: $source_archive" >&2; exit 1
    fi
fi
mkdir -p "$work/fused-scan-sources"
run="$work/fused-scan-sources/large-q4-matrix-$rev"
exec 8>"$run.lock"
flock 8
if [[ -e $run ]] && [[ $(git -C "$run" rev-parse HEAD 2>/dev/null) != "$rev" || -n $(git -C "$run" status --porcelain) ]]; then
    run=$(mktemp -d "$run.XXXXXX")
    git -C "$repo" worktree add -q --detach "$run" "$rev"
elif [[ ! -e $run ]]; then
    git -C "$repo" worktree add -q --detach "$run" "$rev"
fi
flock -u 8
exec 8>&-
if [[ -z $archive ]]; then
    archive="$run/tests/operators/lifetch/support/b24_npu3_ten_call_reference.json"
fi
export PEER_MATRIX_SITE="$site" PEER_G2_WORK="$work" PEER_LOCAL_ONLY=1 PEER_PHYSICAL_NPU="$card" ASCEND_RT_VISIBLE_DEVICES="$card"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
if [[ $site != B16 && $site != B12 ]]; then
    export PEER_REPLAY_PYTHON=${PEER_REPLAY_PYTHON:-$work/peer-baseline/python-da318bdb/bin/python}
fi
# A repeated invocation can export a verified receipt without acquiring the device again.
case ${PEER_MATRIX_STUDY:-} in
    first-wave-visibility) receipt_file=staged_clocks.json; reporter=first_wave_visibility_report.py ;;
    window-flow) receipt_file=window_flow.json; reporter=window_flow_report.py ;;
    window-phase) receipt_file=window_phase.json; reporter=window_phase_report.py ;;
    ready-cq-prefix) receipt_file=ready_prefix.json; reporter=ready_prefix_report.py ;;
    last-window-pair) receipt_file=last_window_gate.json; reporter=last_window_gate_report.py ;;
    *) receipt_file= ;;
esac
if [[ -n $receipt_file ]]; then
    previous="$work/peer-baseline/large-q4-$PEER_MATRIX_STUDY-$site-NPU$card-$rev-$(</proc/sys/kernel/random/boot_id)"
    if [[ -f $previous/g7/bs32/block1/fused/placement_verified && -s $previous/g7/bs32/block1/fused/$receipt_file ]]; then
        report_python=${PEER_REPLAY_PYTHON:-$work/peer-baseline/python-da318bdb/bin/python}
        [[ -x $report_python ]] || report_python=/usr/local/python3.12.13/bin/python3
        exec "$report_python" -B "$run/tests/operators/lifetch/support/$reporter" "$previous"
    fi
fi
if [[ $site == B12 ]]; then
    export PEER_B12_INPUTS="$work/b12-matrix-inputs"
    input_python=
    for py in "${PEER_REPLAY_PYTHON:-}" "$work/peer-baseline/python-da318bdb/bin/python" /usr/local/python3.12.13/bin/python3 python3; do
        if [[ -n $py ]] && "$py" -B -c 'import sys,numpy; assert sys.version_info >= (3,11)' 2>/dev/null; then
            input_python=$py
            break
        fi
    done
    [[ -n $input_python ]] || { echo 'B12 input checks require Python >=3.11 with NumPy.' >&2; exit 1; }
    "$input_python" -B "$run/tests/operators/lifetch/support/b12_matrix_inputs.py" "$repo" "$work" "$PEER_B12_INPUTS"
fi
export FIXED_Q4_BATCHES='32 28 24 20' FIXED_Q4_GROUPS='7 2 10 4 17'
unset PEER_TIMED_SOURCE KVAF_CPU_UB_DEVICE PEER_LARGE_COLD_WINDOWS PEER_FOUR_WINDOW_RANKS PEER_FOUR_WINDOW_CARRY PEER_PACKED_RESUME PEER_BS32_LI
unset PEER_FOUR_RANK_AUDIT PEER_FOUR_RANK_FOLLOWUP PEER_RANK_DIAG_SOURCE PEER_LOCAL_WINDOW_CLOCKS
unset BS20_TAIL_PAIR_ROOT BS20_TAIL_LIVE BS20_ROSTER_ARM BS20_SCORE_HELPERS BS20_SCORE_DONOR_PHASE
unset BS20_ROSTER_FIXED_ROOT BS20_ROSTER_PLACEMENT_ROOT BS32_STREAM_ARM BS32_STREAM_FIXED_ROOT BS32_STREAM_PLACEMENT_ROOT
exec bash "$run/tests/operators/lifetch/large_batch_npu4.sh" --combined-matrix "$archive"
