# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import pytest

import large_matrix_tail_report as study
from test_b20_q4_matrix_report import meta, packed, write


def make_study(root):
    out = meta(root / "trial", "new", card=2)
    (out / "site.txt").write_text("B24")
    doc = Path(study.__file__).with_name("b24_npu3_ten_call_reference.json")
    published = study.portable_summary(out, doc)[7, 20]
    base = meta(root / "serial-source", "7d2e", card=2)
    from large_q4_combined_report import REFERENCE
    (base / "native.txt").write_text(REFERENCE)
    for n in (1, 2):
        packed(base, 7, 20, n, "serial", 210, sha=published["sequence_sha256"])
    for policy in study.POLICIES:
        target = meta(out / policy, "new", card=2)
        for n in (1, 2):
            path = packed(target, 7, 20, n, "fused", 180 if policy == "dynamic" else 200,
                          candidate=True, sha=published["sequence_sha256"])
            data = json.loads(path.read_text())
            if policy == "dynamic":
                data.update(tail_policy=policy, measured_tail_symbol="v9_parallel_terminal_large")
            data["committed_work"] = [dict(windows="a"*64, tail="b"*64, tail_by_q="c"*64,
                                           ambiguous_rows=[]) for _ in range(10)]
            data["traffic"] = [dict(row_window_prefetch=[[0]*4]*20, row_query_final=[[0]*4]*20) for _ in range(10)]
            write(path, data)
    return out


def test_natural_pair_checks_work_and_both_blocks(tmp_path):
    out = make_study(tmp_path)
    study.report(out, 20, 2)
    result = json.loads((out / "g7-bs20-tail-pair.json").read_text())
    assert result["graph_LI_tail_saved_us"]["graph"] == 20
    assert result["matched_ordered_GETs_and_Q_all_calls"]
    assert result["same_card_target"]["dynamic"]["gain_pct"] == pytest.approx(100*(1-180/210))
    path = out / "dynamic/g7/bs20/block2/fused/packed_result.json"
    data = json.loads(path.read_bytes())
    data["committed_work"][3].update(windows="d"*64, ambiguous_rows=[7], tail_by_q=None)
    write(path, data)
    study.report(out, 20, 2)
    result = json.loads((out / "g7-bs20-tail-pair.json").read_text())
    assert not result["matched_ordered_GETs_and_Q_all_calls"]
    assert result["blocks"][1]["identical_calls"]["windows"] == 9
    assert result["blocks"][1]["identical_calls"]["per_q_unresolved"] == 1
    data["li_binary_sha256"] = "e"*64
    write(path, data)
    with pytest.raises(ValueError, match="LI implementations differ"):
        study.report(out, 20, 2)


@pytest.mark.parametrize("study_name", ["tail", "w2", "factorial"])
def test_natural_pair_shell_runs_reverse_order_and_resumes(tmp_path, study_name):
    import subprocess
    support = Path(study.__file__).parent
    command = r'''
set -euo pipefail
out="$1"
workers="$2"
area="$out"
matrix_archive="$out/portable.json"
matrix_site=B20
peer_physical_npu=5
PYTHON=mocked
groups=(7)
batches=(20 32)
if [[ $3 == w2 ]]; then
    PEER_MATRIX_STUDY=window-w2-natural
    groups=(7 2 10 4 17)
    batches=(32)
elif [[ $3 == factorial ]]; then
    PEER_MATRIX_STUDY=window-tail-factorial
    PEER_FLOW_CLOCKS=1
    groups=(7 2)
fi
exec 3>&1
source "$workers/large_matrix_tail_pair.sh"
matrix_prepare_group() { trace=trace; prepared_bank=bank; }
matrix_local_placement() { :; }
set_cpu_placement() { :; }
mocked() {
    case "${2##*/}" in
        large_matrix_tail_report.py|window_w2_natural_report.py|window_tail_factorial_report.py) [[ $3 == "$out" ]];;
        large_batch_placement.py)
            case "$3" in
                get) [[ -s $4 ]]; echo '3 adapter';;
                compare) cmp "$4" "$5";;
                *) return 2;;
            esac;;
        *) return 2;;
    esac
}
run_arm() {
    local group=$1 batch=$2 dir="$5/fused"
    [[ $3 == trace && $4 == fused && $prepared_bank == bank ]]
    env | grep -qx "PEER_MATRIX_TAIL=$PEER_MATRIX_TAIL"
    mkdir "$dir"
    echo info >"$dir/thp.json"
    echo '{}' >"$dir/packed_result.json"
    if [[ ${PEER_MATRIX_STUDY:-} == window-tail-factorial ]]; then
        case $PEER_MATRIX_PHASE_ARM in off|w2) expected=0;; three|both) expected=1;; esac
        env | grep -qx "KVIP_LARGE_MATRIX_THREE_BATCH=$expected"
        [[ $PEER_MATRIX_TAIL == fine_order && $5 == "$out/$PEER_MATRIX_PHASE_ARM/g$group/bs$batch/"* ]]
        echo '{}' >"$dir/flow_bandwidth_diagnostic.json"
        echo "$group $batch $PEER_MATRIX_PHASE_ARM" >>"$out/executed"
    elif [[ ${PEER_MATRIX_STUDY:-} == window-w2-natural ]]; then
        [[ $PEER_MATRIX_TAIL == fine_order && $5 == "$out/$PEER_MATRIX_PHASE_ARM/g$group/bs32/"* ]]
        env | grep -qx "PEER_MATRIX_PHASE_ARM=$PEER_MATRIX_PHASE_ARM"
        echo "$group $batch $PEER_MATRIX_PHASE_ARM" >>"$out/executed"
    else
        echo "$group $batch $PEER_MATRIX_TAIL" >>"$out/executed"
    fi
}
run_large_matrix_natural_pair
run_large_matrix_natural_pair
'''
    subprocess.run(["bash", "-c", command, "test-tail-pair", str(tmp_path), str(support),
                    study_name], check=True)
    if study_name == "factorial":
        expected = [f"{group} {batch} {arm}" for group in (7,2) for batch in (20,32)
                    for arm in ("off","w2","three","both","both","three","w2","off")]
    elif study_name == "w2":
        expected = [f"{group} 32 {arm}" for group in (7, 2, 10, 4, 17)
                    for arm in ("off", "w2", "w2", "off")]
    else:
        expected = [f"7 {batch} {arm}" for batch in (20, 32)
                    for arm in ("fine_order", "dynamic", "dynamic", "fine_order")]
    assert (tmp_path / "executed").read_text().splitlines() == expected
