# SPDX-License-Identifier: Apache-2.0
"""Exercise the archive-only evidence join and the diagnostic-only shell loop."""
import gzip
import json
from pathlib import Path
import subprocess
import sys

import pytest

SUPPORT = Path(__file__).parent / "support"
sys.path.insert(0, str(SUPPORT))
import large_matrix_staged_report as report


def case(batch):
    query = dict(query=1, batches=[dict(tokens=10, cq_seen_us=23, first_poll_us=18, post_end_us=12, post_begin_us=11)])
    single = dict(team=1, row=0, queries=[query], prefetch=dict(end_us=12, begin_us=10))
    partners = [dict(team=0, row=r, queries=[query], prefetch=dict(end_us=19+r, begin_us=15)) for r in [2, 3]]
    call = dict(last_finishing=dict(row=3, query=1, team=0, exit_us=30, ties=[[3, 1]]),
                rows=[single, *partners], terminal_span_us=30,
                work=dict(windows={"ordered_GET": "a"}, tail_by_q={"ordered_GET": "b"}))
    return dict(format="large_q4_staged_clocks_v1", correctness="PASS", clock_mhz=50.0,
                li_build_fingerprint="li", li_binary_sha256="li-sha", ordinary_tail_binary_sha256="tail-sha", checked_rows=batch*10, checked_queries=batch*40,
                diagnostic_protocol="one_diagnostic_graph_ten_independent_states",
                calls=[call]*10, identity=dict(group=7, batch=batch, host="hostname", physical_npu=5, native="rev",
                sequence_sha256="trace", calls=10, donor_rows=list(range(batch)), kvaf_get_kernel_sha256="kvaf"))


def test_archive_and_critical_team(tmp_path, capsys):
    root = tmp_path / "peer-baseline/large-q4-staged-clocks-test"
    root.mkdir(parents=True)
    for k,v in dict(host="hostname", native="rev", physical_npu="5", site="B24").items():
        (root / (k+".txt")).write_text(v)
    for batch in report.BATCHES:
        cell = root / f"g7/bs{batch}/block1/fused"
        cell.mkdir(parents=True)
        (cell / "placement_verified").touch()
        (cell / "staged_clocks.json").write_text(json.dumps(case(batch)))
        (cell / "thp.json").write_text(json.dumps(dict(numa_pages_overlapping_vmas={"3":123},
                    status="measured", page_mode="thp", ub_device="HCA", coverage_min_pct=99.5)))
    report.write_bundle(root)
    packed, = root.glob("*.json.gz")
    saved = json.loads(gzip.decompress(packed.read_bytes()))
    assert set(saved["cases"]) == {"20","24","32"}
    assert saved["archived_tail_pair"] is None
    assert f"RETURN_FILE={packed}" in capsys.readouterr().out
    report.write_bundle(root, destination_dir=tmp_path)
    assert (tmp_path / packed.name).read_bytes() == packed.read_bytes()
    values = saved["cases"]["32"]["critical_team"][0]
    assert values["team_rows"] == [2,3] and values["final_tokens"] == 20
    assert values["max_prefetch_drain_us"] == 7 and values["after_last_terminal_CQ_us"] == 7
    (root / "g7/bs20/block1/fused/placement_verified").unlink()
    with pytest.raises(ValueError, match="placement receipt"):
        report.write_bundle(root)


def test_partially_sampled_prefetch_and_concurrent_queues():
    call = case(20)["calls"][0]
    call["rows"][1]["prefetch"] = {"begin_us": None, "end_us": None}
    data = report.team_metrics(call)
    assert data["sampled_prefetch_rows"] == 1
    q = data["private_GETs_on_last_team"]
    assert (q["peak_unretired_tokens"], q["peak_unretired_batches"]) == (20, 2)
    longest = q["batches_by_ordinal"][1]["longest_post_to_seen"]
    assert (longest["post_duration_us"], longest["before_first_poll_us"], longest["first_poll_to_seen_us"]) == (1, 6, 5)
    call["rows"][2]["prefetch"] = {"begin_us": None, "end_us": None}
    assert report.team_metrics(call)["max_prefetch_drain_us"] is None


def test_digest_join_compares_complete_calls_and_input():
    d = case(20)
    historical = {"identity": dict(d["identity"]), "blocks":[{"fine_order":{
        "committed_work":[dict(windows="a",tail_by_q="b")]*5+[dict(windows="a",tail_by_q=None)]*5,
        "li_build_fingerprint":"li", "li_binary_sha256":"li-sha", "tail_binary_sha256":"tail-sha"}}]}
    row, = report.compare_work(d, historical)["matches_of_10"]
    assert (row["same_ordinal"], row["rematched"], row["same_LI_binary"]) == (5,5,True)
    historical["identity"]["sequence_sha256"] = "different"
    assert not report.compare_work(d, historical)["available"]


@pytest.mark.parametrize(("study", "batches"), [
    ("staged-clocks", (20, 24, 32)), ("first-wave-visibility", (32,)), ("last-window-pair", (32,)), ("ready-cq-prefix", (32,)),
])
def test_device_graph_count_and_no_resubmission_on_resume(tmp_path, study, batches):
    shell = r"""
set -euo pipefail
out=$1 workers=$2 matrix_archive="$1/no_archive.json" peer_physical_npu=5 PYTHON=dispatch
PEER_MATRIX_STUDY=$3
shift 3
batches=("$@")
exec 3>/dev/null
matrix_prepare_group() { trace=G7; prepared_bank=original; }
matrix_local_placement() { true; }
set_cpu_placement() { true; }
dispatch() {
    case "${2##*/}-$3" in
        large_matrix_staged_report.py-placement) true ;;
        large_batch_placement.py-get) [[ -s $4 ]]; echo "3 HCA" ;;
        large_batch_placement.py-compare) cmp "$4" "$5" ;;
        large_matrix_staged_report.py-report) echo staged-clocks >>"$out/events" ;;
        ready_prefix_report.py-"$out") echo ready-cq-prefix >>"$out/events" ;;
        last_window_gate_report.py-"$out") echo last-window-pair >>"$out/events" ;;
        first_wave_visibility_report.py-"$out") echo first-wave-visibility >>"$out/events" ;;
        *) return 99 ;;
    esac
}
run_arm() {
    [[ $PEER_MATRIX_TAIL == fine_order && $1 == 7 && $3 == G7 && $4 == fused ]]
    mkdir "$5/fused"
    echo "5 HCA" > "$5/fused/thp.json"
    if [[ $PEER_MATRIX_STUDY == ready-cq-prefix ]]; then
        echo ok > "$5/fused/ready_prefix.json"
    elif [[ $PEER_MATRIX_STUDY == last-window-pair ]]; then
        echo ok > "$5/fused/last_window_gate.json"
    else
        echo ok > "$5/fused/staged_clocks.json"
    fi
    echo "$2 fused" >> "$out/events"
}
source "$workers/large_matrix_staged_clocks.sh"
run_large_matrix_staged_clocks
run_large_matrix_staged_clocks
"""
    subprocess.run(["bash", "-c", shell, "test", str(tmp_path), str(SUPPORT), study, *map(str, batches)],check=True)
    assert (tmp_path/"events").read_text().splitlines() == [*(f"{b} fused" for b in batches), study, study]



def test_completed_pair_from_same_boot_after_container_machine_id_changed(tmp_path, monkeypatch):
    out, prior = tmp_path/"out", tmp_path/"prior"
    for root in (out, prior):
        root.mkdir()
        for name, value in dict(host="local", boot_id="same-boot", machine_id=root.name,
                                site="B20", physical_npu="0").items():
            (root/f"{name}.txt").write_text(value)
    monkeypatch.setattr(report, "completed_archives", lambda work, site, card: [prior])
    assert report.prior_pair(out) == prior
    (prior/"boot_id.txt").write_text("another-boot")
    assert report.prior_pair(out) is None
