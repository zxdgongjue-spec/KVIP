# SPDX-License-Identifier: Apache-2.0
import copy
import gzip
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parent/"support"))
from window_phase_report import ORDER, WINDOW, compare, report, window_peak
from last_window_gate_report import WORK


def receipt():
    source = [dict.fromkeys(WORK, f"{n:064x}") for n in range(10)]
    images = {s:dict(li=digest*64, tail="1"*64) for s, digest in (("natural", "2"), ("guarded", "3"))}
    blocks = []
    for order in (ORDER, ORDER[::-1]):
        arms = {}
        for arm in order:
            pre = [[100 + 100*w for w in range(4)] for _ in range(32)]
            post = copy.deepcopy(pre)
            if arm != "off":
                for row in range(32):
                    post[row][WINDOW[arm]] += 2 * (row % 4)
            phase = dict(ready_ticks=pre, post_ticks=post, after_post_ticks=post, window_tokens=[[1]*4]*32,
                         counter_mhz=1, step_ticks=2, tail_enter_tick=500, first_private_cq_tick=514, last_private_cq_tick=550)
            duration = 195.0 if arm == "w3" else 200.
            arms[arm] = dict(correctness="PASS", rows=320, queries=1280, protocol=dict(submissions=1,calls=10),
                             graph_mean_us=duration, graph_event_us=10*duration, work=copy.deepcopy(source),
                             samples=[dict(LI=100, LI1=20, LI23=80, tail=duration-107)]*10,
                             traffic=[dict(windows=[32]*4, final=30, peak_row=4)]*10,
                             phase_samples=[phase]*10,
                             private_first=[dict(q_count=1,post_to_first_cq_us=[15.],earliest_private_success_from_first_post_us=14.,
                                                 last_post_to_first_success_us=13.,critical_team_last_private_stream_first_wait_us=15.)]*10)
        blocks.append(dict(order=list(order),arms=arms))
    return dict(format="large_q4_window_phase_v1", correctness="PASS", counter_mhz=1, images=images, captured_work=source,
                restored_address_checks={"1024":10}, phase_blocks=blocks)


def test_half_open_sliding_peaks_and_unresolved_doorbell_time():
    assert window_peak([(1,1,4),(4,4,10),(5,5,8)], 4) == dict(issue=18,lower=18,upper=18)
    assert window_peak([(1,1,4),(5,6,10)], 4) == dict(issue=10,lower=10,upper=10)
    assert window_peak([(1,4,4),(5,6,10)], 4) == dict(issue=10,lower=10,upper=14)


def test_reverse_same_work_and_peak_direction():
    summary = compare(receipt())
    assert summary["comparisons"]["w3"] == dict(saved_mean_us=dict(graph=5,LI=0,tail=5),
        graph_saved_by_block_us=[5.,5.], target_peak_token_reduction_by_block=[16.,16.],
        graph_direction="FASTER_BOTH",target_peak_direction="LOWER_IN_BOTH_WITHIN_STAMP_BOUNDS")
    assert summary["blocks"][0]["arms"]["w3"]["last_private_cq_from_tail_entry_p50_us"] == 50
    assert summary["comparisons"]["w2"]["graph_direction"] == "MIXED_OR_TIED"



def test_phase_with_real_delays_and_no_peak_improvement():
    d = receipt()
    for block in d["phase_blocks"]:
        base = block["arms"]["off"]["phase_samples"]
        for s in base:
            for r in range(32):
                s["post_ticks"][r][2] = s["ready_ticks"][r][2] + 2 * (r % 4)
    outcome = compare(d)["comparisons"]["w3"]
    assert outcome["target_peak_direction"] == "NO_CONSISTENT_PEAK_REDUCTION"
    assert outcome["graph_direction"] == "FASTER_BOTH"


def test_missing_dose_or_changed_addresses():
    d = receipt()
    a = d["phase_blocks"][0]["arms"]["w2"]
    s = a["phase_samples"][5]
    s["post_ticks"][3][1] = s["ready_ticks"][3][1]
    with pytest.raises(ValueError, match="Missing requested row phase"):
        compare(d)
    d = receipt()
    d["phase_blocks"][1]["arms"]["w2"]["work"][9]["windows"] = "5"*64
    with pytest.raises(ValueError, match="captured work"):
        compare(d)


def test_packet_and_host_check(tmp_path, capsys):
    root = tmp_path/"peer-baseline"/"test"; cell = root/"g7/bs32/block1/fused"
    cell.mkdir(parents=True)
    for key, val in dict(site="B24", physical_npu="4", host="localhost", native="rev").items():
        (root/(key+".txt")).write_text(val)
    sample = receipt()
    sample["identity"] = dict(group=7,batch=32,physical_npu=4,host="localhost",native="rev")
    (cell/"window_phase.json").write_text(json.dumps(sample))
    (cell/"thp.json").write_text(json.dumps(dict(status="measured",page_mode="thp",coverage_min_pct=100,
                                                  ub_device="udma",numa_pages_overlapping_vmas={"1":100})))
    (cell/"placement_verified").touch()
    report(root)
    target = tmp_path/"B24-NPU4-G7-BS32-window-phase.json.gz"
    assert json.loads(gzip.decompress(target.read_bytes()))["assessment"]["comparisons"]["w3"]["graph_direction"] == "FASTER_BOTH"
    assert f"RETURN_FILE={target} bytes=" in capsys.readouterr().out
    (root/"physical_npu.txt").write_text("1")
    with pytest.raises(ValueError, match="Foreign"):
        report(root)
