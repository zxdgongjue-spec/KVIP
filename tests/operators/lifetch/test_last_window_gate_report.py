# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
import gzip
import json

import pytest

import last_window_gate_report as report


def workload(n):
    return {key:f"{n+1000*i:064x}" for i,key in enumerate(report.WORK)}


def arm(name):
    on = name=="on"
    rows=[dict(enabled=on,status="visible" if on else "pending",gate_begin_tick=1000+i,
               gate_end_tick=1050+i,window_counts=[1,2,3,4],last_window=4,pending_cq=4,
               cursor=0,sequence=3,depth=16,polls=12 if on else 1,first_visible=False,raw_cqe=4 if on else 0)
          for i in range(32)]
    sample=dict(LI1=50.,LI23=250.,gate=100. if on else 5.,tail=60. if on else 200.,post_li_span=170. if on else 215.)
    return dict(correctness="PASS",checked_queries=1280,checked_rows=320,
                graph_event_us=4800. if on else 5250.,graph_mean_us=480. if on else 525.,
                samples=[dict(sample) for _ in range(10)],gate_records=[deepcopy(rows) for _ in range(10)],
                graph_protocol=dict(captured_graphs=1,calls_per_graph=10,independent_states=10,official_graph_submissions=1,device_event_pairs=1,profiled_calls=10),
                li_binary_sha256="a"*64,tail_binary_sha256="b"*64,gate_binary_sha256="c"*64,
                work=[workload(i) for i in range(10)])


def data():
    return dict(format=report.FORMAT,correctness="PASS",shared_capture=True,measured_graphs=4,input_journals=10,
                identity=dict(group=7,batch=32,physical_npu=7,host="server",native="rev"),
                captured_work=[workload(i) for i in range(10)],
                gate_blocks=[dict(order=order,off=arm("off"),on=arm("on"))
                             for order in (["off","on"],["on","off"])])


def test_counted_gate_and_exact_work():
    x=report.compare_arms(data())
    assert x["status"]=="FASTER_IN_BOTH_BLOCKS"
    assert x["savings_us"]==dict(graph=45.,LI=0.,gate=-95.,tail=140.,post_li_span=45.)
    assert x["blocks"][1]["gate"]["on"]["waited_until_W4_visible_by_call"]==[32]*10


@pytest.mark.parametrize("change, reason", [
    ("wqe","changed_GET_Index_queue_or_schedule"),("idx","changed_GET_Index_queue_or_schedule"),
    ("route","changed_GET_Index_queue_or_schedule"),("correctness","missing_correctness"),
    ("shared","missing_shared_capture"),("device_pairs","unexpected_graph_protocol"),("different_image","changed_binary"),
    ("no_overlap","no_observed_W4_wait_on_this_block"),("on_not_ready","gate_protocol_not_verified"),
    ("earlier_window","gate_also_treated_rows_without_W4"),
])
def test_insufficient_evidence(change,reason):
    d=data()
    a=d["gate_blocks"][0]["on"]
    if change=="wqe": a["work"][2]["wqe_addresses_and_private_queues"]="f"*64
    if change=="idx": a["work"][0]["complete_index"]=None
    if change=="route": a["work"].reverse()
    if change=="correctness": a["correctness"]="FAIL"
    if change=="shared": d["shared_capture"]=False
    if change=="device_pairs": a["graph_protocol"]["device_event_pairs"]=10
    if change=="different_image": a["gate_binary_sha256"]="e"*64
    if change=="no_overlap":
        for call in a["gate_records"]:
            for r in call: r.update(first_visible=True,polls=1)
    if change=="on_not_ready": a["gate_records"][9][31]["status"]="pending"
    if change=="earlier_window": a["gate_records"][9][31].update(window_counts=[1,2,3,0],last_window=3)
    result=report.compare_arms(d)
    assert result["status"]=="INCONCLUSIVE" and reason in result["reasons"] and result["savings_us"] is None


def test_shrinking_tail_can_increase_whole_interval():
    d=data()
    for b in d["gate_blocks"]:
        b["on"].update(graph_event_us=5500.,graph_mean_us=550.)
        for v in b["on"]["samples"]:
            v.update(gate=175.,post_li_span=245.)
    result=report.compare_arms(d)
    assert result["status"]=="SLOWER_IN_BOTH_BLOCKS" and result["savings_us"]["tail"]>0
    assert result["savings_us"]["post_li_span"]<0 and result["savings_us"]["graph"]<0


def test_one_warmup_order_does_not_prove_improvement():
    d=data()
    d["gate_blocks"][1]["on"].update(graph_event_us=5500,graph_mean_us=550)
    assert report.compare_arms(d)["status"]=="INCONCLUSIVE_ORDER_OR_STAGE"


def test_bad_gate_vs_post_li_bounds():
    d=data()
    d["gate_blocks"][0]["on"]["samples"][9]["post_li_span"]=10
    with pytest.raises(ValueError,match="does not include"):
        report.compare_arms(d)


def test_report_fixture_writes_only_to_work(tmp_path,capsys):
    root=tmp_path/"peer-baseline"/"gate"
    cell=root/"g7/bs32/block1/fused"
    cell.mkdir(parents=True)
    d=data()
    for k,v in dict(site="B20",physical_npu=7,host="server",native="rev").items():
        (root/(k+".txt")).write_text(str(v))
    (cell/"thp.json").write_text(json.dumps(dict(status="measured",page_mode="thp",coverage_min_pct=100,
              ub_device="adapter",numa_pages_overlapping_vmas={"3": 100})))
    (cell/"placement_verified").touch()
    (cell/"last_window_gate.json").write_text(json.dumps(d))
    report.report(root)
    dst,=tmp_path.glob("*.gz")
    assert not list(root.rglob("*.gz"))
    result=json.loads(gzip.decompress(dst.read_bytes()))
    assert (result["assessment"]["savings_us"]["post_li_span"],result["physical_npu"])==(45.,7)
    assert capsys.readouterr().out.count("RETURN_FILE=")==1


def test_worker_profile_and_gate_records_feed_report():
    from test_fixed_q4_packed_timing import fixture
    from last_window_gate_worker import paired_profile
    from last_window_gate import decode, SYMBOL
    from large_two_cold import MATRIX_SYMBOL
    tail="v9_parallel_terminal_large_bs32_fine_order"
    d=data()
    for block in d["gate_blocks"]:
        for label in block["order"]:
            on=label=="on"
            slots=block[label]
            events=fixture(["v9_li_large_hot",MATRIX_SYMBOL,SYMBOL,tail])
            parsed=paired_profile(events,"scope",1000.,SYMBOL,tail)["packed"]
            slots.update(parsed)
            row=decode([100,110,int(on),4 if on else 3,4,4,0,3,12 if on else 1,0,
                        4 if on else 0,16,1,2,3,4], on)
            slots["gate_records"]=[[row]*32 for _ in range(10)]
    result=report.compare_arms(d)
    assert result["reasons"]==[]
    assert result["blocks"][0]["means_us"]["on"]["post_li_span"]==34.
    assert result["savings_us"]["graph"]==0.
