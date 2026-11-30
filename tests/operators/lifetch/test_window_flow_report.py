# SPDX-License-Identifier: Apache-2.0
import copy
import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).parent/"support"))
from last_window_gate_report import WORK
from window_flow_report import CAP, CQ_ARM, ORDER, arm_summary, compare


def ledger(cap):
    digest = hashlib.sha256(str(cap).encode()).hexdigest()
    return [dict.fromkeys(WORK, digest) for _ in range(10)]


def make_arm(arm, duration):
    cap = CAP[arm]
    enabled = arm in CQ_ARM
    windows = [32,32,32,32 if cap == 1024 else 16]
    cq = dict(enabled=enabled, early_cqes_by_window=[0,0,32*enabled,0],
              early_tokens_by_window=[0,0,32*enabled,0], probes_by_window=[0,32*enabled,64*enabled,32*enabled],
              pending_tokens_before_window=[0,32,64,96-32*enabled],
              pending_tokens_after_retire_before_post=[0,32,64-32*enabled,96-32*enabled],
              tail_cqes=96+windows[-1]-32*enabled, total_cqes=96+windows[-1])
    return dict(correctness="PASS", rows=320, queries=1280, protocol=dict(calls=10,submissions=1),
                graph_event_us=duration*10, graph_mean_us=duration,
                samples=[dict(LI=90.,LI1=10.,LI23=80.,tail=duration-100.) for _ in range(10)],
                traffic=[dict(windows=windows, peak_row=4,saturated_rows=0,final=15 if cap==1024 else 30) for _ in range(10)],
                cq=[copy.deepcopy(cq) for _ in range(10)], work=ledger(cap),
                private_first=[dict(q_count=1,post_to_first_cq_us=[18.],earliest_private_success_from_first_post_us=7.,
                                    last_post_to_first_success_us=-2.,critical_team_last_private_stream_first_wait_us=18.)
                               for _ in range(10)])


def blocks(budgets):
    arm_times = {"full": 180., "cap":165., "cq":178., "cap_cq":160.}
    results = []
    for i,order in enumerate((ORDER, ORDER[::-1])):
        names=[k for k in order if CAP[k] in budgets]
        results.append(dict(order=names, arms={k:make_arm(k,t+(i if k=="cq" else 0)) for k,t in arm_times.items() if k in names}))
    return results if budgets else []


def sample(budgets=()):
    images = {"natural": dict(li="a"*64, tail="b"*64)}
    if budgets:
        images["guarded"] = dict(li="c"*64, tail="b"*64)
    return dict(format="large_q4_window_flow_v1",correctness="PASS",guard_budgets=list(budgets), images=images,
                captured_work={str(cap):ledger(cap) for cap in budgets},
                natural_blocks=blocks((1024,384)), flow_blocks=blocks(budgets))


@pytest.mark.parametrize("subset",[(), (384,), (1024,), (1024,384)])
def test_summary_of_scoped_guarded_blocks(subset):
    d=sample(subset)
    report=compare(d)
    assert bool(report["controlled_blocks"]) == bool(subset)
    assert report["natural_comparisons"]["cap_vs_full"]["natural_graph_saved_by_block_us"] == [15.,15.]
    assert report["natural_comparisons"]["cq_vs_full"]["natural_graph_saved_by_block_us"] == [2.,1.]
    assert report["natural_comparisons"]["cap_cq_vs_cap"]["same_budget_work_matched"] == [10,10]


def test_drift_with_cq_treatment_requires_and_accepts_reference():
    d=sample()
    d["natural_blocks"][0]["arms"]["cq"]["work"][0] = ledger(41)[0]
    with pytest.raises(ValueError,match="Missing guarded"): compare(d)
    d["guard_budgets"]=[1024]; d["captured_work"]={"1024":ledger(1024)}; d["flow_blocks"]=blocks([1024]); d["images"]=sample([1024])["images"]
    assert compare(d)["natural_comparisons"]["cq_vs_full"]["same_budget_work_matched"] == [9,10]
    d["flow_blocks"][0]["arms"]["cq"]["work"][0] = ledger(80)[0]
    with pytest.raises(ValueError,match="Controlled work changed"): compare(d)


def test_zero_dose_and_order_disagreement():
    d=sample()
    for b in d["natural_blocks"]:
        a=b["arms"]["cq"]
        for c in a["cq"]:
            c.update(early_tokens_by_window=[0]*4, early_cqes_by_window=[0]*4, pending_tokens_before_window=[0,32,64,96],
                     pending_tokens_after_retire_before_post=[0,32,64,96], tail_cqes=128)
        a["work"][0] = ledger(42)[0]
    a=d["natural_blocks"][1]["arms"]["cq"]
    a.update(graph_event_us=1880.,graph_mean_us=188.)
    report=compare(d)["natural_comparisons"]["cq_vs_full"]
    assert report["natural_graph_direction"] == "MIXED_OR_TIED" and report["dose_notes"] == ["NO_CQ_DOSE_IN_AT_LEAST_ONE_BLOCK"]
    d["natural_blocks"][1]["order"].reverse()
    with pytest.raises(ValueError,match="run order"): compare(d)


def test_no_cap_dose_and_receipt_failure():
    d=sample()
    for b in d["natural_blocks"]:
        for key in ("cap","cap_cq"):
            for t,c in zip(b["arms"][key]["traffic"], b["arms"][key]["cq"]):
                t["windows"]=[32]*4
                c["total_cqes"]+=16; c["tail_cqes"]+=16
    assert compare(d)["natural_comparisons"]["cap_vs_full"]["dose_notes"] == ["NO_CAP_DOSE_IN_AT_LEAST_ONE_BLOCK"]
    a=d["natural_blocks"][1]["arms"]["cap_cq"]
    a["cq"][2]["pending_tokens_after_retire_before_post"][2]+=1
    with pytest.raises(ValueError,match="accounting"): arm_summary("cap_cq",a)


def test_packet_and_selected_card_path(tmp_path, capsys):
    import gzip
    import json
    from window_flow_report import report

    d = sample()
    d["identity"] = dict(group=7,batch=32,host="localhost",physical_npu=0,native="source")
    root = tmp_path/"peer-baseline"/"study"
    cell = root/"g7/bs32/block1/fused"
    cell.mkdir(parents=True)
    for k,v in dict(site="B24",physical_npu=0,host="localhost",native="source").items():
        (root/(k+".txt")).write_text(str(v))
    (cell/"placement_verified").touch()
    (cell/"thp.json").write_text(json.dumps(dict(status="measured",page_mode="thp",coverage_min_pct=100,
                                                 ub_device="hca0",numa_pages_overlapping_vmas={"0":1})))
    (cell/"window_flow.json").write_text(json.dumps(d))
    report(root)
    path = tmp_path/"B24-NPU0-G7-BS32-window-flow.json.gz"
    packet=json.loads(gzip.decompress(path.read_bytes()))
    assert packet["assessment"]["natural_comparisons"]["cap_vs_full"]["mean_saved_us"]["graph"] == 15.
    assert f"RETURN_FILE={path} bytes=" in capsys.readouterr().out
    (root/"physical_npu.txt").write_text("4")
    with pytest.raises(ValueError,match="Foreign"): report(root)
