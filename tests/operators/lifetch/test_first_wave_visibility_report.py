# SPDX-License-Identifier: Apache-2.0
import gzip
import json

import pytest

import first_wave_visibility_report as report
from staged_clock_worker import decode_call
from test_staged_clock_worker import graph_call


def fixture():
    native = graph_call(32)
    stamps, extra, seen = native[:3]
    call = decode_call(*native)
    plane = []
    for row in call["rows"]:
        lanes = []
        for q in row["queries"]:
            extra[row["row"]][q["query"]-1][5:8]=[9,3,1]
            if not q["batches"]:
                lanes.append([0]*32)
                continue
            # Sequence 11 at depth 4 expects generation 0. Owner bit 1 signals availability.
            before = [120, 121, 1, 3, 9, 11, 0x10000, 4]
            poll = [125, 126, 1, 3, 9, 11, 0, 4]
            later = [128, 129, 2, 3, 9, 11, 4, 4]
            retry = [127, 128, 2, 3, 9, 11, 4, 4]
            lanes.append(before+poll+later+retry)
        plane.append(lanes)
    return native, call, plane


def decode():
    raw, call, plane = fixture()
    report.add_snapshots(call, plane, *raw[:3], raw[-1])
    return call


def test_valid_first_wave_zero_and_retry_rows():
    native, call, plane = fixture()
    plane[0][0][24:] = [0]*8
    report.add_snapshots(call, plane, *native[:3], native[-1])
    a = report.summarize_call(call)
    assert a["nonempty_private_queries"] == 96
    assert a["sampled_rows"] == 32
    assert a["first_seen_minus_last_first_poll_us"] == 2
    assert a["w4_rows_at_first_private_seen"]["ready"] == list(range(32))
    assert a["statuses_per_Q"]["after_128_failed"]["not_sampled"] == 1
    assert a["closing_private_streams"] and all(x["private_cq"] for x in a["closing_private_streams"])
    assert a["closing_private_streams"][0]["w4_status"] == ["not_visible","not_visible","visible","visible"]


@pytest.mark.parametrize("failure", ("no_post", "new_owner", "cq_error", "zero_lane", "wrong_sequence",
                                      "late_poll", "unreported_retry", "reversed","wrong_anchor","false_retirement"))
def test_bad_mailbox(failure):
    args, call, plane = fixture()
    x = plane[0][0]
    if failure=="no_post": x[:8]=[0]*8
    if failure=="new_owner": x[6]=4
    if failure=="cq_error": x[22]=0x10004
    if failure=="zero_lane": plane[0][2][0]=120
    if failure=="wrong_sequence": x[5]=12
    if failure=="late_poll": x[9]=127
    if failure=="unreported_retry": x[24:]=[0,0,0,0,0,0,1,0]
    if failure=="reversed": x[18],x[22]=1,0
    if failure=="wrong_anchor": args[1][0][0][5]=8
    if failure=="false_retirement": x[18:21]=[3,0,9]
    with pytest.raises(ValueError):
        report.add_snapshots(call, plane, *args[:3], args[-1])


def test_unknown_unavailable_stays_unknown():
    args, call, plane = fixture()
    for r in (0,1,2):
        for q in range(4):
            if q==2:
                continue
            x=plane[r][q]
            for i in (0,1,2):
                x[i*8+2]=5
            x[24:]=[0]*8
        if r==2:
            call["rows"][r]["windows"][3]=0
            for lane in args[1][r]:
                lane[5:8]=[9,2,4]
            for q in (0,1,3):
                for i in (0,1,2):
                    plane[r][q][i*8+2]=4
    report.add_snapshots(call,plane,*args[:3],args[-1])
    metrics=report.summarize_call(call)
    cohort=metrics["w4_rows_at_first_private_seen"]
    assert cohort["active"]==31 and cohort["unresolved"]==[0,1]


def test_schema_missing_and_mixed():
    call = decode()
    del call["rows"][0]["queries"][0]["w4_snapshots"]
    with pytest.raises(ValueError,match="Missing visibility"):
        report.summarize_call(call)
    call["first_wave_visibility_schema"] = "legacy"
    with pytest.raises(ValueError,match="schema"):
        report.summarize_call(call)


def test_report_bundle(tmp_path,capsys):
    root=tmp_path/"peer-baseline"/"visible"
    cell=root/"g7/bs32/block1/fused"
    cell.mkdir(parents=True)
    for k,v in dict(host="host",physical_npu=0,native="controller",site="B20").items():
        (root/(k+".txt")).write_text(str(v))
    data=dict(format=report.FORMAT,correctness="PASS",first_wave_visibility_schema=report.SCHEMA,
              tail_profile="fine_order_with_first_wave_visibility",
              diagnostic_protocol="one_diagnostic_graph_ten_independent_states",
              identity=dict(group=7,batch=32,calls=10,physical_npu=0,host="host",native="controller"),
              checked_rows=320,checked_queries=1280,clock_mhz=1000.,calls=[decode()]*10)
    (cell/"placement_verified").touch()
    (cell/"thp.json").write_text(json.dumps(dict(status="measured",page_mode="thp",coverage_min_pct=100,
              ub_device="adapter",numa_pages_overlapping_vmas={"3": 100})))
    (cell/"staged_clocks.json").write_text(json.dumps(data))
    report.report(root)
    path,=tmp_path.glob("*.json.gz");s=json.loads(gzip.decompress(path.read_bytes()))
    assert s["staged"]["first_wave_visibility_schema"]==report.SCHEMA
    assert len(s["visibility_by_call"])==10 and "RETURN_FILE=" in capsys.readouterr().out
    data["format"]="large_q4_staged_clocks_v1"
    (cell/"staged_clocks.json").write_text(json.dumps(data))
    with pytest.raises(ValueError,match="schema"):
        report.report(root)


def test_visible_before_global_first_cq_and_still_pending_are_row_counts():
    args, call, plane = fixture()
    for r in range(5):
        for q in (0,1,3):
            # In these rows every observer still sees the old owner after private success.
            x=plane[r][q]
            x[18], x[22], x[26], x[30] = 1,0,1,0
    # In row 5 retirement is known from the exact final cursor, including before first Post.
    for q in (0,1,3):
        for i in range(4):
            x=plane[5][q]
            x[8*i+2:8*i+5]=[3,0,12]
    report.add_snapshots(call, plane, *args[:3], args[-1])
    a=report.summarize_call(call)
    cohort=a["w4_rows_at_first_private_seen"]
    assert cohort["still_pending"]==list(range(5)) and cohort["ready"]==list(range(5,32))
    assert a["statuses_per_Q"]["before_poll"]["retired"] == 3
    assert a["unique_rows_observing_each_status"]["before_poll"]["retired"] == 1
