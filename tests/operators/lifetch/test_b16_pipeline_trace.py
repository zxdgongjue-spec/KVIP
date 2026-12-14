# SPDX-License-Identifier: Apache-2.0
import json
from collections import defaultdict

import pytest

from b16_pipeline_trace import select_sample, write_trace


def profile(ccu, graph_us):
    # Four independent two-row scoring rounds feed two four-row gates.
    rounds = [dict(row_begin=i*2, row_end=i*2+2, reads=112, score_start_tick=400*i,
                   score_ready_tick=400*i+480, last_topk_tick=400*i+528,
                   last_lidu_tick=400*i+650, last_post_tick=400*i+720) for i in range(4)]
    stages = [dict(row_begin=r["row_begin"], row_end=r["row_end"], topk_ticks=40, lidu_ticks=85,
                   plan_install_ticks=45) for r in rounds]
    events = [dict(stage="score", start_tick=0, end_tick=480, aiv=5, row=1, tile_begin=3, tile_end=10),
              dict(stage="topk", start_tick=488, end_tick=528, row=0, q=1)]
    data = dict(clock="AscendC GetSystemCycle", graph_event_us=graph_us, origin_cycle=2**42 + graph_us,
                rounds=rounds, producer_stages=dict(rounds=stages), last_post_tick=1920,
                all_get_done_bound_tick=2500, device_events=events)
    if ccu:
        events.append(dict(stage="post_descriptor", start_tick=675, end_tick=720, row=1, q=2))
        data["get_nodes"] = [dict(kind="ccu", join_scope="chain", row_begin=i*4, row_end=i*4+4,
                                  get_start_tick=980+800*i, resolver_stage1_end_tick=1050+800*i,
                                  get_done_tick=2500, gathered_reads=224, reads=448*i,
                                  request_begin=0, request_end=448*i, sequence=33+i,
                                  physical_worker_reads=[64*i]*7, post_commit_q_ticks=[[980+800*i]*4]*4,
                                  post_ub_packed_q=[[1, 1, 0, 1]]*4) for i in range(2)]
        data["worker_finish_bound_ticks"] = [2300+i for i in range(7)]
    else:
        events += [dict(stage="fifo_wait", start_tick=-30, end_tick=650, worker=0, ordinal=0),
                   dict(stage="submit", start_tick=650, end_tick=750, worker=0, ordinal=1),
                   dict(stage="cq_poll", start_tick=750, end_tick=2400, worker=0, ordinal=2)]
        data["get_nodes"] = [dict(kind="aiv_fused", get_start_tick=650, get_done_tick=2500, reads=448,
                                  last_observed_cq_poll_end_tick=2400, workers=[dict(trace_capacity_reached=True)])]
    return data


def test_trace_aligned_replays_are_real_and_bounds_are_explicit(tmp_path):
    arms = {"historical-aiv": dict(diagnostic_samples=[profile(False, us) for us in [308, 450, 106]]),
            "ccu-post7-fast448-c16-a15": dict(diagnostic_samples=[profile(True, us) for us in [400, 20, 150]])}
    trace = json.loads(write_trace(tmp_path, {"case-one": arms, "case-two": arms}).read_text())
    events, meta = trace["traceEvents"], trace["metadata"]
    assert [(s["replay"], s["graph_event_us"]) for s in meta["samples"]] == [(1, 308), (3, 150)] * 2
    assert [s["origin_cycle"] for s in meta["samples"]] == [2**42+308, 2**42+150] * 2
    titles = [e["args"]["name"] for e in events if e["name"] == "process_name"]
    assert titles[:2] == ["case-one · Compare", "case-two · Compare"]
    assert meta["ticks_per_display_us"] == 1000 and meta["first_score_display_tick"] == 30
    lanes = defaultdict(list)
    for e in events:
        if e["ph"] == "M":
            continue
        args = e["args"]
        assert e["ts"] == (args["start_tick"] + 30) / 1000
        if e["ph"] == "X":
            assert e["dur"] == args["ticks"] / 1000 > 0
            lanes[e["tid"]].append((args["start_tick"], args["end_tick"]))
        else:
            assert e["ph"] == "i" and e["s"] == "t" and "dur" not in e
    for intervals in lanes.values():
        assert all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:]))
    assert len([e for e in events if e["name"] == "score" and e["args"]["aiv"] == 5]) == 4
    assert len([e for e in events if e["name"] == "submit" and e["cat"] == "device"]) == 2
    assert len([e for e in events if e["name"] == "cq_poll" and e["cat"] == "device"]) == 2
    markers = [e for e in events if e.get("cat") == "bound" and "worker" in e["args"]]
    assert len(markers) == 14 and all(e["ph"] == "i" for e in markers)
    windows = [e for e in events if "shared join" in e["name"]]
    assert len(windows) == 2 and all(e["args"]["start_tick"] == 1850 for e in windows)
    assert all(e["cat"] == "bound" and e["args"]["end_tick"] == 2500 for e in windows)
    assert len([e for e in events if e["name"] == "G1 FastCommit entry"]) == 32
    assert all(e["args"]["physical_worker_reads"] == [64]*7 for e in events if e["name"] == "G2 FastStamp")


def test_invalid_or_unrelated_observations_are_rejected(tmp_path):
    for times in ([], [1, float("nan")], [0, 10]):
        with pytest.raises(ValueError, match="profile graph timings"):
            select_sample(dict(diagnostic_samples=[dict(graph_event_us=t) for t in times]))
    for error in ("clock", "round", "join", "worker", "interval"):
        sample = profile(True, 150)
        if error == "clock":
            sample["clock"] = "host"
        elif error == "round":
            sample["rounds"][0]["row_end"] += 1
        elif error == "join":
            sample["get_nodes"][0]["get_done_tick"] -= 1
        elif error == "worker":
            sample["worker_finish_bound_ticks"][0] = 2501
        else:
            sample["device_events"][0]["end_tick"] = -1
        with pytest.raises(ValueError):
            write_trace(tmp_path, {"case": {"arm": dict(diagnostic_samples=[sample])}})
    assert not (tmp_path / "trace.json").exists()
