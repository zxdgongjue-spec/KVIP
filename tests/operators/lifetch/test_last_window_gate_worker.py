# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import numpy as np
import pytest

from last_window_gate_worker import OfficialGraph, paired_profile, relative_offsets
from test_fixed_q4_packed_timing import fixture


def test_slot_guard_preserves_captured_Q_order_and_ignores_empty_slots():
    traffic = dict(row_query_final=np.tile([4,0,2,3], (32,1)).tolist(),
                   row_window_prefetch=np.tile([2,5,9,1], (32,1)).tolist())
    # R-local old reservation order is Q4, Q1, Q3; empty Q2 has an unused zero.
    ts = np.tile([20,0,24,17], (32,1))
    offsets = relative_offsets(traffic, ts)
    np.testing.assert_array_equal(offsets, np.tile([3,0,7,0],(32,1)))
    ts[5,0] -= 2
    with pytest.raises(ValueError, match="gap or overlap"):
        relative_offsets(traffic, ts)


def test_only_one_actual_profiled_submission():
    submitted = []
    graph = OfficialGraph(SimpleNamespace(replay=lambda:submitted.append(1)))
    with pytest.raises(RuntimeError, match="synchronization"):
        graph.completed()
    graph.replay()
    graph.completed()
    with pytest.raises(RuntimeError, match="second official"):
        graph.replay()
    assert submitted == [1] and (graph.submitted,graph.retired) == (1,1)


GATE = "v9_last_window_ready_gate"
TAIL = "v9_parallel_terminal_large_bs32_fine_order"


def test_ten_mixed_device_invocations_include_gate_in_graph_and_exposed_tail_span():
    events = fixture(["v9_li_large_hot", "v9_li_large_matrix", GATE, TAIL])
    events.append(dict(name=GATE, ph="X", ts=events[0]["ts"], dur=1200, cat="cpu_op"))
    p = paired_profile(events,"scope",1060.,GATE,TAIL)
    assert p["packed"]["graph_event_us"] == 1060.
    assert len(p["packed"]["samples"]) == 10
    for sample in p["packed"]["samples"]:
        # Gate is [35,40], LI23 finishes at 23, tail finishes at 57 (all offsets per call).
        assert (sample["LI1"],sample["LI23"],sample["gate"],sample["tail"]) == (5.,4.,5.,6.)
        assert sample["post_li_span"] == 34.
        assert sample["span"] == sum(sample[k] for k in ("LI1","LI23","gate","tail","inter_kernel_gap"))


def test_missing_gate_cannot_be_reported_as_graph_overhead():
    events = fixture(["v9_li_large_hot", "v9_li_large_matrix", GATE, TAIL])
    events.pop(next(i for i,e in enumerate(events) if e.get("name") == GATE + "_1"))
    with pytest.raises(ValueError, match="ten single-AIV"):
        paired_profile(events,"scope",1060.,GATE,TAIL)


def test_prefix_experiment_measures_first_private_cq_and_last_team():
    from last_window_gate_worker import first_private_sample
    times = np.zeros((32, 4, 32), dtype=np.int64)
    counts = np.zeros((32, 4), dtype=np.int64)
    first = np.zeros_like(counts)
    teams = {"pairs": [[i, 31-i] for i in range(16)]}
    for r, q, p, s, final, end in [(0,0,70,80,90,130),(31,1,100,120,125,126),(1,0,101,110,115,120)]:
        times[r,q,[4,23,10]] = [p, final, end]
        counts[r,q], first[r,q] = 51,s
    out = first_private_sample(times,first,counts,teams,2)
    assert out["q_count"] == 3
    assert out["post_to_first_cq_us"] == [5,4.5,10]
    assert out["last_post_to_first_success_us"] == -10.5
    assert out["earliest_private_success_from_first_post_us"] == 5
    assert out["critical_team_last_private_stream_first_wait_us"] == 10
    first[2,3] = 555
    with pytest.raises(ValueError,match="empty"):
        first_private_sample(times, first, counts, teams, 2)
