# SPDX-License-Identifier: Apache-2.0
"""Completion markers from a separate profiled hybrid graph."""
import json

import pytest

import b16_official as official
from b16_pipeline_trace import attach_hybrid_bounds, write_hybrid_trace
from test_b16_official import log_for
from v2_bench import read_worker_bounds


def _report():
    return dict(origin_cycle=10000, ccu_reads=[7, 8, 9, 10], aiv_reads=[40]*4,
                device_events=[dict(stage="ccu_pack", worker=0, start_tick=3, end_tick=8)],
                aiv_completion_bound_tick=675)


def test_hybrid_uses_the_seven_final_mission_stamps_and_one_join(tmp_path):
    lease = [0]*30
    lease[14:16] = [2048, 2176]
    lease[24:27] = [7, 0, 1]
    report = _report()

    def copy(dst, size, src, n, kind):
        assert (size, n, kind) == (7*64, 7*64, 2)
        assert src == lease[15] + 17*64
        for i in range(7):
            dst[8*i] = 10600 + i*20
        return 0

    bounds = read_worker_bounds(copy, lease, 7, report["origin_cycle"])
    attach_hybrid_bounds(report, bounds, [dict(kernel_finish_cycle=10735, ccu=dict(reads=10))])
    assert report["worker_finish_bound_ticks"] == list(range(600, 721, 20))
    assert report["ccu_join_bound_tick"] == 735
    trace = json.loads(write_hybrid_trace(tmp_path, [("miss5-bs16", "ccu-hybrid-dual", report)]).read_text())
    events = [e for e in trace["traceEvents"] if e.get("cat") == "bound"]
    assert len(events) == 9 and all(e["ph"] == "i" and "dur" not in e for e in events)
    assert [e["args"]["start_tick"] for e in events] == [*bounds, 675, 735]
    assert trace["metadata"]["samples"][0]["ccu_join_bound_tick"] == 735
    lease[26] = 0
    with pytest.raises(ValueError):
        read_worker_bounds(copy, lease, 7, report["origin_cycle"])


def test_hybrid_rejects_mismatched_lease_missing_worker_or_early_join():
    report = _report()
    for workers, done, reads in (([500]*7, 800, 8), ([500]*6, 800, 10), ([0]*7, 800, 10),
                                 ([900]*7, 800, 10), ([100]*7, 650, 10)):
        with pytest.raises(ValueError):
            attach_hybrid_bounds(report, workers, [dict(kernel_finish_cycle=10000+done, ccu=dict(reads=reads))])
    with pytest.raises(ValueError):
        attach_hybrid_bounds(report, [200]*7, [])
    assert "ccu_join_bound_tick" not in report


def test_confirmation_chain_needs_clean_capture_then_profile(tmp_path, monkeypatch):
    path = tmp_path / "worker.log"
    key = "ccu-hybrid-t1"
    prefix = "HYBRID_AIV ready=1 workers=4 jettys=1,2,3,4 tpns=4,3,9,9\n"
    clean = log_for(16).replace("READY device=", "READY tpns=[1,2,3,4,5,6,7] device=")
    profiled = clean[clean.index("[KVAF_CCU] GRAPH_ORDER"):].replace("profile=0", "profile=1")
    path.write_text(prefix + clean)
    assert official.read_transport(path, key, 16, 1, hybrid_confirm=True)["graph"]["chain_captures"] == 1
    probe = official.Probe(key)
    probe.hybrid_tickets = 4
    monkeypatch.setattr(official, "Probe", lambda arm: probe)
    assert official.read_transport(path, key, 16, 1)["graph"]["chain_captures"] == 1
    with pytest.raises(ValueError):
        official.read_transport(path, key, 16, 1, hybrid_confirm=True)
    path.write_text(prefix + clean + profiled)
    assert official.read_transport(path, key, 16, 1, hybrid_confirm=True)["graph"]["chain_captures"] == 2
    path.write_text(prefix + clean + profiled.replace("profile=1", "profile=0"))
    with pytest.raises(ValueError):
        official.read_transport(path, key, 16, 1, hybrid_confirm=True)
