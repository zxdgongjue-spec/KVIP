# SPDX-License-Identifier: Apache-2.0
"""Run the fused packed measurement through the URMA graph-capture interface on CPU."""
from types import SimpleNamespace

import pytest

import bs20_stage_compare
import bs20_stage_diagnostic
import execution
from kvip.adapters.kvaf import KvafGetLease
from large_batch_input import FrozenRound
from reporting import timing_summary
from test_fixed_q4_packed_worker import FakeNPU, State


class FusedForward:
    def __init__(self, run):
        self.run = run
        self.terminal = SimpleNamespace(times=SimpleNamespace(zero_=lambda: None))

    def __call__(self):
        self.run()

    def set_diagnostics(self, enabled):
        self.diagnostics = enabled


class Ledger:
    def __init__(self, inputs):
        self.inputs = inputs
        self.traffic = []
        self.roster_checks = []

    def reset(self, state):
        state.reset()

    def validate(self, state, inputs, ordinal):
        assert inputs is self.inputs and state.native.output.value == 6
        assert ordinal == len(self.traffic)
        self.traffic.append(ordinal)
        self.roster_checks.append(ordinal)


@pytest.mark.parametrize("missing_clocks", [False, True])
def test_urma_lends_the_same_ten_call_graph_to_untimed_diagnostics(tmp_path, monkeypatch, missing_clocks):
    npu = FakeNPU()
    torch = SimpleNamespace(npu=npu)
    stream = SimpleNamespace(npu_stream=11, synchronize=lambda: None)
    npu.current_stream = lambda device: stream
    npu.synchronize = lambda device: None

    # The actual URMA lease's constructor binds native device resources. Its capture
    # scope and stream checks below only need the fields populated here.
    lease = KvafGetLease.__new__(KvafGetLease)
    lease.torch, lease.device, lease.stream = torch, 0, stream
    lease.closed = lease.capturing_startup = lease.capture_fence_failed = False
    assert not hasattr(lease, "graphs") and not hasattr(lease, "retain_graph")

    inputs = SimpleNamespace(source_round=1)
    states = [State(inputs, torch, None) for _ in range(10)]
    for state in states:
        state.lease = lease
        state.forward = FusedForward(state.forward)
        state.check_completion = lambda: None
    frozen = Ledger(inputs)
    proof = {}
    protocol = []
    physical_graphs = []
    submissions = []
    make_graph = npu.NPUGraph

    def recorded_graph():
        graph = make_graph()
        physical_graphs.append(graph)
        replay = graph.replay

        def submit():
            submissions.append(graph)
            replay()

        graph.replay = submit
        return graph

    monkeypatch.setattr(npu, "NPUGraph", recorded_graph)
    monkeypatch.setattr(bs20_stage_diagnostic, "missing_stage_clocks", lambda *args: missing_clocks)
    monkeypatch.setattr(bs20_stage_diagnostic, "signatures", lambda states, ledger, schedules: tuple(ledger.traffic))
    monkeypatch.setattr(bs20_stage_compare, "guarded_calls", lambda states, traffic, *args, **kwargs: list(traffic))
    # Production quarantine terminates the process. Surface the original failure in pytest.
    monkeypatch.setattr(execution.NativeFetchSession, "quarantine", lambda reason, error: pytest.fail(str(error)))

    def profile(torch, tracked_graph, *, calls, **kwargs):
        assert npu.captured == states and len(submissions) == 4
        tracked_graph.replay()
        tracked_graph.completed()
        protocol.append(tracked_graph.submission_receipt())
        timing = dict(timing_summary([1] * calls), stage_mean_us={}, inter_kernel_gap_mean_us=0,
                      overlap_mean_us=0, outside_invocations_mean_us=0)
        return dict(timing=timing, samples=[{"us": 1}] * calls, accounting={}, trace="test")

    with bs20_stage_diagnostic.collect_at_validation_end(
            torch, states, frozen, "fine_order", None, lambda *_: {}, proof):
        result = execution.measure_replay_batch(
            torch, states, FrozenRound(inputs, []), SimpleNamespace(mode="bench", warmup=4, transport="urma"),
            tmp_path, fused=True, profile=profile, frozen=frozen)

    assert result["correctness"] == "PASS"
    assert protocol == [dict(captured_graphs=1, calls_per_graph=10, independent_states=10,
                             warmup_graph_submissions=4, official_graph_submissions=1, official_calls=10)]
    assert len(physical_graphs) == 1
    assert len(submissions) == 5 + int(missing_clocks)
    assert all(graph is physical_graphs[0] for graph in submissions)
    assert frozen.traffic == proof["stage_calls"] == list(range(10))
    assert proof["stage_evidence"]["additional_untimed_submissions"] == int(missing_clocks)
    assert not hasattr(lease, "retain_graph")
