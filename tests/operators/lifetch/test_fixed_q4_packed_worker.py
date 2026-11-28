# SPDX-License-Identifier: Apache-2.0
"""Check that all ten graph invocations see independent, correctly restored state."""
from contextlib import contextmanager, nullcontext
import json
from types import SimpleNamespace

import numpy as np
import pytest

import correctness
import execution
import large_batch_pair
from fixed_q4_packed_worker import FrozenPackedRound
from large_batch_input import FrozenRound
from reporting import timing_summary


class Buffer:
    def __init__(self, value=5):
        self.value = value

    def data_ptr(self):
        return id(self)

    def copy_(self, source):
        self.value = source.value

    def clone(self):
        return Buffer(self.value)


class State:
    def __init__(self, inputs, torch, runtime):
        self.initial, self.torch, self.device = inputs, torch, 0
        self.executions = 0
        fields = ("forward", "reverse", "cursors", "output", "preferred", "bitmap", "destinations", "counts")
        self.native = SimpleNamespace(**{name: Buffer() for name in fields},
                                     owner=SimpleNamespace(session=SimpleNamespace(runtime=runtime)))

    def reset(self):
        self.native.output.value = 5

    def forward(self):
        if self.torch.npu.graph_capturing:
            self.torch.npu.captured.append(self)
        else:
            assert self.native.output.value == 5
            self.native.output.value = 6
            self.executions += 1


class FakeNPU:
    def __init__(self):
        self.captured = []
        self.graph_capturing = False

    def current_stream(self, device):
        return SimpleNamespace(synchronize=lambda: None)

    def Stream(self):
        return self.current_stream(0)

    def stream(self, capture):
        return nullcontext()

    def NPUGraph(self):
        return SimpleNamespace(replay=lambda: [s.forward() for s in self.captured], reset=lambda: None)

    def graph(self, graph, stream):
        @contextmanager
        def capture():
            self.graph_capturing = True
            try:
                yield
            finally:
                self.graph_capturing = False
        return capture()


def test_packed_graph_restores_all_states_and_checks_after_the_same_timed_replay(monkeypatch, tmp_path):
    npu, runtime = FakeNPU(), object()
    torch = SimpleNamespace(npu=npu)
    inputs = SimpleNamespace(source_round=1)
    states = [State(inputs, torch, runtime) for _ in range(10)]
    frozen = FrozenPackedRound(states, inputs, None, False)
    measured = []
    checks = []
    def validate(state, actual, index):
        assert measured == [10] and state.native.output.value == 6
        assert state is states[index] and actual is inputs
        checks.append(index)
    frozen.validate = validate
    resources = SimpleNamespace(close=lambda: None)
    @contextmanager
    def prepare_get(runtime, stream, forward):
        forward()
        yield resources
    monkeypatch.setattr(execution, "capture_native_get", prepare_get)

    def profile(torch, graph, *, calls, **kwargs):
        assert npu.captured == states
        assert all(s.native.output.value == 5 for s in states)
        measured.append(calls)
        graph.replay()
        graph.completed()
        times = dict(timing_summary([1] * calls), mean_us=1.2, stage_mean_us={'li': 0.4},
                     inter_kernel_gap_mean_us=0, overlap_mean_us=0, outside_invocations_mean_us=0.2)
        return dict(timing=times, samples=[dict(us=1)] * calls, accounting={}, trace="fake")

    result = execution.measure_replay_batch(torch, states, FrozenRound(inputs, []),
        SimpleNamespace(mode="bench", warmup=4, transport="urma"), tmp_path, fused=False,
        profile=profile, frozen=frozen)
    assert checks == list(range(10))
    assert all(s.executions == 7 for s in states)  # Registration, GET prepare, four warmups, one timed graph.
    assert result['correctness'] == 'PASS' and result['all_rounds']['graph_calls'] == 10
    states[0].native.output = states[1].native.output
    with pytest.raises(ValueError, match="share mutable"):
        FrozenPackedRound(states, inputs, None, False)


class ArrayBuffer:
    def __init__(self, value):
        self.value = value

    def __getitem__(self, key):
        return ArrayBuffer(self.value[key])

    def cpu(self):
        return self

    def numpy(self):
        return self.value


@pytest.mark.parametrize("capture_topk", (False, True))
def test_topk_failure_reports_call_and_permuted_query(monkeypatch, tmp_path, capture_topk):
    monkeypatch.setattr(correctness, "validate_terminal_receipts", lambda *args: None)
    monkeypatch.setattr(large_batch_pair, "verify_abc", lambda *args: None)
    batch, history = 2, 4096
    layout = np.tile(np.arange(history)[::-1], (batch, 1))
    topk = np.tile(np.arange(2048), (batch, 4, 1))
    topk[1, 2, 100] = 7
    logical = layout[np.arange(batch)[:, None, None], topk]
    unpack = np.arange(batch * 4)
    unpack[1], unpack[6] = unpack[6], unpack[1]
    emitted = logical.reshape(-1, 2048)[unpack].reshape(topk.shape)
    inputs = SimpleNamespace(query_ends=np.full((batch, 4), history),
                             logical_score_valid=np.ones((batch, 4, history), dtype=bool), tail_bounds=None)
    terminal = SimpleNamespace(owner=SimpleNamespace(core_status=ArrayBuffer(np.zeros(1, np.uint64))),
                               queue_views=None)
    state = State(inputs, None, None)
    state.batch, state.history, state.resident, state.stride = batch, history, 1, history
    state.input_layout = layout
    state.check_completion = lambda: None
    state.forward = SimpleNamespace(terminal=terminal)
    state.rotating = SimpleNamespace(
        final_posts=ArrayBuffer(np.zeros((batch, 4, 1), np.int32)),
        rows=ArrayBuffer(np.zeros((batch, 10), np.int32)),
    )
    state.workspace = SimpleNamespace(topk=ArrayBuffer(topk),
                                      inputs=SimpleNamespace(unpack_indices=ArrayBuffer(unpack)))
    state.update = SimpleNamespace(logical_output=ArrayBuffer(emitted),
                                   slot_output=ArrayBuffer(np.ones_like(topk)))
    state.storage = SimpleNamespace(hot_valid=ArrayBuffer(np.ones((batch + 1, 1))),
                                    logical_ids=ArrayBuffer(np.zeros((batch + 1, 1))))

    frozen = FrozenPackedRound.__new__(FrozenPackedRound)
    frozen.inputs, frozen.traffic, frozen.fused = inputs, [None, None], True
    frozen.topk_output, frozen.snapshots = tmp_path, {}
    if capture_topk:
        snapshots = np.zeros((batch, 4, 3, 2080), np.int32)
        snapshots[1, 2, :, 0] = 1
        snapshots[1, 2, :, 2] = (1024, history, history)
        snapshots[1, 2, :, 32:] = np.arange(2048)
        snapshots[1, 2, 1:, 32 + 100] = 7
        snapshots.view(np.uint32)[1, 2, :, 32 + 7] = 0x80000007
        frozen.snapshots[state] = ArrayBuffer(snapshots)
    with pytest.raises(ValueError, match=r"call=2: .*request=0 q=1"):
        frozen.validate(state, inputs, 2)
    report = json.loads((tmp_path / "topk_failure.json").read_text())
    assert report["call_index"] == 2
    error, = report["rows"]
    assert (error["request"], error["q"], error["device_request"], error["device_q"]) == (0, 1, 1, 2)
    assert error["duplicate_physical_ids"] == [7]
    assert error["duplicate_logical_ids"] == [history - 8]
    assert error["duplicate_positions"] == [7, 100]
    assert error["terminal_physical_ids"][100] == 7
    assert error["terminal_logical_ids"][100] == history - 8
    if capture_topk:
        stages = error["stages"]
        assert stages["before_last_window"]["duplicate_physical_ids"] == []
        assert stages["before_last_window"]["cursor"] == [1024, 0]
        assert stages["after_last_window"]["duplicate_physical_ids"] == [7]
        assert stages["terminal_topk"]["duplicate_logical_ids"] == [history - 8]
        assert (tmp_path / report["snapshots"]).is_file()
        with np.load(tmp_path / "topk_snapshots/call-02.npz", allow_pickle=False) as archive:
            assert np.array_equal(archive["physical_ids"][1, 2, -1], topk[1, 2])
            assert archive["tagged_ids"][1, 2, -1, 7] == 0x80000007
    else:
        assert "snapshots" not in report and "stages" not in error
