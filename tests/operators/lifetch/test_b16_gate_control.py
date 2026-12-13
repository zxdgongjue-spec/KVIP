# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import numpy as np
import pytest

from b16_transport_probe import GATE_DELAY_TICKS, check_gate_stamps, measure_prefilled_post
from workloads import TOKEN_BYTES


def test_gate_stamp_bounds():
    check_gate_stamps([10, 21, 22, 23, 24020], 20, False)
    check_gate_stamps([10, *(20 + d for d in GATE_DELAY_TICKS[1:])], 20, True)
    for row, delayed in [
        ([10, 20, 22, 23, 24], False),  # First DMA has not completed yet.
        ([10, 21, 22, 23, 24021], False),
        ([10, 21, 23, 23, 24], False),
        ([10, 21, 22, 23, 24.0], False),
        ([10, 53820, 108024, 157562, 209435], True),  # One tick early.
        ([10, 53821, 108024, 157562, 233436], True),
    ]:
        with pytest.raises(ValueError):
            check_gate_stamps(row, 20, delayed)


def run_probe(monkeypatch, fault=None, *, direct=False):
    torch = pytest.importorskip("torch")
    control = torch.zeros(16, dtype=torch.int64)
    output = torch.zeros((6, TOKEN_BYTES), dtype=torch.uint8)
    ledger = np.zeros((5, 3), dtype=np.int32)
    ledger[:, 2] = np.arange(5)
    payload = torch.arange(5 * TOKEN_BYTES).reshape(5, -1).to(torch.uint8)
    frozen = ledger, payload, "ledger", "oracle"
    modes, checks = [], []
    timed = False

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self, stream):
            nonlocal timed
            timed = not timed

        def synchronize(self):
            assert not timed

        def elapsed_time(self, end):
            return 0.45 if modes[-1] == "A" else 0.48

    def replay():
        seq = len(modes) + 1
        assert timed == (seq > 2)
        assert torch.equal(output[:5], torch.bitwise_not(payload))
        assert control[5].item() == seq and control[8:].tolist() == [-1] * 8
        delays = control[:5].tolist()
        assert delays in ([0] * 5, [0, 53801, 108004, 157542, 209415])
        modes.append("B" if delays[-1] else "A")
        output[:5].copy_(payload)
        base = seq * 1000000
        if fault == "clock" and seq == 4:
            base -= 1000000
        ticks = [base] + [base + 50 + i + delays[i] for i in range(1, 5)]
        control[8:] = torch.tensor([*ticks, base + 50, 0, seq])
        if seq == 4:
            if fault == "missing":
                output[4, -1] ^= 1
            if fault == "unrelated":
                output[5, 0] ^= 1
            if fault == "stale":
                control[15] -= 1
            if fault == "timer":
                control[14] = 2
            if fault == "early":
                control[9] -= 2

    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=Event), raising=False)
    fences = []
    stream = SimpleNamespace(synchronize=lambda: None)

    def fence(actual):
        assert actual is stream and not timed
        fences.append(len(modes))

    result = measure_prefilled_post(
        torch, SimpleNamespace(replay=replay), stream,
        output, [1] * 5, [1, 0, 0, 0] * 5, frozen, lambda: checks.append(len(modes)),
        warmup=1, iterations=10, gate_control=control, replay_fence=fence if direct else None)
    assert "".join(modes) == "AB" + "ABBA" * 5
    assert checks == list(range(1, 23))
    assert fences == (checks if direct else [])
    return result


@pytest.mark.parametrize("direct", [False, True])
def test_uses_one_graph_and_splits_abba_samples(monkeypatch, direct):
    result = run_probe(monkeypatch, direct=direct)
    assert result["order"] == "ABBA" * 5
    assert result["delayed_ticks"] == list(GATE_DELAY_TICKS)
    for mode, name, us in [("A", "open", 450), ("B", "delayed", 480)]:
        arm = result[name]
        assert arm["checked"] == 10 and arm["gates_open"] == 0
        assert arm["timing"]["samples_us"] == [us] * 10
        assert arm["payload_bytes"] == 5 * TOKEN_BYTES
        starts = [(i + 3) * 1000000 for i, char in enumerate(result["order"]) if char == mode]
        assert [ts[0] for ts in arm["release_ticks"]] == starts
        assert arm["first_done_ticks"] == [start + 50 for start in starts]


@pytest.mark.parametrize("fault", ["missing", "unrelated", "stale", "timer", "early", "clock"])
def test_rejects_bad_replay(monkeypatch, fault):
    if fault in ("missing", "unrelated"):
        with pytest.raises(AssertionError, match="payload bytes"):
            run_probe(monkeypatch, fault)
    else:
        with pytest.raises(ValueError, match="Post gate"):
            run_probe(monkeypatch, fault)
