# SPDX-License-Identifier: Apache-2.0
"""Window journals name source positions in the pre-call Index."""
from types import SimpleNamespace

import numpy as np
import pytest

from support import window_flow_worker as worker


@pytest.mark.parametrize("corrupt_last", [False, True])
def test_read_completed_arm_then_check_restored_addresses(monkeypatch, corrupt_last):
    torch = pytest.importorskip("torch")
    rows = 32
    journal = {f"r{r}_{kind}{q}": np.empty((0, 5), dtype="<i4")
               for r in range(rows) for kind in ("w", "q") for q in range(4)}
    journal["r0_w0"] = np.array([[1, 1, 0, 0, 0]], dtype="<i4")
    journal["r0_q0"] = np.array([[0, 0, 1, 0, 0]], dtype="<i4")
    counts = np.zeros((rows, 4), dtype=np.int32)
    counts[0, 0] = 1
    traffic = dict(row_window_prefetch=counts, row_query_final=counts)
    replay = worker.FlowReplay.__new__(worker.FlowReplay)
    replay.states = []
    replay.tables, replay.journals, replay.captured, replay.reference_address_checks = {}, {}, {}, {}
    replay.inputs, replay.mhz = object(), 1
    replay.stream = SimpleNamespace(synchronize=lambda: None)
    for n in range(10):
        logical = (torch.arange(rows * 2, dtype=torch.int64) + 1 + 100 * n).reshape(rows, 2)
        # Physical owners 1..BS reserve row zero. The completed tail swapped row 0's slots.
        original = torch.cat((torch.zeros_like(logical[:1]), logical))
        addresses = original.clone()
        addresses[1] = addresses[1].flip(0)
        owners = torch.arange(1, rows + 1, dtype=torch.int32)
        context = torch.zeros(48, dtype=torch.int64)
        context[23:26] = torch.tensor([owners.data_ptr(), addresses.data_ptr(), addresses.stride(0)])
        stamps = torch.zeros((rows, 4, 24), dtype=torch.int64)
        stamps[0, 0, 22] = 1
        replay.states.append(SimpleNamespace(
            torch=torch, device="cpu", batch=rows, history=2, pages=None,
            storage=SimpleNamespace(addresses=addresses), original=original,
            logical_addresses=logical.numpy().astype(np.uint64),
            workspace=SimpleNamespace(inputs=SimpleNamespace(row_owners=owners)),
            forward=SimpleNamespace(_context=context, terminal=SimpleNamespace(times=stamps),
                                    events_src=torch.zeros(1), events_dst=torch.zeros(1)),
            frozen_binding=(None, None, torch.zeros(1), None, torch.zeros((rows, 4, 16))),
            _bs32_first_private_tick=torch.ones((rows, 4, 1), dtype=torch.int64)))

    def reset(state):
        state.storage.addresses.copy_(state.original)
        if corrupt_last and state is replay.states[-1]:
            state.storage.addresses[1, 0] += 123

    def descriptor(state, *args):
        assert torch.equal(state.storage.addresses[1], state.original[1].flip(0))
        return "post-Index recorded"

    replay.frozen = SimpleNamespace(traffic=[], reset=reset)
    replay.frozen.validate = lambda *args: replay.frozen.traffic.append(traffic)
    monkeypatch.setattr(worker, "descriptor", descriptor)
    monkeypatch.setattr(worker, "device_journal", lambda *args: journal)
    monkeypatch.setattr(worker, "receipts", lambda *args: {"enabled": False})
    monkeypatch.setattr(worker, "read_schedule", lambda *args: {})
    monkeypatch.setattr(worker, "first_private_sample", lambda *args: {})

    # Applying the actual address checker here reproduces the original false rejection.
    with pytest.raises(ValueError, match="different registered memory"):
        worker.validate_bound_addresses(replay.states[0], journal)
    result = replay.read_arm("full", guarded=False, remember=True)
    assert result["work"] == ["post-Index recorded"] * 10
    assert replay.reference_address_checks == {}
    if corrupt_last:
        with pytest.raises(ValueError, match="budget 1024, call 10: .*different registered memory"):
            replay.restore("cq", guarded=False)
        assert replay.reference_address_checks == {}
    else:
        replay.restore("cq", guarded=False)
        assert replay.reference_address_checks == {1024: 10}
