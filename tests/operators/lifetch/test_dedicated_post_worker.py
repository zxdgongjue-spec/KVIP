# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent / "support"))
from dedicated_post_worker import KEYS, SCRATCH_LINES, load_plan, read_cqs, save_plan
from four_rank_tail_clocks import expected_final_prefixes


def test_seed_preserves_journal_then_restores_pre_call_get_addresses(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import dedicated_post_worker as worker
    from four_rank_controlled import validate_bound_addresses

    initial = torch.arange(66, dtype=torch.int64).reshape(33, 2) + 1
    inputs = SimpleNamespace(geometry=dict(history=2, resident=2, token_bytes=656),
                             captured_layout=np.tile([0, 1], (32, 1)),
                             logical_address_valid=np.ones((32, 2), dtype=bool))
    pages = SimpleNamespace(page_indices=np.zeros((32, 1), dtype=int))
    journal = {k: np.empty((0, 5), dtype="<i4") for k in KEYS}
    journal["r0_w0"] = np.array([[1, 1, 0, 656, 0]], dtype="<i4")
    windows = np.zeros((32, 4), dtype=int)
    windows[0, 0] = 1
    counts = dict(row_window_prefetch=windows, row_query_final=np.zeros_like(windows))
    states = []
    for _ in range(10):
        addresses = initial.clone()
        owners = torch.arange(1, 33, dtype=torch.int32)
        context = torch.zeros(44, dtype=torch.int64)
        context[23:26] = torch.tensor([owners.data_ptr(), addresses.data_ptr(), addresses.stride(0)])
        forward = Mock(side_effect=lambda a=addresses: a[1].copy_(a[1].flip(0)))
        forward._context = context
        forward.terminal.times = torch.zeros((32, 4, 24), dtype=torch.int64)
        states.append(SimpleNamespace(torch=torch, device="cpu", batch=32, pages=pages, forward=forward,
                                      storage=SimpleNamespace(addresses=addresses), check_completion=Mock(),
                                      logical_addresses=initial[1:].numpy().astype(np.uint64),
                                      workspace=SimpleNamespace(inputs=SimpleNamespace(row_owners=owners))))

    def capture(state, *_):
        # The seed has committed its Index. A pre-call GET cannot be rebound here.
        with pytest.raises(ValueError, match="different registered memory"):
            validate_bound_addresses(state, journal)
        return journal

    monkeypatch.setattr(worker, "device_journal", capture)
    stream = Mock()
    frozen = SimpleNamespace(reset=lambda s: s.storage.addresses.copy_(initial), traffic=[],
                             validate=lambda *_: frozen.traffic.append(counts))
    path = tmp_path / "plan.npz"
    worker.seed_on_candidate(path, states, inputs, frozen, stream, Mock())
    recorded, _ = load_plan(path)
    for state, entries in zip(states, recorded, strict=True):
        validate_bound_addresses(state, entries)
    states[-1].storage.addresses[1, 1] += 1
    with pytest.raises(ValueError, match="different registered memory"):
        validate_bound_addresses(states[-1], recorded[-1])


def test_roundtrip_preserves_call_row_queue_and_order(tmp_path):
    calls = []
    for ordinal in range(10):
        journal = {k: np.empty((0, 5), dtype="<i4") for k in KEYS}
        journal["r7_w2"] = np.array([[10+ordinal, 40, 15, 16, 8192], [4, 90, 20, 0, 8191]], dtype="<i4")
        calls.append(journal)
    offsets = np.zeros((10, 32, 4), dtype="<i4")
    path = tmp_path / "plan.npz"
    save_plan(path, calls, offsets)
    read, starts = load_plan(path)
    assert len(read) == 10 and np.array_equal(offsets, starts)
    for a, b in zip(calls, read, strict=True):
        assert a.keys() == b.keys()
        assert all(np.array_equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("cores", (16, 8, 4))
@pytest.mark.parametrize("has_get", (False, True))
def test_receipts_require_actual_owners_and_same_prefixes(cores, has_get):
    tails = np.zeros((32,4), dtype=np.int32)
    if has_get:
        tails[3] = (41, 87, 192, 0)
    data = np.zeros((SCRATCH_LINES,16), dtype=np.int64)
    data[0,0] = 10
    pairs = [[t,31-t] for t in range(16)]
    for t,pair in enumerate(pairs):
        for r in pair:
            for q,n in enumerate(tails[r]):
                pos = 1 + 2*(r*4+q)
                src, res = data[pos:pos+2]
                bounds = expected_final_prefixes(n, sum(tails[r]))
                src[0], src[2], src[3] = 1,n,len(bounds)
                src[4:4+len(bounds)] = bounds
                res[0] = 1
                if n:
                    res[2:8] = (20+q, 42+q, 60+q, 1+(t+q)%cores, len(bounds),len(bounds))
    route = {"pairs": pairs}
    answer = read_cqs(data,tails,route,cores,1)
    assert answer["first_post_to_first_cq_us"] == (22 if has_get else None)
    assert answer["first_post_to_last_cq_us"] == (42 if has_get else None)
    if has_get:
        pos = 1 + 2*3*4
        data[pos,4] += 1
        with pytest.raises(ValueError,match="four-prefix"):
            read_cqs(data,tails,route,cores,1)
        data[pos,4] -= 1
        data[pos+1,5] = 0
        with pytest.raises(ValueError,match="AIV"):
            read_cqs(data,tails,route,cores,1)
