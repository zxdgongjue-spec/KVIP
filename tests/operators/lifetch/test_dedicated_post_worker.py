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


@pytest.mark.parametrize(("have_plan", "previous"), [(True, True), (True, False), (False, False)])
@pytest.mark.parametrize(("by_row", "progress", "cap"), [(False, False, 0), (True, False, 0), (True, True, 0), (True, False, 128)])
def test_natural_evidence_precedes_fixed_audit_and_keeps_measured_work(tmp_path, monkeypatch, have_plan, previous, by_row, progress, cap):
    import dedicated_post_worker as worker

    path = tmp_path / "journal.npz"
    if have_plan:
        path.write_bytes(b"old-checked-plan")
    monkeypatch.setenv("PEER_DEDICATED_JOURNAL", str(path))
    monkeypatch.delenv("PEER_DEDICATED_PREVIOUS_CELL", raising=False)
    if previous:
        monkeypatch.setenv("PEER_DEDICATED_PREVIOUS_CELL", str(tmp_path/"old-cell"))
    stream = Mock()
    torch = SimpleNamespace(npu=SimpleNamespace(current_stream=lambda device: stream))
    states = [SimpleNamespace(index=i, device="cpu", _bs20_stage_guard=None, _bs20_stage_libraries=[SimpleNamespace(_name=path)],
                              _dedicated_scratch=Mock(data_ptr=lambda i=i: i), terminal_long_row_batches=4,
                              terminal_final_shape="original", pages=None) for i in range(10)]
    original = [dict(row_window_prefetch=[i], row_query_final=[i]) for i in range(10)]
    width = 8 if by_row else 16
    proofs = dict(traffic=original, schedules=[None]*10, row_owned_prefetch=by_row, private_progress=progress, private_token_cap=cap)
    events = []
    phase = "official"
    def validate(state, _, i):
        assert state is states[i]
        out = dict(original[i])
        if phase == "clock" and i == 1:
            out["row_query_final"] = [-1]
        frozen.traffic.append(out)
    frozen = SimpleNamespace(validate=validate, reset=lambda s: events.append("restore"))

    def run_graph(*args, clocks=True):
        nonlocal phase
        phase = "clock" if clocks else "fixed"
        events.append(phase)
        return 1000 if clocks else None

    def read(state, inputs, counts, schedule, cores, mhz=None):
        assert phase in ("official", "clock") and cores == width
        events.append(phase + "-read")
        i = state.index
        digest = "clock-other" if phase == "clock" and i == 2 else i
        stamps = dict(us=i)
        if cap:
            stamps["credit_by_owner"] = [dict(owner=i) for i in range(8)]
        if progress:
            stamps["pair_finish_order_codes"] = [2]*16
        if by_row and mhz:
            stamps["row_prefetch"] = dict(drained_rows=32)
        return stamps, {"digest": digest}, {"index": i}, np.full((32,4), i)

    def save(path, calls, offsets):
        assert not have_plan and [c["index"] for c in calls] == list(range(10))
        assert offsets.shape == (10,32,4)
        path.write_bytes(b"measured-plan")

    def bind(states, inputs, timed, journals, offsets, cores, *, row_owned_prefetch=False, private_progress=False, private_token_cap=0):
        assert private_token_cap == cap
        assert private_progress == progress
        assert row_owned_prefetch == by_row and cores == width
        assert events.count("restore") == 10 and stream.synchronize.called
        events.append("bind")
        return SimpleNamespace(matrix_library=path), "tail-symbol", None

    def measure_fixed(ex, torch, states, sequence, config, directory, frozen, symbol, receipt):
        assert directory == tmp_path/"frozen-performance" and symbol == "tail-symbol" and previous
        events.append("paired-time")
        for i, state in enumerate(states):
            frozen.validate(state, None, i)
        receipt["unprofiled_graph_us"] = [1000]*3

    monkeypatch.setattr(worker, "clock_replay", run_graph)
    monkeypatch.setattr(worker, "natural_call", read)
    monkeypatch.setattr(worker, "save_plan", save)
    monkeypatch.setattr(worker, "load_plan", lambda path: (list(range(10)), None))
    monkeypatch.setattr(worker, "bind_fixed", bind)
    monkeypatch.setattr(worker, "time_fixed", measure_fixed)
    monkeypatch.setattr(worker, "validate_physical_operands", lambda *_: None)
    monkeypatch.setattr(worker, "read_schedule", lambda *_: None)
    monkeypatch.setattr(worker, "verify_call", lambda state, *_: (None, state.index, {"pair_finish_order_codes": [3]*16, "credit_by_owner": [dict(owner=i) for i in range(8)]}))
    worker.collect_natural(None, proofs, torch, states, frozen, SimpleNamespace(inputs=None), None, tmp_path/"path", None, width)
    assert events == ["official-read"]*10 + ["clock"] + ["clock-read"]*10 + ["restore"]*10 + ["bind", "paired-time" if previous else "fixed"]
    assert proofs["committed_work"] == [{"digest":i} for i in range(10)]
    assert proofs["traffic"] == original and proofs["dedicated_clock_match_calls"] == 9
    assert proofs["dedicated_clock_work_matches"] == 8
    assert proofs["fixed_work"] == list(range(10)) and proofs["fixed_get_checked_calls"] == 10
    assert len(proofs.get("row_prefetch_diagnostics", [])) == 10 * by_row
    if cap:
        assert all(proofs["private_credit_by_owner"][key] == [[dict(owner=i) for i in range(8)]]*10 for key in ("natural", "clock", "fixed"))
    if progress:
        assert proofs["pair_finish_order_codes"] == dict(natural=[[2]*16]*10, clock=[[2]*16]*10, fixed=[[3]*16]*10)
    if previous:
        assert proofs["fixed_performance"]["private_progress"] == progress
        assert proofs["fixed_performance"]["row_owned_prefetch"] == by_row
        assert proofs["fixed_performance"]["previous_cell"] == str(tmp_path/"old-cell")
        assert proofs["fixed_performance"]["unprofiled_graph_us"] == [1000]*3
    else:
        assert "fixed_performance" not in proofs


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


@pytest.mark.parametrize("fault", [None, "old-generation", "wrong-owner", "clock", "unwritten", "stale-release"])
def test_prefetch_clock_uses_actual_row_and_folds_only_after_all_index_chunks(fault):
    from dedicated_post_worker import read_row_prefetch

    rows = [[31-t, t] for t in range(16)]
    data = np.zeros((SCRATCH_LINES + 32, 16), dtype=np.int64)
    data[0, 0] = 100
    for t, pair in enumerate(rows):
        for side, row in enumerate(pair):
            owner = 4 * (t+2) + 2 + side if t < 2 else 4*t + side
            data[1 + 2*(4*row + 1), 8] = row + 5
            data[SCRATCH_LINES + row, :5] = [row + 5, owner + 1, 117 + row, 120 + row, row + 5]
    changed = data[SCRATCH_LINES + 31]
    if fault is None:
        stats = read_row_prefetch(data, {"pairs": rows}, 2)
        assert stats["drained_rows"] == len(set(stats["owners"])) == 32
        assert min(stats["owners"]) >= 8 and max(stats["owners"]) < 64
        assert stats["last_prefetch_observed_from_entry_us"] == 25.5
        assert stats["max_owner_drain_span_us"] == 1.5
        assert stats["by_row"][31] == dict(owner=10, start_us=24., end_us=25.5, span_us=1.5)
    else:
        if fault == "old-generation":
            changed[0] -= 1
        elif fault == "wrong-owner":
            changed[1] = 1
        elif fault == "stale-release":
            changed[4] = changed[0] - 1
        elif fault == "clock":
            changed[2] = changed[3] + 1
        else:
            changed[:] = 0
        with pytest.raises(ValueError, match="R31"):
            read_row_prefetch(data, {"pairs": rows}, 2)


def test_team_finish_order_checks_the_device_decision_against_both_rows():
    from dedicated_post_worker import pair_finish_order
    scratch = np.zeros((SCRATCH_LINES + 32, 16), dtype=np.int64)
    pairs = [[row, 31 - row] for row in range(16)]
    tails = [[0]*4 for _ in range(32)]
    tails[31][3] = 2
    for row, _ in pairs:
        scratch[1 + 8*row, 14] = (2 if row == 0 else 3) << 32
    assert pair_finish_order(scratch, {"pairs": pairs}, tails) == [2] + [3]*15
    for bad in (0, 3 << 32, 4 << 32, (1 << 32) + 1):
        scratch[1, 14] = bad
        with pytest.raises(ValueError, match="retirement decision"):
            pair_finish_order(scratch, {"pairs": pairs}, tails)


def test_private_credit_verifies_token_charges_by_owner_and_real_batch():
    from dedicated_post_worker import read_owner_credit
    pairs = [[r, 31-r] for r in range(16)]
    scratch = np.zeros((SCRATCH_LINES + 32 + 8, 16), dtype=np.int64)
    records = scratch[-8:]
    tails = [[0]*4 for _ in range(32)]
    tails[0][0] = 150
    tails[31][0] = 25
    for owner, row in enumerate(records):
        row[:3] = [1, owner+1, 128]
    # Owner 0, separate private queues for r0/q0 and r31/q0. The
    # indivisible 150-token request may proceed alone after the 25 retire.
    records[0, 3:13] = [150, 1, 3, 175, 175, 0, 0, 150, 2, 2]
    result = read_owner_credit(scratch, {"pairs": pairs}, tails, 128)
    assert result[0] == dict(owner=0, posted_tokens=175, retired_tokens=175, peak_tokens=150,
                             max_batch_tokens=150, oversize_alone=1, blocked_Qs=2)
    for field, bad in ((0,0), (3,151), (4,0), (5,4), (6,176), (7,150), (8,25), (9,1), (11,3), (12,1)):
        old = records[0, field]
        records[0, field] = bad
        with pytest.raises(ValueError, match="credit receipt"):
            read_owner_credit(scratch, {"pairs": pairs}, tails, 128)
        records[0, field] = old
