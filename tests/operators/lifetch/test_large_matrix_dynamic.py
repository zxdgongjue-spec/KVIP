# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

import bs20_roster_replay
import large_matrix_dynamic as dynamic
import large_matrix_worker as worker
import large_two_cold
from fixed_q4_packed_timing import packed_account
from test_fixed_q4_packed_timing import fixture


def ledger(batch):
    # Team 0 may finish several rows before any other team finishes its first.
    order = list(reversed(range(batch)))
    routes = [[r] for r in order[:16]]
    routes[0].extend(order[16:])
    words = [0] * 128
    words[:3] = [0, 16 + batch, 16]
    words[32:32 + batch] = order
    words[64:64 + batch] = [4] * batch
    for route in routes:
        for r, next_row in zip(route, route[1:] + [batch], strict=True):
            words[96 + r] = next_row + 1
    return words, routes


@pytest.mark.parametrize("batch", [20, 24, 28, 32])
def test_native_team_can_claim_multiple_rows(batch):
    words, expected = ledger(batch)
    assert dynamic.decode_schedule(words, batch) == dict(team_rows=expected, retired_queries=4 * batch)


@pytest.mark.parametrize("position,value", [(0, 1), (1, 35), (2, 15), (32, 5), (64, 15), (85, 4),
                                           (115, 20), (115, 0), (115, 21), (116, 15)])
def test_device_schedule_rejects_incomplete_or_invalid_routes(position, value):
    words, _ = ledger(20)
    words[position] = value
    with pytest.raises(ValueError):
        dynamic.decode_schedule(words, 20)


@pytest.mark.parametrize("policy", ["dynamic", "fine_order"])
def test_tail_pair_profiles_expected_kernel_and_reads_committed_work_after_measurement(tmp_path, monkeypatch, policy):
    batch = 20
    li = tmp_path / "li.so"
    tail = tmp_path / "tail.so"
    li.write_bytes(b"li")
    tail.write_bytes(b"tail")
    launch = NS(matrix_li=True, matrix_library=li, window_policy="four-ranks", trace_only=False, source_fingerprint="li")
    words, routes = ledger(batch)
    tensor = NS(cpu=lambda: NS(reshape=lambda _: NS(tolist=lambda: words)))
    states = [NS(batch=batch, large_window_launch=launch, rotating=NS(library=NS(_name=str(tail))),
                 forward=NS(terminal=NS(row_schedule=tensor))) for _ in range(10)]
    attached = []
    monkeypatch.setattr(large_two_cold, "attach", lambda s, l: attached.append(s))
    strict_symbol = f"v9_parallel_terminal_large_bs{batch}_fine_order"
    def attach_staged(states, timed, arm):
        for s in states:
            s._bs20_stage_libraries = [NS(_name=str(tail))]
        return strict_symbol, "key"
    monkeypatch.setattr(worker, "attach", attach_staged)
    monkeypatch.setattr(worker, "read_schedule", lambda s, a: dict(retired_queries=80, staged_pairs=4))
    counts = [dict(call=i) for i in range(10)]
    monkeypatch.setattr(worker, "FrozenPackedRound", lambda *args: NS(exact=0, traffic=counts))
    monkeypatch.setattr(worker, "check_natural_index", lambda *args: None)
    observed_symbol = dynamic.SYMBOL if policy == "dynamic" else strict_symbol
    timed = []
    def profile(*args, **kwargs):
        measured = packed_account(fixture(["v9_li_large_hot", large_two_cold.MATRIX_SYMBOL, observed_symbol]),
                                  "scope", 1000, fused=True, **kwargs)
        return {"packed": measured}
    monkeypatch.setattr(worker, "profile_fixed_graph_batch", profile)
    def replay(*args, **kwargs):
        kwargs["profile"]()
        timed.append(True)
        return dict(correctness="PASS", failures=[])
    def committed(state, inputs, count, *, resolve_queries):
        assert timed and resolve_queries and state is states[count["call"]]
        return dict(windows="w", tail="t", tail_by_q=None, ambiguous_rows=[0])
    monkeypatch.setattr(bs20_roster_replay, "committed", committed)
    monkeypatch.setenv("PEER_MATRIX_TAIL", policy)
    monkeypatch.setenv("PEER_MATRIX_STUDY", "tail-pair")
    proofs = {}
    worker.measure_matrix(NS(measure_replay_batch=replay), proofs, None, None, states, NS(rounds=[0], inputs=None),
                          NS(mode="bench", warmup=4), tmp_path, fused=True, timed=tmp_path)
    assert len(proofs["committed_work"]) == 10 and proofs["committed_work"][0]["ambiguous_rows"] == [0]
    assert (proofs["tail_policy"], proofs["measured_tail_symbol"]) == (policy, observed_symbol)
    assert (proofs["li_binary_sha256"], proofs["tail_binary_sha256"]) == (worker.sha256(li), worker.sha256(tail))
    if policy == "dynamic":
        assert proofs["schedules"][0]["team_rows"] == routes and attached == states
        with pytest.raises(ValueError):
            profile(batch=batch, expected_li23=large_two_cold.MATRIX_SYMBOL, expected_tail=strict_symbol)
