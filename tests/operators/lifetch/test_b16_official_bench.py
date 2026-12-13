# SPDX-License-Identifier: Apache-2.0
"""Host checks for the two-row score / four-row Post synthetic comparison."""
from types import SimpleNamespace

import numpy as np
import pytest

from b16_ccu_pipeline import MIX_ARGS
from test_b16_ccu_pipeline import DirectJoinFixture
from v2_bench import (POST7_CARRY_WORDS, QUERIES, TOKEN_BYTES, TOPK, _official_aiv_posted,
                      _official_results, apply_post_order, check_post_carry, round_export_table)


def ptr(address):
    return SimpleNamespace(data_ptr=lambda: address)


@pytest.mark.parametrize("batch", (16, 24, 32))
def test_paired_post_two_score_rounds_share_one_four_row_lease(batch):
    n = batch // 4
    fixture = DirectJoinFixture(capacities=(32768,) * n, paired=True)
    fixture.result = fixture.pipeline.output = ptr(0xA000)
    ready = [256 * (i + 1) for i in range(n)]
    plans = [SimpleNamespace(begin=4*i, end=4*i+4, binding=ptr(0x1000 + 128*i)) for i in range(n)]
    embedded = round_export_table(plans, ready, batch, 4)
    assert len(embedded) == n
    assert round_export_table(plans, ready, batch, 2) == [x for row in embedded for x in (row, row)]
    fixture.pipeline.prepare()
    try:
        fixture.capture(ready)
        assert [x for x in fixture.calls if x[0] == "get"] == [("get", i, 2, 101+i) for i in range(n)]
        columns = []
        for i, blob in enumerate(fixture.bindings):
            addrs = [0x10000 + 256*i + 64*j for j in range(4)]
            columns.append(list(map(ptr, addrs)))
            desc, size = 0x100000 * (i + 1), 0xA0000
            status = desc + size + 64
            MIX_ARGS.pack_into(blob, 0, 1, 2, *addrs, fixture.result.data_ptr(), 65600, 1, 1, 1, 1,
                               desc, size, status, status + 128, 0, 32768, 10, 10, 100, 656, 128, 64, 7, 0, 0, 0, 1, 0)
        private = fixture.pipeline.mix_snapshot(columns, profiling=False, post_aligned=True)
        with pytest.raises(ValueError, match="group count"):
            apply_post_order(private, 0x3B1)
        with pytest.raises(ValueError, match="group count"):
            apply_post_order(private, 0x331, paired=True)
        apply_post_order(private, 0x3B1, paired=True)
        assert [a[16] for a in MIX_ARGS.iter_unpack(private)] == [0x504F5354000003B1] * n
        assert all(MIX_ARGS.unpack(blob)[16] == 0 for blob in fixture.bindings)
    finally:
        fixture.pipeline.close()


@pytest.mark.parametrize("n", (1, 3, 5, 7, 9))
def test_paired_post_rejects_unpaired_shapes(n):
    with pytest.raises(ValueError, match="Paired Post"):
        DirectJoinFixture(capacities=(32768,) * n, paired=True)


@pytest.mark.parametrize("n", (4, 6, 8))
def test_paired_post_carry_covers_every_boundary(n):
    args = [0] * 12
    args[6], args[8], args[10] = 1 << 40, 1 << 42, 1 << 63
    tokens = np.arange(897 * n, dtype=np.int32)
    bases = np.uint64(args[8]) + np.arange(len(tokens) // 128 + 1, dtype=np.uint64) * 128 * TOKEN_BYTES
    groups = [(t // 128, t % 128 * TOKEN_BYTES, t) for t in np.split(tokens, n)]
    carry = np.zeros((n-1, POST7_CARRY_WORDS), dtype=np.uint64)
    for i, row in enumerate(carry, 1):
        row[0] = i
        offsets = np.arange(i * 896, i * 897, dtype=np.uint64) * TOKEN_BYTES
        row[8:8+2*i:2] = args[10] + offsets
        row[9:9+2*i:2] = args[6] + offsets
    check_post_carry(carry, groups, bases, args, 896, post_prefetch=True, paired=True)
    carry[-1, 8] += np.uint64(1)
    with pytest.raises(AssertionError, match="address pairs"):
        check_post_carry(carry, groups, bases, args, 896, post_prefetch=True, paired=True)


def test_official_jetty_deltas_cover_all_samples_without_interleaved_checks():
    def state(sq, cq, active):
        return (0x4B564151, 1, sq, cq, active, 0, 0)

    before = [state(32, 2, 1), state(17, 1, 1)]
    after = [state(192, 42, 21), state(57, 11, 11)]
    assert _official_aiv_posted(before, after, 10, 20) == 200
    for broken in (state(193, 42, 21), state(192, 2, 21), state(192, 42, 22)):
        with pytest.raises(AssertionError, match="AIV"):
            _official_aiv_posted(before, [broken, after[1]], 10, 20)


def test_official_result_separates_query_misses_from_deduplicated_gets():
    batch = 16
    initial = np.tile(np.arange(TOPK, dtype=np.int32), (batch, 1))
    initial[:, :128] = -1
    selected = np.tile(np.arange(TOPK, dtype=np.int32), (batch, QUERIES, 1))
    counts = [128] * batch
    evidence = dict(selected_sha256="a"*64, logical_kv_sha256="b"*64)
    probe = SimpleNamespace(retained=True, checks=[dict(counts=counts)], uses_ccu=False,
                            query_evidence=[[[evidence] * QUERIES] * batch], cache_evidence=[["f"*64] * batch],
                            captured_launches={"mix": [[0, batch]], "ccu_get": []})
    aiv = _official_results(probe, initial, selected, counts, 20, sum(counts)*20, None)
    assert aiv["actual_miss_pct"] == 6.25 and aiv["cold_per_query"] == [[128]*4]*batch
    assert sum(map(sum, aiv["cold_per_query"])) == 4 * sum(aiv["counts"])
    probe.uses_ccu = True

    def headers(seq):
        return [dict(sequence=seq+i) for i in range(4)]

    probe.post_headers = [headers(24), headers(25)]
    ccu = _official_results(probe, initial, selected, counts, 20, 0, headers(4))
    assert ccu["logical_sha256"] == aiv["logical_sha256"]
    with pytest.raises(AssertionError, match="sequence"):
        _official_results(probe, initial, selected, counts, 20, 0, headers(5))
