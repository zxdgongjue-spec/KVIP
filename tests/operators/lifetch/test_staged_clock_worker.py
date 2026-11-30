# SPDX-License-Identifier: Apache-2.0
import pytest

from four_rank_tail_clocks import expected_final_prefixes
from staged_clock_worker import decode_call, work_digests


def graph_call(batch, long_row_batches=4, final_shape="original"):
    planes = [[[[0]*32 for q in range(4)] for r in range(batch)] for _ in range(3)]
    clock, extra, observed = planes
    windows = [[1, 0, 2, 3] for _ in range(batch)]
    finals = [[255, 1, 0, 1] for _ in range(batch)]
    events = [[[0]*16 for _ in range(batch)] for _ in range(4)]
    for r in range(batch):
        for w in range(4):
            events[w][r][2:4] = [(w << 32) + r, 1]
            events[w][r][10:13] = [windows[r][w], 60+w, 70+w]
        for q in range(4):
            t, x, seen = clock[r][q], extra[r][q], observed[r][q]
            entries = {0:100, 1:101, 2:112, 3:114, 14:120, 15:124, 4:125, 8:126, 16:147,
                       20:finals[r][q], 24:172, 17:182, 10:190+r+q}
            for k, v in entries.items():
                t[k] = v
            ends = expected_final_prefixes(finals[r][q], sum(finals[r]), long_row_batches, final_shape)
            x[0] = len(ends)
            x[1:1+len(ends)] = ends
            for k in range(len(ends)):
                pb = 124 + 10*k
                x[8+4*k:12+4*k] = [pb, pb+1, pb+2, pb+5]
                seen[k] = pb+4
            if q == 1:
                x[24:32] = [3, 173, 178, 3, 174, 176, 177, 0]
    starts = 32-batch
    schedule = dict(retired_queries=4*batch, singles=list(range(starts)),
                    pairs=[[i, 16+i-starts] for i in range(starts, 16)])
    return (*planes, events, dict(row_window_prefetch=windows, row_query_final=finals), schedule, 1.0)


@pytest.mark.parametrize("bs", (20, 24, 28, 32))
@pytest.mark.parametrize("parts", (1, 2, 3, 4))
def test_staged_clocks_all_batches(bs, parts):
    result = decode_call(*graph_call(bs, parts), long_row_batches=parts)
    assert result["last_finishing"]["ties"] == [[bs-1, 4]]
    row = result["rows"][0]
    assert row["prefetch"]["last_window_cq_us"] == 77
    assert row["prefetch"]["last_window_last_post_us"] == -27
    query = row["queries"][0]
    assert sum(b["tokens"] for b in query["batches"]) == 255
    assert query["batches"][0]["cq_seen_us"] < query["index_us"][1]
    assert row["queries"][2]["batches"] == []
    assert len(query["batches"]) == parts


def test_quarter_curve_measured_prefixes_must_match_timing_kernel():
    args = graph_call(32, 3, "quarter")
    result = decode_call(*args, long_row_batches=3, final_shape="quarter")
    issued = result["rows"][0]["queries"][0]["batches"]
    assert [b["tokens"] for b in issued] == [64, 96, 95]  # 255 GETs
    with pytest.raises(ValueError):
        decode_call(*args, long_row_batches=3)


@pytest.mark.parametrize("stats,pending,sampled", [
    ([0, 173, 174, 0, 0, 0, 0, 0], 0, True),  # All prefetch receipts retired before the final poll.
    ([0, 0, 0, 0, 0, 0, 0, 0], None, False),  # Drain bypassed or unobserved.
    ([1, 173, 179, 2, 176, 0, 0, 0], 1, True),  # Earlier retirements; the full mapping is unavailable.
])
def test_prefetch_with_earlier_retirements(stats, pending, sampled):
    args = graph_call(20)
    args[1][0][1][24:] = stats
    pf = decode_call(*args)["rows"][0]["prefetch"]
    assert (pf["drain_sampled"], pf["pending"]) == (sampled, pending)
    assert (pf["begin_us"] is not None) == sampled
    assert pf["last_window_cq_us"] is None
    assert pf["join_us"] == [72, 82]


def test_rejects_seen_before_first_poll_and_stale_prefetch():
    args = graph_call(24)
    args[2][0][0][0] = 125
    with pytest.raises(ValueError, match="unordered"):
        decode_call(*args)
    args = graph_call(24)
    args[1][0][1][31] = 999
    with pytest.raises(ValueError, match="prefetch CQ"):
        decode_call(*args)


def test_source_digest_separates_token_membership_order_and_destination():
    import numpy as np
    data = np.array([[2, 6, 9, 656, 8], [4, 7, 3, 1312, 5]], dtype="<i4")
    ref = work_digests({"r0_w0": data})["windows"]
    reordered = work_digests({"r0_w0": data[::-1]})["windows"]
    assert ref["ordered_GET"] != reordered["ordered_GET"]
    assert ref["ordered_source"] != reordered["ordered_source"]
    assert ref["source_multiset"] == reordered["source_multiset"]
    data[:, 4] = [5, 8]
    changed = work_digests({"r0_w0": data})["windows"]
    assert ref["ordered_source"] == changed["ordered_source"]
    assert ref["ordered_destination"] != changed["ordered_destination"]
