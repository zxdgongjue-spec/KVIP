# SPDX-License-Identifier: Apache-2.0
import pytest

from flow_bandwidth_diagnostic import bandwidth, call_metrics, population


def test_overlapping_queues_and_partial_prefetch_coverage():
    first = population([(2, -2., -1., 8.), (1, 0., 1., 10.)], 3)
    assert first["span_us"] == 12.
    assert first["first_post_to_first_seen_us"] == 10 and first["first_seen_to_last_seen_us"] == 2
    second = population([(6, 1., 2., 5.)], 6)
    calls = [{"final": first}, {"final": second}]
    summary = bandwidth(calls, "final", 656)
    assert summary["first_post_to_first_seen_mean_us"] == 7 and summary["first_seen_to_last_seen_mean_us"] == 1
    assert summary["payload_GBps"] == pytest.approx(9*.656/16)
    assert bandwidth([{"final": population([],0)}],"final",656)["payload_GBps"] is None
    assert bandwidth([{"prefetch":population([],4)}],"prefetch",656)["payload_GBps"] is None


def test_index_overlaps_completion_on_correct_last_team():
    call = {"last_finishing":{"ties":[[1,1]],"exit_us":100.}, "rows":[]}
    for row, end, seen in [(0,75.,48.), (1,55.,96.)]:
        item = dict(tokens=4, post_begin_us=11., post_end_us=12., cq_seen_us=seen)
        pf = dict(window_transfers=[dict(tokens=2, first_post_us=-4.,last_post_us=-3.,cq_seen_us=seen)])
        call["rows"].append(dict(row=row, team=row, windows=[2,0,0,0], prefetch=pf,
                                 queries=[dict(index_us=[20.,end], final_tokens=4, batches=[item])]))
    got = call_metrics(call)
    assert got["last_teams"][0]["latest_private_CQ_minus_index_end_us"] == 41.
    assert got["final"]["span_us"] == 85.
    assert got["prefetch"]["span_us"] == 100.
