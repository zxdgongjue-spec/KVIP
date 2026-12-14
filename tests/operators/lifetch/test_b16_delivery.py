# SPDX-License-Identifier: Apache-2.0
"""Delivery evidence from a separate replay, independent of CCU finish stamps."""
import json

import numpy as np
import pytest

from b16_delivery import parse_delivery

ORIGIN = 2**40
TICKETS = [128, 192, 89, 35]*4


def _observe(row, begin, end, aiv=1, ccu=1):
    row[:2] = ORIGIN+begin, ORIGIN+end
    for i in range(16):
        row[16+i] = aiv >> i & 1
        row[32+i] = ccu >> i & 1


@pytest.mark.parametrize("policy,cut,end", [(4, 64, 128), (5, 128, 320)])
def test_fifo_ranges_strict_witness_and_union(policy, cut, end):
    samples = np.zeros((4, 8, 48), dtype=np.int64)
    for rows, (a, b) in zip(samples, [(12, 31), (24, 38), (60, 75), (71, 74)]):
        _observe(rows[0], a-6, a-4, 1, 0)
        _observe(rows[1], a-2, a, 1, 0x8000)
        _observe(rows[2], b, b+2, 3, 0xc000)
        _observe(rows[3], b+4, b+6, 0xffff, 0xc000)
    result = parse_delivery(policy, np.array(TICKETS), samples, np.int64(ORIGIN))
    assert result == json.loads(json.dumps(result))
    assert result["overlap_groups"] == result["covered_groups"] == result["eligible_groups"] == 4
    assert result["overlap_lower_bound_ticks"] == 41
    group = result["groups"][1]
    assert group["aiv_range"] == [444, 444+cut] and group["ccu_range"] == [444+cut, 444+end]
    assert group["witness_slots"] == [1, 2]
    assert (group["overlap_start_tick"], group["overlap_end_tick"]) == (24, 38)
    assert group["observations"][1] == dict(slot=1, begin_tick=22, end_tick=24, aiv_mask=1, ccu_mask=0x8000)


def test_a_single_partial_sample_or_adjacent_windows_do_not_prove_overlap():
    samples = np.zeros((4, 8, 48), dtype=np.int64)
    _observe(samples[0, 0], 2, 4)
    _observe(samples[1, 0], 2, 4)
    _observe(samples[1, 1], 4, 6)
    _observe(samples[2, 0], 2, 4, 1, 0)
    _observe(samples[2, 1], 6, 8)
    _observe(samples[2, 2], 10, 12, 0xffff, 3)
    result = parse_delivery(4, TICKETS[:12] + [95, 128, 0, 0], samples, ORIGIN)
    assert [g["status"] for g in result["groups"]] == ["missing", "missing", "inconclusive", "ineligible"]
    assert result["eligible_groups"] == 3 and result["covered_groups"] == 1
    assert result["missing_groups"] == 2 and result["overlap_groups"] == 0
    assert parse_delivery(5, [0, 128, 100, 120]*4, samples*0, ORIGIN)["eligible_groups"] == 0


def test_lost_word_even_with_higher_popcount_and_clock_regression_reject_whole_group():
    samples = np.zeros((4, 8, 48), dtype=np.int64)
    for rows in samples:
        _observe(rows[0], 2, 4)
        _observe(rows[1], 6, 8)
    _observe(samples[0, 2], 10, 12, 6, 1)
    _observe(samples[1, 2], 10, 12, 1, 2)
    _observe(samples[2, 2], 7, 15)
    _observe(samples[3, 2], 19, 17)
    result = parse_delivery(4, TICKETS, samples, ORIGIN)
    assert result["untrusted_groups"] == 4
    assert result["covered_groups"] == result["overlap_groups"] == result["overlap_lower_bound_ticks"] == 0
    assert all(g["errors"] and not g["witness_slots"] for g in result["groups"])
    # One AIV request was sampled 16 times. Later visibility of just one
    # bit is inconsistent with that word having already arrived.
    samples[:, 2] = 0
    assert parse_delivery(5, [1, 128, 0, 0]*4, samples, ORIGIN)["untrusted_groups"] == 4


def test_reject_bad_sample_abi_or_out_of_range_words():
    samples = np.zeros((4, 8, 48), dtype=np.int64)
    for args in ((3, TICKETS, samples), (4, TICKETS[:-1], samples), (5, [8193]*16, samples),
                 (4, TICKETS, samples.astype(np.float64)), (5, TICKETS, samples[:, :, :47])):
        with pytest.raises(ValueError):
            parse_delivery(*args, ORIGIN)
    samples[0, 0, 47] = 2
    with pytest.raises(ValueError):
        parse_delivery(4, TICKETS, samples, ORIGIN)


@pytest.mark.parametrize("policy,cut,end,next_end", [(4, 64, 128, 320), (5, 128, 320, 409)])
@pytest.mark.parametrize("batch", [16, 24, 32])
def test_following_ticket_is_separate_from_prefix_and_next_group(policy, cut, end, next_end, batch):
    tickets = TICKETS[:4] * (batch // 4)
    samples = np.zeros((2, batch // 4, 8, 48), dtype=np.int64)
    for i, (prefix, following) in enumerate(zip(*samples)):
        # Independent lanes can probe the same CCU suffix concurrently.
        t = i*100
        for k in range(8):
            _observe(prefix[k], t+2*k, t+2*k+1, 0xffff, 1)
            _observe(following[k], t+2*k+1, t+2*k+2, 3, 1)
    report = parse_delivery(policy, tickets, samples, ORIGIN)
    assert report == json.loads(json.dumps(report))
    following = report.pop("following")
    assert report == parse_delivery(policy, tickets, samples[0], ORIGIN)
    assert report["overlap_groups"] == 0
    assert following["overlap_groups"] == batch//4
    assert following["overlap_lower_bound_ticks"] == (batch//4)*13
    for i, (prior, after) in enumerate(zip(report["groups"], following["groups"])):
        start = i * 444
        assert prior["aiv_range"] == [start, start+cut]
        assert prior["ccu_range"] == after["ccu_range"] == [start+cut, start+end]
        assert after["aiv_range"] == [start+end, start+next_end]
        assert after["witness_slots"] == [0, 7]
        assert after["observations"][0]["begin_tick"] == i*100 + 1
        assert after["observations"][0]["aiv_mask"] == 3
        assert after["observations"][0]["ccu_mask"] == 1


def test_following_empty_short_missing_and_invalid_samples():
    tickets = [0, 128, 1, 99, 1, 128, 0, 314, 1, 31, 83, 13, 20, 64, 64, 13]
    samples = np.zeros((2, 4, 8, 48), dtype=np.int64)
    _observe(samples[1, 0, 0], 1, 2)
    _observe(samples[1, 0, 1], 4, 6)
    _observe(samples[1, 3, 0], 8, 9)
    report = parse_delivery(5, tickets, samples, ORIGIN)
    assert report["groups"][0]["status"] == "ineligible"
    after = report["following"]["groups"]
    assert after[0]["aiv_range"] == [128, 129] and after[0]["ccu_range"] == [0, 128]
    assert [g["status"] for g in after] == ["untrusted", "ineligible", "ineligible", "missing"]
    assert after[1]["aiv_range"] == [357, 357]  # Never skip an empty ticket into a later one.
    samples[1, 3, 7, 47] = 2
    with pytest.raises(ValueError):
        parse_delivery(5, tickets, samples, ORIGIN)


@pytest.mark.parametrize("first", [0, 1])
def test_lost_ccu_word_between_lanes_invalidates_both_witnesses(first):
    samples = np.zeros((2, 4, 8, 48), dtype=np.int64)
    _observe(samples[first, 0, 0], 1, 2, ccu=3)
    _observe(samples[first, 0, 1], 5, 6, ccu=7)
    _observe(samples[1-first, 0, 0], 7, 8, ccu=6)
    _observe(samples[1-first, 0, 1], 11, 12, ccu=15)
    report = parse_delivery(4, TICKETS, samples, ORIGIN)
    for plane in (report, report["following"]):
        assert plane["untrusted_groups"] == 1
        assert plane["groups"][0]["witness_slots"] == []
        assert plane["overlap_groups"] == plane["overlap_lower_bound_ticks"] == 0
