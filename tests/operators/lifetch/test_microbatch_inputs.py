# SPDX-License-Identifier: Apache-2.0
from functools import reduce

import numpy as np
import pytest

from microbatch_inputs import BS, MIXES, SEEDS, rows_for
from ragged_common import PAGE, TOKEN_BYTES, kv_payload, page_bytes, page_layout
from ragged_inputs.score_fixture import validate_row


def _observed_get(row, union):
    begin, end = row['abc']
    outside_ring = union[(union < begin) | (union >= end)]
    return np.setdiff1d(outside_ring, row['hot_slot_to_token'])


def _groups(rows):
    return [{row['owner'] for row in rows[i:i + 4]} for i in range(0, len(rows), 4)]


def test_figure_matches_request_ids_causal_fp8_scores_and_missing_tokens():
    rows = rows_for(12, 0, 'figure')
    assert [r['owner'] for r in rows] == list(range(1, 13))
    assert [r['length'] // 1024 for r in rows] == [8, 64, 32, 8, 64, 32, 8, 80, 64, 8, 80, 64]
    assert [r['estimated_get'] for r in rows] == [0, 64, 256, 0, 64, 256, 0, 64, 256, 0, 64, 256]
    ordered = sorted(rows, key=lambda r: (r['fully_resident'], r['length'], -r['estimated_get']))
    assert _groups(ordered) == [{3, 6, 9, 12}, {2, 5, 8, 11}, {1, 4, 7, 10}]
    for row in rows:
        end = row['length']
        np.testing.assert_array_equal(row['query_ends'], np.arange(end - 3, end + 1))
        selected = validate_row(row['key4'], row['expected_topk'])
        union = np.unique(np.concatenate(selected))
        if not row['fully_resident']:
            assert all(len(q) == 2048 for q in selected)
            shared = reduce(np.intersect1d, selected)
            assert len(shared) == 1664
            private = np.concatenate([np.setdiff1d(q, shared) for q in selected])
            assert len(np.unique(private)) == len(private) == 4 * 384
            assert len(union) == 3200 and np.any(union >= row['abc'][0])
        actual = _observed_get(row, union)
        np.testing.assert_array_equal(actual, row['expected_unique_get'])
        assert len(actual) == row['estimated_get']


@pytest.mark.parametrize('bs', BS)
@pytest.mark.parametrize('seed', SEEDS)
def test_profiles_hold_requests_fixed_and_change_rate_at_microbatch_boundaries(bs, seed):
    baseline = rows_for(bs, seed, 'short_high')
    owners = [r['owner'] for r in baseline]
    assert sorted(owners) == list(range(1, bs + 1)) and owners != sorted(owners)
    resident_count = sum(r['fully_resident'] for r in baseline)
    assert resident_count == bs // 4
    expected_rates = sorted((5, 10, 15, 20)[i % 4] for i in range(bs - resident_count))
    unions = [np.unique(np.concatenate(r['expected_topk'])) for r in baseline]
    tie_changes_group = False
    for mix in MIXES:
        rows = rows_for(bs, seed, mix)
        offloaded = [r for r in rows if not r['fully_resident']]
        rates = [r['target_rate'] for r in offloaded]
        if mix == 'uniform':
            assert set(rates) == {10}
        else:
            assert sorted(rates) == expected_rates
        if mix in ('short_high', 'long_high'):
            decreasing = mix == 'short_high'
            by_length = sorted(offloaded, key=lambda r: (r['length'], (-1 if decreasing else 1) * r['target_rate']))
            assert [r['target_rate'] for r in by_length] == sorted(rates, reverse=decreasing)
        by_length = sorted(offloaded, key=lambda r: r['length'])
        joint = sorted(offloaded, key=lambda r: (r['length'], -r['estimated_get']))
        if _groups(by_length) != _groups(joint):
            tie_changes_group = True
        for ref, row, union in zip(baseline, rows, unions):
            for field in ('owner', 'source_id', 'length', 'fully_resident', 'abc'):
                assert ref[field] == row[field]
            for field in ('page_table', 'query_ends', 'key4', 'expected_topk', 'lru_candidate_slots'):
                # Short causal prefixes can have different TopK sizes per query.
                if field == 'expected_topk':
                    for first, second in zip(ref[field], row[field]):
                        np.testing.assert_array_equal(first, second)
                else:
                    np.testing.assert_array_equal(ref[field], row[field])
            hot, candidates = row['hot_slot_to_token'], row['lru_candidate_slots']
            assert len(np.unique(hot)) == min(16384, row['length'])
            assert len(np.unique(candidates)) == (0 if row['fully_resident'] else 2048)
            assert not np.intersect1d(hot[candidates], union).size
            actual = _observed_get(row, union)
            np.testing.assert_array_equal(actual, row['expected_unique_get'])
            assert isinstance(row['target_rate'], int) and isinstance(row['estimated_get'], int)
            assert len(actual) == row['estimated_get'] == 3200 * row['target_rate'] // 100
            if row['fully_resident']:
                assert row['target_rate'] == 0
            else:
                assert len(union) == 3200
            # Raising the rate removes exactly the extra winners. Slots holding
            # common hits, all LRU candidates and the page addresses stay fixed.
            changes = np.count_nonzero(hot != ref['hot_slot_to_token'])
            assert changes == abs(len(actual) - ref['estimated_get'])
    if seed == 47:
        assert len({r['length'] for r in offloaded}) == len(offloaded)
        assert not tie_changes_group
    else:
        assert tie_changes_group


def test_mixed_microbatch_preserves_physical_source_and_owner_slots_after_permutation():
    rows = rows_for(12, 0, 'figure')
    for order in (rows, list(reversed(rows))):
        row_of, offsets = page_layout(order)
        # Walk one partial group with two different offloaded rates and one hit-only owner.
        subset = [r for r in order if r['owner'] in (1, 2, 3)]
        sources, destinations = set(), set()
        for row in subset:
            hot = row['hot_slot_to_token'].copy()
            fetched = row['expected_unique_get']
            victims = row['lru_candidate_slots'][:len(fetched)]
            hot[victims] = fetched
            union = np.unique(np.concatenate(row['expected_topk']))
            begin, end = row['abc']
            in_ring = (union >= begin) & (union < end)
            inverse = np.full(row['length'], -1, np.int32)
            inverse[hot] = np.arange(len(hot), dtype=np.int32)
            slots = inverse[union]
            slots[in_ring] = 16384 + union[in_ring] % PAGE
            assert np.all(slots >= 0) and len(np.unique(slots)) == len(slots)
            np.testing.assert_array_equal(hot[slots[~in_ring]], union[~in_ring])
            global_slots = (row['owner'] - 1) * (16384 + PAGE) + slots
            assert destinations.isdisjoint(global_slots)
            destinations.update(global_slots)
            if not len(fetched):
                continue
            tokens = fetched[[0, -1]]
            pages = row['page_table'][tokens // PAGE]
            np.testing.assert_array_equal(offsets[pages] + tokens % PAGE, tokens)
            assert all(order[i]['owner'] == row['owner'] for i in row_of[pages])
            addresses = (pages.astype(np.int64) * PAGE + tokens % PAGE) * TOKEN_BYTES
            assert sources.isdisjoint(addresses)
            sources.update(addresses)
            payload = page_bytes(order, pages, row_of, offsets)[np.arange(len(tokens)), tokens % PAGE]
            np.testing.assert_array_equal(payload, kv_payload(row['source_id'], tokens))
        if order is rows:
            original_slots, original_addresses = destinations, sources
        else:
            assert original_slots == destinations and original_addresses == sources
