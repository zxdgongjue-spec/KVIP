# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from microbatch_inputs import BS, MIXES, SEEDS, UNION, _batch_layout
from section53_inputs import CONTROL_MIXES, POLICIES, fixtures, order, rows_for


def test_pilot_extends_to_99_unique_cases_and_covers_original_85():
    pilot, full = fixtures('s53-pilot'), fixtures('s53-full')
    assert len(pilot) == len(set(pilot)) == 20
    assert len(full) == len(set(full)) == 99
    assert full[:len(pilot)] == pilot
    original = {(bs, seed, mix) for bs in BS for seed in SEEDS for mix in MIXES} | {(12, 0, 'figure')}
    assert set(full) - original == {(bs, 11, mix) for bs in (16, 32) for mix in CONTROL_MIXES}
    with pytest.raises(ValueError):
        fixtures('full')


def observed_get(row):
    winners = np.unique(np.concatenate(row['expected_topk']))
    if row['fully_resident']:
        return np.setdiff1d(winners, row['hot_slot_to_token'])
    begin, end = row['abc']
    return np.setdiff1d(winners[(winners < begin) | (winners >= end)], row['hot_slot_to_token'])


@pytest.mark.parametrize('bs', (16, 32))
def test_controlled_rate_sweep_uses_identical_scores_owners_and_payload_address_layout(bs):
    reference = rows_for(bs, 11, 'uniform')
    n_active = 3 * bs // 4
    for mix in CONTROL_MIXES:
        rows = rows_for(bs, 11, mix)
        for a, b in zip(reference, rows):
            assert a['owner'] == b['owner'] and a['source_id'] == b['source_id']
            assert a['fully_resident'] == b['fully_resident']
            if mix != 'equal_length_skew':
                for field in ('key4', 'page_table', 'lru_candidate_slots'):
                    np.testing.assert_array_equal(a[field], b[field])
                for qa, qb in zip(a['expected_topk'], b['expected_topk']):
                    np.testing.assert_array_equal(qa, qb)
            np.testing.assert_array_equal(observed_get(b), b['expected_unique_get'])
            assert len(b['expected_unique_get']) == b['estimated_get'] == UNION * b['target_rate'] // 100
        active = [r for r in rows if not r['fully_resident']]
        if mix.startswith('uniform'):
            assert {r['target_rate'] for r in active} == {int(mix[-2:])}
        else:
            assert sum(r['estimated_get'] for r in active) == n_active * 320
            assert sorted(r['target_rate'] for r in active) == sorted([5, 5, 10, 20] * (n_active // 4))
        if mix == 'equal_length_skew':
            assert {r['length'] for r in active} == {80 * 1024}
        elif mix in ('skew_short', 'skew_long'):
            by_length = sorted(active, key=lambda r: (r['length'], r['owner']))
            rates = [r['target_rate'] for r in by_length]
            assert rates == sorted(rates, reverse=mix == 'skew_short')


@pytest.mark.parametrize('bs', BS)
def test_factorial_arms_keep_members_within_round_order_and_tail_on_reversal(bs):
    lengths, rates, arrival = _batch_layout(bs, 29, 'shuffled')
    rows = [dict(owner=i, length=lengths[i], fully_resident=lengths[i] <= 16384,
                 estimated_get=rates[i] * 32) for i in arrival]
    layout = {p: [r['owner'] for r in order(rows, p)] for p in POLICIES}
    assert layout['arrival'] == list(arrival)
    assert all(sorted(owners) == list(range(bs)) for owners in layout.values())
    full = 4 * (sum(not r['fully_resident'] for r in rows) // 4)
    rank = {owner: i for i, owner in enumerate(layout['short'])}
    for forward, reverse in [('short', 'group_reverse'), ('spread', 'spread_reverse')]:
        groups = [layout[forward][i:i+4] for i in range(0, full, 4)]
        assert all([rank[r] for r in group] == sorted(rank[r] for r in group) for group in groups)
        assert layout[reverse][:full] == [r for group in reversed(groups) for r in group]
        assert layout[forward][full:] == layout[reverse][full:] == layout['short'][full:]
    groups = full // 4
    assert layout['spread'][:full] == [r for i in reversed(range(groups))
                                       for r in layout['short'][:full][i::groups]]
    if groups == 1:
        assert len({tuple(layout[p]) for p in ('short', 'spread', 'group_reverse', 'spread_reverse')}) == 1


def test_figure_policy_reproduces_the_document_and_uses_only_forecast_quantities():
    rows = rows_for(12, 0, 'figure')
    stripped = [{k: r[k] for k in ('owner', 'length', 'estimated_get', 'fully_resident')} for r in rows]
    plans = {p: order(stripped, p) for p in POLICIES}
    owners = [r['owner'] for r in plans['joint']]
    assert owners == [3, 6, 9, 12, 2, 5, 8, 11, 1, 4, 7, 10]
    assert plans['arrival'] == stripped
    assert all(all(any(r is original for original in stripped) for r in plan) for plan in plans.values())
    assert all(plans[p][-4:] == plans['short'][-4:] for p in POLICIES if p != 'arrival')


def test_all_99_manifest_legacy_long_and_ratio_and_alias_keys():
    from microbatch_policy import order as legacy_order
    from ragged_fused import _schedule_indices
    from section53_inputs import scheduling_hints

    for key in fixtures('s53-full'):
        hints = scheduling_hints(*key)
        assert [r['owner'] for r in hints] == [r['owner'] for r in order(hints, 'arrival')]
        for p in ('long', 'ratio'):
            assert order(hints, p) == legacy_order(hints, p)
        groups = {}
        for p in POLICIES:
            sequence = tuple(r['owner'] for r in order(hints, p))
            indices = _schedule_indices(hints, sequence)
            assert tuple(hints[i]['owner'] for i in indices) == sequence
            groups.setdefault(sequence, []).append(p)
        if key[-1] == 'equal_length_skew':
            assert any('ratio' in arms and 'miss' in arms for arms in groups.values())
            assert any('long' in arms and 'short' in arms for arms in groups.values())


@pytest.mark.parametrize('key', [(12, 0, 'figure'), (16, 11, 'skew_shuffled'), (32, 11, 'equal_length_skew')])
def test_manifest_equals_fully_materialized_rows(key):
    from section53_inputs import scheduling_hints

    hints = scheduling_hints(*key)
    rows = rows_for(*key)
    assert hints == [{k: r[k] for k in hints[0]} for r in rows]
    for p in POLICIES:
        assert [r['owner'] for r in order(hints, p)] == [r['owner'] for r in order(rows, p)]
