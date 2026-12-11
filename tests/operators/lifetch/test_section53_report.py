# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from section53_report import publish


def record(block, arm, policy, us, alias=None):
    row = dict(bs=4, seed=11, mix='uniform05', fixture_key='fx', input_owners=[2, 3, 1, 4],
               owners=[2, 3, 1, 4], row_resident=[False] * 4, row_estimated_get=[2, 2, 1, 1],
               row_target_rates=[5] * 4, row_lengths=[32000] * 4, row_misses=[2, 2, 1, 1],
               score_tiles=[250] * 4, union_per_call=120, actual_gets_per_call=6,
               actual_miss_pct=5., correctness='PASS', graph_calls=10, graph_event_us=us * 10,
               arm=arm, policy=policy, alias_of=alias, block=block, position=1,
               graph_mean_us=us, LI_mean_us=66., tail_mean_us=20.,
               source_receipt=f'b{block}/{arm}-{alias or policy}.json')
    if arm == 'fused':
        row.update(mean_active_score_ready_us=44., mean_active_plan_done_us=51.,
                   stage_path=f'b{block}/stages.json', stage_sha256='digest')
    return row


JOBS = [(4, 11, 'uniform05'), (8, 29, 'shuffled')]


def test_partial_alias_order_and_per_round_pressure(tmp_path):
    rows = []
    for b in (1, 2):
        rows += [record(b, 'serial', 'native', 130),
                 record(b, 'fused', 'arrival', 100),
                 record(b, 'fused', 'joint', 100, alias='arrival'),
                 record(b, 'fused', 'short', 99 if b == 1 else 102)]
    rows.append(record(2, 'fused', 'spread', 104))
    out, md = publish(tmp_path, rows, 's53-pilot', 'interrupted', JOBS)
    data = json.loads(out.read_text())
    comparisons = {(tuple(r['reference']), tuple(r['candidate'])): r for r in data['comparisons']}
    short = comparisons[('fused', 'arrival'), ('fused', 'short')]
    assert short['direction'] == '方向翻转' and short['mean_delta_us'][0] == -0.5
    assert short['mean_active_delta_us'] == [0, 0]
    assert comparisons[('fused', 'arrival'), ('fused', 'joint')]['direction'] == '同序复用'
    assert comparisons[('fused', 'short'), ('fused', 'spread')]['mean_delta_us'] is None
    assert comparisons[('serial', 'native'), ('fused', 'joint')]['graph_gain_pct'] == pytest.approx(100 * 30 / 130)
    assert data['independent_graph_measurements'] == 7
    assert data['records'][1]['round_gets'] == [6] and data['records'][1]['owners'] == [2, 3, 1, 4]
    assert '| arrival | joint | 1/2 |' in md.read_text()
    assert data['complete_inputs'] == 0 and data['expected_inputs'] == 2
    assert 'round_gets' not in data['records'][0]


def test_declaring_unmeasured_fixtures_complete_fails(tmp_path):
    with pytest.raises(ValueError, match='Incomplete section'):
        publish(tmp_path, [], 's53-pilot', 'complete', JOBS)
    with pytest.raises(ValueError, match='outside'):
        publish(tmp_path, [record(1, 'fused', 'native', 100)], 's53-full', 'in_progress', [])
