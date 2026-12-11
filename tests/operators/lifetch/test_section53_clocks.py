# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import pytest

import section53_clocks as clocks
from reporting import atomic_json


def _specs(bs, seed, mix):
    ids = list(range(1, bs+1))
    orders = [ids, ids, ids[::-1], ids[::-1], ids[1:]+ids[:1], ids[2:]+ids[:2], ids[3:]+ids[:3]]
    return {p: dict(bs=bs, seed=seed, mix=mix, input_owners=ids, owners=order,
                    row_misses=[8]*bs, fixture_key='fixture')
            for p, order in zip(clocks.POLICIES + clocks.GROUP_POLICIES, orders)}


@pytest.mark.parametrize('fixture', sorted(clocks.FIXTURES))
def test_section53_marker_pairs_reuse_equal_orientations(tmp_path, monkeypatch, fixture):
    seen = []

    def mock_measure(root, sdk, prefix, folder, ident, products):
        assert folder == Path(ident['raw_trace']).parent
        assert ident['arm'] == 'clocks'
        seen.append((ident['block'], ident['position'], ident['policy']))
        invocations = []
        for i in range(10):
            t = 19000 + i * 30
            rows = [dict(score_skipped=owner < 5, score_ready_ticks=None if owner < 5 else t+10,
                         first_post_start_ticks=t+20, last_post_done_ticks=t+40) for owner in ident['owners']]
            invocations.append(dict(origin_ticks=t, rows=rows))
        atomic_json(folder / 'fetch_clocks.json', dict(counter_clock_mhz=10, invocations=invocations))
        first_get = 3 * ident['position']
        return dict(ident, trace_sha256='digest', first_get_us=first_get, last_cq_us=first_get+3, get_to_cq_us=3)

    monkeypatch.setattr(clocks, 'measure_clock', mock_measure)
    base = dict(geometry={'fetch_aiv_count': 4}, product_hashes={'diagnostic_library': 'libdigest'}, physical_npu=3)
    report = clocks.collect(tmp_path, None, [], base, {'diagnostic_library': 'diag.so'}, _specs(*fixture), 1)
    expected = ['short', *clocks.GROUP_POLICIES, 'arrival'] if fixture == clocks.GROUP_FIXTURE else ['short', 'arrival']
    assert seen == [(1, i, p) for i, p in enumerate(expected, 1)] + [
        (2, i, p) for i, p in enumerate(reversed(expected), 1)]
    result = json.loads(report.read_text())
    assert len(result['group_pairs']) == (8 if fixture == clocks.GROUP_FIXTURE else 0)
    for pair in result['group_pairs']:
        observed = result['blocks'][str(pair['block'])]
        assert pair['saved_us'] == {m: observed[pair['before']][m+'_us'] - observed[pair['after']][m+'_us']
                                    for m in clocks.METRICS}
    for block in result['blocks'].values():
        assert block['arrival'] == block['native']
        assert block['short'] == block['joint']
        assert block['short']['saved_vs_reference_us']['native']['first_get'] == (
            block['native']['first_get_us'] - block['short']['first_get_us'])
        assert block['native']['rounds'][0]['first_score_ready_us'] is None
        assert block['native']['rounds'][1]['first_score_ready_us'] == 1
        assert block['native']['rounds'][0]['gets'] == 32
        assert block['short']['rounds'][0]['postprocessing_done_us'] == 4


def test_section53_clocks_skips_other_cases(tmp_path):
    assert clocks.collect(tmp_path, None, [], {}, {}, _specs(24, 11, 'skew_long'), 0) is None
    assert list(tmp_path.iterdir()) == []
