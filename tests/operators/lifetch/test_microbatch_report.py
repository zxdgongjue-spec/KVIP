# SPDX-License-Identifier: Apache-2.0
"""Report fixtures contain synthetic times only."""
from copy import deepcopy

import pytest

from microbatch_report import write


def replay(block, policy, time, *, seed=11, arm='fused', alias=None):
    order = (1, 2, 0) if (alias or policy) in ('short', 'joint') else (0, 1, 2)
    lengths = (12800, 4096, 256)
    misses = (2, 1, 0)
    tiles = (100, 32, 0)
    rates = (2, 1, 0)
    return dict(bs=3, seed=seed, mix='long_high', block=block, arm=arm, policy=policy,
                owners=list(order), row_lengths=[lengths[i] for i in order],
                row_target_rates=[rates[i] for i in order], row_estimated_get=[misses[i] for i in order],
                row_misses=[misses[i] for i in order], score_tiles=[tiles[i] for i in order],
                fixture_key=f'fixture-{seed}', union_per_call=300, actual_miss_pct=1.0,
                actual_gets_per_call=3, graph_mean_us=time, LI_mean_us=10.0,
                tail_mean_us=4.0, alias_of=alias, correctness='PASS',
                source_receipt=f'seed{seed}/block{block}/{arm}/{alias or policy}/verified.json')


def test_paired_per_block_aliases_and_independent_seeds(tmp_path):
    rows = []
    for seed, times in [(11, (80, 110)), (29, (92, 92))]:
        for block, short in enumerate(times, 1):
            rows += [replay(block, 'native', 100, seed=seed),
                     replay(block, 'short', short, seed=seed),
                     replay(block, 'joint', short, seed=seed, alias='short'),
                     replay(block, 'native', 200, seed=seed, arm='serial')]
    text = write(tmp_path, rows, 'pilot').read_text()
    assert ('| 3 | long_high | 11 | native − short | +20.00 / +0.00 / +0.00 | '
            '-10.00 / +0.00 / +0.00 | +5.00 / +0.00 / +0.00 | 方向翻转 |') in text
    assert '| 3 | long_high | native − short | 2/2 | 1.000 | +6.50 / +0.00 / +0.00 | 1 / 0 / 1 / 0 / 0 / 0 |' in text
    assert '| 3 | long_high | short − joint | 2/2 | 1.000 | +0.00 / +0.00 / +0.00 | 0 / 0 / 0 / 0 / 0 / 2 |' in text
    assert '| 3 | long_high | 11 | 串行 native − joint | +120.00 / +0.00 / +0.00 | +90.00 / +0.00 / +0.00 |' in text
    assert '| short / short |' in text
    assert '12 次独立图计时' in text and '4 条复用同序测量' in text


def test_partial_missing_blocks_and_distinct_outputs(tmp_path):
    pilot = write(tmp_path, [], 'pilot')
    records = [replay(1, 'native', 100), replay(1, 'short', 95), replay(2, 'miss', 93)]
    text = write(tmp_path, records, 'full').read_text()
    assert '| 3 | long_high | 11 | native − short | +5.00 / +0.00 / +0.00 | — | — | 待配对 |' in text
    assert '| 3 | long_high | native − short | 0/1 | — | — |' in text
    assert 'microbatch_full_results.json' in text
    assert '0 组输入' in pilot.read_text()
    assert not list(tmp_path.glob('*.tmp'))


def test_rejects_cross_fixture_and_spurious_alias(tmp_path):
    native = replay(1, 'native', 100)
    alias = replay(1, 'short', 100, alias='native')
    modified = deepcopy(alias)
    modified['row_estimated_get'][0] += 1
    with pytest.raises(ValueError, match='Different fixtures'):
        write(tmp_path, [native, modified], 'pilot')
    alias['graph_mean_us'] += 1
    with pytest.raises(ValueError, match='does not match'):
        write(tmp_path, [native, alias], 'pilot')
    with pytest.raises(ValueError, match='duplicate cell'):
        write(tmp_path, [native, native], 'pilot')


@pytest.mark.parametrize('times, status', [((100, 100), '持平'), ((100, 101), '一区块持平'), ((101, 101), '均变慢')])
def test_distinguishes_independent_ties_from_aliases(tmp_path, times, status):
    rows = [r for b, t in enumerate(times, 1) for r in (replay(b, 'native', 100), replay(b, 'short', t))]
    text = write(tmp_path, rows, 'full').read_text()
    assert any('11 | native − short' in line and line.endswith(f'| {status} |') for line in text.splitlines())
