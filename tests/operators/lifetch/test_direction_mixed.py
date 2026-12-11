# SPDX-License-Identifier: Apache-2.0
"""Check direction pairing and resumable event reporting without NPU timing."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import direction_mixed as mixed


def test_full_matrix_compares_the_same_owner_inputs_and_keeps_resident_suffix():
    keys = mixed.matrix.fixtures('full')
    assert len(keys) == len(set(keys)) == 85
    for bs, seed, mix in [(12, 0, 'figure'), (8, 11, 'short_high'), (16, 47, 'long_high')]:
        specs = mixed.matrix.prepare(bs, seed, mix, policies=mixed.POLICIES)
        short, long = [specs[p] for p in mixed.POLICIES]
        assert short['fixture_key'] == long['fixture_key']
        n = short['row_resident'].count(False)
        assert short['owners'][n:] == long['owners'][n:]
        assert {o: k for o, k in zip(short['owners'], short['row_misses'])} == dict(zip(long['owners'], long['row_misses']))
        assert short['row_lengths'][:n] == sorted(long['row_lengths'][:n])
        assert long['row_lengths'][:n] == sorted(short['row_lengths'][:n], reverse=True)
        for spec in (short, long):
            for size in set(spec['row_lengths'][:n]):
                tied = [o for o, length in zip(spec['owners'][:n], spec['row_lengths'][:n]) if length == size]
                assert tied == sorted(tied, key=spec['input_owners'].index)


def test_paired_controller_restarts_and_reports_only_new_verified_fused_graphs(tmp_path, monkeypatch, capsys):
    matrix = mixed.matrix
    keys = [(8, 11, 'long_high'), (8, 11, 'uniform')]
    monkeypatch.setattr(matrix, 'fixtures', lambda mode: keys)
    monkeypatch.setattr(matrix, 'load_products', lambda *a: ({}, dict(li_v2_provider='p', product_hashes={})))
    monkeypatch.setattr(matrix.replay, 'cpu_prefix', lambda: [])
    for key in ('RAGGED_TEST_SHA', 'RAGGED_MAIN_SHA', 'RAGGED_DEVICE'):
        monkeypatch.setenv(key, '0')
    read = Path.read_text
    monkeypatch.setattr(Path, 'read_text', lambda p, *a, **k:
                        'boot' if p.name == 'boot_id' else read(p, *a, **k))
    jobs = []
    stop = True

    def worker(sdk, prefix, folder, root, ident, products):
        if len(jobs) == 2 and stop:
            raise RuntimeError('interrupted')
        jobs.append((ident['mix'], ident['block'], ident['position'], ident['arm'], ident['policy']))
        assert ident['experiment'] == 'direction-mixed'
        cost = {('short', 1): 10, ('long', 1): 8, ('short', 2): 14, ('long', 2): 16}
        graph = cost[ident['policy'], ident['block']]
        return dict(graph_calls=10, checked_calls=10, checked_rows=80, checked_queries=320,
                    correctness='PASS', misses_per_call=[ident['row_misses']] * 10,
                    graph_row_to_fixture_row=[ident['input_owners'].index(o) for o in ident['owners']],
                    graph_row_owners=ident['owners'], measured_replays=1, graph_event_us=[graph * 10],
                    graph_mean_us=graph, LI_mean_us=3, tail_mean_us=1)

    monkeypatch.setattr(matrix.replay, 'run_new_arm', worker)
    args = SimpleNamespace(root=tmp_path, kvaf_root=tmp_path, card=0)
    with pytest.raises(RuntimeError, match='interrupted'):
        mixed.execute(args)
    output = tmp_path / 'direction_mixed_results.json'
    partial = json.loads(output.read_text())
    assert partial['status'] == 'interrupted' and len(partial['results']) == 2
    stop = False
    mixed.execute(args)
    first = [('short', 'long'), ('long', 'short')]
    assert jobs == [(mix, block, pos, 'fused', policy)
                    for (_, _, mix), order in zip(keys, (first, first[::-1]))
                    for block, policies in enumerate(order, 1)
                    for pos, policy in enumerate(policies, 1)]
    complete = json.loads(output.read_text())
    assert complete['status'] == 'complete' and len(complete['results']) == 8
    report = tmp_path / 'direction_mixed_summary.md'
    assert '10.00 / 8.00 | 14.00 / 16.00 | 12.00 / 12.00 | +0.00' in report.read_text()
    assert f'REPORT_URI={report.as_uri()}' in capsys.readouterr().out
    monkeypatch.setenv('RAGGED_TEST_SHA', 'changed')
    with pytest.raises(ValueError, match='checkout'):
        mixed.execute(args)
