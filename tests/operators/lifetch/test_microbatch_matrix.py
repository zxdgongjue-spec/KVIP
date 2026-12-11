# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks of scheduling, checkpoint provenance and graph receipt translation."""
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import microbatch_matrix as matrix
import ragged_hbm


def test_pilot_is_repeatable_prefix_and_blocks_reverse_measured_arms():
    pilot, full = matrix.fixtures('pilot'), matrix.fixtures('full')
    assert len(pilot) == 13 and len(full) == len(set(full)) == 85
    assert full[:len(pilot)] == pilot
    assert full[0] == (12, 0, 'figure')
    specs = dict(native={'owners': [1, 2, 3]}, short={'owners': [2, 1, 3]},
                 miss={'owners': [1, 3, 2]}, joint={'owners': [2, 1, 3]}, ratio={'owners': [2, 3, 1]})
    starts = []
    for i in range(5):
        jobs = list(matrix.schedule(specs, i))
        first, second = [[(arm, policy) for b, pos, arm, policy, _ in jobs if b == block]
                         for block in (1, 2)]
        assert first[::-1] == second
        assert all(aliases == (['joint'] if policy == 'short' else [])
                   for _, _, _, policy, aliases in jobs)
        assert len(set(first)) == len(first) == 5
        starts.append(first[0])
    assert len(set(starts)) == 5


@pytest.mark.parametrize('arm', ('fused', 'clocks'))
def test_worker_preserves_input_slots_and_converts_counts_by_owner(tmp_path, monkeypatch, arm):
    spec = matrix.prepare(12, 0, 'figure')['joint']
    assert spec['input_owners'] != spec['owners']
    job = dict(spec, microbatch_policy='joint', arm=arm, root=str(tmp_path), geometry=matrix.GEOMETRY,
               kvaf_root=str(tmp_path), server='unused',
               products={k: 'unused' for k in ('fused_library', 'diagnostic_library', 'calibration_library')})
    jobfile = tmp_path / 'job.json'
    matrix.atomic_json(jobfile, job)

    def fused(cfg, rows, folder):
        assert [r['owner'] for r in rows] == spec['input_owners']
        assert cfg.scheduled_owners == spec['owners']
        return {'misses_per_call': [[len(r['expected_unique_get']) for r in rows]] * 10}

    import ragged_fused
    monkeypatch.setattr(ragged_fused, 'run_diagnostic' if arm == 'clocks' else 'run', fused)
    monkeypatch.setenv('RAGGED_DEVICE', '0')
    matrix.replay.worker(SimpleNamespace(job=jobfile))
    result = json.loads((tmp_path / 'worker.json').read_text())
    assert result['misses_per_call'] == [spec['row_misses']] * 10
    wrong = dict(job, input_owners=list(reversed(job['input_owners'])))
    with pytest.raises(ValueError, match='fixture or schedule'):
        matrix.worker_rows(wrong)


@pytest.mark.parametrize('batch,threshold', [(8, 12), (12, 12), (20, 16), (24, 16), (28, 16)])
def test_hbm_guard_uses_next_larger_batch(batch, threshold, monkeypatch):
    monkeypatch.setenv('RAGGED_HBM_WAIT_S', '0')
    monkeypatch.setattr(ragged_hbm, '_probe', lambda *a: ((threshold - 1) * ragged_hbm.GIB, 92 * ragged_hbm.GIB))
    with pytest.raises(RuntimeError, match=rf'BS={batch} .*required_GiB={threshold}'):
        ragged_hbm.before_attempt(card=0, device=0, batch=batch, arm='fused')


def test_interrupted_controller_resumes_only_verified_same_card_jobs(tmp_path, monkeypatch):
    key = (8, 11, 'uniform')
    specs = matrix.prepare(*key)
    monkeypatch.setattr(matrix, 'fixtures', lambda mode: [key])
    monkeypatch.setattr(matrix, 'prepare', lambda *args: specs)
    native = dict(li_v2_provider='provider', product_hashes={'li_v2_provider': 'hash'})
    monkeypatch.setattr(matrix, 'load_products', lambda *a: ({}, native))
    monkeypatch.setattr(matrix.replay, 'cpu_prefix', lambda: [])
    for var in ('RAGGED_TEST_SHA', 'RAGGED_MAIN_SHA', 'RAGGED_DEVICE'):
        monkeypatch.setenv(var, '0')
    read = Path.read_text

    def read_file(path, *args, **kw):
        return 'test-boot' if str(path) == '/proc/sys/kernel/random/boot_id' else read(path, *args, **kw)
    monkeypatch.setattr(Path, 'read_text', read_file)
    # Keep synthetic unit-test receipts out of performance reports.
    import microbatch_report
    monkeypatch.setattr(microbatch_report, 'write', lambda *a: None)
    completed = []
    fail = True

    def replay(sdk, prefix, folder, root, ident, products):
        if fail and completed:
            raise RuntimeError('simulated interruption')
        completed.append((ident['block'], ident['arm'], ident['policy']))
        result = dict(graph_calls=10, checked_calls=10, checked_rows=80, checked_queries=320,
                      correctness='PASS', misses_per_call=[ident['row_misses']] * 10,
                      measured_replays=1, graph_event_us=[100], graph_mean_us=10, LI_mean_us=7, tail_mean_us=2)
        if ident['arm'] == 'serial':
            result.update(serial_li_version='QuantLightningIndexerV2', li_v2_launches=10, serial_get_workers=2,
                          li_v2_provider_sha256='hash', li_v2_provider='provider')
        else:
            result.update(graph_row_to_fixture_row=[ident['input_owners'].index(i) for i in ident['owners']],
                          graph_row_owners=ident['owners'])
        return result

    monkeypatch.setattr(matrix.replay, 'run_new_arm', replay)
    args = SimpleNamespace(root=tmp_path, kvaf_root=tmp_path, card=2, mode='pilot')
    with pytest.raises(RuntimeError, match='simulated interruption'):
        matrix.execute(args)
    file = tmp_path / 'microbatch_pilot_results.json'
    assert json.loads(file.read_text())['status'] == 'interrupted'
    fail = False
    matrix.execute(args)
    payload = json.loads(file.read_text())
    assert payload['status'] == 'complete'
    records = payload['results']
    assert len(records) == 12 and len(set(completed)) == len(completed) < len(records)
    assert Counter(r['arm'] for r in records) == {'serial': 2, 'fused': 10}
    for r in records:
        source = json.loads(Path(r['source_receipt']).read_text())
        assert source['policy'] == (r['alias_of'] or r['policy'])
        assert source['owners'] == r['owners'] and source['block'] == r['block']
    completed.clear()
    args.mode = 'full'
    matrix.execute(args)
    assert not completed and (tmp_path / 'microbatch_full_results.json').is_file()
    args.card += 1
    with pytest.raises(ValueError, match='Card, boot'):
        matrix.execute(args)
    args.card -= 1
    native['product_hashes']['li_v2_provider'] = 'other-binary'
    with pytest.raises(ValueError, match='products changed'):
        matrix.execute(args)
    native['product_hashes']['li_v2_provider'] = 'hash'
    path = Path(records[0]['source_receipt'])
    matrix.atomic_json(path, dict(records[0], owners=records[0]['owners'][::-1]))
    with pytest.raises(ValueError, match='Foreign checkpoint'):
        matrix.execute(args)
