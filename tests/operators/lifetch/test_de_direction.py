# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the original-fixture direction benchmark and checkpoint handling."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import de_direction as runner
import microbatch_matrix as matrix


@pytest.fixture(scope='module')
def archive(tmp_path_factory):
    root = tmp_path_factory.mktemp('original-de')
    runner.prepare_archive(root)
    return root


def test_original_fixture_oracles_and_worker_storage(archive, monkeypatch, tmp_path):
    for rate, count in zip((5, 10, 15, 20), (5498, 10995, 16493, 21991)):
        d, specs = runner.prepare(archive, rate)
        assert all(s['union_per_call'] == 109953 and sum(s['row_misses']) == count for s in specs.values())
        assert all(s['input_owners'] == [r['owner'] for r in d] for s in specs.values())
    spec = specs['e_reverse']
    job = dict(spec, root=str(archive), microbatch_policy='e_reverse', arm='fused',
               geometry=matrix.GEOMETRY, kvaf_root=str(tmp_path), server='unused',
               products={k: 'unused' for k in ('fused_library', 'diagnostic_library', 'calibration_library')})
    jobfile = tmp_path / 'job.json'
    runner.atomic_json(jobfile, job)

    def fused(cfg, rows, folder):
        assert [r['owner'] for r in rows] == spec['input_owners'] != spec['owners']
        assert cfg.scheduled_owners == spec['owners']
        return dict(misses_per_call=[[len(r['expected_unique_get']) for r in rows]] * 10)

    import ragged_fused
    monkeypatch.setattr(ragged_fused, 'run', fused)
    monkeypatch.setenv('RAGGED_DEVICE', '0')
    matrix.replay.worker(SimpleNamespace(job=jobfile))
    assert json.loads((tmp_path / 'worker.json').read_text())['misses_per_call'] == [spec['row_misses']] * 10
    with pytest.raises(ValueError, match='fixture or schedule'):
        matrix.worker_rows(dict(job, owners=spec['input_owners']))


def _worker_receipt(folder, job, products):
    positions = [job['input_owners'].index(owner) for owner in job['owners']]
    misses = job['row_misses']
    result = dict(graph_calls=10, checked_calls=10, checked_rows=320, checked_queries=1280,
                  correctness='PASS', misses_per_call=[misses] * 10,
                  graph_row_to_fixture_row=positions, graph_row_owners=job['owners'],
                  phase_diagnostic_calls=10, counter_clock_mhz=100.0)
    rows = [dict(misses=count, visible=[length - 3, length - 2, length - 1, length], round=i//4 + 1,
                 score_skipped=length <= 2048, score_ready_ticks=400 + i, first_post_start_ticks=500 + i,
                 last_post_done_ticks=550 + i) for i, (count, length) in enumerate(zip(misses, job['row_lengths']))]
    by_owner = dict(zip(job['owners'], misses))
    invocation = dict(unit='ticks', origin='first_li_score_begin', origin_ticks=100, rows=rows, rounds=[{}] * 8,
                      LI_us=3.0, tail_us=2.0, reads_per_original_row=[by_owner[i] for i in job['input_owners']])
    if job['arm'] == 'clocks':
        name, library = 'fetch_clocks.json', products['diagnostic_library']
        markers = dict(origin='first_li_score_begin', origin_ticks=100, reads=sum(misses))
        for metric, ticks in (('first_get', 10), ('last_cq', 40), ('get_to_cq', 30)):
            markers[metric + '_ticks'] = ticks
            result[metric + '_us'] = invocation[metric + '_us'] = ticks / 100
            result[metric + '_samples_us'] = [ticks / 100] * 10
        invocation['fetch_clocks'] = markers
    else:
        name, library = 'fused_stages.json', products['fused_library']
        result.update(graph_event_us=[60.0], measured_replays=1, graph_mean_us=6.0, LI_mean_us=3.0,
                      tail_mean_us=2.0, LI_samples_us=[3.0] * 10, tail_samples_us=[2.0] * 10)
    runner.atomic_json(folder / name, dict(counter_clock_mhz=100.0, library=library,
                                          graph_row_to_fixture_row=positions, invocations=[invocation] * 10))
    return result


def test_replay_resumes_and_detects_session_and_stage_changes(archive, tmp_path, monkeypatch):
    (tmp_path / 'inputs').symlink_to(archive / 'inputs', target_is_directory=True)
    monkeypatch.setattr(runner.replay, 'RATES', (15,))
    for var in ('RAGGED_TEST_SHA', 'RAGGED_MAIN_SHA', 'RAGGED_DEVICE'):
        monkeypatch.setenv(var, '0')
    read = Path.read_text

    def read_file(path, *args, **kw):
        return 'test-boot' if str(path) == '/proc/sys/kernel/random/boot_id' else read(path, *args, **kw)
    monkeypatch.setattr(Path, 'read_text', read_file)
    monkeypatch.setattr(runner.replay, 'cpu_prefix', lambda: [])
    products = dict(fused_library='fused.so', diagnostic_library='markers.so')
    native = dict(li_v2_provider='provider.so', product_hashes={'diagnostic_library': 'test-hash'})
    monkeypatch.setattr(matrix, 'load_products', lambda *a: (products, native))
    completed = []
    interrupted = True

    def run(sdk, prefix, folder, root, job, libs):
        if interrupted and len(completed) == 2:
            raise RuntimeError('test interruption')
        completed.append((job['arm'], job['block'], job['policy']))
        return _worker_receipt(folder, job, libs)
    monkeypatch.setattr(runner.replay, 'run_new_arm', run)
    args = SimpleNamespace(root=tmp_path, kvaf_root=tmp_path, card=0)
    with pytest.raises(RuntimeError, match='test interruption'):
        runner.execute(args)
    summary = tmp_path / 'direction_summary.json'
    assert json.loads(summary.read_text())['status'] == 'interrupted'
    interrupted = False
    runner.execute(args)
    payload = json.loads(summary.read_text())
    assert payload['status'] == 'complete'
    assert len(set(completed)) == len(completed) == 16
    markers = json.loads((tmp_path / 'direction_fetch_clocks.json').read_text())['results']
    for records, n in ((payload['results'], 5), (markers, 3)):
        first, last = [[r['policy'] for r in records if r['block'] == block] for block in (1, 2)]
        assert len(set(first)) == n and first == last[::-1]
    assert (tmp_path / 'direction_summary.md').is_file()
    args.card = 2
    with pytest.raises(ValueError, match='Card, boot'):
        runner.execute(args)
    args.card = 0
    trace = Path(payload['results'][0]['stage_path'])
    trace.write_text(trace.read_text() + '\n')
    with pytest.raises(ValueError, match='trace digest'):
        runner.execute(args)
    assert len(completed) == 16
