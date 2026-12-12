# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

import microbatch_matrix as matrix
import ragged_hbm
import section53_clocks
import section53_matrix as study


@pytest.mark.parametrize('fail_after', [False, True])
def test_bs20_retry_guarded_ten_call_arm_only(tmp_path, monkeypatch, fail_after):
    spec = study.prepare((20, 29, 'long_high'))['serial']
    session = dict(physical_npu=4, device=0, hbm_min_free_gib=85,
                   products_provider='serial-v2', product_hashes={'li_v2_provider': 'hash'})
    events = []
    attempts = []
    probes = iter([None, 91, None if fail_after else 90, 91, 90])

    def probe(args, **kwargs):
        free = next(probes)
        events.append(free)
        assert args[-2:] == ['4', '0']
        if free is None:
            raise subprocess.TimeoutExpired(args, 30)
        return subprocess.CompletedProcess(args, 0, f'RAGGED_HBM_BYTES 4 {free << 30} {92 << 30}', '')

    def worker(sdk, prefix, folder, fields):
        assert fields['block'] == 2 and fields['position'] == 5 and fields['arm'] == 'serial'
        assert not (folder / 'verified.json').exists() and not (folder / 'worker.json').exists()
        events.append('worker')
        attempts.append(100 + len(attempts))
        row = dict(correctness='PASS', graph_calls=10, measured_replays=1, checked_calls=10,
                   checked_rows=200, checked_queries=800, graph_event_us=[10*attempts[-1]],
                   graph_mean_us=attempts[-1], LI_mean_us=60, tail_mean_us=30,
                   misses_per_call=[fields['row_misses']]*10, serial_li_version='QuantLightningIndexerV2',
                   li_v2_launches=10, serial_get_workers=2, li_v2_provider='serial-v2', li_v2_provider_sha256='hash')
        matrix.atomic_json(folder/'worker.json', row)
        return 0

    monkeypatch.setenv('RAGGED_HBM_WAIT_S', '21600')
    monkeypatch.setenv('RAGGED_MIN_FREE_GIB', '85')
    monkeypatch.setattr(ragged_hbm.time, 'sleep', lambda _: None)
    monkeypatch.setattr(ragged_hbm.subprocess, 'run', probe)
    monkeypatch.setattr(matrix.replay, 'run_arm_process', worker)
    args = (tmp_path, None, [], session, {}, spec, 2, 5, 'serial', 'native')
    result = study.measure_checked(*args)
    assert result['graph_mean_us'] == (101 if fail_after else 100)
    assert study.measure_checked(*args) == result
    assert events == [None, 91, 'worker'] + ([None, 91, 'worker'] if fail_after else []) + [90]


def test_retry_only_probe_timeout_and_bound_postflight_replays(monkeypatch):
    errors = []

    def measure(*args):
        errors.append(error)
        raise error

    monkeypatch.setattr(matrix, 'measure', measure)
    for error, count in ((ragged_hbm.HBMProbeTimeout('after'), 3),
                         (subprocess.TimeoutExpired(['worker'], 30), 1),
                         (RuntimeError('NPU mapping changed'), 1), (ValueError('TopK mismatch'), 1)):
        errors.clear()
        with pytest.raises(type(error)):
            study.measure_checked(None, None, [], {}, {}, {'bs': 20}, 2, 5, 'serial', 'native')
        assert len(errors) == count


def test_same_inputs_worker_and_pilot_resume_into_full(tmp_path, monkeypatch):
    key = (12, 0, 'figure')
    monkeypatch.setattr(study.inputs, 'fixtures', lambda mode: [key])
    monkeypatch.setattr(matrix.replay, 'cpu_prefix', lambda: [])
    monkeypatch.setattr(section53_clocks, 'collect', lambda *args: None)
    products = {'fused_library': 'production'}
    native = dict(product_hashes={'li_v2_provider': 'hash'}, li_v2_provider='serial-v2')
    monkeypatch.setattr(matrix, 'load_products', lambda *args: (products, native))
    orig_read = Path.read_text
    monkeypatch.setattr(Path, 'read_text', lambda p, *a, **kw:
                        'boot' if str(p) == '/proc/sys/kernel/random/boot_id' else orig_read(p, *a, **kw))
    for var in ('RAGGED_TEST_SHA', 'RAGGED_MAIN_SHA', 'RAGGED_DEVICE', 'RAGGED_MIN_FREE_GIB'):
        monkeypatch.setenv(var, '0')
    runs = []

    def run(sdk, prefix, folder, root, ident, products):
        rows = matrix.worker_rows(ident)
        assert [r['owner'] for r in rows] == ident['input_owners']
        runs.append((ident['block'], ident['arm'], ident['policy']))
        r = dict(correctness='PASS', graph_calls=10, checked_calls=10, checked_rows=120, checked_queries=480,
                 measured_replays=1, graph_event_us=[1000], graph_mean_us=100, LI_mean_us=60,
                 tail_mean_us=30, misses_per_call=[ident['row_misses']]*10)
        if ident['arm'] == 'serial':
            return dict(r, serial_li_version='QuantLightningIndexerV2', li_v2_launches=10,
                        serial_get_workers=2, li_v2_provider='serial-v2', li_v2_provider_sha256='hash')
        perm = [ident['input_owners'].index(owner) for owner in ident['owners']]
        trace_rows = [dict(visible=[length]*4, misses=misses, score_ready_ticks=6000, last_post_done_ticks=6500)
                      for length, misses in zip(ident['row_lengths'], ident['row_misses'])]
        call = dict(rows=trace_rows, origin='first_li_score_begin', unit='ticks', origin_ticks=1000,
                    LI_us=60, tail_us=30)
        matrix.atomic_json(folder/'fused_stages.json', dict(library='production', counter_clock_mhz=100,
                         graph_row_to_fixture_row=perm, invocations=[call]*10))
        return dict(r, graph_row_to_fixture_row=perm, graph_row_owners=ident['owners'],
                    counter_clock_mhz=100, LI_samples_us=[60]*10, tail_samples_us=[30]*10)

    monkeypatch.setattr(matrix.replay, 'run_new_arm', run)
    args = SimpleNamespace(root=tmp_path, card=0, kvaf_root=tmp_path, mode='s53-pilot')
    study.execute(args)
    assert len(set(runs)) == len(runs)
    data = json.loads((tmp_path/'s53-pilot_results.json').read_text())
    assert data['complete_inputs'] == 1 and len(data['records']) == 2*(1+len(study.inputs.POLICIES))
    assert all(r['mean_active_score_ready_us'] == 50 and r['mean_active_plan_done_us'] == 55
               for r in data['records'] if r['arm'] == 'fused')
    runs.clear()
    args.mode = 's53-full'
    study.execute(args)
    assert runs == []
    # A new split controller uses the same primary arm identities and receipts.
    import section53_merge
    import section53_partition
    args.cards, args.controller_revision = '0,4', 'a'*40
    monkeypatch.setattr(section53_partition, 'partition', lambda *a: [(0, key)])
    monkeypatch.setattr(section53_merge, 'merge_if_ready', lambda *a: None)
    study.execute(args)
    assert runs == []
    shard = tmp_path / f'shard-{args.controller_revision}-cards-0,4-part1'
    assert (shard / 's53-full_results.json').is_file()
    path = next(tmp_path.glob('bs*/block1/fused-*/fused_stages.json'))
    path.write_text(path.read_text() + ' ')
    with pytest.raises(ValueError, match='timestamps changed'):
        study.execute(args)


def test_import_only_matching_serial_receipt(tmp_path):
    origin, root = tmp_path/'previous', tmp_path/'current'
    old = 'afeb4d302a615d6458c46c38dc9b70baf759e142'
    spec = study.prepare((12, 0, 'figure'))['serial']
    session = dict(test_sha='new', native={'products': {'fused_library': '/local/fused.so'}},
                   main_sha='main', physical_npu=4, device=0, boot_id='boot', hbm_min_free_gib=85,
                   product_hashes={'li_v2_provider': 'hash'}, products_provider='/lib/opapi.so')
    case = 'bs12-seed0-figure'
    rel = Path(case)/'block1/serial-native/verified.json'
    prior, dest = origin/rel, root/rel
    native = dict(session, test_sha=old)
    matrix.atomic_json(origin/'section53_session.json', native)
    base = {k: v for k, v in native.items() if k != 'native'}
    gets = sum(spec['row_misses'])
    row = dict(base, **spec, case=case, block=1, position=1, rate='per-owner', arm='serial',
               policy='native', microbatch_policy='native', source_receipt=str(prior), alias_of=None,
               correctness='PASS', graph_calls=10, checked_calls=10, checked_rows=120,
               checked_queries=480, misses_per_call=[spec['row_misses']]*10, measured_replays=1,
               graph_event_us=[1292.77], graph_mean_us=129.277, LI_mean_us=49.758, tail_mean_us=73.335,
               actual_gets_per_call=gets, actual_miss_pct=100*gets/spec['union_per_call'],
               serial_li_version='QuantLightningIndexerV2', li_v2_launches=10, serial_get_workers=2,
               li_v2_provider='/lib/opapi.so', li_v2_provider_sha256='hash',
               hbm_free_before=91*2**30, hbm_free_after=90*2**30)
    matrix.atomic_json(prior, row)
    for changed in [dict(session, physical_npu=7), dict(session, native={'products': {}})]:
        study.reuse_serial(origin, root, changed, spec, 1, 1)
        assert not dest.exists()
    study.reuse_serial(origin, root, session, spec, 1, 2)
    assert not dest.exists()
    for field, value in [('fixture_key', 'different'), ('graph_calls', 1), ('hbm_free_after', 83*2**30)]:
        matrix.atomic_json(prior, dict(row, **{field: value}))
        study.reuse_serial(origin, root, session, spec, 1, 1)
        assert not dest.exists()
    matrix.atomic_json(prior, row)
    study.reuse_serial(origin, root, session, spec, 1, 1)
    imported = json.loads(dest.read_text())
    assert imported['test_sha'] == 'new' and imported['measured_test_sha'] == old
    assert imported['archived_source_receipt'] == str(prior)
    assert imported['archived_source_sha256'] == study._digest(prior)
    assert imported['graph_event_us'] == row['graph_event_us']


def test_optional_hbm_floor(monkeypatch):
    monkeypatch.setenv('RAGGED_MIN_FREE_GIB', '85')
    monkeypatch.setenv('RAGGED_HBM_WAIT_S', '0')
    monkeypatch.setattr(ragged_hbm, '_probe', lambda *_: (22*ragged_hbm.GIB, 92*ragged_hbm.GIB))
    with pytest.raises(RuntimeError, match='required_GiB=85'):
        ragged_hbm.before_attempt(card=0, device=0, batch=32, arm='fused')


def test_discard_primary_if_hbm_dropped_during_graph(tmp_path, monkeypatch):
    ident = dict(physical_npu=0, device=0, bs=32, arm='fused', case='controlled', hbm_min_free_gib=85)
    monkeypatch.setattr(matrix.replay, 'before_attempt', lambda **kw: (91*ragged_hbm.GIB, 92*ragged_hbm.GIB))

    def run(*unused):
        matrix.atomic_json(tmp_path/'worker.json', dict(correctness='PASS'))
        return 0

    monkeypatch.setattr(matrix.replay, 'run_arm_process', run)
    monkeypatch.setattr(ragged_hbm, '_probe', lambda *_: (22*ragged_hbm.GIB, 92*ragged_hbm.GIB))
    with pytest.raises(RuntimeError, match='HBM outside measurement guard'):
        matrix.replay.run_new_arm(None, [], tmp_path, tmp_path, ident, {})
    assert not (tmp_path/'verified.json').exists()
