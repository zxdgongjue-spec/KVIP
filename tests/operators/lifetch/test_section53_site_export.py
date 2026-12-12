# SPDX-License-Identifier: Apache-2.0
import gzip
import json
import pytest

import section53_site_export as export
from reporting import atomic_json


@pytest.mark.parametrize('site', ['B12', 'B20'])
def test_sites_partition_by_global_ordinal(site):
    before, after = export.assigned_fixtures('B16'), export.assigned_fixtures(site)
    assert [i for i, _ in before] == list(range(42))
    assert [i for i, _ in after] == list(range(42, 99))
    assert [k for _, k in before + after] == export.inputs.fixtures('s53-full')
    assert export.clocks.FIXTURES.issubset({k for _, k in before})


def _archive(directory, index, boot=None):
    key = export.inputs.fixtures('s53-full')[index]
    bs, seed, mix = key
    case = f'bs{bs}-seed{seed}-{mix}'
    boot = boot or (export.B16_BOOT if index < 42 else 'b12-boot')
    root = directory / f'section53-q4-ten-{export.MEASUREMENT}-npu4-{boot}'
    base = dict(experiment='section53', test_sha=export.MEASUREMENT, main_sha=export.MAIN, physical_npu=4,
                device=0, host='host', boot_id=boot, geometry=export.matrix.GEOMETRY, hbm_min_free_gib=85,
                cpu_binding=[], products_provider='provider', product_hashes={'li_v2_provider':'hash'})
    session = dict(base, native={'products': {'fused_library': 'production'}})
    atomic_json(root / 'section53_session.json', session)
    specs = export.prepare(key)
    for block, position, arm, policy, aliases in export.matrix.schedule(specs, index, export.inputs.POLICIES):
        folder = root / case / f'block{block}' / f'{arm}-{policy}'
        path = folder / 'verified.json'
        spec = specs['serial' if arm == 'serial' else policy]
        gets = sum(spec['row_misses'])
        data = dict(base, **spec, block=block, position=position, case=case, arm=arm, rate='per-owner',
                    policy=policy, microbatch_policy=policy, source_receipt=str(path), alias_of=None,
                    graph_calls=10, measured_replays=1, graph_mean_us=20, graph_event_us=[200],
                    LI_mean_us=7.5, tail_mean_us=12, actual_miss_pct=100*gets/spec['union_per_call'],
                    actual_gets_per_call=gets, checked_calls=10, checked_rows=bs*10, checked_queries=bs*40,
                    correctness='PASS', misses_per_call=[spec['row_misses']]*10,
                    hbm_free_before=91*2**30, hbm_free_after=90*2**30)
        if arm == 'serial':
            data.update(serial_li_version='QuantLightningIndexerV2', li_v2_launches=10, serial_get_workers=2,
                        li_v2_provider='provider', li_v2_provider_sha256='hash')
        else:
            stage = folder / 'fused_stages.json'
            atomic_json(stage, {})
            data.update(graph_row_owners=spec['owners'],
                        graph_row_to_fixture_row=[spec['input_owners'].index(o) for o in spec['owners']],
                        stage_sha256=export._digest(stage), stage_path=str(stage),
                        mean_active_score_ready_us=4, mean_active_plan_done_us=7)
        atomic_json(path, data)
    return root, key


def test_three_sites_skip_partial_b20_fixture_and_retain_global_indices(tmp_path):
    parts = [export.assigned_fixtures(s, three_sites=True) for s in ('B16', 'B20', 'B24')]
    assert [len(part) for part in parts] == [42, 3, 54]
    assert [pair for part in parts for pair in part] == list(enumerate(export.inputs.fixtures('s53-full')))
    assert parts[-1][0] == (45, (16, 11, 'long_high'))
    for index, key in parts[1]:
        root, actual = _archive(tmp_path, index, export.B20_BOOT)
        assert actual == key
    # Failed B20 graph in the next fixture cannot enter the portable report.
    atomic_json(root / 'bs16-seed11-long_high/block1/fused-arrival/verified.json', {})
    dest = tmp_path / 'B20.json.gz'
    export.export_part(root, 'B20', dest, three_sites=True)
    doc = json.loads(gzip.decompress(dest.read_bytes()))
    assert len(doc['records']) == 3 * 22
    assert {r['mix'] for r in doc['records']} == {'shuffled', 'uniform', 'short_high'}
    with pytest.raises(ValueError, match='session'):
        export.export_part(root, 'B24', dest, three_sites=True)


def test_b20_missing_session_recovers_only_from_all_original_receipts(tmp_path):
    for index in range(42, 45):
        root, _ = _archive(tmp_path, index, export.B20_BOOT)
    manifest = root / 'section53_session.json'
    original = json.loads(manifest.read_text())
    original.pop('native')
    dest = tmp_path / 'B20.json.gz'
    manifest.unlink()
    export.export_part(root, 'B20', dest, three_sites=True)
    payload = dest.read_bytes()
    doc = json.loads(gzip.decompress(payload))
    assert doc['session_source'] == 'verified_receipts' and doc['session'] == original
    assert len(doc['records']) == 66 and len({r['source_receipt'] for r in doc['records']}) == 56
    assert not manifest.exists()
    with pytest.raises(FileNotFoundError, match='section53_session.json'):
        export.export_part(root, 'B20', dest)
    path = root / 'bs16-seed11-short_high/block2/fused-native/verified.json'
    item = json.loads(path.read_text())
    for delta in (dict(device=1), dict(cpu_binding=['taskset']), dict(product_hashes={'li_v2_provider': 'other'}),
                  dict(hbm_free_before=84*2**30), dict(stage_sha256='tampered')):
        atomic_json(path, dict(item, **delta))
        with pytest.raises(ValueError):
            export.export_part(root, 'B20', dest, three_sites=True)
    path.unlink()
    with pytest.raises(FileNotFoundError, match='verified.json'):
        export.export_part(root, 'B20', dest, three_sites=True)
    assert dest.read_bytes() == payload and not manifest.exists()


def test_b20_never_overrides_bad_manifest_or_missing_identity(tmp_path):
    root, _ = _archive(tmp_path, 42, export.B20_BOOT)
    manifest = root / 'section53_session.json'
    dest = tmp_path / 'B20.json.gz'
    manifest.write_text('{')
    with pytest.raises(json.JSONDecodeError):
        export.export_part(root, 'B20', dest, three_sites=True)
    manifest.unlink()
    path = root / 'bs12-seed47-shuffled/block1/serial-native/verified.json'
    item = json.loads(path.read_text())
    item.pop('cpu_binding')
    atomic_json(path, item)
    with pytest.raises(ValueError, match='Incomplete B20'):
        export.export_part(root, 'B20', dest, three_sites=True)
    path.unlink()
    with pytest.raises(FileNotFoundError, match='B20 NPU4.*verified.json'):
        export.export_part(root, 'B20', dest, three_sites=True)
    assert not dest.exists()


def test_fast_export_skips_pruned_arms_and_keeps_full_control(tmp_path, monkeypatch):
    jobs = export.assigned_fixtures('B24', three_sites=True)[:2]
    monkeypatch.setattr(export, 'assigned_fixtures', lambda site, **kw: jobs)
    for index, key in jobs:
        root, _ = _archive(tmp_path, index, 'boot24')
    dest = tmp_path / 'B24-fast.json.gz'
    for path in root.glob('bs16-seed11-long_high/block*/fused-long/verified.json'):
        path.unlink()
    export.export_part(root, 'B24', dest, three_sites=True, fast=True)
    doc = json.loads(gzip.decompress(dest.read_bytes()))
    assert doc['plan'] == 'fast'
    assert len(doc['records']) == 14 + 22
    assert all(r['mix'] == 'shuffled' for r in doc['records'] if r['policy'] == 'long')
    (root / 'bs16-seed11-shuffled/block2/fused-long/verified.json').unlink()
    with pytest.raises(FileNotFoundError):
        export.export_part(root, 'B24', dest, three_sites=True, fast=True)
    with pytest.raises(ValueError, match='only available for B24'):
        export.export_part(root, 'B20', dest, three_sites=True, fast=True)


def test_portable_export_verifies_original_receipts_and_aliases(tmp_path, monkeypatch):
    root, key = _archive(tmp_path, 42)
    monkeypatch.setattr(export, 'assigned_fixtures', lambda site, **kw: [(42, key)])
    dest = tmp_path / 'outside' / 'B12.json.gz'
    assert export.export_part(root, 'b12', dest) == dest
    doc = json.loads(gzip.decompress(dest.read_bytes()))
    assert doc['site'] == 'B12' and doc['session']['physical_npu'] == 4
    assert doc['schema'] == 'section53-site-v1' and doc['clocks'] == {}
    assert len(doc['records']) == 22
    for alias in (r for r in doc['records'] if r['alias_of']):
        original = next(r for r in doc['records'] if not r['alias_of'] and r['source_receipt']==alias['source_receipt'])
        assert alias == dict(original, policy=alias['policy'], alias_of=original['policy'])
    previous = dest.read_bytes()
    path = next(root.glob('*/block2/serial-native/verified.json'))
    raw = json.loads(path.read_text())
    for change in (dict(physical_npu=7), dict(boot_id=export.B16_BOOT), dict(graph_calls=1),
                   dict(serial_li_version='v1'), dict(hbm_free_after=82*2**30)):
        atomic_json(path, dict(raw, **change))
        with pytest.raises(ValueError):
            export.export_part(root, 'b12', dest)
        assert dest.read_bytes() == previous
    path.unlink()
    with pytest.raises(FileNotFoundError):
        export.export_part(root, 'b12', dest)
    assert dest.read_bytes() == previous


def test_refuse_other_boot_and_changed_trace(tmp_path, monkeypatch):
    root, key = _archive(tmp_path, 41)
    monkeypatch.setattr(export, 'assigned_fixtures', lambda site, **kw: [(41, key)])
    dest = tmp_path / 'part.gz'
    with pytest.raises(ValueError, match='session'):
        export.export_part(root, 'b12', dest)
    stage = next(root.glob('*/block1/fused-*/fused_stages.json'))
    stage.write_text(stage.read_text() + ' ')
    with pytest.raises(ValueError, match='stage trace'):
        export.export_part(root, 'B16', dest)
    assert not dest.exists()


def test_required_clock_summary_with_original_receipt(tmp_path, monkeypatch):
    key = (12, 0, 'figure')
    root, _ = _archive(tmp_path, 0)
    session = json.loads((root/'section53_session.json').read_text())
    session['product_hashes']['diagnostic_library'] = 'clock-hash'
    session['native']['products']['diagnostic_library'] = 'clock-lib'
    case, specs = 'bs12-seed0-figure', export.prepare(key)
    blocks = {'1': {}, '2': {}}
    for b, slots in blocks.items():
        representatives = {}
        for label in export.clocks.POLICIES:
            positions = tuple(specs[label]['owners'])
            source_policy, position = representatives.setdefault(positions, (label, len(representatives)+1))
            folder = root / case / 'clocks' / f'block{b}' / source_policy
            path, trace = folder / 'verified.json', folder / 'fetch_clocks.json'
            values = dict(position=position, source_receipt=str(path), raw_trace=str(trace),
                          first_get_us=15, last_cq_us=25, get_to_cq_us=10, trace_sha256='clock')
            slots[label] = dict(values, source_policy=source_policy)
            atomic_json(path, values)
    monkeypatch.setattr(export.microbatch_clocks, '_check', lambda item, ident, trace: None)
    name = case + '_section53_fetch_clocks.json'
    data = dict(case=case, fixture_key=specs['serial']['fixture_key'], physical_npu=4,
                geometry=session['geometry'], diagnostic_library_sha256='clock-hash', unit='us',
                origin=export.microbatch_clocks.ORIGIN, blocks=blocks)
    atomic_json(root/name, data)
    assert export._clock(root, session, specs, case, key) == (name, data)
    blocks['1']['arrival']['last_cq_us'] += 5
    atomic_json(root/name, data)
    with pytest.raises(ValueError, match='Original clock values'):
        export._clock(root, session, specs, case, key)
