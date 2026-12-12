# SPDX-License-Identifier: Apache-2.0
"""Regression tests for complete site-local pairs and equal-fixture weighting."""
import gzip
import json
from pathlib import Path

import pytest

import section53_site_merge as merge
from section53_matrix import prepare
from section53_report import ARMS, compact
from test_section53_report import record


def _write(path, value):
    path.write_bytes(gzip.compress(json.dumps(value).encode()))
    return path


@pytest.fixture
def parts(tmp_path, monkeypatch, request):
    peer = getattr(request, 'param', 'B20')
    keys = [(4, 11, 'uniform05'), (4, 29, 'shuffled')]
    sites = [('B16', merge.B16_BOOT), (peer, f'boot-{peer}')]
    if peer == 'B24':
        keys.append((4, 47, 'uniform'))
        sites.insert(1, ('B20', merge.B20_BOOT))

    def assignments(site, *, three_sites=False):
        assert three_sites == (peer == 'B24')
        return [(i, keys[i]) for i, (name, _) in enumerate(sites) if name == site]

    monkeypatch.setattr(merge, 'assigned_fixtures', assignments)
    monkeypatch.setattr(merge, 'CLOCK_FIXTURES', {keys[0]})
    output = []
    for i, (bs, seed, mix) in enumerate(keys):
        site, boot = sites[i]
        case = f'bs{bs}-seed{seed}-{mix}'
        root = Path('/server/archive') / f'section53-q4-ten-{merge.MEASUREMENT}-npu4-{boot}'
        diagnostic = 'a' * 64 if i == 0 else 'b' * 64
        session = dict(experiment='section53', test_sha=merge.MEASUREMENT, main_sha=merge.MAIN, physical_npu=4,
                       boot_id=boot, geometry=merge.GEOMETRY, hbm_min_free_gib=85,
                       product_hashes=dict(li_v2_provider=diagnostic, diagnostic_library=diagnostic))
        rows = []
        for block in (1, 2):
            for arm, policy in ARMS:
                # Two physically measured arms. All fusion policies have the same row order.
                is_serial = arm == 'serial'
                alias = None if is_serial or policy == 'arrival' else 'arrival'
                us = (100, 50, 200)[i] if is_serial else (50, 45, 150)[i]
                position = 1 if (is_serial == ((block + i) % 2 == 1)) else 2
                row = record(block, arm, policy, us, alias)
                receipt = root / case / f'block{block}' / f'{arm}-{alias or policy}' / 'verified.json'
                row.update(seed=seed, mix=mix, position=position, graph_event_us=[us * 10], source_receipt=str(receipt))
                if not is_serial:
                    row['stage_path'] = str(receipt.with_name('fused_stages.json'))
                rows.append(compact(row))
        clocks = {}
        if i == 0:
            clocks[case + '_section53_fetch_clocks.json'] = dict(case=case, fixture_key='fx', unit='us',
                physical_npu=4, geometry=merge.GEOMETRY, diagnostic_library_sha256=diagnostic,
                blocks={'1': {}, '2': {}})
        output.append(_write(tmp_path / f'{site}.gz', dict(schema='section53-site-v1', site=site,
            session=session, source_root=str(root), planned_fixtures=[dict(bs=bs, seed=seed, mix=mix)],
            records=rows, clocks=clocks)))
    return output


@pytest.mark.parametrize('parts', ['B20', 'B12'], indirect=True)
def test_merge_uses_local_ratios_and_preserves_clocks(parts, tmp_path):
    peer = parts[1].stem
    result, report = merge.merge_parts(parts[1], parts[0], tmp_path / 'out')
    data = json.loads(result.read_text())
    assert data['complete_inputs'] == 2 and len(data['records']) == 4 * len(ARMS)
    assert [r['site'] for r in data['planned_fixtures']] == ['B16', peer]
    for row in data['comparisons']:
        assert row['physical_npu'] == 4 and row['site'] == ['B16', peer][row['fixture_ordinal'] - 1]
    first = data['paired_serial_summary'][0]
    assert first['mean_graph_gain_pct'] == 30 and first['mean_delta_us'][0] == 27.5
    assert json.loads((report.parent / data['fetch_clock_files'][0]).read_text())['site'] == 'B16'
    assert '同卡强串行对照' in report.read_text()
    assert set(data['site_sessions']) == {peer, 'B16'}
    assert first['sites'] == f'B16+{peer}' and f'来自 {peer} NPU4' in report.read_text()


@pytest.mark.parametrize('parts', ['B24'], indirect=True)
def test_merge_three_sites_keeps_complete_pairs_in_original_order(parts, tmp_path):
    result, report = merge.merge_parts(parts[2], parts[0], tmp_path / 'out', third=parts[1])
    data = json.loads(result.read_text())
    assert [r['site'] for r in data['planned_fixtures']] == ['B16', 'B20', 'B24']
    assert data['complete_inputs'] == 3
    assert data['paired_serial_summary'][0]['mean_graph_gain_pct'] == pytest.approx((50 + 10 + 25) / 3)
    assert [s['sites'] for s in data['paired_serial_summary'][:4]] == ['B16+B20+B24', 'B16', 'B20', 'B24']
    assert '第 3～3 组来自 B24 NPU4' in report.read_text()


@pytest.mark.parametrize('parts', ['B24'], indirect=True)
def test_fast_b24_uses_only_measured_pairs_and_keeps_core_checks(parts, tmp_path, monkeypatch):
    # One core-only B24 fixture and one fully sampled B24 fixture.
    assigned = merge.assigned_fixtures
    extra = [(2, (16, 11, 'long_high')), (3, (16, 11, 'shuffled'))]

    def jobs(site, *, three_sites):
        return extra if site == 'B24' else assigned(site, three_sites=three_sites)

    monkeypatch.setattr(merge, 'assigned_fixtures', jobs)
    data = json.loads(gzip.decompress(parts[2].read_bytes()))
    data.update(plan='fast', planned_fixtures=[], records=[])
    for i, key in extra:
        specs = prepare(key)
        data['planned_fixtures'].append(dict(zip(('bs', 'seed', 'mix'), key)))
        for b, position, arm, policy, aliases in merge.planned_schedule(specs, i, key, fast=True):
            spec = specs['serial' if arm == 'serial' else policy]
            folder = Path(data['source_root']) / merge._case(key) / f'block{b}' / f'{arm}-{policy}'
            us = 200 if arm == 'serial' else 150
            gets = sum(spec['row_misses'])
            row = dict(record(b, arm, policy, us), **spec, position=position, graph_event_us=[10 * us],
                       source_receipt=str(folder / 'verified.json'), stage_path=str(folder / 'fused_stages.json'),
                       actual_gets_per_call=gets, actual_miss_pct=100 * gets / spec['union_per_call'])
            data['records'].append(compact(row))
            for alias in aliases:
                data['records'].append(compact(dict(row, alias_of=policy, policy=alias)))
    _write(parts[2], data)
    result, report = merge.merge_parts(parts[0], parts[1], tmp_path / 'out', third=parts[2])
    rows = json.loads(result.read_text())['paired_serial_summary']
    totals = {r['policy']: r for r in rows if r['sites'] == 'B16+B20+B24'}
    assert totals['joint']['fixtures'] == 4 and totals['long']['fixtures'] == 3
    assert totals['long']['mean_graph_gain_pct'] == pytest.approx((50 + 10 + 25) / 3)
    assert '| long | B24 | 1/2 | 50.00% |' in report.read_text()
    row = next(r for r in data['records'] if r['policy'] == 'joint')
    row['position'] += 1
    _write(parts[2], data)
    with pytest.raises(ValueError, match='physical arm order'):
        merge.merge_parts(parts[0], parts[1], tmp_path / 'bad', third=parts[2])
    data['records'].remove(row)
    _write(parts[2], data)
    with pytest.raises(ValueError, match='incomplete local pair'):
        merge.merge_parts(parts[0], parts[1], tmp_path / 'bad', third=parts[2])


@pytest.mark.parametrize('parts', ['B24'], indirect=True)
@pytest.mark.parametrize(('bad', 'expected'), [
    ('missing_fixture', 'original fixture range'), ('foreign_boot', 'boot mismatch'),
    ('foreign_receipt', 'local paired measurement'), ('duplicate', 'one export each'),
    ('wrong_plan_site', 'Unexpected measurement plan'),
])
def test_three_sites_rejects_gaps_and_foreign_data(parts, tmp_path, bad, expected):
    idx = 1 if bad == 'wrong_plan_site' else 2
    data = json.loads(gzip.decompress(parts[idx].read_bytes()))
    if bad == 'missing_fixture':
        data['planned_fixtures'].clear()
    elif bad == 'foreign_boot':
        data['session']['boot_id'] = merge.B20_BOOT
    elif bad == 'foreign_receipt':
        data['records'][0]['source_receipt'] = json.loads(gzip.decompress(parts[1].read_bytes()))['records'][0]['source_receipt']
    elif bad == 'wrong_plan_site':
        data['plan'] = 'fast'
    else:
        parts[2] = parts[1]
    if bad != 'duplicate':
        _write(parts[idx], data)
    with pytest.raises(ValueError, match=expected):
        merge.merge_parts(parts[0], parts[1], tmp_path / 'out', third=parts[2])
    assert not (tmp_path / 'out/s53-full_summary.md').exists()


@pytest.mark.parametrize(('bad', 'expected'), [
    ('missing', 'incomplete local pair'), ('mix_sites', 'local paired measurement'),
    ('bad_event', 'ten-call graph'), ('bad_order', 'order differs'), ('missing_clock', 'clock files'),
    ('foreign_card', 'NPU identity'), ('duplicate', 'one B16 export'),
])
def test_reject_unpaired_or_foreign_exports(parts, tmp_path, bad, expected):
    idx = 0 if bad == 'missing_clock' else 1
    data = json.loads(gzip.decompress(parts[idx].read_bytes()))
    if bad == 'missing':
        data['records'].pop()
    elif bad == 'mix_sites':
        data['records'][0]['source_receipt'] = json.loads(gzip.decompress(parts[0].read_bytes()))['records'][0]['source_receipt']
    elif bad == 'bad_event':
        data['records'][0]['graph_event_us'] *= 10
    elif bad == 'bad_order':
        data['records'][0]['position'] += 1
    elif bad == 'missing_clock':
        data['clocks'].clear()
    elif bad == 'foreign_card':
        data['session']['physical_npu'] = 7
    else:
        parts[1] = parts[0]
    if bad != 'duplicate':
        _write(parts[idx], data)
    with pytest.raises(ValueError, match=expected):
        merge.merge_parts(*parts, tmp_path / 'out')
    assert not (tmp_path / 'out/s53-full_summary.md').exists()
