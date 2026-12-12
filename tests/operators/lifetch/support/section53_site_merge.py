# SPDX-License-Identifier: Apache-2.0
"""Merge the B16 prefix and its continuations offline, pairing within each NPU."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from microbatch_matrix import GEOMETRY
from reporting import atomic_json
from section53_clocks import FIXTURES as CLOCK_FIXTURES
from section53_inputs import POLICIES, order, scheduling_hints
from section53_plan import kept_policies, planned_schedule
from section53_report import publish, SERIAL

from section53_site_export import (assigned_fixtures, B16_BOOT, B20_BOOT, MAIN, MEASUREMENT,
                                   REMAINING_SITES, THREE_SITE_RANGES)


def _key(row):
    return (row['bs'], row['seed'], row['mix'])


def _case(key):
    bs, seed, mix = key
    return f'bs{bs}-seed{seed}-{mix}'


def _validate(part, jobs, ordinal, *, fast=False):
    site = part['site']
    session = part['session']
    source = Path(part['source_root'])
    boot = session['boot_id']
    if (part['schema'] != 'section53-site-v1' or session['experiment'] != 'section53'
            or session['test_sha'] != MEASUREMENT or session['main_sha'] != MAIN
            or session['geometry'] != GEOMETRY or session['physical_npu'] != 4
            or session['hbm_min_free_gib'] != 85 or not session['product_hashes'].get('li_v2_provider')
            or not source.is_absolute() or source.name != f'section53-q4-ten-{MEASUREMENT}-npu4-{boot}'
            or (site == 'B16') != (boot == B16_BOOT)):
        raise ValueError(f'{site} session, measurement or NPU identity mismatch')
    if [_key(row) for row in part['planned_fixtures']] != jobs:
        raise ValueError(f'{site} expected its original fixture range in sequence')

    cases = defaultdict(dict)
    for row in part['records']:
        key = _key(row)
        block, arm, policy = row['block'], row['arm'], row['policy']
        cell = (block, arm, policy)
        if key not in ordinal or cell in cases[key]:
            raise ValueError(f'{site} unexpected or duplicate row {key} {cell}')
        receipt = source / _case(key) / f'block{block}' / f'{arm}-{row.get("alias_of") or policy}' / 'verified.json'
        if row['source_receipt'] != str(receipt) or (arm == 'fused' and
                row['stage_path'] != str(receipt.with_name('fused_stages.json'))):
            raise ValueError(f'{site} row points outside its local paired measurement {key} {cell}')
        event = row['graph_event_us']
        if (row['graph_calls'] != 10 or not isinstance(event, list) or len(event) != 1
                or not math.isclose(event[0] / 10, row['graph_mean_us'], rel_tol=1e-5)):
            raise ValueError(f'{site} row lacks a ten-call graph measurement {key} {cell}')
        cases[key][cell] = row

    if set(cases) != set(jobs):
        raise ValueError(f'{site} received fixtures outside or missing from its own range')
    for key, cells in cases.items():
        policies = kept_policies(key) if fast else POLICIES
        expected = {(b, 'fused', p) for b in (1, 2) for p in policies}
        expected.update((b, *SERIAL) for b in (1, 2))
        if set(cells) != expected:
            raise ValueError(f'{site} incomplete local pair for {key}')
        if fast:
            # Rotation precedes filtering. Reconstruct the omitted arms to recover their positions.
            hints = scheduling_hints(*key)
            specs = {p: dict(owners=[r['owner'] for r in order(hints, p)]) for p in POLICIES}
        else:
            specs = {p: cells[1, 'fused', p] for p in POLICIES}
        for block, pos, arm, policy, aliases in planned_schedule(specs, ordinal[key] - 1, key, fast=fast):
            for label in [policy, *aliases]:
                row = cells[block, arm, label]
                if fast and row['owners'] != specs['arrival' if arm == 'serial' else label]['owners']:
                    raise ValueError(f'{site} owner order differs for {key} block {block} {label}')
                if (row['position'] != pos or row['alias_of'] != (policy if label != policy else None)):
                    raise ValueError(f'{site} physical arm order differs for {key} block {block} {label}')

    required = {_case(key) + '_section53_fetch_clocks.json': key for key in set(jobs) & CLOCK_FIXTURES}
    if set(part['clocks']) != set(required):
        raise ValueError(f'{site} expected exactly its scheduled clock files')
    for name, key in required.items():
        doc = part['clocks'][name]
        if (doc['case'] != _case(key) or doc['fixture_key'] != cases[key][(1,) + SERIAL]['fixture_key']
                or doc['unit'] != 'us' or doc['physical_npu'] != 4 or doc['geometry'] != GEOMETRY
                or set(doc['blocks']) != {'1', '2'}
                or doc['diagnostic_library_sha256'] != session['product_hashes']['diagnostic_library']):
            raise ValueError(f'{site} foreign or incomplete diagnostic clocks {name}')


def _primary(comparisons, assigned):
    """Every fixture contributes its locally paired percentage with equal weight."""
    cells = defaultdict(list)
    combined = '+'.join(assigned)
    counts = {site: len(jobs) for site, jobs in assigned.items()}
    counts[combined] = sum(counts.values())
    for row in comparisons:
        if tuple(row['reference']) == SERIAL:
            cells[row['candidate'][1], row['site']].append(row)
            cells[row['candidate'][1], combined].append(row)
    summary = []
    for policy in POLICIES:
        for group in (combined, *assigned):
            items = cells[policy, group]
            if not items:
                continue
            averages = [mean(values) for values in zip(*(i['mean_delta_us'] for i in items))]
            summary.append(dict(policy=policy, sites=group, fixtures=len(items), mean_delta_us=averages,
                                total_fixtures=counts[group], coverage_pct=100 * len(items) / counts[group],
                                mean_graph_gain_pct=mean(i['graph_gain_pct'] for i in items)))
    return summary


def merge_parts(first, second, destination, *, third=None, b20_check_log=False):
    """Publish same-card pairs, retaining the original global fixture order."""
    parts = {}
    filenames = (first, second) if third is None else (first, second, third)
    if b20_check_log and third is None:
        raise ValueError('B20 CHECK log recovery requires both B16 and B24 exports')
    for i, filename in enumerate(filenames):
        data = Path(filename).read_bytes()
        if b20_check_log and i == 1:
            from section53_b20_log import read_b20_log
            part = read_b20_log(data)
        else:
            part = json.loads(gzip.decompress(data))
        parts[part['site']] = (part, hashlib.sha256(data).hexdigest())
    if third is None:
        peers = set(parts).intersection(REMAINING_SITES)
        if 'B16' not in parts or len(peers) != 1:
            raise ValueError('Expected one B16 export and one continuation from B20 or B12')
        sites = ('B16', *peers)
    else:
        sites = tuple(THREE_SITE_RANGES)
        if set(parts) != set(sites):
            raise ValueError('Expected exactly one export each from B16, B20 and B24')
        if (parts['B20'][0]['session']['boot_id'] != B20_BOOT
                or parts['B24'][0]['session']['boot_id'] in (B16_BOOT, B20_BOOT)):
            raise ValueError('B20 or B24 archive boot mismatch')
    fast = third is not None and parts['B24'][0].get('plan') == 'fast'
    assigned = {site: [key for _, key in assigned_fixtures(site, three_sites=third is not None)]
                for site in sites}
    jobs = [key for site in sites for key in assigned[site]]
    ordinal = {key: idx for idx, key in enumerate(jobs, 1)}
    site_info, clocks, records, source_map = {}, {}, [], {}
    for site in assigned:
        part, digest = parts[site]
        fast_site = fast and site == 'B24'
        if part.get('plan', 'full') != ('fast' if fast_site else 'full'):
            raise ValueError(f'Unexpected measurement plan for {site}')
        # read_b20_log has already matched every line to the complete physical
        # schedule. Ordinary bundles always require original event receipts.
        if not (b20_check_log and site == 'B20'):
            _validate(part, assigned[site], ordinal, fast=fast_site)
        session = part['session']
        site_info[site] = dict(source_root=part['source_root'], session=session, export_sha256=digest)
        if 'session_source' in part:
            site_info[site]['session_source'] = part['session_source']
        for key in assigned[site]:
            source_map[key] = dict(site=site, physical_npu=4, fixture_ordinal=ordinal[key])
        for name, doc in part['clocks'].items():
            clocks[name] = dict(doc, site=site, boot_id=session['boot_id'])
        records.extend(part['records'])

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as staging:
        staging = Path(staging)
        for name, doc in clocks.items():
            atomic_json(staging / name, doc)
        json_path, md_path = publish(staging, records, 's53-full', 'complete', jobs, fast=fast)
        report = json.loads(json_path.read_bytes())
        for field in ('planned_fixtures', 'records', 'comparisons'):
            for row in report[field]:
                row.update(source_map[_key(row)])
        summary = _primary(report['comparisons'], assigned)
        report.update(site_sessions=site_info, paired_serial_summary=summary)
        atomic_json(json_path, report)
        sources = '，'.join(f'第 {ordinal[keys[0]]}～{ordinal[keys[-1]]} 组来自 {site} NPU4'
                           for site, keys in assigned.items())
        lines = ['## 同卡强串行对照', '', sources + '。',
                 '每组的融合与 LI-v2 强串行取自同一台服务器、同一物理卡的两个反序区块。', '',
                 '先计算每组相对本卡强串行的时延降幅，再对组等权平均。正数表示融合节省时间。', '']
        if fast:
            lines.extend(['B24 在每个 BS 选取 seed=11 的 shuffled 输入测全策略，其余输入测六种核心行序。'
                          '各行均值只包含该策略完成同卡配对的组。比较覆盖范围不同的策略时，请使用下方共同输入的配对差。', ''])
        lines.extend(['| 融合行序 | 取数范围 | 配对组数 / 总组数 | 覆盖率 | 整图节省 µs | LI 节省 µs | 尾部节省 µs | 整图降幅 % |',
                      '|---|---|---:|---:|---:|---:|---:|---:|'])
        for row in summary:
            graph, li, tail = row['mean_delta_us']
            lines.append(f'| {row["policy"]} | {row["sites"]} | {row["fixtures"]}/{row["total_fixtures"]} | '
                         f'{row["coverage_pct"]:.2f}% | {graph:+.2f} | '
                         f'{li:+.2f} | {tail:+.2f} | {row["mean_graph_gain_pct"]:+.2f} |')
        intro, details = md_path.read_text().split('\n', 1)
        md_path.write_text('\n'.join([intro, '', *lines, '', details]))
        for path in [*(staging / name for name in clocks), json_path, md_path]:
            path.replace(destination / path.name)
    return destination / json_path.name, destination / md_path.name


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    parser.add_argument('third', type=Path, nargs='?')
    parser.add_argument('destination', type=Path)
    parser.add_argument('--b20-check-log', action='store_true',
                        help='Read original B20 console output as the second input instead of an archive')
    args = parser.parse_args()
    result, report = merge_parts(args.first, args.second, args.destination, third=args.third,
                                 b20_check_log=args.b20_check_log)
    print(f'RESULTS={result.resolve()}\nREPORT={report.resolve()}')
