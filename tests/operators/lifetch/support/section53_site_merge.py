# SPDX-License-Identifier: Apache-2.0
"""Merge the B16 prefix and one continuation offline, pairing within each NPU."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from microbatch_matrix import GEOMETRY, schedule
from reporting import atomic_json
from section53_clocks import FIXTURES as CLOCK_FIXTURES
from section53_inputs import POLICIES
from section53_report import ARMS, publish, SERIAL

from section53_site_export import assigned_fixtures, B16_BOOT, MAIN, MEASUREMENT, REMAINING_SITES


def _key(row):
    return (row['bs'], row['seed'], row['mix'])


def _case(key):
    bs, seed, mix = key
    return f'bs{bs}-seed{seed}-{mix}'


def _validate(part, jobs, ordinal):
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

    expected = {(b, arm, policy) for b in (1, 2) for arm, policy in ARMS}
    if set(cases) != set(jobs):
        raise ValueError(f'{site} received fixtures outside or missing from its own range')
    for key, cells in cases.items():
        if set(cells) != expected:
            raise ValueError(f'{site} incomplete local pair for {key}')
        specs = {p: cells[1, 'fused', p] for p in POLICIES}
        for block, pos, arm, policy, aliases in schedule(specs, ordinal[key] - 1, POLICIES):
            for label in [policy, *aliases]:
                row = cells[block, arm, label]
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


def _primary(comparisons, peer):
    """Every fixture contributes its locally paired percentage with equal weight."""
    cells = defaultdict(list)
    combined = f'B16+{peer}'
    for row in comparisons:
        if tuple(row['reference']) == SERIAL:
            cells[row['candidate'][1], row['site']].append(row)
            cells[row['candidate'][1], combined].append(row)
    summary = []
    for policy in POLICIES:
        for group in (combined, 'B16', peer):
            items = cells[policy, group]
            averages = [mean(values) for values in zip(*(i['mean_delta_us'] for i in items))]
            summary.append(dict(policy=policy, sites=group, fixtures=len(items), mean_delta_us=averages,
                                mean_graph_gain_pct=mean(i['graph_gain_pct'] for i in items)))
    return summary


def merge_parts(first, second, destination):
    """Publish two-site absolute timings, paired comparisons and clock diagnostics."""
    parts = {}
    for filename in (first, second):
        data = Path(filename).read_bytes()
        part = json.loads(gzip.decompress(data))
        parts[part['site']] = (part, hashlib.sha256(data).hexdigest())
    peers = set(parts).intersection(REMAINING_SITES)
    if 'B16' not in parts or len(peers) != 1:
        raise ValueError('Expected one B16 export and one continuation from B20 or B12')
    peer, = peers
    assigned = {site: [key for _, key in assigned_fixtures(site)] for site in ('B16', peer)}
    jobs = assigned['B16'] + assigned[peer]
    ordinal = {key: idx for idx, key in enumerate(jobs, 1)}
    b16_count = len(assigned['B16'])
    site_info, clocks, records, source_map = {}, {}, [], {}
    for site in assigned:
        part, digest = parts[site]
        _validate(part, assigned[site], ordinal)
        session = part['session']
        site_info[site] = dict(source_root=part['source_root'], session=session, export_sha256=digest)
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
        json_path, md_path = publish(staging, records, 's53-full', 'complete', jobs)
        report = json.loads(json_path.read_bytes())
        for field in ('planned_fixtures', 'records', 'comparisons'):
            for row in report[field]:
                row.update(source_map[_key(row)])
        summary = _primary(report['comparisons'], peer)
        report.update(site_sessions=site_info, paired_serial_summary=summary)
        atomic_json(json_path, report)
        lines = ['## 同卡强串行对照', '',
                 f'第 1～{b16_count} 组来自 B16 NPU4，第 {b16_count + 1}～{len(jobs)} 组来自 {peer} NPU4。'
                 '每组的融合与 LI-v2 强串行取自同一台服务器、同一物理卡的两个反序区块。', '',
                 '先计算每组相对本卡强串行的时延降幅，再对组等权平均。正数表示融合节省时间。', '',
                 '| 融合行序 | 取数范围 | 组数 | 整图节省 µs | LI 节省 µs | 尾部节省 µs | 整图降幅 % |',
                 '|---|---|---:|---:|---:|---:|---:|']
        for row in summary:
            graph, li, tail = row['mean_delta_us']
            lines.append(f'| {row["policy"]} | {row["sites"]} | {row["fixtures"]} | {graph:+.2f} | '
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
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    result, report = merge_parts(args.first, args.second, args.destination)
    print(f'RESULTS={result.resolve()}\nREPORT={report.resolve()}')
