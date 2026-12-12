# SPDX-License-Identifier: Apache-2.0
"""Read a site's original same-card receipts and export its share of the section 5.3 matrix."""
import argparse
import gzip
import json
from pathlib import Path
import tempfile

import microbatch_clocks
import microbatch_matrix as matrix
from native_li_v2 import _digest
import section53_clocks as clocks
import section53_inputs as inputs
from section53_matrix import prepare
from section53_plan import planned_schedule
from section53_report import compact

MEASUREMENT = 'ed43259d8b1ef4e87ab3099228d81bd3bb486232'
MAIN = '1ad360fc8460334e1f1ffc28825ac84d9060f848'
B16_BOOT = '0ce693e6-bfac-4220-8fc8-a6673eb79e73'
B20_BOOT = '1cacc53a-d06d-4da9-a298-4c817bcb29c5'
REMAINING_SITES = ('B20', 'B12')
THREE_SITE_RANGES = {'B16': (0, 42), 'B20': (42, 45), 'B24': (45, 99)}


def _read(path):
    return json.loads(path.read_text())


def _b20_receipt_session(root, first_key):
    """Seed the identity from one required receipt. _fixture_records verifies every arm against it."""
    bs, seed, mix = first_key
    source = root / f'bs{bs}-seed{seed}-{mix}' / 'block1/serial-native/verified.json'
    try:
        item = _read(source)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f'B20 NPU4 fixtures 43–45: missing section53_session.json and required receipt {source}. '
            'Check the original B20 archive mount and PEER_G2_WORK.'
        ) from exc
    fields = ('experiment', 'test_sha', 'main_sha', 'physical_npu', 'device', 'host', 'boot_id',
              'geometry', 'hbm_min_free_gib', 'products_provider', 'product_hashes', 'cpu_binding')
    if any(item.get(k) is None for k in fields):
        raise ValueError(f'Incomplete B20 session identity at {source}')
    # B20's original singleton mapping was ACL index 0 -> physical NPU4.
    if (item['device'] != 0 or not item['host'] or not item['products_provider']
            or not item['product_hashes'].get('li_v2_provider') or not isinstance(item['cpu_binding'], list)):
        raise ValueError(f'Invalid B20 session identity at {source}')
    return {k: item[k] for k in fields}


def _fixture_records(root, base, specs, ordinal_index, case, key, *, fast):
    records = []
    for block, position, arm, policy, aliases in planned_schedule(specs, ordinal_index, key, fast=fast):
        source = root / case / f'block{block}' / f'{arm}-{policy}' / 'verified.json'
        spec = specs['serial' if arm == 'serial' else policy]
        identity = dict(base, **spec, case=case, rate='per-owner', block=block, position=position,
                        arm=arm, policy=policy, microbatch_policy=policy, source_receipt=str(source),
                        alias_of=None)
        item = _read(source)
        matrix.check(item, identity)
        if min(item['hbm_free_before'], item['hbm_free_after']) < base['hbm_min_free_gib'] * 2**30:
            raise ValueError(f'HBM below the archived admission floor at {source}')
        if arm == 'fused':
            stage = source.with_name('fused_stages.json')
            if item['stage_path'] != str(stage) or item['stage_sha256'] != _digest(stage):
                raise ValueError(f'Foreign or changed stage trace for {source}')
        records.append(compact(item))
        records.extend(compact(dict(item, policy=name, alias_of=policy)) for name in aliases)
    return records


def _clock(root, session, specs, case, key):
    name = case + '_section53_fetch_clocks.json'
    report = _read(root / name)
    if (report['case'] != case or report['fixture_key'] != specs['serial']['fixture_key']
            or report['physical_npu'] != session['physical_npu'] or report['geometry'] != session['geometry']
            or report['diagnostic_library_sha256'] != session['product_hashes']['diagnostic_library']
            or report['origin'] != microbatch_clocks.ORIGIN or report['unit'] != 'us'
            or set(report['blocks']) != {'1', '2'}):
        raise ValueError(f'Foreign or incomplete clock report at {root / name}')
    base = {k: v for k, v in session.items() if k != 'native'}
    expected = clocks.POLICIES + (clocks.GROUP_POLICIES if key == clocks.GROUP_FIXTURE else ())
    for block, entries in report['blocks'].items():
        if set(entries) != set(expected):
            raise ValueError(f'Missing clock policies for {case} block {block}')
        receipts = {}
        for label, row in entries.items():
            policy = row['source_policy']
            folder = root / case / 'clocks' / f'block{block}' / policy
            path, trace = folder / 'verified.json', folder / 'fetch_clocks.json'
            if (policy not in expected or row['source_receipt'] != str(path) or row['raw_trace'] != str(trace)
                    or specs[label]['owners'] != specs[policy]['owners']):
                raise ValueError(f'Foreign or invalid clock alias for {case} block {block} {label}')
            if policy not in receipts:
                item = _read(path)
                ident = dict(base, **specs[policy], case=case, rate='per-owner', block=int(block), arm='clocks',
                             policy=policy, microbatch_policy=policy, position=row['position'],
                             source_receipt=str(path), raw_trace=str(trace),
                             diagnostic_library=session['native']['products']['diagnostic_library'])
                microbatch_clocks._check(item, ident, trace)
                receipts[policy] = item
            item = receipts[policy]
            fields = ('trace_sha256', 'position', *(m + '_us' for m in microbatch_clocks.METRICS))
            if any(row[k] != item[k] for k in fields):
                raise ValueError(f'Original clock values differ at {path} for {label}')
    return name, report


def assigned_fixtures(site, *, three_sites=False):
    fixtures = inputs.fixtures('s53-full')
    if len(fixtures) != 99:
        raise ValueError(f'Expected a 99-fixture split, got {len(fixtures)} for {site}')
    if three_sites and site in THREE_SITE_RANGES:
        start, stop = THREE_SITE_RANGES[site]
    elif not three_sites and site in ('B16', *REMAINING_SITES):
        start, stop = (0, 42) if site == 'B16' else (42, 99)
    else:
        raise ValueError(f'Unexpected site {site} for this split')
    return list(enumerate(fixtures[start:stop], start=start))


def export_part(root, site, destination, *, three_sites=False, fast=False):
    """Validate ten-call paired blocks on one physical card, then install a portable gzip atomically."""
    root, destination = Path(root).resolve(), Path(destination).resolve()
    site = site.upper()
    if fast and (site != 'B24' or not three_sites):
        raise ValueError('The fast plan is only available for B24 fixtures 46–99')
    assignments = assigned_fixtures(site, three_sites=three_sites)
    manifest = root / 'section53_session.json'
    recovered = False
    try:
        session = _read(manifest)
    except FileNotFoundError:
        if not (three_sites and site == 'B20') or manifest.is_symlink():
            raise
        session = _b20_receipt_session(root, assignments[0][1])
        recovered = True
    boot = session['boot_id']
    if (session['test_sha'] != MEASUREMENT or session['main_sha'] != MAIN or session['experiment'] != 'section53'
            or session['physical_npu'] != 4 or session['hbm_min_free_gib'] != 85
            or session['geometry'] != matrix.GEOMETRY or root.name != f'section53-q4-ten-{MEASUREMENT}-npu4-{boot}'
            or (site == 'B16') != (boot == B16_BOOT)
            or (three_sites and (site == 'B20') != (boot == B20_BOOT))):
        raise ValueError(f'Archive does not match {site} NPU4 and the measurement session: {root}')
    base = {k: v for k, v in session.items() if k != 'native'}
    records, clocks_by_name = [], {}
    for index, key in assignments:
        bs, seed, mix = key
        case = f'bs{bs}-seed{seed}-{mix}'
        specs = prepare(key)
        records.extend(_fixture_records(root, base, specs, index, case, key, fast=fast))
        if key in clocks.FIXTURES:
            name, report = _clock(root, session, specs, case, key)
            clocks_by_name[name] = report
    document = dict(schema='section53-site-v1', site=site, session=session, source_root=str(root),
                    planned_fixtures=[dict(bs=bs, seed=seed, mix=mix) for _, (bs, seed, mix) in assignments],
                    records=records, clocks=clocks_by_name)
    if recovered:
        document['session_source'] = 'verified_receipts'
    if fast:
        document['plan'] = 'fast'
    payload = json.dumps(document, separators=(',', ':'), allow_nan=False).encode()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        partial = Path(tmp.name)
        try:
            with gzip.GzipFile(fileobj=tmp, mode='wb', mtime=0, filename='') as zipped:
                zipped.write(payload)
            tmp.close()
            partial.replace(destination)
        finally:
            partial.unlink(missing_ok=True)
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('site', type=str.upper, choices=('B16', *REMAINING_SITES, 'B24'))
    parser.add_argument('destination', type=Path)
    parser.add_argument('--three-sites', action='store_true',
                        help='Use B16 1–42, B20 43–45 and B24 46–99')
    parser.add_argument('--fast', action='store_true', help='Export only the B24 fast plan')
    args = parser.parse_args()
    path = export_part(args.root, args.site, args.destination, three_sites=args.three_sites, fast=args.fast)
    print(f'RETURN_FILE={path} bytes={path.stat().st_size}')
