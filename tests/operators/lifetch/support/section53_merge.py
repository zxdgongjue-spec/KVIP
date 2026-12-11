# SPDX-License-Identifier: Apache-2.0
"""Combine two complete, disjoint same-card scheduling matrices on one host."""
import fcntl
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from reporting import atomic_json
from section53_inputs import fixtures
from section53_report import compact, publish


def merge_if_ready(root, mode, cards, controller_revision):
    """Return report paths after both parts finish. An unfinished peer needs no wait."""
    root = Path(root).resolve()
    match = re.fullmatch(r'(section53-q4-ten)-([0-9a-f]{40})-npu([0-7])-(.+)', root.name)
    if match is None:
        raise ValueError(f'Unrecognized section 5.3 result root {root}')
    prefix, measurement, selected, boot = match.groups()
    if len(set(cards)) != 2 or int(selected) not in cards:
        raise ValueError(f'Unexpected physical card pair {cards} for {root}')
    pair = ','.join(map(str, cards))
    roots = [root.parent / f'{prefix}-{measurement}-npu{card}-{boot}' for card in cards]
    outputs = [r / f'shard-{controller_revision}-cards-{pair}-part{i}' / f'{mode}_results.json'
               for i, r in enumerate(roots, 1)]
    if not all(p.is_file() for p in outputs):
        return None
    target = root.parent / f'section53-combined-{measurement}-{controller_revision}-cards{pair}-{boot}'
    target.mkdir(exist_ok=True)
    with (target / 'merge.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        parts = [json.loads(p.read_text()) for p in outputs]
        if any(part['status'] != 'complete' for part in parts):
            return None
        jobs = fixtures(mode)
        rows, source_cards, clock_links = [], {}, {}
        common = None
        for card, src, part in zip(cards, roots, parts):
            session = json.loads((src / 'section53_session.json').read_text())
            if (session['physical_npu'] != card or session['boot_id'] != boot
                    or session['test_sha'] != measurement or part['mode'] != mode):
                raise ValueError(f'Foreign report/session at {src}')
            signature = {k: session[k] for k in ('host', 'main_sha', 'geometry', 'product_hashes',
                                                  'products_provider', 'hbm_min_free_gib', 'cpu_binding')}
            if common is not None and signature != common:
                raise ValueError('The two cards used different host, products, geometry or placement')
            common = signature
            planned = [(c['bs'], c['seed'], c['mix']) for c in part['planned_fixtures']]
            if (len(set(planned)) != len(planned) or len(planned) != part['expected_inputs']
                    or len(planned) != part['complete_inputs'] or set(planned).intersection(source_cards)):
                raise ValueError('Duplicate or incomplete shard coverage')
            source_cards.update(dict.fromkeys(planned, card))
            for row in part['records']:
                key = (row['bs'], row['seed'], row['mix'])
                if key not in planned:
                    raise ValueError(f'Fixture from another shard at {src}: {key}')
                bs, seed, mix = key
                physical_policy = row['alias_of'] or row['policy']
                receipt = (src / f'bs{bs}-seed{seed}-{mix}' / f'block{row["block"]}' /
                           f'{row["arm"]}-{physical_policy}' / 'verified.json')
                if Path(row['source_receipt']).resolve() != receipt:
                    raise ValueError(f'Foreign same-card measurement: {row["source_receipt"]}')
                raw = json.loads(receipt.read_text())
                if (raw['physical_npu'] != card or raw['test_sha'] != measurement
                        or raw['boot_id'] != boot or raw['product_hashes'] != signature['product_hashes']
                        or raw['policy'] != physical_policy or raw['alias_of'] is not None
                        or compact(dict(raw, policy=row['policy'], alias_of=row['alias_of'])) != row):
                    raise ValueError(f'Shard measurement and original receipt disagree: {receipt}')
                rows.append(row)
            expected_names = {f'bs{bs}-seed{seed}-{mix}_section53_fetch_clocks.json'
                              for bs, seed, mix in planned}
            for name in part['fetch_clock_files']:
                path = src / name
                if name not in expected_names or not path.is_file() or name in clock_links:
                    raise ValueError(f'Unmatched Fetch clock for NPU{card}: {name}')
                clock_links[name] = path
        if set(source_cards) != set(jobs):
            raise ValueError('The complete reports do not cover the requested fixture matrix')
        for name, path in clock_links.items():
            link = target / name
            if not link.is_symlink():
                link.symlink_to(os.path.relpath(path, target))
            if link.resolve() != path.resolve():
                raise ValueError(f'Foreign Fetch clock symlink at {link}')
        with TemporaryDirectory(dir=target) as folder:
            stage = Path(folder)
            for name in clock_links:
                (stage / name).symlink_to(target / name)
            result, report = publish(stage, rows, mode, 'complete', jobs)
            data = json.loads(result.read_text())
            for scope in ('planned_fixtures', 'records', 'comparisons'):
                for item in data[scope]:
                    item['physical_npu'] = source_cards[item['bs'], item['seed'], item['mix']]
            data.update(source_reports=[str(p) for p in outputs], physical_cards=list(cards),
                        boot_id=boot, measurement_revision=measurement, controller_revision=controller_revision)
            atomic_json(result, data)
            attribution = ['## 各组输入所在的物理卡', '',
                           '每组的两个区块、串行对照与融合策略均在列出的同一张卡上测量。', '',
                           '| BS | 种子 | 输入 | 物理卡 |', '|---:|---:|---|---:|']
            attribution += [f'| {bs} | {seed} | {mix} | {source_cards[bs,seed,mix]} |' for bs, seed, mix in jobs]
            report.write_text(report.read_text() + '\n' + '\n'.join(attribution) + '\n')
            report.replace(target / report.name)
            result.replace(target / result.name)
            return target / result.name, target / report.name
