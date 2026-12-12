# SPDX-License-Identifier: Apache-2.0
"""Recover the printed metrics for fixtures 43–45, without inventing event or stage receipts."""
import argparse
from pathlib import Path
import re

from section53_matrix import prepare
from section53_plan import planned_schedule
from section53_report import publish
from section53_site_export import B20_BOOT, MEASUREMENT, assigned_fixtures

CONTROLLER = '7c34a67173802255e8d0d0d31de18b3973e34b85'
CONFIG = ('CONFIG s53-full fixtures=57 blocks=2 calls_per_graph=10 AIV=44+16+4 pipeline_depth=4 '
          'READ_credits=1280 comparison=LI-v2-serial-two-workers physical_NPU=4 paired_HBM_floor_GiB=85')
RANGE = 'FIXTURE_RANGE=43..99 of 99 first=bs12-seed47-shuffled'
TIMES = re.compile(r'graph_us=(\d+\.\d{3}) LI_us=(\d+\.\d{3}) tail_us=(\d+\.\d{3})')


def read_b20_log(data):
    """Accept one complete original CHECK sequence. Never stitch retries or other boots."""
    lines = data.decode('utf-8').splitlines()
    try:
        start = next(i for i, s in enumerate(lines) if s.startswith('RESULT_ROOT='))
        stop = next((i for i in range(start + 1, len(lines)) if lines[i].startswith('RESULT_ROOT=')), len(lines))
        root = Path(lines[start].split('=', 1)[1])
        header = lines[start:lines.index(CONFIG, start, stop)]
    except (StopIteration, ValueError) as exc:
        raise ValueError('Missing B20 original run header or ten-call configuration') from exc
    if (not root.is_absolute() or root.name != f'section53-q4-ten-{MEASUREMENT}-npu4-{B20_BOOT}'
            or not any(s.startswith('NPU_MAP mode=singleton index=0 physical=4 kvaf_physical=4 ') for s in header)
            or not any(s.startswith('SERIAL_PROVIDER=QuantLightningIndexerV2 library=') for s in header)
            or f'CONTROLLER_SHA={CONTROLLER} MEASUREMENT_SHA={MEASUREMENT}' not in header or RANGE not in header):
        raise ValueError('Foreign B20 NPU4 log, controller or LI-v2 provider')
    first = start + len(header) + 1
    checks = [(i + 1, lines[i]) for i in range(first, stop) if lines[i].startswith('CHECK ')]
    records, planned = [], []
    cursor = 0
    for index, key in assigned_fixtures('B20', three_sites=True):
        bs, seed, mix = key
        case = f'bs{bs}-seed{seed}-{mix}'
        planned.append(dict(bs=bs, seed=seed, mix=mix))
        specs = prepare(key)
        for block, pos, arm, policy, aliases in planned_schedule(specs, index, key):
            if cursor >= len(checks):
                raise ValueError(f'Missing CHECK for {case} block {block} position {pos}')
            line_no, line = checks[cursor]
            cursor += 1
            spec = specs['serial' if arm == 'serial' else policy]
            source = root / case / f'block{block}' / f'{arm}-{policy}' / 'verified.json'
            gets = sum(spec['row_misses'])
            prefix = (f'CHECK {case} block={block} position={pos} arm={arm}/{policy} '
                      f'TopK/KV/Index=PASS actual_GETs={gets} ')
            suffix = f' file={source}'
            match = TIMES.fullmatch(line[len(prefix):-len(suffix)])
            if not line.startswith(prefix) or not line.endswith(suffix) or not match:
                raise ValueError(f'Unexpected B20 CHECK at line {line_no}, expected {prefix}')
            graph, li, tail = map(float, match.groups())
            if min(graph, li, tail) <= 0:
                raise ValueError(f'Invalid B20 timing at line {line_no}')
            row = dict(spec, arm=arm, block=block, position=pos, source_receipt=str(source),
                       graph_calls=10, graph_event_us=None, graph_mean_us=graph, LI_mean_us=li, tail_mean_us=tail,
                       actual_gets_per_call=gets, actual_miss_pct=100 * gets / spec['union_per_call'],
                       correctness='PASS', evidence='check_log', log_line=line_no)
            if arm == 'fused':
                row.update(stage_path=None, stage_sha256=None, mean_active_score_ready_us=None,
                           mean_active_plan_done_us=None)
            records.append(dict(row, policy=policy, alias_of=None))
            records.extend(dict(row, policy=a, alias_of=policy) for a in aliases)
    cases = {f"bs{r['bs']}-seed{r['seed']}-{r['mix']}" for r in planned}
    if any(line.split()[1] in cases for _, line in checks[cursor:] if len(line.split()) > 1):
        raise ValueError('Duplicate B20 checks after fixture 45')
    return dict(site='B20', source_root=str(root), session_source='check_log',
                session=dict(boot_id=B20_BOOT, physical_npu=4, test_sha=MEASUREMENT, controller=CONTROLLER),
                planned_fixtures=planned, records=records, clocks={})


def recover(log_path, output):
    """Preserve only the relevant console evidence, apart from verified site bundles."""
    text = log_path.read_text()
    data = read_b20_log(text.encode())
    lines = text.splitlines()
    numbers = {r['log_line'] for r in data['records']}
    prefixes = ('RESULT_ROOT=', 'NPU_MAP ', 'SERIAL_PROVIDER=', 'CONTROLLER_SHA=', 'FIXTURE_RANGE=', 'CONFIG ')
    start = next(i for i, line in enumerate(lines) if line.startswith('RESULT_ROOT='))
    excerpt = ''.join(line + '\n' for i, line in enumerate(lines[start:max(numbers)], start + 1)
                      if i in numbers or line.startswith(prefixes))
    part = read_b20_log(excerpt.encode())
    jobs = [(r['bs'], r['seed'], r['mix']) for r in part['planned_fixtures']]
    output.mkdir(parents=True, exist_ok=True)
    result, report = publish(output, part['records'], 's53-full', 'complete', jobs)
    target = output / 'B20-NPU4-s53-43-45.check.log'
    target.write_text(excerpt)
    print(f'LOG_ONLY physical_NPU=4 fixtures=43..45 graphs={len(numbers)} archived_events=UNAVAILABLE')
    print(f'RESULTS={result}\nREPORT={report}\nRETURN_FILE={target}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    recover(args.log, args.output)
