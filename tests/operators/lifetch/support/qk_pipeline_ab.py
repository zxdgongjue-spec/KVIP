# SPDX-License-Identifier: Apache-2.0
"""Validate the BS32 QK pipeline comparison and report like-for-like timings."""
import csv
from decimal import Decimal
import json
import os
from pathlib import Path
import re
from statistics import mean, median
import sys


ARMS = {
    'native': ('0', '0'),
    'q-resident': ('1', '0'),
    'q-k2': ('1', '1'),
}
SWITCHES = ('KVIP_WIDE_Q_RESIDENT', 'KVIP_WIDE_ASYNC_K2')
KERNELS = {
    'hot_us': 'v9_li_large_hot',
    'li23_us': 'v9_li_large_threshold_cold',
    'terminal_us': 'v9_parallel_terminal_large',
}
KERNEL_SUFFIX = r'(?:_(?:mix_ai[cv]|ai[cv]|[0-9]+))*'
FIXTURE = {
    'batches': [32], 'queries': 4, 'index_heads': 32, 'miss_percent': 10,
    'intermediate_fetches': 4, 'prefetch_tokens': 1024, 'prefetch_rank_start': 1024,
    'seed': 43, 'transport': 'urma', 'input': 'synthetic',
}


def check_config(config):
    arm = config.qk_pipeline_arm
    if arm not in ARMS or tuple(os.environ.get(key) for key in SWITCHES) != ARMS[arm]:
        raise ValueError('QK pipeline arm differs from its build switches')
    values = vars(config) | {'batches': list(config.batches)}
    if any(values[key] != value for key, value in FIXTURE.items()):
        raise ValueError('QK pipeline comparison requires the fixed BS32/URMA/prefetch fixture')
    if (config.history, config.resident) not in ((131072, 16384), (16384, 4096)):
        raise ValueError('Unexpected QK pipeline history/resident pair')


def check_library(library, arm):
    options = json.loads(Path(library).with_name('complete.json').read_text())
    expected = tuple('ON' if value == '1' else 'OFF' for value in ARMS[arm])
    if tuple(options.get(key) for key in SWITCHES) != expected:
        raise ValueError(f'Built LIFetch library options do not match arm {arm}: {library}')


def replay_traffic(rotating):
    shape = rotating.runtime_shape
    if (shape.batch, shape.rounds) != (32, 4):
        raise ValueError('The checked replay must use BS32 with four effective windows')
    # Row ABI stores total and per-window accepted WQEs and the final Get count.
    entries = []
    for row in rotating.rows.cpu().numpy()[:shape.batch]:
        windows = list(map(int, row[16:16 + shape.rounds]))
        prefetch, final = int(row[9]), int(row[247])
        if min(prefetch, final, *windows) < 0 or sum(windows) != prefetch:
            raise ValueError('Inconsistent prefetch WQE or final Get counters')
        entries.append(dict(windows=windows, prefetch=prefetch, final=final))
    return entries


def read_events(path):
    trace = json.loads(path.read_text())
    return trace['traceEvents'] if isinstance(trace, dict) else trace


def stage_breakdown(path, calls):
    events = read_events(path)
    (scope,) = [e for e in events if e.get('name') == 'lifetch_measured_graph' and e.get('ph') == 'X']
    origin = Decimal(str(scope['ts']))
    finish = origin + Decimal(str(scope['dur']))
    stages = {key: set() for key in KERNELS}
    for event in events:
        name = (event.get('name') or '').lower()
        category = (event.get('cat') or '').lower()
        if event.get('ph') != 'X' or (category and 'kernel' not in category):
            continue
        key = next((key for key, kernel in KERNELS.items() if re.fullmatch(kernel + KERNEL_SUFFIX, name)), None)
        if key is None:
            continue
        start = Decimal(str(event['ts']))
        length = Decimal(str(event['dur']))
        if origin <= start and length > 0 and start + length <= finish:
            stages[key].add((start, length))
    if any(len(values) != calls for values in stages.values()):
        raise ValueError(f'Hot/LI23/Terminal kernel count differs from graph calls in {path}')
    for hot, li23, terminal in zip(*(sorted(values) for values in stages.values())):
        if not hot[0] + hot[1] <= li23[0] or not li23[0] + li23[1] <= terminal[0]:
            raise ValueError(f'Unexpected BS32 kernel order or overlap in {path}')
    return {key: mean(float(length) for _, length in values) for key, values in stages.items()}


def trace_breakdown(path):
    events = read_events(path)
    stages = {e['name']: (e['ts'], e['ts'] + e['dur']) for e in events if e.get('pid') == 0 and e.get('ph') == 'X'}
    hot = stages['Hot Score']
    threshold = stages['Resident threshold']
    score = stages['Cold Score + Service']
    terminal = stages['Parallel Terminal']
    first_wqe = min((e['ts'] - hot[0] for e in events if e.get('ph') == 'X'
                     and e.get('pid') == 2 and e.get('args', {}).get('phase_id') == 223), default=None)
    return dict(hot_us=hot[1] - hot[0],
                li23_us=max(threshold[1], score[1]) - min(threshold[0], score[0]),
                terminal_us=terminal[1] - terminal[0],
                source_graph_envelope_us=terminal[1] - hot[0],
                first_prefetch_doorbell_us=first_wqe)


def checked(case):
    receipt = json.loads((case / 'worker-result.json').read_text())
    report = json.loads((case / 'miss10/case-b32/report.json').read_text())
    config = json.loads((case / 'config.json').read_text())
    if receipt['exit_code'] != 0 or report['correctness'] != 'PASS' or report['execution'] != 'COMPLETED':
        raise ValueError(f'BS32 KV/Index or completion validation failed in {case}')
    timing = report['timing']['prototype_with_update']
    arm = config['qk_pipeline_arm']
    if timing['qk_pipeline_arm'] != arm or arm not in ARMS:
        raise ValueError(f'QK pipeline replay arm mismatch in {case}')
    traffic = timing['traffic']
    external = timing['timing_protocol'] == 'external_msprof'
    if external != config['external_msprof'] or timing['timing_protocol'] not in ('event_only', 'external_msprof'):
        raise ValueError(f'Unexpected timing protocol in {case}')
    calls = timing['graph_calls'] * (1 if external else timing['measured_graphs'])
    if len(traffic) != calls or any(len(rows) != 32 for rows in traffic):
        raise ValueError(f'Incomplete per-request Get counters in {case}')
    if not external:
        sampled = timing['profiler_traffic']
        if len(sampled) != timing['graph_calls'] or any(len(rows) != 32 for rows in sampled):
            raise ValueError(f'Incomplete stage-profile Get counters in {case}')
        traffic = [*traffic, *sampled]
    stages = trace_breakdown(case / 'lifetch_business_trace.json') if external else timing['stages']
    fixture = {key: config[key] for key in (*FIXTURE, 'device', 'history', 'resident')}
    if any(fixture[key] != value for key, value in FIXTURE.items()):
        raise ValueError(f'Unexpected QK pipeline fixture in {case}')
    requests = traffic[0]
    return dict(arm=arm, case=str(case), revision=(case.parent / 'revision.txt').read_text().strip(),
                fixture=fixture, protocol=timing['timing_protocol'],
                kv_ready_p50_us=timing.get('p50_us'), kv_ready_samples_us=timing.get('samples_us'),
                stages=stages, per_request=requests,
                prefetch_per_window=[sum(row['windows'][w] for row in requests) for w in range(4)],
                final_get=sum(row['final'] for row in requests),
                traffic_stable=all(call == requests for call in traffic),
                trace=str(case / 'lifetch_business_trace.json') if external else timing['stage_trace'])


def compare(output, cases):
    legs = [checked(case) for case in cases]
    order = list(ARMS)
    expected = order if len(legs) == 3 else [*order, *reversed(order)]
    if [leg['arm'] for leg in legs] != expected:
        raise ValueError('Unexpected three-arm benchmark order')
    first = legs[0]
    if any(any(leg[key] != first[key] for key in ('fixture', 'protocol', 'revision')) for leg in legs):
        raise ValueError('Fixture, revision or timing protocol differs between legs')
    equality = all(leg['traffic_stable'] and leg['per_request'] == first['per_request'] for leg in legs)
    fields = ('hot_us', 'li23_us', 'terminal_us')
    arms = []
    for arm in order:
        group = [leg for leg in legs if leg['arm'] == arm]
        prefetch = sum(group[0]['prefetch_per_window'])
        final_get = group[0]['final_get']
        row = dict(arm=arm, prefetch=prefetch, final_get=final_get, total_get=prefetch + final_get,
                   **{f'prefetch_w{window}': count for window, count in enumerate(group[0]['prefetch_per_window'])},
                   **{stage: median(leg['stages'][stage] for leg in group) for stage in fields})
        row['kv_ready_p50_us'] = (None if first['protocol'] == 'external_msprof'
                                  else median(value for leg in group for value in leg['kv_ready_samples_us']))
        if first['protocol'] == 'external_msprof':
            row['first_prefetch_doorbell_us'] = group[0]['stages']['first_prefetch_doorbell_us']
            row['source_graph_envelope_us'] = group[0]['stages']['source_graph_envelope_us']
        arms.append(row)
    if equality and first['protocol'] == 'event_only':
        for row in arms:
            for field in ('kv_ready_p50_us', 'li23_us'):
                row[f'{field}_over_native'] = row[field] / arms[0][field]
                row[f'{field}_over_q_resident'] = row[field] / arms[1][field]
    summary = dict(traffic_match=equality, revision=first['revision'], fixture=first['fixture'],
                   protocol=first['protocol'], arms=arms, legs=legs)
    output.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    with output.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(arms[0]))
        writer.writeheader()
        writer.writerows(arms)
    print(f'SUMMARY={output} traffic_match={equality}')
    for row in arms:
        print(json.dumps(row))
    if not equality:
        raise ValueError('Per-request window WQE/final Get counts differ. Ratios withheld.')


def main(argv):
    if len(argv) == 2 and argv[0] == 'check':
        checked(Path(argv[1]))
    elif len(argv) in (5, 8) and argv[0] == 'compare':
        output, *cases = map(Path, argv[1:])
        compare(output, cases)
    else:
        raise ValueError('Usage: qk_pipeline_ab.py check CASE | compare OUTPUT CASE...')


if __name__ == '__main__':
    try:
        main(sys.argv[1:])
    except (KeyError, OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
