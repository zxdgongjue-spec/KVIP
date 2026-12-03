# SPDX-License-Identifier: Apache-2.0
"""Validate the BS32 QK pipeline comparison and report like-for-like timings."""
from collections import defaultdict
import csv
from decimal import Decimal
import json
import os
from pathlib import Path
import re
from statistics import mean, median
import sys

from credit_pmu import read_graph_pmu


ARMS = {
    'native': ('0', '0'),
    'q-resident': ('1', '0'),
    'q-k2': ('1', '1'),
}
SERIAL_ARM = 'serial'
SERIAL_SWITCHES = ('0', '0')
SERIAL_STAGES = {'serial_li_us': 'li', 'serial_lidu_us': 'lidu_prepare', 'serial_get_us': 'fetch'}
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
    expected = SERIAL_SWITCHES if arm == SERIAL_ARM else ARMS.get(arm)
    if tuple(os.environ.get(key) for key in SWITCHES) != expected:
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


def serial_traffic(counts):
    if len(counts) != 33 or min(counts) < 0 or sum(counts[:-1]) != counts[-1]:
        raise ValueError('Inconsistent BS32 LIDU Get counts')
    return [dict(windows=[0] * 4, prefetch=0, final=int(count)) for count in counts[:-1]]


def serial_stage_breakdown(samples):
    return {name: mean(sample['stages_us'][stage] for sample in samples)
            for name, stage in SERIAL_STAGES.items()}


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


def summarize_source_trace(events, origin):
    cold = defaultdict(list)
    terminal = defaultdict(list)
    for event in events:
        args = event.get('args', {})
        if event.get('ph') != 'X' or 'phase_id' not in args:
            continue
        phase = args['phase_id']
        begin = event['ts'] - origin
        span = (begin, begin + event['dur'])
        if args['stage'] == 'Cold Score + Service':
            if (phase == 180 and event['pid'] == 1) or phase == 223:
                request = args['detail'] >> 24
            elif phase in (150, 151, 25):
                request = args['detail']
            elif phase in (21, 22):
                request = args['request']
            else:
                continue
            if 0 <= request < 32:
                cold[request, args['window'], phase].append(span)
        elif args['stage'] == 'Parallel Terminal' and phase in (160, 165, 166, 167, 168, 169):
            terminal[args['request'], args['query'], phase].append(span)

    def interval(spans):
        if not spans:
            return None
        return dict(first_us=min(start for start, _ in spans),
                    last_us=max(end for _, end in spans), count=len(spans),
                    max_span_us=max(end - start for start, end in spans))

    windows = []
    queries = []
    for request in range(32):
        for window in range(4):
            values = {key: interval(cold[request, window, phase]) for key, phase in (
                ('aic_score_job', 21), ('aiv_score_job', 22),
                ('sampled_credit_wait', 180), ('service', 150), ('predecessor_wait', 151),
                ('topk_publication', 25), ('prefetch_doorbell', 223))}
            windows.append(dict(request=request, window=window, **values))
        for query in range(1, 5):
            values = {key: interval(terminal[request, query, phase]) for key, phase in (
                ('topk', 160), ('final_doorbell', 165), ('index_update', 166),
                ('final_cq_wait', 167), ('prefetch_cq_join', 168), ('finish', 169))}
            doorbell, cq = values['final_doorbell'], values['final_cq_wait']
            queries.append(dict(request=request, query=query, **values,
                                final_doorbell_to_last_cq_us=(cq['last_us'] - doorbell['first_us']
                                                             if doorbell and cq else None)))
    return dict(windows=windows, terminal_queries=queries)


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
                first_prefetch_doorbell_us=first_wqe,
                diagnostics=summarize_source_trace(events, hot[0]))


def checked(case):
    receipt = json.loads((case / 'worker-result.json').read_text())
    report = json.loads((case / 'miss10/case-b32/report.json').read_text())
    config = json.loads((case / 'config.json').read_text())
    if receipt['exit_code'] != 0 or report['correctness'] != 'PASS' or report['execution'] != 'COMPLETED':
        raise ValueError(f'BS32 KV/Index or completion validation failed in {case}')
    arm = config['qk_pipeline_arm']
    serial = arm == SERIAL_ARM
    timing = report['timing']['native_chain' if serial else 'prototype_with_update']
    if timing['qk_pipeline_arm'] != arm or (not serial and arm not in ARMS):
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
    business_trace = case / 'lifetch_business_trace.json' if external and not serial else None
    stages = trace_breakdown(business_trace) if business_trace else ({} if external else timing['stages'])
    pmu = read_graph_pmu(case) if business_trace else None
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
                trace=str(business_trace) if business_trace else timing.get('stage_trace'),
                timelines=(case / 'timelines.txt').read_text().splitlines() if external else [],
                pmu_csv=sorted(str(path) for path in (case / 'msprof').rglob('op_summary_*.csv')),
                pmu=pmu)


def compare(output, cases):
    legs = [checked(case) for case in cases]
    serial_compare = legs[0]['arm'] == SERIAL_ARM
    order = [SERIAL_ARM, 'native', 'q-k2'] if serial_compare else list(ARMS)
    expected = order if len(legs) == 3 else [*order, *reversed(order)]
    if [leg['arm'] for leg in legs] != expected:
        raise ValueError('Unexpected three-arm benchmark order')
    first = legs[0]
    if any(any(leg[key] != first[key] for key in ('fixture', 'protocol', 'revision')) for leg in legs):
        raise ValueError('Fixture, revision or timing protocol differs between legs')
    fused = [leg for leg in legs if leg['arm'] != SERIAL_ARM]
    equality = all(leg['traffic_stable'] and leg['per_request'] == fused[0]['per_request'] for leg in fused)
    serial_stable = all(leg['traffic_stable'] and leg['per_request'] == first['per_request']
                        for leg in legs if leg['arm'] == SERIAL_ARM)
    fields = ('hot_us', 'li23_us', 'terminal_us', *SERIAL_STAGES) if serial_compare else (
        'hot_us', 'li23_us', 'terminal_us')
    arms = []
    for arm in order:
        group = [leg for leg in legs if leg['arm'] == arm]
        prefetch = sum(group[0]['prefetch_per_window'])
        final_get = group[0]['final_get']
        row = dict(arm=arm, prefetch=prefetch, final_get=final_get, total_get=prefetch + final_get,
                   **{f'prefetch_w{window}': count for window, count in enumerate(group[0]['prefetch_per_window'])})
        for stage in fields:
            values = [leg['stages'][stage] for leg in group if stage in leg['stages']]
            row[stage] = median(values) if values else None
        row['kv_ready_p50_us'] = (None if first['protocol'] == 'external_msprof'
                                  else median(value for leg in group for value in leg['kv_ready_samples_us']))
        if first['protocol'] == 'external_msprof':
            row['first_prefetch_doorbell_us'] = group[0]['stages'].get('first_prefetch_doorbell_us')
            row['source_graph_envelope_us'] = group[0]['stages'].get('source_graph_envelope_us')
            pmu = group[0]['pmu'] or {}
            row['pmu_status'] = pmu.get('status')
            counters = pmu.get('kernels', {}).get('li23', {})
            for key in ('aic_total_cycles', 'aic_mac_time_us', 'aic_mac_ratio',
                        'aic_mte2_ratio', 'aic_fixpipe_ratio'):
                row[f'li23_{key}'] = counters.get(key)
        arms.append(row)
    if equality and serial_stable and first['protocol'] == 'event_only':
        baseline = arms[order.index('native')]
        for row in arms:
            for field in ('kv_ready_p50_us', 'li23_us'):
                row[f'{field}_over_native'] = row[field] / baseline[field] if row[field] is not None else None
                if serial_compare and field == 'kv_ready_p50_us':
                    row[f'{field}_over_serial'] = row[field] / arms[0][field]
                if not serial_compare:
                    row[f'{field}_over_q_resident'] = row[field] / arms[1][field]
    summary = dict(traffic_match=equality, serial_traffic_stable=serial_stable,
                   revision=first['revision'], fixture=first['fixture'],
                   protocol=first['protocol'], arms=arms, legs=legs)
    output.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    with output.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(arms[0]))
        writer.writeheader()
        writer.writerows(arms)
    print(f'SUMMARY={output} traffic_match={equality}')
    for row in arms:
        print(json.dumps(row))
    if not equality or not serial_stable:
        raise ValueError('Per-request Get counters differ within the fused comparison or serial repeats. Ratios withheld.')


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
