# SPDX-License-Identifier: Apache-2.0
"""Run fixed-Q4/Q1 and Cold scheduling comparisons on Ascend A5."""

import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import socket
from statistics import mean
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[4]
BASE = 'af52a02b97daddadd5d93b9d100f2ff1b03b499d'
PRESSURE_BASE = '20d3b82601b48d5986b8b83d5359eaf0d5619168'
SCORE_REASSIGN_BASE = '1a60ca381b9502f5960a5e23c4f7eccb474b83fd'
ARMS = ('p2_q4', 'fixed_q4', 'p2_q1', 'fixed_q1')
PRESSURE_ARMS = (
    ('fixed_q1', 'baseline', 32),
    ('cold_p4_q1', 'cold_p4', 16),
    ('overlap_q1', 'overlap', 32),
    ('cold_p4_overlap_q1', 'combined', 16),
)
FIXED_GROUPS_PER_REQUEST = {1: 8, 2: 8, 4: 8, 8: 4}
MISSES = (5, 10, 15, 20)
STAGED_BATCHES = (1, 2, 4, 8, 16)
SCORE_REASSIGN_ARMS = ('fixed_q1', 'score_reassign_q1')
Q_GRANULARITY_BATCHES = (8, 16)
W3_SUITES = ('last_window_q_granularity', 'last_window_q3_remap', 'last_window_q_dynamic')


def staged_suite(suite, miss, batch, *, include_resident=True):
    windows = 2 if batch == 1 else 4
    native_groups = 2 * batch
    fixed = batch in FIXED_GROUPS_PER_REQUEST
    same_score_groups = batch * FIXED_GROUPS_PER_REQUEST.get(batch, 2)
    cases, comparisons = [], {}

    def arm(name, *, native, policy='none', mode, cold=None):
        groups = native_groups if native else same_score_groups
        workers = {'none': 1, 'last_pair': 2}.get(policy, 4)
        binding = f"{'p2' if native else 'fixed'}_q{4 // workers}"
        if policy == 'last_q3_remap' and native:
            workers = 3
        elif policy == 'last_q_dynamic':
            workers = None
        cases.append(dict(arm=name, binding_arm=binding, pressure_mode=mode, batch=batch,
                          miss_percent=miss, windows=windows, service_lanes=max(2, batch),
                          score_groups=groups, cold_score_groups=groups if cold is None else cold,
                          q_policy=policy, q_workers=workers,
                          hot_kernel='v9_li_kernel' if native else 'v9_li_fixed_hot',
                          cold_kernel='v9_li_kernel_2' if native else 'v9_li_fixed_cold'))

    if suite in W3_SUITES:
        prefix = 'fixed' if fixed else 'native'
        serial = 'fixed_q4' if fixed else 'native_p2_q4'
        remap = suite != 'last_window_q_granularity'
        dynamic = suite == 'last_window_q_dynamic'
        if not remap or not fixed:
            arm(serial, native=not fixed, mode='baseline' if fixed else 'native')
        if not remap or fixed:
            arm(f'{prefix}_last_q2', native=not fixed, policy='last_pair',
                mode='last_q2' if fixed else 'native_last_q2')
        if not dynamic:
            arm(f'{prefix}_last_q1', native=not fixed, policy='last',
                mode='baseline' if fixed else 'native_last_q1')
        if remap:
            arm(f'{prefix}_last_q3_remap', native=not fixed, policy='last_q3_remap',
                mode='last_q3_remap' if fixed else 'native_last_q3_remap')
        if dynamic:
            arm(f'{prefix}_last_q_dynamic', native=not fixed, policy='last_q_dynamic',
                mode='last_q_dynamic' if fixed else 'native_last_q_dynamic')
        for case in cases:
            case.update(measure_last_window_q=True, expected_cold_score_groups_by_window=[32, 32, 32])
            if remap:
                case['measure_last_window_q_requests'] = True
        return cases, {'q1': tuple(case['arm'] for case in cases)}

    q = suite in ('q1', 'all')
    split = batch == 4 and suite in ('cold', 'all')
    if suite in ('baseline', 'all') or (q and not fixed):
        arm('native_p2_q4', native=True, mode='native')
    if q and fixed:
        arm('fixed_q4', native=False, mode='baseline')
    if q or split:
        arm('fixed_q1' if fixed else 'native_last_q1', native=not fixed, policy='last',
            mode='baseline' if fixed else 'native_last_q1')
    if split:
        arm('cold_p4_q1', native=False, policy='last', mode='cold_p4', cold=16)
        arm('cold_p2_q1', native=False, policy='last', mode='cold_p2', cold=8)
        comparisons['cold'] = ('fixed_q1', 'cold_p4_q1', 'cold_p2_q1')
    if q:
        base = ('fixed_q4', 'fixed_q1') if fixed else ('native_p2_q4', 'native_last_q1')
        earlier = ()
        if windows > 2:
            arm('all_cold_q1', native=not fixed, policy='all_cold',
                mode='all_cold_q1' if fixed else 'native_all_cold_q1')
            earlier = ('all_cold_q1',)
        comparisons['q1'] = (*base, *earlier)
        if include_resident:
            arm('all_windows_q1', native=not fixed, policy='all_windows',
                mode='all_windows_q1' if fixed else 'native_all_windows_q1')
            comparisons['q1'] += ('all_windows_q1',)
    return cases, comparisons


def plan(args):
    cases = []
    window_matrix = getattr(args, 'window_q_matrix', False)
    reassign = getattr(args, 'score_reassign', False)
    w3_suite = next((suite for suite in W3_SUITES if getattr(args, suite, False)), None)
    misses = tuple(dict.fromkeys(args.miss_percent or ((10,) if window_matrix or reassign or w3_suite else (5, 15))))
    matrix = dict(base_commit=PRESSURE_BASE if args.pressure else BASE,
                  cases=cases, device=args.device, history=131072, resident=16384, queries=4,
                  index_heads=32, requested_windows=4, prefetch_tokens=512, prefetch_window_limit=128,
                  prefetch_rank_start=1024, seed=43, warmup=args.warmup, iterations=args.iterations,
                  timeout_seconds=args.timeout_seconds)
    if reassign:
        matrix.update(base_commit=SCORE_REASSIGN_BASE, score_reassign=True)
        for miss in misses:
            group, _ = staged_suite('q1', miss, 4, include_resident=False)
            baseline = next(case for case in group if case['arm'] == 'fixed_q1')
            baseline.update(score_reassign=False, expected_cold_score_groups_by_window=[32, 32, 32])
            candidate = dict(baseline, arm='score_reassign_q1', pressure_mode='score_reassign',
                             score_reassign=True, expected_cold_score_groups_by_window=[32, 30, 30])
            cases.extend((baseline, candidate))
        if args.trace_only:
            matrix.update(trace_only=True, iterations=1)
        return matrix
    if window_matrix or w3_suite:
        suite = w3_suite or 'q1'
        batches = Q_GRANULARITY_BATCHES if w3_suite else STAGED_BATCHES
        comparisons = {}
        for batch in dict.fromkeys(args.batch or batches):
            for miss in misses:
                group, comparison = staged_suite(suite, miss, batch, include_resident=False)
                cases.extend(group)
                comparisons[f'{batch}:{miss}'] = comparison['q1']
        matrix['window_q_comparisons'] = comparisons
        if w3_suite:
            matrix[w3_suite] = True
        if args.trace_only:
            matrix.update(trace_only=True, iterations=1)
        return matrix
    batches = dict.fromkeys(args.batch or ((4,) if args.pressure else (1, 4)))
    for batch in batches:
        windows = 2 if batch == 1 else 4
        service_lanes = 2 if batch == 1 else batch
        for miss in misses:
            if args.pressure:
                for arm, mode, cold_score_groups in PRESSURE_ARMS:
                    cases.append(dict(batch=batch, miss_percent=miss, arm=arm, windows=windows,
                                      score_groups=32, cold_score_groups=cold_score_groups,
                                      service_lanes=service_lanes, q_workers=4, pressure_mode=mode))
                continue
            for arm in ARMS:
                cases.append(dict(batch=batch, miss_percent=miss, arm=arm, windows=windows,
                                  score_groups=batch * (FIXED_GROUPS_PER_REQUEST[batch]
                                                        if arm.startswith('fixed_') else 2),
                                  service_lanes=service_lanes, q_workers=4 if arm.endswith('_q1') else 1))
    if args.pressure and not args.skip_msprof:
        trace_miss = args.msprof_miss or (15 if 15 in misses else misses[0])
        matrix['msprof_pair'] = dict(batch=4, miss_percent=trace_miss, baseline='fixed_q1',
                                    optimized='overlap_q1', measured_calls_per_arm=1)
    if suite := getattr(args, 'staged_suite', None):
        trace = matrix.pop('msprof_pair')
        selected = args.batch or ((4,) if suite == 'cold' else STAGED_BATCHES)
        matrix['cases'], matrix['staged_comparisons'] = [], {}
        for batch in dict.fromkeys(selected):
            group, comparisons = staged_suite(suite, trace['miss_percent'], batch)
            matrix['cases'].extend(group)
            matrix['staged_comparisons'][str(batch)] = comparisons
        matrix.update(trace_only=True, staged_suite=suite, iterations=1)
    elif getattr(args, 'trace_only', False):
        trace = matrix['msprof_pair']
        matrix['cases'] = [case for case in cases if case['miss_percent'] == trace['miss_percent']
                           and case['arm'] in (trace['baseline'], trace['optimized'])]
        matrix['trace_only'] = True
    return matrix


def native_arguments(args, case, *, iterations):
    return [
        'diagnose', '--input', 'synthetic', '--transport', 'urma', '--level', '1',
        '--kvaf-root', str(args.kvaf_root), '--kvaf-server', args.kvaf_server,
        '--device', str(args.device), '--timeout-seconds', str(args.timeout_seconds),
        '--batches', str(case['batch']), '--miss-percent', str(case['miss_percent']),
        '--history', '131072', '--resident', '16384', '--queries', '4', '--index-heads', '32',
        '--seed', '43', '--prefetch-tokens', str(case.get('prefetch_tokens', 512)), '--prefetch-rank-start', '1024',
        # The native runtime clamps BS1 to W2 after deriving the requested W4 cap.
        '--intermediate-fetches', '4', '--warmup', str(args.warmup), '--iterations', str(iterations),
    ]


def read_json(path):
    return json.loads(Path(path).read_text())


def files_digest(paths):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        with path.open('rb') as stream:
            part = hashlib.sha256()
            for block in iter(lambda: stream.read(1 << 20), b''):
                part.update(block)
            digest.update(part.digest())
    return digest.hexdigest()


def read_counters(samples, case, iterations):
    if [sample['accounting']['invocation'] for sample in samples] != list(range(iterations)):
        raise ValueError('Missing or duplicated attributed graph invocations')
    batch, windows = case['batch'], case['windows']
    counts = []
    for sample in samples:
        algorithm = sample['algorithm']
        if 'error' in algorithm:
            raise ValueError(f"Invalid Get counters: {algorithm['error']}")
        requests = algorithm['requests']
        if [request['request'] for request in requests] != list(range(batch)):
            raise ValueError('Incomplete Get counters by request')
        call = []
        for request in requests:
            early = [window['posted'] for window in request['windows']]
            final = [query['final_posted'] for query in request['queries']]
            if (len(early) != windows or len(final) != 4
                    or sum(early) != request['prefetch'] or sum(final) != request['final']
                    or any(not 0 <= count <= case.get('prefetch_window_limit', 128) for count in early)):
                raise ValueError('Decoded windows or Get totals disagree with the arm')
            call.append(dict(prefetch_per_window=early, final_per_q=final))
        counts.append(call)
    return counts


def launch_spans(intervals):
    # Two overlapping AIC/AIV events belong to the same mixed launch.
    # Touching intervals still denote separate launches.
    spans = []
    for start, end in sorted(intervals):
        if spans and start < spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([start, end])
    return spans


def read_stages(samples):
    times = []
    for sample in samples:
        intervals = sample['accounting']['intervals_us']
        li = launch_spans(intervals['li'])
        terminal = launch_spans(intervals['topk_resolve_update'])
        # Graph attribution accepts only named kernels. Within each checked
        # invocation the small route always launches Hot, Threshold, Cold, Terminal.
        if len(li) != 3 or len(terminal) != 1 or li[-1][1] > terminal[0][0]:
            raise ValueError(f'Expected three ordered LI kernels and one Terminal: {intervals}')
        intervals = [*li, *terminal]
        if any(not math.isfinite(start) or not math.isfinite(end) or start >= end for start, end in intervals):
            raise ValueError(f'Invalid kernel spans: {intervals}')
        times.append([end - start for start, end in intervals])
    return dict(zip(('hot_us', 'threshold_us', 'cold_service_us', 'terminal_us'), map(mean, zip(*times))))


def read_arm(worker, case, iterations):
    folder = worker / f"miss{case['miss_percent']}"
    case_dir = folder / f"case-b{case['batch']}"
    report = read_json(case_dir / 'report.json')
    path = case_dir / 'fused/path_result.json'
    result = read_json(path)
    if (report['execution'] != 'COMPLETED' or report['correctness'] != 'PASS'
            or result['correctness'] != 'PASS'):
        raise ValueError(f'Unchecked benchmark result: {path}')
    route = result['combo']
    expected = {key: case[key] for key in ('arm', 'score_groups', 'windows', 'service_lanes', 'q_workers')}
    if 'pressure_mode' in case:
        expected.update(arm=case.get('binding_arm', 'fixed_q1'), pressure_mode=case['pressure_mode'],
                        cold_score_groups=case['cold_score_groups'])
    if 'cold_score_groups' in case:
        expected['cold_score_groups'] = case['cold_score_groups']
    if 'q_policy' in case:
        expected['q_policy'] = case['q_policy']
    if 'score_reassign' in case:
        expected['score_reassign'] = case['score_reassign']
    for field, value in expected.items():
        if route[field] != value:
            raise ValueError(f"Unexpected {field} {route[field]!r} for {case['arm']}, expected {value!r}")
    timing = result['all_rounds']
    event = timing['event_mean_us']
    if (timing['graph_calls'] != iterations or timing['measured_graphs'] != 1
            or not math.isfinite(event) or event <= 0):
        raise ValueError(f'Incomplete per-call Graph Event timing: {path}')
    attribution = case_dir / 'fused/diagnose/round-1/full_attribution.json'
    data = read_json(attribution)
    samples = data['samples']
    if data['graph_calls'] != iterations or len(samples) != iterations:
        raise ValueError(f'Incomplete profiling samples: {attribution}')
    counts = read_counters(samples, case, iterations)
    prefetch = mean(sum(sum(row['prefetch_per_window']) for row in call) for call in counts)
    final = mean(sum(sum(row['final_per_q']) for row in call) for call in counts)
    fixture = folder / 'fixture'
    sources = [fixture / name for name in ('fixture.json', 'physical_to_logical.npy', 'logical_scores.npy',
                                           *(f'arg{i}.bin' for i in range(5)))]
    library = Path(route['library']).resolve()
    pool = read_json(worker / 'pool.json')
    return dict(**case, correctness='PASS', kv_ready_us=event, profiler_p50_us=timing['p50_us'],
                **read_stages(samples), prefetch_per_call=prefetch, final_get_per_call=final,
                total_get_per_call=prefetch + final, fixture_sha256=files_digest(sources),
                library_sha256=files_digest([library]), library=str(library), counts=counts,
                put_shutdown_retries=pool.get('shutdown_retries', 0),
                trace=data['trace'], report=str(path))


def match_counts(left, right):
    paired = [(a, b) for call_a, call_b in zip(left, right, strict=True)
              for a, b in zip(call_a, call_b, strict=True)]
    if all(a == b for a, b in paired):
        return 'same_window_and_final_q_counts'
    def totals(row):
        early = sum(row['prefetch_per_window'])
        final = sum(row['final_per_q'])
        return early, final
    values = [(totals(a), totals(b)) for a, b in paired]
    if all(a == b for a, b in values):
        return 'same_prefetch_and_final_counts'
    if all(sum(a) == sum(b) for a, b in values):
        return 'same_total_counts'
    return 'different_request_totals'


def verify_cell(arms):
    for field in ('fixture_sha256', 'library_sha256'):
        if len({value[field] for value in arms.values()}) != 1:
            raise ValueError(f'The comparison arms used different {field}')


def compare_window_q_cell(arms):
    verify_cell(arms)
    by_policy = {row['q_policy']: row for row in arms.values()}
    remap = by_policy.get('last_q3_remap')
    dynamic = by_policy.get('last_q_dynamic')
    baseline_policy = 'last_pair' if remap and remap['batch'] == 8 else 'none'
    base = by_policy[baseline_policy]
    comparison = {key: base[key] for key in ('batch', 'miss_percent', 'windows', 'score_groups')}
    for policy, row in by_policy.items():
        comparison[f'{policy}_kv_ready_us'] = row['kv_ready_us']
        if 'last_pair' in by_policy or remap:
            for metric in ('hot_us', 'threshold_us', 'cold_service_us', 'terminal_us',
                           'prefetch_per_call', 'final_get_per_call', 'total_get_per_call'):
                comparison[f'{policy}_{metric}'] = row[metric]
    if dynamic:
        comparison['best_baseline_arm'] = base['arm']
        pairs = [('dynamic_vs_best', base, dynamic), ('dynamic_vs_remap', remap, dynamic),
                 ('remap_vs_best', base, remap)]
    elif remap:
        last = by_policy['last']
        comparison['best_baseline_arm'] = base['arm']
        pairs = [('remap_vs_best', base, remap), ('remap_vs_last', last, remap),
                 ('last_vs_best', base, last)]
    else:
        last = by_policy['last']
        pairs = [('last_vs_serial', base, last)]
        if last_pair := by_policy.get('last_pair'):
            pairs.extend([('last_pair_vs_serial', base, last_pair), ('last_vs_last_pair', last_pair, last)])
        if all_cold := by_policy.get('all_cold'):
            pairs.extend([('all_cold_vs_last', last, all_cold), ('all_cold_vs_serial', base, all_cold)])
    for label, before, after in pairs:
        saved = before['kv_ready_us'] - after['kv_ready_us']
        comparison[f'{label}_savings_us'] = saved
        comparison[f'{label}_savings_percent'] = 100 * saved / before['kv_ready_us']
        comparison[f'{label}_get_match'] = match_counts(before['counts'], after['counts'])
    return comparison


def compare_score_reassign_cell(arms):
    verify_cell(arms)
    baseline, optimized = (arms[arm] for arm in SCORE_REASSIGN_ARMS)
    comparison = {key: baseline[key] for key in ('batch', 'miss_percent', 'windows', 'score_groups')}
    for stage in ('kv_ready_us', 'hot_us', 'threshold_us', 'cold_service_us', 'terminal_us'):
        comparison[f'baseline_{stage}'] = baseline[stage]
        comparison[f'reassign_{stage}'] = optimized[stage]
        comparison[stage.removesuffix('_us') + '_savings_us'] = baseline[stage] - optimized[stage]
    comparison['kv_ready_savings_percent'] = 100 * comparison['kv_ready_savings_us'] / baseline['kv_ready_us']
    for metric in ('prefetch_per_call', 'final_get_per_call', 'total_get_per_call'):
        comparison[f'baseline_{metric}'] = baseline[metric]
        comparison[f'reassign_{metric}'] = optimized[metric]
    comparison['get_match'] = match_counts(baseline['counts'], optimized['counts'])
    return comparison


def compare_cell(arms):
    verify_cell(arms)
    p2_q4, fixed_q4, p2_q1, fixed_q1 = (arms[arm] for arm in ARMS)
    a, b, c, d = (row['kv_ready_us'] for row in (p2_q4, fixed_q4, p2_q1, fixed_q1))
    return dict(batch=p2_q4['batch'], miss_percent=p2_q4['miss_percent'],
                fixed_score_savings_us=a - b, q1_savings_on_p2_us=a - c,
                q1_savings_on_fixed_us=b - d, combined_savings_us=a - d,
                combined_savings_percent=100 * (a - d) / a, interaction_savings_us=(b - d) - (a - c),
                q1_on_p2_get_match=match_counts(p2_q4['counts'], p2_q1['counts']),
                q1_on_fixed_get_match=match_counts(fixed_q4['counts'], fixed_q1['counts']),
                fixed_score_get_match=match_counts(p2_q4['counts'], fixed_q4['counts']),
                combined_get_match=match_counts(p2_q4['counts'], fixed_q1['counts']))


def compare_pressure_cell(arms):
    verify_cell(arms)
    baseline, cold_p4, overlap, combined = (arms[arm] for arm, _, _ in PRESSURE_ARMS)
    base_us = baseline['kv_ready_us']
    comparison = dict(batch=baseline['batch'], miss_percent=baseline['miss_percent'],
                      fixed_q1_kv_ready_us=base_us)
    for stem, row in (('cold_p4', cold_p4), ('overlap', overlap), ('combined', combined)):
        savings = base_us - row['kv_ready_us']
        comparison.update({
            f'{stem}_kv_ready_us': row['kv_ready_us'],
            f'{stem}_savings_us': savings,
            f'{stem}_savings_percent': 100 * savings / base_us,
            f'{stem}_cold_service_savings_us': baseline['cold_service_us'] - row['cold_service_us'],
            f'{stem}_terminal_savings_us': baseline['terminal_us'] - row['terminal_us'],
            f'{stem}_get_match': match_counts(baseline['counts'], row['counts']),
        })
    comparison['overlap_savings_on_cold_p4_us'] = cold_p4['kv_ready_us'] - combined['kv_ready_us']
    comparison['interaction_savings_us'] = (
        comparison['overlap_savings_on_cold_p4_us'] - comparison['overlap_savings_us']
    )
    return comparison


@contextmanager
def case_environment(case, extra=None):
    # The existing subprocess launcher inherits its environment.
    arm = case.get('binding_arm', 'fixed_q1' if 'pressure_mode' in case else case['arm'])
    options = dict(KVIP_FIXED_Q4_COMBO_ARM=arm,
                   KVIP_FIXED_Q4_PRESSURE_MODE=case.get('pressure_mode'),
                   KVIP_FIXED_Q4_PRESSURE_PROFILE=None)
    options.update(extra or {})
    saved = {key: os.environ.get(key) for key in options}
    try:
        for key, value in options.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def write_reports(output, arms, cells):
    from reporting import atomic_json

    atomic_json(output / 'summary.json', dict(arms=arms, cells=cells))
    for name, rows in (('arms', arms), ('comparison', cells)):
        if rows:
            keys = list(dict.fromkeys(key for row in rows for key in row if key != 'counts'))
            with (output / f'{name}.csv').open('w', newline='') as file:
                writer = csv.DictWriter(file, keys, extrasaction='ignore')
                writer.writeheader()
                writer.writerows(rows)


@contextmanager
def kvaf_service(args, output):
    host, port = args.kvaf_server.rsplit(':', 1)
    endpoint = (host, int(port))

    def listening():
        try:
            with socket.create_connection(endpoint, timeout=1):
                return True
        except OSError:
            return False

    if listening():
        yield
        return
    if host not in ('127.0.0.1', 'localhost'):
        raise RuntimeError(f'KVAF is unavailable at {args.kvaf_server}')
    service = args.kvaf_root / 'build-cpu/runtime/kvaf_cpu_service'
    log = output / 'kvaf-service.log'
    with log.open('w') as stream:
        process = subprocess.Popen([str(service), '--listen', host, '--port', port],
                                   stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try:
            for _ in range(15):
                if process.poll() is not None:
                    break
                if listening():
                    yield
                    return
                time.sleep(1)
            raise RuntimeError(f'KVAF service did not start. See {log}')
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, action='append', choices=STAGED_BATCHES)
    parser.add_argument('--miss-percent', type=int, action='append', choices=MISSES)
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--iterations', type=int, default=5)
    parser.add_argument('--device', type=int, default=os.environ.get('KVIP_A5_DEVICE', '0'))
    parser.add_argument('--timeout-seconds', type=int, default=2400)
    parser.add_argument('--kvaf-server', default=os.environ.get('KVIP_KVAF_SERVER', '127.0.0.1:28986'))
    parser.add_argument('--output', type=Path, default=os.environ.get('KVIP_AB_OUTPUT', ROOT / 'tests/results/lifetch-combo'))
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--window-q-matrix', action='store_true',
                        help='compare serial Q4, last-window Q1, and every Cold window Q1 on BS1/2/4/8/16')
    last_window = parser.add_mutually_exclusive_group()
    last_window.add_argument('--last-window-q-granularity', action='store_true',
                             help='compare serial Q4, last-window Q2+Q2 and last-window four Q1 on BS8/16 at miss 10%%')
    last_window.add_argument('--last-window-q3-remap', action='store_true',
                             help='compare W3 Q3 remap against four Q1 and the fastest baseline on BS8/16 at miss 10%%')
    last_window.add_argument('--last-window-q-dynamic', action='store_true',
                             help='compare W3 dynamic Q1-Q3 against static Q3 remap and the fastest baseline on BS8/16')
    parser.add_argument('--score-reassign', action='store_true',
                        help='compare BS4 Fixed Q1 against next-window Score reassignment')
    parser.add_argument('--pressure', action='store_true',
                        help='compare BS4 Cold P4/P8 and deferred AIC result-bank credit, then capture one msprof pair')
    parser.add_argument('--skip-msprof', action='store_true', help='run only pressure timing')
    parser.add_argument('--trace-only', action='store_true', help='capture one checked msprof replay per selected arm')
    parser.add_argument('--staged-suite', choices=('baseline', 'q1', 'cold', 'all'),
                        help='capture controlled Q1 and/or Cold split staged traces, or the standalone P2 baseline')
    parser.add_argument('--msprof-miss', type=int, choices=MISSES, help='override the paired trace miss rate')
    args = parser.parse_args(argv)
    w3_suite = next((suite for suite in W3_SUITES if getattr(args, suite)), None)
    if w3_suite:
        option = '--' + w3_suite.replace('_', '-')
        if (args.window_q_matrix or args.score_reassign or args.pressure or args.staged_suite
                or args.skip_msprof or args.msprof_miss):
            parser.error(f'{option} is a standalone timing or --trace-only comparison')
        if args.batch and not set(args.batch).issubset(Q_GRANULARITY_BATCHES):
            parser.error(f'{option} requires BS8 or BS16')
        if args.miss_percent and set(args.miss_percent) != {10}:
            parser.error(f'{option} requires miss 10%')
    window_matrix = args.window_q_matrix or bool(w3_suite)
    if args.score_reassign:
        if args.window_q_matrix or args.pressure or args.staged_suite or args.skip_msprof or args.msprof_miss:
            parser.error('--score-reassign uses --miss-percent and --trace-only to select capture')
        if args.batch and set(args.batch) != {4}:
            parser.error('--score-reassign requires BS4')
    if args.window_q_matrix and (args.pressure or args.staged_suite or args.skip_msprof or args.msprof_miss):
        parser.error('--window-q-matrix uses --batch, --miss-percent and --trace-only to select cases and capture')
    if args.staged_suite:
        if not args.pressure or args.skip_msprof:
            parser.error('--staged-suite requires --pressure and msprof capture')
        args.trace_only = True
    if args.staged_suite == 'cold' and args.batch and set(args.batch) != {4}:
        parser.error('Cold P2/P4/P8 staged comparison requires BS4')
    if not args.staged_suite and args.pressure and args.batch and set(args.batch) != {4}:
        parser.error('The original credit-pressure experiment requires BS4')
    if not (args.pressure or window_matrix) and args.batch and 16 in args.batch:
        parser.error('BS16 requires a staged suite or a last-window comparison')
    if not (args.pressure or window_matrix or args.score_reassign) and (
            args.skip_msprof or args.msprof_miss or args.trace_only):
        parser.error('Capture controls require --pressure, --window-q-matrix, --score-reassign, '
                     'or a last-window comparison')
    if args.trace_only and args.skip_msprof:
        parser.error('--trace-only and --skip-msprof are mutually exclusive')
    if args.trace_only and args.msprof_miss is not None and not args.miss_percent:
        args.miss_percent = [args.msprof_miss]
    if args.msprof_miss and (args.skip_msprof or args.msprof_miss not in (args.miss_percent or (5, 15))):
        parser.error('--msprof-miss must be one of the measured miss rates and requires msprof capture')
    if min(args.warmup, args.device) < 0 or min(args.timeout_seconds, args.iterations) <= 0:
        parser.error('device and warmup must be nonnegative; iterations and timeout must be positive')
    try:
        host, port = args.kvaf_server.rsplit(':', 1)
        if not host or not 0 < int(port) <= 65535:
            raise ValueError
    except ValueError:
        parser.error('KVAF server must be HOST:PORT')
    matrix = plan(args)
    if args.dry_run:
        print(json.dumps(matrix, indent=2))
        return 0
    if not os.environ.get('KVIP_KVAF_ROOT'):
        parser.error('set KVIP_KVAF_ROOT')
    args.kvaf_root = Path(os.environ['KVIP_KVAF_ROOT']).resolve()
    sys.path.insert(0, str(ROOT / 'python'))
    from execution import launch
    from reporting import atomic_json
    from workloads import configuration

    args.output.mkdir(exist_ok=True, parents=True)
    output = Path(tempfile.mkdtemp(prefix='fixed-q4-combo.', dir=args.output.resolve()))
    print(f'Run output: {output}', flush=True)
    commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    kvaf = subprocess.check_output(['git', '-C', str(args.kvaf_root), 'rev-parse', 'HEAD'], text=True).strip()
    atomic_json(output / 'manifest.json', dict(matrix, commit=commit, kvaf_commit=kvaf))
    rows, cells, arms = [], [], {}

    def launch_case(case, worker, *, env=None, iterations=1):
        config = configuration(native_arguments(args, case, iterations=iterations))
        with case_environment(case, env):
            if launch(config, worker):
                raise RuntimeError(f'Failed arm {case["arm"]}. See {worker / "summary.log"}')
        return read_arm(worker, case, iterations)

    with kvaf_service(args, output):
        for case in (() if args.trace_only else matrix['cases']):
            batch, miss, arm = case['batch'], case['miss_percent'], case['arm']
            worker = output / f'bs{batch}' / f'miss{miss}' / arm
            groups = (f'{case["score_groups"]} Hot/{case["cold_score_groups"]} Cold'
                      if 'cold_score_groups' in case else case['score_groups'])
            print(f'BS{batch} miss{miss} {arm}: {groups} MIX, W{case["windows"]}', flush=True)
            row = launch_case(case, worker, iterations=args.iterations)
            if rows and rows[0]['library_sha256'] != row['library_sha256']:
                raise ValueError('The benchmark library changed within the matrix')
            arms[arm] = row
            rows.append(row)
            if args.score_reassign:
                expected = SCORE_REASSIGN_ARMS
            elif window_matrix:
                expected = matrix['window_q_comparisons'][f'{batch}:{miss}']
            else:
                expected = ARMS
            if len(arms) == len(expected):
                if args.score_reassign:
                    cell = compare_score_reassign_cell(arms)
                elif window_matrix:
                    cell = compare_window_q_cell(arms)
                else:
                    cell = compare_pressure_cell(arms) if args.pressure else compare_cell(arms)
                cells.append(cell)
                if args.score_reassign:
                    print(f"  Score reassignment KV ready {cell['kv_ready_savings_percent']:+.2f}%, "
                          f"Cold + Service {cell['cold_service_savings_us']:+.2f} µs ({cell['get_match']})",
                          flush=True)
                elif args.last_window_q_dynamic:
                    print(f"  Dynamic vs static remap {cell['dynamic_vs_remap_savings_percent']:+.2f}% "
                          f"({cell['dynamic_vs_remap_get_match']}), vs {cell['best_baseline_arm']} "
                          f"{cell['dynamic_vs_best_savings_percent']:+.2f}% ({cell['dynamic_vs_best_get_match']})",
                          flush=True)
                elif args.last_window_q3_remap:
                    print(f"  Remap vs four Q1 {cell['remap_vs_last_savings_percent']:+.2f}% "
                          f"({cell['remap_vs_last_get_match']}), vs {cell['best_baseline_arm']} "
                          f"{cell['remap_vs_best_savings_percent']:+.2f}% ({cell['remap_vs_best_get_match']})",
                          flush=True)
                elif window_matrix:
                    print(f"  Last Q1 vs serial {cell['last_vs_serial_savings_percent']:+.2f}% "
                          f"({cell['last_vs_serial_get_match']})", flush=True)
                    if 'all_cold_vs_last_savings_percent' in cell:
                        print(f"  All Cold Q1 vs last {cell['all_cold_vs_last_savings_percent']:+.2f}% "
                              f"({cell['all_cold_vs_last_get_match']})", flush=True)
                    if args.last_window_q_granularity:
                        print(f"  Last Q2+Q2 vs serial {cell['last_pair_vs_serial_savings_percent']:+.2f}% "
                              f"({cell['last_pair_vs_serial_get_match']}); "
                              f"last Q1 vs Q2+Q2 {cell['last_vs_last_pair_savings_percent']:+.2f}% "
                              f"({cell['last_vs_last_pair_get_match']})", flush=True)
                elif args.pressure:
                    print(f"  Cold P4 {cell['cold_p4_savings_us']:+.2f} µs, "
                          f"deferred credit {cell['overlap_savings_us']:+.2f} µs, "
                          f"combined {cell['combined_savings_us']:+.2f} µs ({cell['combined_get_match']})",
                          flush=True)
                else:
                    print(f"  Combined {cell['combined_savings_percent']:+.2f}% ({cell['combined_get_match']}), "
                          f"Q1 on fixed {cell['q1_savings_on_fixed_us']:+.2f} µs", flush=True)
                arms = {}
            write_reports(output, rows, cells)
            print(f"  KV ready {row['kv_ready_us']:.2f} µs, early/final "
                  f"{row['prefetch_per_call']:.2f}/{row['final_get_per_call']:.2f}", flush=True)
        if not args.trace_only:
            print(f'Finished {len(rows)} checked arms. Comparisons: {output / "comparison.csv"}', flush=True)
        if args.staged_suite:
            from fixed_q4_pressure_msprof import collect_matrix

            groups = matrix['staged_comparisons']
            for batch, comparisons in groups.items():
                batch_cases = [case for case in matrix['cases'] if case['batch'] == int(batch)]
                directory = 'staged_matrix' if len(groups) == 1 else f'staged_matrix/bs{batch}'
                collect_matrix(output, batch_cases, comparisons, launch_case=launch_case, directory=directory)
        if window_matrix and args.trace_only:
            from fixed_q4_pressure_msprof import collect_matrix

            for cell, comparison in matrix['window_q_comparisons'].items():
                batch, miss = map(int, cell.split(':'))
                cell_cases = [case for case in matrix['cases']
                              if (case['batch'], case['miss_percent']) == (batch, miss)]
                collect_matrix(output, cell_cases, {w3_suite or 'q1': comparison}, launch_case=launch_case,
                               directory=f'staged_matrix/bs{batch}/miss{miss}')
        if args.score_reassign and args.trace_only:
            from fixed_q4_pressure_msprof import collect_matrix

            for miss in dict.fromkeys(case['miss_percent'] for case in matrix['cases']):
                cell_cases = [case for case in matrix['cases'] if case['miss_percent'] == miss]
                collect_matrix(output, cell_cases, {'score_reassign': SCORE_REASSIGN_ARMS}, launch_case=launch_case,
                               directory=f'staged_matrix/bs4/miss{miss}')
        trace = matrix.get('msprof_pair')
        if trace:
            from fixed_q4_pressure_msprof import collect_pair

            match = {case['arm']: case for case in matrix['cases']
                     if case['batch'] == trace['batch'] and case['miss_percent'] == trace['miss_percent']}
            collect_pair(output, match[trace['baseline']], match[trace['optimized']], launch_case=launch_case)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
