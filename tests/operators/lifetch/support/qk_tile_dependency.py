# SPDX-License-Identifier: Apache-2.0
"""Join the fixed BS32 A5 timing pass with a separate dependency replay."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys

from qk_pipeline_ab import ARMS, FIXTURE


ROWS = (0, 7, 15, 16, 23, 31)
WINDOW_STARTS = {1: 128, 2: 426, 3: 725}
K_OBSERVED = 257
FIXP_OBSERVED = 258
CREDIT_PUBLISH = 256
CREDIT_OBSERVED = 259
AIC_PHASES = {180, 183, 184, 185, 186, K_OBSERVED, FIXP_OBSERVED}
AIV_PHASES = {CREDIT_PUBLISH, CREDIT_OBSERVED}
SEMANTICS = (
    'Every per-tile number comes from a separate diagnostic replay. Observation ends '
    'are scalar fence-return upper bounds, including relay and counter-read overhead. '
    'The second observation starts only after the first returns. Its residual duration '
    'includes observer overhead and is not an independently timed retirement interval. '
    'MMAD, FIXP and credit issue scopes describe source execution. Bounds that overlap '
    'leave the readiness order unresolved. LI23 and KV ready use the independent recorder-off pass.'
)


def read_json(path):
    return json.loads(Path(path).read_text())


def require_fixed_pass(summary, protocol):
    if summary['protocol'] != protocol:
        raise ValueError(f'Expected {protocol} comparison')
    fixture = summary['fixture']
    if (any(fixture.get(key) != val for key, val in FIXTURE.items())
            or (fixture.get('history'), fixture.get('resident')) != (131072, 16384)):
        raise ValueError('Tile dependency comparison requires the checked full-length BS32 fixture')
    if [row['arm'] for row in summary['arms']] != list(ARMS):
        raise ValueError('Expected exactly the native, Q-resident and Q+K2 arms')
    expected = list(ARMS) if protocol == 'external_msprof' else [*ARMS, *reversed(ARMS)]
    if [row['arm'] for row in summary['legs']] != expected:
        raise ValueError(f'Unexpected checked leg order for {protocol}')


def index_cold_events(document):
    aic = defaultdict(list)
    aiv = defaultdict(list)
    starts = defaultdict(set)
    for event in document['traceEvents']:
        if event.get('ph') != 'X' or event.get('cat') != 'Cold Score + Service':
            continue
        args = event['args']
        row, window = args.get('request'), args.get('window')
        if row not in ROWS or window not in WINDOW_STARTS:
            continue
        phase = args.get('phase_id')
        if event.get('pid') == 1 and phase == 21:
            starts[row, window].add(args['first_tile'])
        if args.get('tile') is None:
            continue
        if event.get('pid') == 1 and phase in AIC_PHASES:
            aic[row, window, args['tile'], phase].append(event)
        if event.get('pid') == 2 and phase in AIV_PHASES:
            aiv[row, window, args['tile'], phase].append(event)
    expected = {(row, w): {tile} for row in ROWS for w, tile in WINDOW_STARTS.items()}
    if dict(starts) != expected:
        raise ValueError('Missing or unexpected per-request starting tiles for the wide Cold windows')
    return aic, aiv


def one(events, key):
    matches = events.get(key, ())
    if len(matches) != 1:
        raise ValueError(f'Expected one tile phase for {key}, got {len(matches)}')
    return matches[0]


def two_lanes(events, key):
    matches = sorted(events.get(key, ()), key=lambda event: event['tid'])
    if len(matches) != 2 or len({e['tid'] for e in matches}) != 2:
        raise ValueError(f'Expected two AIV lanes for {key}, got {len(matches)}')
    return matches


def tick(event, position):
    begin, end = event['args']['begin_tick'], event['args']['end_tick']
    if begin <= 0 or end < begin:
        raise ValueError('Invalid source clock interval')
    return begin if position == 'begin' else end


def read_boundary(aic, aiv, row, window, first, consumer, clock):
    target = first + consumer - 1
    producer = target - 2
    origin = tick(one(aic, (row, window, target - 1, 184)), 'begin')
    k_source = one(aic, (row, window, target, 183))
    fix_source = one(aic, (row, window, producer, 185))
    k_ready = one(aic, (row, window, target, K_OBSERVED))
    fix_ready = one(aic, (row, window, target, FIXP_OBSERVED))
    if len({e['tid'] for e in (k_source, fix_source, k_ready, fix_ready)}) != 1:
        raise ValueError(f'Wide owner AIC lane changed for request {row} W{window} tile {consumer}')
    fix_first = (row >= 16) != (window == 2)
    first_observer, second_observer = (fix_ready, k_ready) if fix_first else (k_ready, fix_ready)
    if tick(first_observer, 'end') > tick(second_observer, 'begin'):
        raise ValueError(f'Unexpected observer order for request {row} W{window} tile {consumer}')

    credit_source = two_lanes(aiv, (row, window, target - 4, CREDIT_PUBLISH))
    credit_ready = two_lanes(aiv, (row, window, target - 4, CREDIT_OBSERVED))
    if [e['tid'] for e in credit_source] != [e['tid'] for e in credit_ready]:
        raise ValueError(f'Credit publication and observation lanes differ for request {row} W{window}')

    us = lambda ticks: (ticks - origin) / clock
    duration = lambda e: (tick(e, 'end') - tick(e, 'begin')) / clock
    k_lower, k_upper = tick(k_source, 'begin'), tick(k_ready, 'end')
    fix_lower, fix_upper = tick(fix_source, 'begin'), tick(fix_ready, 'end')
    if k_upper < k_lower or fix_upper < fix_lower:
        raise ValueError(f'Completion observation precedes source issue for request {row} W{window}')
    readiness = 'overlapping_bounds'
    if k_lower > fix_upper:
        readiness = 'k_later_with_disjoint_bounds'
    elif fix_lower > k_upper:
        readiness = 'fixp_later_with_disjoint_bounds'

    return dict(
        request=row, window=window, aic_lane=k_ready['tid'],
        previous_tile=consumer - 1, consumer_tile=consumer, absolute_tile=target,
        fixp_producer_tile=consumer - 2, aiv_credit_return_tile=consumer - 4,
        observer_order='fixp_first' if fix_first else 'k_first',
        readiness_order=readiness,
        cube_issue_start_delta_us=us(tick(one(aic, (row, window, target, 184)), 'begin')),
        k_l0_source_start_us=us(k_lower), k_completion_observed_us=us(k_upper),
        k_observer_duration_us=duration(k_ready),
        fixp_release_source_start_us=us(fix_lower), fixp_release_observed_us=us(fix_upper),
        fixp_observer_duration_us=duration(fix_ready),
        k_minus_fixp_observed_us=(k_upper - fix_upper) / clock,
        second_observer_wait_us=duration(second_observer),
        aic_credit_wait_issue_span_us=duration(one(aic, (row, window, producer, 180))),
        aic_fixp_wait_issue_span_us=duration(one(aic, (row, window, target, 186))),
        aiv0_lane=credit_ready[0]['tid'], aiv1_lane=credit_ready[1]['tid'],
        aiv0_credit_publish_us=us(tick(credit_source[0], 'end')),
        aiv1_credit_publish_us=us(tick(credit_source[1], 'end')),
        aiv0_credit_observed_us=us(tick(credit_ready[0], 'end')),
        aiv1_credit_observed_us=us(tick(credit_ready[1], 'end')),
    )


def tile_dependencies(trace):
    document = read_json(trace)
    metadata = document['metadata']
    if (metadata.get('qk_tile_dependency') is not True or metadata.get('batch') != 32
            or tuple(metadata.get('dependency_rows', ())) != ROWS):
        raise ValueError(f'Missing fixed-cohort dependency trace metadata in {trace}')
    clock = float(metadata['counter_mhz'])
    if not 0 < clock < float('inf'):
        raise ValueError(f'Invalid source clock in {trace}')
    aic, aiv = index_cold_events(document)
    return [
        read_boundary(aic, aiv, row, window, first, consumer, clock)
        for row in ROWS
        for window, first in WINDOW_STARTS.items()
        for consumer in (5, 7)
    ]


def write_rows(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def residual_waits(rows, order):
    return [row['second_observer_wait_us'] for row in rows if row['observer_order'] == order]


def compare_observer_groups(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['arm'], row['window'], row['consumer_tile'], row['observer_order']].append(row)
    result = []
    for (arm, window, tile, order), group in sorted(groups.items()):
        last = max(group, key=lambda row: max(row['k_completion_observed_us'], row['fixp_release_observed_us']))
        result.append(dict(
            arm=arm, window=window, consumer_tile=tile, observer_order=order, requests=len(group),
            second_observer_wait_p50_us=median(row['second_observer_wait_us'] for row in group),
            second_observer_wait_max_us=max(row['second_observer_wait_us'] for row in group),
            k_minus_fixp_observed_p50_us=median(row['k_minus_fixp_observed_us'] for row in group),
            last_observed_request=last['request'],
            last_observed_dependency_us=max(last['k_completion_observed_us'], last['fixp_release_observed_us']),
        ))
    return result


def aggregate(out, timing_file, trace_file):
    timing, trace = read_json(timing_file), read_json(trace_file)
    require_fixed_pass(timing, 'event_only')
    require_fixed_pass(trace, 'external_msprof')
    if any(timing[key] != trace[key] for key in ('revision', 'fixture')):
        raise ValueError('The timing and dependency replay must use the same commit, fixture and fixed A5 card')
    traffic = timing['legs'][0]['per_request']
    comparable = (timing['traffic_match'] and trace['traffic_match']
                  and all(row['per_request'] == traffic for row in trace['legs']))
    arm_rows = []
    boundary_rows = []
    for measured, profiled, leg in zip(timing['arms'], trace['arms'], trace['legs']):
        arm = measured['arm']
        rows = tile_dependencies(leg['trace'])
        boundary_rows.extend(dict(arm=arm, **row) for row in rows)
        counts = Counter(row['readiness_order'] for row in rows)
        remaining_k = residual_waits(rows, 'fixp_first')
        remaining_fixp = residual_waits(rows, 'k_first')
        arm_rows.append(dict(
            arm=arm, traffic_match=comparable, complete_boundaries=len(rows),
            k_first_boundaries=sum(row['observer_order'] == 'k_first' for row in rows),
            li23_us=measured['li23_us'], kv_ready_p50_us=measured['kv_ready_p50_us'],
            prefetch=measured['prefetch'], final_get=measured['final_get'],
            profile_prefetch=profiled['prefetch'], profile_final_get=profiled['final_get'],
            comparison_li23_over_native=(measured['li23_us'] / timing['arms'][0]['li23_us'] if comparable else None),
            comparison_kv_ready_over_native=(
                measured['kv_ready_p50_us'] / timing['arms'][0]['kv_ready_p50_us'] if comparable else None
            ),
            k_later_with_disjoint_bounds=counts['k_later_with_disjoint_bounds'],
            fixp_later_with_disjoint_bounds=counts['fixp_later_with_disjoint_bounds'],
            overlapping_bounds=counts['overlapping_bounds'],
            k_residual_after_fixp_p50_us=median(remaining_k),
            k_residual_after_fixp_max_us=max(remaining_k),
            fixp_residual_after_k_p50_us=median(remaining_fixp),
            fixp_residual_after_k_max_us=max(remaining_fixp),
            k_first_gap_p50_us=median(
                row['k_minus_fixp_observed_us'] for row in rows if row['observer_order'] == 'k_first'
            ),
            fixp_first_gap_p50_us=median(
                row['k_minus_fixp_observed_us'] for row in rows if row['observer_order'] == 'fixp_first'
            ),
        ))
    groups = compare_observer_groups(boundary_rows)
    summary = dict(revision=timing['revision'], fixture=timing['fixture'], traffic_match=comparable,
                   timing_summary=str(timing_file), trace_summary=str(trace_file),
                   semantics=SEMANTICS, tile_timestamp_origin='preceding tile MMAD source issue begins',
                   arms=arm_rows, observer_groups=groups, boundaries=boundary_rows)
    result = out / 'qk_tile_dependencies.json'
    result.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    write_rows(out / 'qk_tile_dependencies.csv', boundary_rows)
    write_rows(out / 'qk_dependency_summary.csv', arm_rows)
    write_rows(out / 'qk_observer_groups.csv', groups)
    print(f'DEPENDENCY_SUMMARY={result} traffic_match={comparable}')
    for row in arm_rows:
        print(json.dumps(row))
    if not comparable:
        raise ValueError('Per-request prefetch/final Get traffic differs. Timing ratios withheld.')


if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit('Usage: qk_tile_dependency.py OUT TIMING_SUMMARY TRACE_SUMMARY')
    try:
        aggregate(*map(Path, sys.argv[1:]))
    except (KeyError, OSError, TypeError, ValueError) as error:
        raise SystemExit(str(error)) from error
