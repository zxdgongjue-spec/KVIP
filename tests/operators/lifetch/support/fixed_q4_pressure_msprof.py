# SPDX-License-Identifier: Apache-2.0
"""Collect two checked fixed-Q4 replays with the CANN msprof timeline."""

from contextlib import ExitStack, contextmanager
from decimal import Decimal, InvalidOperation
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


# AscendCL task timing, msproftx marks, runtime calls, and ACL calls.
DATA_TYPES = 0x0002 | 0x0080 | 0x0100 | 0x0001
STEPS = ('init', 'start', 'stop', 'destroy_config', 'finalize')
PHASES = (
    ('HOT', 'v9_li_fixed_hot', 'Hot Score'),
    ('THRESHOLD', 'v9_li_kernel_1', 'Resident Threshold'),
    ('COLD_SERVICE', 'v9_li_fixed_cold', 'Cold Score + Service'),
    ('TERMINAL', 'v9_parallel_terminal', 'Parallel Terminal'),
)
TOLERANCE = Decimal('0.001')
COMPUTE_TYPES = {'AI_CORE', 'AI_VECTOR_CORE', 'AIC', 'AIV', 'AIV_SQE', 'FUSION',
                 'MIX_AIC', 'MIX_AIV', 'KERNEL_MIX_AIC', 'KERNEL_MIX_AIV'}


@contextmanager
def scoped_msprof(prof, output, device_id):
    """Use the live ACL context and collect one already-prepared replay."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    capture = dict(api='acl.prof', output=str(output), device_id=device_id,
                   data_types=DATA_TYPES, status={})

    def checked(operation, *args):
        code = getattr(prof, operation)(*args)
        capture['status'][operation] = code
        if code != 0:
            raise RuntimeError(f'acl.prof.{operation} failed with status {code}')

    with ExitStack() as cleanup:
        checked('init', str(output))
        cleanup.callback(checked, 'finalize')
        handle = prof.create_config([device_id], 0, 0, DATA_TYPES)
        if not handle:
            raise RuntimeError('acl.prof.create_config returned no configuration')
        cleanup.callback(checked, 'destroy_config', handle)
        checked('start', handle)
        cleanup.callback(checked, 'stop', handle)
        yield capture


def _events(document):
    events = document.get('traceEvents') if isinstance(document, dict) else document
    if not isinstance(events, list):
        raise ValueError('CANN export does not contain a trace event list')
    return events


def _interval(event):
    try:
        start, duration = Decimal(str(event['ts'])), Decimal(str(event.get('dur', 0)))
    except (KeyError, InvalidOperation):
        return None
    if not start.is_finite() or not duration.is_finite() or duration < 0:
        return None
    return start, start + duration


def _launch(tasks, label):
    if not tasks:
        raise ValueError(f'Missing {label} device task')
    bounds = sorted({(begin, end) for _name, _stream, begin, end in tasks})
    begin, end = bounds[0]
    for following, finish in bounds[1:]:
        if following >= end:
            raise ValueError(f'{label} contains multiple launches')
        end = max(end, finish)
    return begin, end


def _stage_intervals(document, hot_kernel='v9_li_fixed_hot', cold_kernel='v9_li_fixed_cold',
                     threshold_kernel='v9_li_kernel_1'):
    selected = {'HOT': hot_kernel, 'COLD_SERVICE': cold_kernel, 'THRESHOLD': threshold_kernel}
    phases = tuple((stage, selected.get(stage, kernel), label) for stage, kernel, label in PHASES)
    kernels = sorted((kernel for _, kernel, _ in phases), key=len, reverse=True)
    pattern = {kernel: re.compile(re.escape(kernel) + r'(?:(?:_\d+)|(?:_mix_ai[cv])|(?:_ai[cv]))*', re.I)
               for kernel in kernels}
    mark_names = {f'KVIP_LIFETCH_{stage}_{side}' for stage, _, _ in phases for side in ('BEGIN', 'END')}
    marks, tasks = {}, []
    for event in _events(document):
        if not isinstance(event, dict):
            continue
        args = event.get('args')
        name = event.get('name')
        if not isinstance(args, dict) or not isinstance(name, str):
            continue
        device = {'Physic Stream Id', 'Task Id'}.issubset(args)
        stream = str(args.get('Physic Stream Id', event.get('tid')))
        interval = _interval(event)
        if interval is None:
            continue
        begin, end = interval
        if device and name in mark_names:
            marks.setdefault(name, set()).add((stream, str(args['Task Id']), begin))
        named = next((kernel for kernel, regex in pattern.items() if regex.fullmatch(name)), '')
        kernel_event = ('kernel' in str(event.get('cat', '')).lower()
                        or str(args.get('Task Type', '')).upper() in COMPUTE_TYPES)
        if event.get('ph') == 'X' and end > begin and (device or kernel_event):
            if 'batchput' in re.sub(r'[^a-z]', '', name.lower()):
                raise ValueError('Batch Put leaked into the scoped capture')
            if named or kernel_event:
                tasks.append((named, stream, begin, end))

    marked = mark_names == marks.keys()
    if marks and not marked:
        raise ValueError('Missing one or more device fusion marks')
    if marked and (any(len(copies) != 1 for copies in marks.values())
                   or len({stream for copies in marks.values() for stream, _task, _ts in copies}) != 1):
        raise ValueError('Device fusion marks do not identify one replay stream')
    intervals = []
    last_end = Decimal('-Infinity')
    for stage, kernel, label in phases:
        named = [row for row in tasks if row[0] == kernel]
        if marked:
            stream, _task, opening = next(iter(marks[f'KVIP_LIFETCH_{stage}_BEGIN']))
            _stream, _task, closing = next(iter(marks[f'KVIP_LIFETCH_{stage}_END']))
            if closing <= opening or opening < last_end - TOLERANCE:
                raise ValueError(f'{label} device marks are out of order')
            enclosed = [row for row in tasks if row[1] == stream
                        and opening <= row[2] + TOLERANCE and row[3] <= closing + TOLERANCE]
            if any(row not in enclosed for row in named) or any(row[0] not in ('', kernel) for row in enclosed):
                raise ValueError(f'{label} device marks enclose the wrong task')
            begin, end = _launch(named or enclosed, label)
            last_end = closing
        else:
            begin, end = _launch(named, label)
            if begin < last_end - TOLERANCE:
                raise ValueError(f'{label} precedes the previous fusion stage')
            last_end = end
        row = dict(stage=stage, kernel=kernel, name=label, begin_us=float(begin),
                   end_us=float(end), duration_us=float(end - begin))
        if marked:
            row.update(stream_id=stream, begin_mark_us=float(opening), end_mark_us=float(closing))
        intervals.append(row)
    return intervals


def _export(profiler, directory, log):
    profiles = sorted(path for path in directory.glob('PROF_*') if path.is_dir())
    with log.open('w') as stream:
        for profile in profiles:
            if not any(profile.rglob('msprof_*.json')):
                subprocess.run([profiler, '--export=on', f'--output={profile}'], check=True,
                               stdout=stream, stderr=subprocess.STDOUT, timeout=300)
    paths = sorted(path for profile in profiles for path in profile.rglob('msprof_*.json'))
    if not paths:
        raise RuntimeError(f'No CANN timeline was exported, see {log}')
    return paths


def _overlay(events, intervals, caption, pid, offset):
    events.append(dict(name='process_name', ph='M', pid=pid, tid=0, args={'name': caption}))
    for row in intervals:
        events.append(dict(name=row['name'], cat='KVIP LIFetch', ph='X', pid=pid, tid=0,
                           ts=row['begin_us'] - offset, dur=row['duration_us'], args=row))


def _device_handoffs(intervals):
    handoffs = []
    for left, right in zip(intervals, intervals[1:]):
        begin, end = left['end_us'], right['begin_us']
        row = dict(name=f"{left['name']} to {right['name']}", begin_us=begin, end_us=end,
                   duration_us=end - begin)
        if 'end_mark_us' in left:
            end_mark, begin_mark = left['end_mark_us'], right['begin_mark_us']
            row.update(stream_id=left['stream_id'], prior_end_mark_us=end_mark, next_begin_mark_us=begin_mark,
                       kernel_to_end_mark_us=end_mark - begin, between_marks_us=begin_mark - end_mark,
                       begin_mark_to_kernel_us=end - begin_mark)
        handoffs.append(row)
    return handoffs


def _label_capture(paths, route, caption, case, save):
    failures = {}
    for path in paths:
        try:
            vendor = json.loads(path.read_text())
            intervals = _stage_intervals(
                vendor, case.get('hot_kernel', 'v9_li_fixed_hot'), case.get('cold_kernel', 'v9_li_fixed_cold'),
                case.get('threshold_kernel', 'v9_li_kernel_1'))
        except (ValueError, OSError) as error:
            failures[str(path)] = str(error)
            continue
        events = list(_events(vendor))
        used = {str(row.get('pid')) for row in events if isinstance(row, dict)}
        pid = 2000000
        while str(pid) in used:
            pid += 1
        _overlay(events, intervals, caption, pid, 0)
        handoffs = _device_handoffs(intervals)
        events.append(dict(name='thread_name', ph='M', pid=pid, tid=1,
                           args={'name': 'Kernel handoffs | CANN device task clock'}))
        for row in handoffs:
            if row['duration_us'] > 0:
                events.append(dict(name=row['name'], cat='KVIP device handoff', ph='X', pid=pid, tid=1,
                                   ts=row['begin_us'], dur=row['duration_us'], args=row))
        view = dict(vendor) if isinstance(vendor, dict) else {}
        view['traceEvents'] = events
        trace = route / 'lifetch_msprof_trace.json'
        save(trace, view)
        (route / 'msprof_trace.json').symlink_to(trace.name)
        attribution_source = 'device_marks' if 'begin_mark_us' in intervals[0] else 'kernel_names'
        return dict(attribution='VERIFIED', attribution_source=attribution_source, trace=str(trace),
                    intervals=intervals, device_handoffs=handoffs)
    # Preserve the vendor trace even if CANN did not expose attributable names.
    return dict(attribution='UNATTRIBUTED', errors=failures)


def _source_comparison(captures):
    events = []
    for index, (label, capture) in enumerate(captures.items()):
        doc = json.loads(Path(capture['business_trace']).read_text())
        title = label if label == capture["arm"] else f'{label}: {capture["arm"]}'
        for event in doc['traceEvents']:
            remapped = dict(event, pid=event['pid'] + 16 * index)
            if event['name'] == 'process_name':
                remapped['args'] = dict(event['args'], name=f"{title} | {event['args']['name']}")
            events.append(remapped)
    return dict(traceEvents=events, displayTimeUnit='us',
                metadata=dict(alignment='Independent staged replay clocks aligned at their first recorded scope',
                              routes={label: capture['business_trace'] for label, capture in captures.items()}))


def _profiler_path():
    profiler = shutil.which(os.environ.get('KVIP_MSPROF', 'msprof'))
    if not profiler:
        raise FileNotFoundError('msprof is missing from the active CANN environment')
    return profiler


def last_window_scope_metrics(report, counts):
    """Report wall-clock envelopes across AIVs for the W3 source scopes."""
    epoch = report['windows'] - 1
    stages = {stage['phase_id']: stage for stage in report['stages']
              if stage['kernel_id'] == 22 and stage['window_epoch'] == epoch}
    metrics = dict(window_epoch=epoch, query_workers_per_request=report['q_workers'])
    for phase, label in ((155, 'top2048'), (252, 'join'), (154, 'wqe_submit'), (255, 'dispatch')):
        scope = stages.get(phase)
        metrics[f'{label}_envelope_us'] = scope['envelope_us'] if scope else None
        metrics[f'{label}_max_core_us'] = scope['max_core_envelope_us'] if scope else None
        metrics[f'{label}_events'] = scope['events'] if scope else 0
        metrics[f'{label}_aivs'] = scope['logical_aiv_lanes'] if scope else 0
    metrics['window_prefetch'] = sum(request['prefetch_per_window'][epoch] for request in counts[0])
    return metrics


def last_window_q_requests(trace, batch, epoch):
    """Extract comparable W3 handoffs on the source clock, starting at Cold."""
    cold = [event for event in trace['traceEvents']
            if event['ph'] == 'X' and event['args'].get('kernel_id') == 22]
    start = min(event['args']['begin_tick'] for event in cold if event['args']['phase_id'] == 1)
    mhz = trace['metadata']['counter_mhz']
    scopes, by_lane = {}, {}
    for event in cold:
        args = event['args']
        if args['iteration'] != epoch:
            continue
        phase = args['phase_id']
        for index, key in ((scopes, (phase, args['detail'])), (by_lane, (phase, event['tid']))):
            previous = index.get(key)
            if previous is None or previous['args']['end_tick'] < args['end_tick']:
                index[key] = event

    def elapsed(event, tick):
        return (event['args'][tick] - start) / mhz if event else None

    def latest(events):
        return max(events, key=lambda event: event['args']['end_tick'], default=None)

    for request in range(batch):
        q3 = request * 4 + 3
        query_ids = range(q3 - 3, q3 + 1)
        topk, worker = (scopes.get((phase, q3)) for phase in (155, 253))
        owner = scopes[150, request]
        placement = worker or topk
        if placement is None:
            raise ValueError(f'Missing W{epoch} Q3 placement for request {request}')
        lane, raw_core = placement['tid'], placement['args']['raw_core_id']
        score = by_lane.get((22, lane))
        wait = scopes.get((254, q3))
        if worker and wait is None:
            # Static paired workers may wait once for two Qs in this request.
            wait = next((event for q in query_ids if (event := scopes.get((254, q)))
                         and event['tid'] == lane), None)
        queries = [scopes[253, q] for q in query_ids if (253, q) in scopes]
        tail = latest(queries)
        row_flush = scopes.get((244, request))
        writeback = row_flush or latest(scopes[202, q] for q in query_ids if (202, q) in scopes)
        writeback_source = ('serial_row_flush' if row_flush else 'per_query_mte3') if writeback else None
        row = dict(request=request, owner_aiv=owner['tid'], q3_aiv=lane, q3_raw_core=raw_core,
                   q3_aiv_score_request=score['args']['detail'] if score else None,
                   q3_wait_for_query=wait['args']['detail'] % 4 if wait else None,
                   last_worker_query=tail['args']['detail'] % 4 if tail else None,
                   last_worker_aiv=tail['tid'] if tail else None,
                   last_worker_raw_core=tail['args']['raw_core_id'] if tail else None,
                   last_worker_end_us=elapsed(tail, 'end_tick'),
                   query_worker_aivs=len({item['tid'] for item in queries}) if queries else 1,
                   last_q_writeback_source=writeback_source,
                   last_q_writeback_query=writeback['args']['detail'] % 4 if writeback and not row_flush else None,
                   last_q_writeback_aiv=writeback['tid'] if writeback else None,
                   last_q_writeback_raw_core=writeback['args']['raw_core_id'] if writeback else None)
        stages = (('q3_score_scan', score), ('q3_score_drain', by_lane.get((237, lane))),
                  ('owner_snapshot', scopes.get((251, request))), ('q3_wait_for_snapshot', wait),
                  ('q3_top2048', topk), ('q3_last_mte3', scopes.get((202, q3))), ('q3_worker', worker),
                  ('last_q_writeback', writeback), ('join', scopes.get((252, request))),
                  ('wqe', scopes.get((154, request))),
                  ('service', owner))
        for label, event in stages:
            row[f'{label}_start_us'] = elapsed(event, 'begin_tick')
            row[f'{label}_end_us'] = elapsed(event, 'end_tick')
            row[f'{label}_duration_us'] = ((event['args']['end_tick'] - event['args']['begin_tick']) / mhz
                                           if event else None)
        yield row


def collect_arm(route, label, case, *, launch_case, profiler):
    """Produce a standalone checked business trace and CANN timeline."""
    from fixed_q4_combo_a5 import read_counters
    from reporting import atomic_json

    raw = route / 'msprof'
    raw.mkdir(parents=True)
    print(f'Collecting one msprof replay for {label} {case["arm"]}', flush=True)
    row = launch_case(case, route / 'worker', env={'KVIP_FIXED_Q4_PRESSURE_PROFILE': str(raw)})
    receipt = raw / 'capture.json'
    check = json.loads(receipt.read_text())
    if check.get('correctness') != 'PASS' or check.get('status') != dict.fromkeys(STEPS, 0):
        raise ValueError(f'Unchecked scoped replay for {label}, see {receipt}')
    timelines = _export(profiler, raw, route / 'msprof-export.log')
    capture = dict(arm=case['arm'], receipt=str(receipt), raw=[str(path) for path in timelines],
                   fixture_sha256=row['fixture_sha256'], library_sha256=row['library_sha256'])
    cycle_report = raw / 'window_cycles.json'
    detail = json.loads(cycle_report.read_text())
    trace_counts = read_counters(
        [{'accounting': {'invocation': 0}, 'algorithm': detail['algorithm']}], case, 1
    )
    stage_report = route / 'baseline_stage_report.json'
    stage_trace = route / 'baseline_stage_trace.json'
    stage_raw = route / 'baseline_stage_trace.bin'
    report = json.loads(stage_report.read_text())
    if (report.get('correctness') != 'PASS' or report.get('execution') != 'COMPLETED'
            or report.get('traced_invocations') != 1 or not stage_raw.is_file()
            or (report['total_prefetch'], report['total_final_get']) != (
                detail['algorithm']['totals']['prefetch'], detail['algorithm']['totals']['final'])):
        raise ValueError(f'Unchecked staged capture for {label}, see {stage_report}')
    if 'expected_cold_score_groups_by_window' in case:
        observed = report['cold_score_groups_by_window']
        if observed != case['expected_cold_score_groups_by_window']:
            raise ValueError(f'Unexpected active Cold Score groups {observed} for {label}, see {stage_report}')
        capture['cold_score_groups_by_window'] = observed
    if case.get('measure_last_window_q'):
        capture['last_window_q'] = last_window_scope_metrics(report, trace_counts)
    if case.get('measure_last_window_q_requests'):
        trace = json.loads(stage_trace.read_text())
        capture['last_window_q_requests'] = list(last_window_q_requests(trace, case['batch'], report['windows'] - 1))
    business = route / 'lifetch_business_trace.json'
    shutil.copyfile(stage_trace, business)
    capture.update(q_policy=report['q_policy'], hot_score_groups=report['hot_score_groups'],
                   cold_score_groups=report['cold_score_groups'], total_prefetch=report['total_prefetch'],
                   total_final_get=report['total_final_get'], window_cycles=str(cycle_report),
                   business_trace=str(business),
                   stage_report=str(stage_report), stage_trace=str(stage_trace), stage_raw=str(stage_raw))
    capture.update(_label_capture(timelines, route, label, case, atomic_json))
    handoff_report = route / 'lifetch_handoff_report.json'
    atomic_json(handoff_report, dict(source_clock=report['clock'], source_handoffs=report['source_handoffs'],
                                     device_clock='CANN msprof device task timestamps',
                                     device_attribution=capture.get('attribution_source'),
                                     device_handoffs=capture.get('device_handoffs', [])))
    capture['handoff_report'] = str(handoff_report)
    atomic_json(route / 'capture_summary.json', capture)
    path = capture.get('trace', capture['raw'][0])
    print(f'{label} staged business trace: {business}', flush=True)
    print(f'{label} msprof trace: {path}', flush=True)

    return capture, row, trace_counts


def _write_last_window_q_summary(matrix, captures, rows):
    metrics, requests = [], []
    for arm, capture in captures.items():
        if 'last_window_q' not in capture:
            continue
        row = rows[arm]
        terminal = next((stage['duration_us'] for stage in capture.get('intervals', [])
                         if stage['stage'] == 'TERMINAL'), None)
        arm_requests = capture.get('last_window_q_requests', ())
        writeback = max((request for request in arm_requests if request['last_q_writeback_end_us'] is not None),
                        key=lambda request: request['last_q_writeback_end_us'], default={})
        completions = {
            f'last_{stage}_end_us': max((request[f'{stage}_end_us'] for request in arm_requests
                                       if request[f'{stage}_end_us'] is not None), default=None)
            for stage in ('join', 'wqe', 'service')
        }
        metrics.append(dict(batch=row['batch'], miss_percent=row['miss_percent'], arm=arm,
                            **capture['last_window_q'], marked_terminal_us=terminal,
                            marked_prefetch=capture['total_prefetch'], marked_final_get=capture['total_final_get'],
                            unmarked_kv_ready_us=row['kv_ready_us'],
                            last_q_writeback_request=writeback.get('request'),
                            **{key: writeback.get(key) for key in ('last_q_writeback_end_us',
                                                                  'last_q_writeback_query',
                                                                  'last_q_writeback_aiv',
                                                                  'last_q_writeback_raw_core',
                                                                  'last_q_writeback_source')},
                            **completions))
        requests.extend(dict(batch=row['batch'], miss_percent=row['miss_percent'], arm=arm, **request)
                        for request in arm_requests)
    if not metrics:
        return
    report = matrix / 'last_window_q.csv'
    with report.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    print(f'Last-window Top2048, join, WQE and Terminal: {report}', flush=True)
    if requests:
        report = matrix / 'last_window_q_requests.csv'
        with report.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(requests[0]))
            writer.writeheader()
            writer.writerows(requests)
        print(f'Last-window query placement and handoff by request: {report}', flush=True)


def collect_matrix(output, cases, comparisons, *, launch_case, directory='staged_matrix'):
    from fixed_q4_combo_a5 import match_counts
    from reporting import atomic_json

    profiler = _profiler_path()
    matrix = Path(output).resolve() / directory
    matrix.mkdir(parents=True)
    captures, rows, counters, groups = {}, {}, {}, {}
    for case in cases:
        arm = case['arm']
        captures[arm], rows[arm], counters[arm] = collect_arm(
            matrix / arm, arm, case, launch_case=launch_case, profiler=profiler)
        atomic_json(matrix / 'captures.json', captures)
        for field in ('fixture_sha256', 'library_sha256'):
            if len({row[field] for row in rows.values()}) != 1:
                raise ValueError(f'Staged routes used different {field}')
        for group, arms in comparisons.items():
            if group in groups or not all(name in captures for name in arms):
                continue
            arm_captures = {name: captures[name] for name in arms}
            view = matrix / f'comparison_{group}_trace.json'
            atomic_json(view, _source_comparison(arm_captures))
            base = arms[0]
            groups[group] = dict(baseline=base, comparison_trace=str(view),
                                 profiler_get_match={name: match_counts(counters[base], counters[name])
                                                     for name in arms[1:]})
            print(f'Open {group} staged comparison: {view}', flush=True)

        # Keep independent results even if a subsequent experimental arm fails.
        measurements = {name: {key: row[key] for key in ('kv_ready_us', 'hot_us', 'threshold_us',
                        'cold_service_us', 'terminal_us', 'prefetch_per_call', 'final_get_per_call')}
                        for name, row in rows.items()}
        atomic_json(matrix / 'comparison.json', dict(groups=groups, routes=captures,
                    single_unmarked_graph_per_arm=measurements, marked_counts=counters))
    _write_last_window_q_summary(matrix, captures, rows)
    if any(capture['attribution'] != 'VERIFIED' for capture in captures.values()):
        raise ValueError(f'A full capture requires attributable CANN device stages, see {matrix / "comparison.json"}')


def collect_pair(output, baseline_case, optimized_case, *, launch_case, profiler=None):
    """Run one selected case per route, then publish raw and compared traces."""
    from fixed_q4_combo_a5 import match_counts
    from reporting import atomic_json

    profiler = profiler or _profiler_path()
    geometry = ('batch', 'miss_percent', 'windows', 'score_groups', 'cold_score_groups',
                'service_lanes', 'q_workers')
    if any(baseline_case[key] != optimized_case[key] for key in geometry):
        raise ValueError('msprof pair requires the same fixture and launch geometry')
    pair = Path(output).resolve() / 'msprof_pair'
    pair.mkdir()
    captures, rows, trace_counts = {}, [], []
    for label, case in (('baseline', baseline_case), ('optimized', optimized_case)):
        captures[label], row, counts = collect_arm(pair / label, label, case, launch_case=launch_case,
                                                  profiler=profiler)
        rows.append(row)
        trace_counts.append(counts)

    for field in ('fixture_sha256', 'library_sha256'):
        if rows[0][field] != rows[1][field]:
            raise ValueError(f'msprof routes used different {field}')
    summary = dict(batch=baseline_case['batch'], miss_percent=baseline_case['miss_percent'],
                   fixture_sha256=rows[0]['fixture_sha256'], library_sha256=rows[0]['library_sha256'],
                   profiler_get_match=match_counts(*trace_counts),
                   unmarked_graph_get_match=match_counts(rows[0]['counts'], rows[1]['counts']), **captures)
    view = pair / 'comparison_trace.json'
    atomic_json(view, _source_comparison(captures))
    summary['comparison_trace'] = str(view)
    print(f'Open full staged comparison: {view}', flush=True)
    if all(capture['attribution'] == 'VERIFIED' for capture in captures.values()):
        base, optimized = (capture['intervals'] for capture in captures.values())
        comparison = [dict(stage=before['name'], baseline_us=before['duration_us'],
                           optimized_us=after['duration_us'],
                           savings_us=before['duration_us'] - after['duration_us'])
                      for before, after in zip(base, optimized, strict=True)]
        with (pair / 'comparison.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(comparison[0]))
            writer.writeheader()
            writer.writerows(comparison)
        events = []
        for pid, (label, capture) in enumerate(captures.items(), 1):
            intervals = capture['intervals']
            _overlay(events, intervals, f'{label}: {capture["arm"]}', pid, intervals[0]['begin_us'])
        kernel_view = pair / 'kernel_comparison_trace.json'
        atomic_json(kernel_view, dict(traceEvents=events, displayTimeUnit='us'))
        summary.update(comparison=comparison, kernel_comparison_trace=str(kernel_view))
    else:
        print('Raw msprof and staged source files saved. At least one CANN replay lacks attributable stages.',
              flush=True)
    atomic_json(pair / 'comparison.json', summary)
    if any(capture['attribution'] != 'VERIFIED' for capture in captures.values()):
        raise ValueError(f'A full capture requires attributable CANN device stages, see {pair / "comparison.json"}')
    return summary
