#!/usr/bin/env python3
"""Verify the timed main serial chain and report source spans from the fixed BS32 A/B."""
import ast
from collections import defaultdict
import csv
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median
import subprocess
import sys


SUPPORT = Path('tests/operators/lifetch/support')
MAIN = 'd7be9215060a81410d6348fac84a30099e5fba34'
WIDE = '8b0468a3ba772c1ee2b7827533449f76b15aeea3'
SERIAL_MARKER = 'LIFETCH_BS32_SERIAL_REPLAY'
SERIAL_KERNELS = {
    'LI Top2048': ('quantlightningindexer',),
    'LIDU Prepare': ('a5lidufusedbatchgetpreparemtp',),
    'KVAF BatchGet': ('kvafexecutebatchgetaivkernelv3', 'kvafexecutebatchgetaivkernelv2'),
}
WINDOW_PHASES = {
    151: 'predecessor_wait', 25: 'window_advance', 155: 'per_q_topk',
    150: 'service_post', 152: 'candidate_dedup', 153: 'descriptor_prepare',
    154: 'prefetch_wqe_submit', 223: 'prefetch_doorbell', 252: 'peer_topk_wait',
    251: 'score_suffix_wait', 253: 'publish_score_ready',
}
TERMINAL_PHASES = {
    160: 'top2048', 233: 'publish_topk_and_prepare_resolve',
    161: 'resolve_dedup', 162: 'capacity_pass', 163: 'publish_slots',
    164: 'final_wqe_write', 165: 'final_doorbell', 166: 'index_update',
    167: 'final_get_cq_wait', 168: 'prefetch_cq_join', 169: 'request_join',
}


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()


def load(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def require(condition, error):
    if not condition:
        raise ValueError(error)


def node(tree, names):
    for name in names:
        tree = next(item for item in tree.body if getattr(item, 'name', None) == name)
    return ast.dump(tree, include_attributes=False)


def prepare(main, wide, out, kvaf, cann):
    require((git(main, 'rev-parse', 'HEAD'), git(wide, 'rev-parse', 'HEAD')) == (MAIN, WIDE),
            'Unexpected source revisions')
    lidu = git(main, 'rev-parse', 'HEAD:csrc/operators/lidu')
    require(lidu == git(wide, 'rev-parse', 'HEAD:csrc/operators/lidu'), 'LIDU source differs')
    checks = {
        'execution.py': [('native_fixture',), ('native_li',), ('capture_native_get',),
                         ('NativeReplayState', 'forward'), ('NativeMtp', 'launch'),
                         ('NativeMtp', 'prepare'), ('NativeMtp', 'fetch')],
        'workloads.py': [('prepare_compact_fixture',), ('payload',)],
    }
    for file, names in checks.items():
        left, right = [ast.parse((repo / SUPPORT / file).read_text()) for repo in (main, wide)]
        for symbol in names:
            require(node(left, symbol) == node(right, symbol), f'Serial chain differs at {symbol}')
    source = wide / SUPPORT / 'execution.py'
    code = source.read_text()
    adjustments = (
        ("workers = 40 if fused and config.transport == 'urma' else 2\n    get_jettys = 2",
         "workers = 40 if fused and config.transport == 'urma' else 2\n"
         "    if not fused and getattr(config, 'qk_pipeline_arm', None) == 'serial':\n"
         "        workers = int(os.environ['KVIP_BS32_SERIAL_WORKERS'])\n    get_jettys = 2"),
        ('import nanovllm_dsa_lidu_fused_batch_get_prepare_mtp  # noqa: F401\n        import torch',
         'import nanovllm_dsa_lidu_fused_batch_get_prepare_mtp as lidu\n'
         '        import torch\n'
         "        if not Path(lidu.__file__).resolve().is_relative_to(Path(os.environ['KVIP_LIDU_ROOT']).resolve()):\n"
         "            raise RuntimeError(f'Unexpected LIDU extension: {lidu.__file__}')"),
        ('                finally:\n                    torch_npu.npu.mstx.range_end(marker_id)',
         '                    stream.synchronize()\n                finally:\n'
         '                    torch_npu.npu.mstx.range_end(marker_id)'),
        ("        replay_stage('binding and initial inputs ready')",
         "        if getattr(config, 'qk_pipeline_arm', None):\n"
         "            from hashlib import sha256\n"
         "            atomic_json(directory / 'input_state.json', {\n"
         "                key: sha256(np.ascontiguousarray(getattr(initial, key)).tobytes()).hexdigest()\n"
         "                for key in ('captured_layout', 'captured_hot_valid', 'captured_lru')\n"
         "            })\n"
         "        replay_stage('binding and initial inputs ready')"),
    )
    for before, after in adjustments:
        require(code.count(before) == 1, f'Unexpected benchmark harness near {before.splitlines()[0]}')
        code = code.replace(before, after)
    ast.parse(code)
    source.write_text(code)
    save(out / 'provenance.json', dict(
        main_serial=MAIN, wide_fused=WIDE, lidu_tree=lidu, cann=str(cann), kvaf_root=str(kvaf),
        kvaf_commit=git(kvaf, 'rev-parse', 'HEAD'), serial_workers=40, wide_workers=32,
        serial_jettys_per_worker=2, wide_get_jettys_per_worker=5,
        serial_equal_symbols=checks, harness_sha256=sha256(code.encode()).hexdigest(),
        main_serial_scope='main-equivalent timed methods and main-built LIDU, common KVAF and wide replay harness',
    ))


def case_path(out, name):
    return Path((out / f'{name}.path').read_text().strip())


def read_cases(out, stage, names, expected_order, trace=False):
    sys.path.insert(0, str(stage / SUPPORT))
    from qk_pipeline_ab import checked

    paths = [case_path(out, name) for name in names]
    arms = [checked(path) for path in paths]
    hashes = []
    for path, arm in zip(paths, arms):
        fixture = path / 'miss10/fixture'
        hashes.append({p.name: sha256(p.read_bytes()).hexdigest() for p in fixture.iterdir()
                       if p.suffix in ('.npy', '.bin') and p.is_file()})
        expected_worker_count = 40 if arm['arm'] == 'serial' else 32
        route = 'serial' if arm['arm'] == 'serial' else 'fused'
        route_dir = path / f'miss10/case-b32/{route}'
        path_result = load(route_dir / 'path_result.json')
        arm['input_state'] = load(route_dir / 'input_state.json')
        require(path_result['runtime_workers'] == expected_worker_count, f'Wrong runtime size for {path}')
    require([arm['arm'] for arm in arms] == expected_order, 'Wrong arm order')
    require(hashes[0] and all(digest == hashes[0] for digest in hashes), 'Fixture bytes differ')
    require(all(arm['input_state'][key] == arms[0]['input_state'][key] for arm in arms
                for key in ('captured_layout', 'captured_hot_valid')), 'Initial resident mapping differs')
    require(all(arm['fixture'] == arms[0]['fixture'] and arm['revision'] == WIDE
                for arm in arms), 'Arm device, fixture or harness revision differs')
    require(all(arm['protocol'] == ('external_msprof' if trace else 'event_only') for arm in arms),
            'Wrong timing protocol')
    require((arms[0]['fixture']['history'], arms[0]['fixture']['resident']) == (131072, 16384),
            'Expected full 128K history and 16K resident')
    return paths, arms, hashes[0]


def traffic(arm):
    windows = arm['prefetch_per_window']
    return dict(prefetch=sum(windows), final_get=arm['final_get'],
                total_get=sum(windows) + arm['final_get'], prefetch_per_window=windows,
                stable=arm['traffic_stable'], per_request=arm['per_request'])


def timing(out, stage):
    names = [f'timing-{i}' for i in range(1, 5)]
    _, arms, hashes = read_cases(out, stage, names, ['serial', 'native', 'native', 'serial'])
    rows = [dict(route='main_serial' if arm['arm'] == 'serial' else 'wide_fused',
                 case=arm['case'], graph_mean_p50_us=arm['kv_ready_p50_us'],
                 graph_mean_samples_us=arm['kv_ready_samples_us'],
                 input_state=arm['input_state'], separate_profiler_stage_means_us=arm['stages'],
                 **traffic(arm)) for arm in arms]
    pairs = [rows[f]['graph_mean_p50_us'] / rows[s]['graph_mean_p50_us'] for s, f in ((0, 1), (3, 2))]
    stage_deltas = []
    for s, f in ((0, 1), (3, 2)):
        serial, fused = [rows[i]['separate_profiler_stage_means_us'] for i in (s, f)]
        stage_deltas.append(dict(
            fused_hot_li23_minus_serial_li_us=fused['hot_us'] + fused['li23_us'] - serial['serial_li_us'],
            fused_terminal_minus_serial_lidu_get_us=fused['terminal_us'] - serial['serial_lidu_us']
            - serial['serial_get_us'],
        ))
    result = dict(fixture=arms[0]['fixture'], fixture_sha256=hashes,
                  timing_semantics='median of five NPU Event graph means, four complete BS32 calls per graph',
                  fused_over_serial=pairs, median_fused_over_serial=median(pairs), legs=rows,
                  initial_lru_equal=len({arm['input_state']['captured_lru'] for arm in arms}) == 1,
                  separate_profiler_stage_deltas_us=stage_deltas,
                  same_route_traffic_stable=all(
                      arms[left]['traffic_stable'] and arms[right]['traffic_stable']
                      and arms[left]['per_request'] == arms[right]['per_request']
                      for left, right in ((0, 3), (1, 2))))
    save(out / 'timing-summary.json', result)
    print(f'TIMING_SUMMARY={out / "timing-summary.json"} wide_fused/main_serial={pairs}')


def serial_label(raw):
    name = re.sub(r'[^a-z0-9]', '', raw.lower().split(':')[-1])
    return next((label for label, aliases in SERIAL_KERNELS.items()
                 if name.startswith(aliases)), None)


def write_serial_trace(found, destination, metadata):
    origin = min(start for _, start, _, _ in found)
    events = [dict(ph='X', pid=1, tid=1, name=label, cat=metadata['evidence'],
                   ts=float(start - origin), dur=float(duration), args={'kernel': kernel})
              for label, start, duration, kernel in found]
    save(destination, dict(traceEvents=events, metadata=metadata))
    return {label: interval([(e['ts'], e['ts'] + e['dur'], e['tid']) for e in events if e['name'] == label])
            for label in SERIAL_KERNELS}


def ordered_serial(found):
    ordered = sorted(found, key=lambda key: key[1])
    stage_ends = {}
    for label, start, duration, _ in ordered:
        if label in stage_ends and label != next(reversed(stage_ends)):
            return None
        if label not in stage_ends and stage_ends:
            # Task start and duration are exported separately at finite precision.
            if float(next(reversed(stage_ends.values())) - start) > 0.002:
                return None
        stage_ends[label] = max(stage_ends.get(label, start), start + duration)
    return ordered if list(stage_ends) == list(SERIAL_KERNELS) else None


def csv_rows(filename):
    with Path(filename).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames:
            reader.fieldnames = [re.sub(r'[^a-z0-9]', '', key.lower()) for key in reader.fieldnames]
            yield from reader


def decimal_time(value):
    try:
        stamp = Decimal(str(value))
    except InvalidOperation:
        return None
    return stamp if stamp.is_finite() else None


def device_scopes(directory):
    bounds = set()
    for filename in directory.glob('msprof_tx_*.csv'):
        for row in csv_rows(filename):
            if (row.get('message') or '').strip() != SERIAL_MARKER:
                continue
            begin, end = (decimal_time(row.get(key)) for key in ('devicestarttimeus', 'deviceendtimeus'))
            if begin is not None and end is not None and 0 < begin < end:
                bounds.add((begin, end))
    return bounds


def serial_trace(timelines, pmu_csv, destination):
    """Pick only device kernels contained in the measured MSTX replay range."""
    scopes_seen = 0
    marker_candidates = {}
    for filename in timelines:
        data = json.loads(Path(filename).read_text(), parse_float=Decimal)
        events = data['traceEvents'] if isinstance(data, dict) else data
        scopes = [event for event in events if event.get('name') == SERIAL_MARKER and event.get('ph') == 'X']
        scopes_seen += len(scopes)
        bounds = device_scopes(Path(filename).parent)
        if not bounds and len(scopes) == 1:
            scope = scopes[0]
            start, duration = (decimal_time(scope.get(key)) for key in ('ts', 'dur'))
            if start is not None and duration is not None and duration > 0:
                bounds.add((start, start + duration))
        hardware = {event['pid'] for event in events if event.get('ph') == 'M'
                    and event.get('name') == 'process_name'
                    and 'ascend hardware' in str(event.get('args', {}).get('name', '')).lower()}
        for begin, finish in bounds:
            matches = {}
            for event in events:
                if event.get('ph') != 'X':
                    continue
                category = str(event.get('cat', '')).lower()
                if any(token in category for token in ('cpu', 'runtime', 'python', 'host')):
                    continue
                if event.get('pid') not in hardware and not any(
                    token in category for token in ('kernel', 'device task', 'ascend hardware')
                ):
                    continue
                raw = event.get('name') or ''
                label = serial_label(raw)
                if not label:
                    continue
                start, duration = (decimal_time(event.get(key)) for key in ('ts', 'dur'))
                if start is None or duration is None or duration <= 0:
                    continue
                if begin <= start < finish and start + duration <= finish:
                    matches[event.get('pid'), event.get('tid'), label, start, duration] = raw
            found = ordered_serial([(*key[2:], raw) for key, raw in matches.items()])
            if found:
                marker_candidates[tuple(found)] = str(filename)
    if len(marker_candidates) == 1:
        found, filename = next(iter(marker_candidates.items()))
        return write_serial_trace(found, destination, dict(msprof=filename, replay=SERIAL_MARKER,
                                                          evidence='device spans in MSTX replay'))

    # Some msprof versions put MSTX and device activity in separate exports.
    # The worker captures one graph replay. Reject ambiguous graphs and eager rows.
    models = defaultdict(dict)
    for filename in pmu_csv:
        for row in csv_rows(filename):
            raw = row.get('opname') or ''
            label = serial_label(raw)
            device, model, stream_id, task = ((row.get(key) or '').strip()
                                              for key in ('deviceid', 'modelid', 'streamid', 'taskid'))
            if not label or not all(x.isdecimal() for x in (device, model, stream_id, task)):
                continue
            if int(model) >= (1 << 32) - 1:
                continue
            start, duration = (decimal_time(row.get(key)) for key in ('taskstarttimeus', 'taskdurationus'))
            if start is not None and duration is not None and duration > 0:
                # The same stream/task identity may recur in separate replays.
                # Preserve all distinct starts so repeated rounds stay ambiguous.
                tasks = models[device, model]
                task_key = stream_id, task, start
                item = (label, start, duration, raw)
                require(tasks.setdefault(task_key, item) == item, f'Inconsistent msprof task {task}')
    candidates = [(model, order) for model, rows in models.items() if (order := ordered_serial(rows.values()))]
    require(len(candidates) == 1 and len(marker_candidates) <= 1,
            f'Cannot uniquely attribute the serial msprof replay: scopes={scopes_seen}, '
            f'MSTX candidates={len(marker_candidates)}, profiled models={len(models)}, '
            f'complete models={len(candidates)}.')
    model, found = candidates[0]
    return write_serial_trace(found, destination, dict(op_summary=list(map(str, pmu_csv)), model=model,
                                                      evidence='unique non-eager graph in op_summary'))


def measured_serial_profile(path, destination):
    """Use the independent, checked torch_npu profiler capture from timing-1."""
    profile = load(path)
    timing = profile['timing']
    require(timing['timing_protocol'] == 'one_profiled_graph' and timing['graph_calls'] == len(profile['samples']),
            f'Invalid serial stage profile: {path}')
    require(len(profile['samples']) > 0 and 'error' not in profile['accounting'],
            f'Missing checked device intervals: {path}')
    sample = profile['samples'][0]
    stage_keys = dict(zip(SERIAL_KERNELS, ('li', 'lidu_prepare', 'fetch')))
    found = []
    for label, key in stage_keys.items():
        for start, end in sample['intervals_us'].get(key, []):
            require(isfinite(start) and isfinite(end) and start < end, f'Invalid interval for {key}')
            found.append((label, start, end - start, key))
    require(ordered_serial(found), f'Serial stage profile contains an incomplete invocation: {path}')
    return write_serial_trace(ordered_serial(found), destination,
                              dict(torch_npu_profile=str(path), trace=profile['trace'],
                                   invocation=sample['invocation'], graph_calls=timing['graph_calls'],
                                   evidence='independent checked torch_npu device profiler replay'))


def export_serial(serial, timing_out, destination):
    try:
        return dict(serial_business_stages=serial_trace(serial['timelines'], serial['pmu_csv'], destination))
    except ValueError as error:
        profile = case_path(timing_out, 'timing-1') / 'miss10/case-b32/serial/stage_profile/graph_profile.json'
        if not profile.is_file():
            raise
        return dict(serial_business_stages=measured_serial_profile(profile, destination),
                    serial_msprof_attribution=str(error))


def serial_only(timing_out, capture_out=None):
    capture_out = capture_out or timing_out
    _, arms, hashes = read_cases(capture_out, timing_out / 'wide-harness', ['trace-serial'], ['serial'], trace=True)
    serial = arms[0]
    timings = load(timing_out / 'timing-summary.json')
    require(timings['fixture_sha256'] == hashes and timings['fixture'] == serial['fixture'],
            'Serial capture fixture or device differs from timing')
    initial = timings['legs'][0]['input_state']
    require(all(initial[key] == serial['input_state'][key] for key in ('captured_layout', 'captured_hot_valid')),
            'Initial serial resident mapping differs from timing')
    result = dict(serial_msprof=serial['timelines'], serial_op_summary=serial['pmu_csv'],
                  serial_input_state=serial['input_state'], serial_lru_matches_timing=(
                      initial['captured_lru'] == serial['input_state']['captured_lru']),
                  serial_traffic=traffic(serial))
    result.update(export_serial(serial, timing_out, capture_out / 'serial_business_trace.json'))
    if capture_out == timing_out:
        summary = capture_out / 'trace-summary.json'
        if summary.is_file():
            existing = load(summary)
            existing.pop('serial_business_error', None)
            save(summary, existing | result)
    save(capture_out / 'serial-trace-summary.json', result)
    print(f'SERIAL_BUSINESS_TRACE={capture_out / "serial_business_trace.json"}')


def check_recapture(out, kvaf, cann, device):
    provenance = load(out / 'provenance.json')
    timings = load(out / 'timing-summary.json')
    require((provenance['main_serial'], provenance['wide_fused']) == (MAIN, WIDE),
            'Original capture source revisions differ')
    require((str(kvaf), str(cann), git(kvaf, 'rev-parse', 'HEAD')) ==
            (provenance['kvaf_root'], provenance['cann'], provenance['kvaf_commit']),
            'Recapture must use the original KVAF and CANN')
    require(timings['fixture']['device'] == int(str(device)), 'Recapture must use the original device')
    stage = out / 'wide-harness'
    require(git(stage, 'rev-parse', 'HEAD') == WIDE and
            sha256((stage / SUPPORT / 'execution.py').read_bytes()).hexdigest() == provenance['harness_sha256'],
            'Original staging harness changed')


def interval(spans):
    first, last, total = None, None, 0.0
    for start, end, _ in sorted(spans):
        first = start if first is None else first
        total += end - (start if last is None else min(end, max(start, last)))
        last = end if last is None else max(last, end)
    return dict(count=len(spans), first_us=first, last_us=last, union_us=total,
                max_lane_span_us=max((end - start for start, end, _ in spans), default=None),
                lanes=' '.join(map(str, sorted({lane for _, _, lane in spans}))))


def source_groups(events):
    groups = defaultdict(list)
    posts, completions, tails = defaultdict(list), defaultdict(list), []
    for event in events:
        args = event.get('args', {})
        if event.get('ph') != 'X' or event.get('pid') != 2 or 'phase_id' not in args:
            continue
        phase, detail = args['phase_id'], args['detail']
        span = event['ts'], event['ts'] + event['dur'], event['tid']
        if args['stage'] == 'Cold Score + Service' and phase in WINDOW_PHASES:
            if phase == 150 and detail >= 32:
                continue  # Inner FastService uses packed detail; the outer span includes it.
            request = (detail if phase in (25, 150, 151) else
                       args['request'] if phase == 155 else detail >> 24)
            groups['window', request, args['window'], WINDOW_PHASES[phase]].append(span)
        elif args['stage'] == 'Parallel Terminal' and phase in TERMINAL_PHASES:
            request, query = args['request'], args['query']
            key = request, query, args['iteration']
            if phase != 167:
                groups['terminal', request, query, TERMINAL_PHASES[phase]].append(span)
            if phase == 165:
                posts[key].append(span)
            elif phase == 167:
                completions[key].append(span)
            elif phase == 169:
                tails.append((span[1], request, query))
    transfers = []
    for (request, query, prefix), cq in sorted(completions.items()):
        doorbell = posts.get((request, query, prefix), [])
        if doorbell:
            groups['terminal', request, query, TERMINAL_PHASES[167]].extend(cq)
            post_us, cq_us = min(item[0] for item in doorbell), max(item[1] for item in cq)
            if cq_us >= post_us:
                transfers.append(dict(request=request, query=query, prefix=prefix, doorbell_us=post_us,
                                      cq_us=cq_us, doorbell_to_cq_us=cq_us - post_us))
    require(tails, 'Missing Terminal request completion spans')
    end, request, query = max(tails)
    return groups, transfers, dict(request=request, query=query, end_us=end)


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def trace(out, stage):
    paths, arms, hashes = read_cases(out, stage, ['trace-serial', 'trace-fused'], ['serial', 'native'], trace=True)
    serial, fused = arms
    timings = load(out / 'timing-summary.json')
    require(timings['fixture_sha256'] == hashes and timings['fixture'] == fused['fixture'],
            'Trace fixture differs from timing')
    data = load(fused['trace'])
    groups, transfers, tail = source_groups(data['traceEvents'])
    by_kind = {'window': [], 'terminal': []}
    for (kind, request, part, phase), spans in sorted(groups.items()):
        by_kind[kind].append(dict(request=request, **{'window' if kind == 'window' else 'query': part},
                                  phase=phase, **interval(spans)))
    require(all(by_kind.values()), 'Incomplete fused window or Terminal coverage')
    write_csv(out / 'window_service.csv', by_kind['window'])
    write_csv(out / 'terminal_queries.csv', by_kind['terminal'])
    if transfers:
        write_csv(out / 'final_get_doorbell_to_cq.csv', transfers)
    device_spans = {key: value for key, value in fused['stages'].items() if key != 'diagnostics'}
    result = dict(fixture=fused['fixture'], serial_msprof=serial['timelines'], fused_msprof=fused['timelines'],
                  serial_op_summary=serial['pmu_csv'], fused_op_summary=fused['pmu_csv'], fused_pmu=fused['pmu'],
                  fused_business_trace=fused['trace'], fused_business_envelopes=device_spans,
                  serial_input_state=serial['input_state'], fused_input_state=fused['input_state'],
                  serial_traffic=traffic(serial), fused_traffic=traffic(fused),
                  last_request_join=tail, same_request_terminal=[row for row in by_kind['terminal']
                                                                 if row['request'] == tail['request']],
                  matched_doorbell_cq_prefixes=len(transfers),
                  trace_semantics='One measured replay per arm. Nested spans and concurrent lanes can overlap.')
    try:
        result.update(export_serial(serial, out, out / 'serial_business_trace.json'))
    except ValueError as error:
        result['serial_business_error'] = str(error)
        save(out / 'trace-summary.json', result)
        raise
    save(out / 'trace-summary.json', result)
    print('TRACE_SUMMARY=', out / 'trace-summary.json', sep='')


if __name__ == '__main__':
    action, *paths = sys.argv[1:]
    {'prepare': prepare, 'timing': timing, 'trace': trace, 'serial': serial_only,
     'check-recapture': check_recapture}[action](*map(Path, paths))
