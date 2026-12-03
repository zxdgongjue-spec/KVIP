# SPDX-License-Identifier: Apache-2.0
"""A5 route comparison with 32 requests as the graph timing unit."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean, median
import sys


FIXTURE = dict(history=131072, resident=16384, queries=4, index_heads=32, miss_percent=10,
               seed=43, intermediate_fetches=4, prefetch_tokens=1024, prefetch_rank_start=1024,
               transport='urma', input='synthetic')
FILES = ('arg0.bin', 'arg1.bin', 'arg2.bin', 'arg3.bin', 'arg4.bin',
         'physical_to_logical.npy', 'logical_scores.npy')
ORDER = ('serial', 'main_split', 'native')


def split_profile(samples):
    if len(samples) != 8:
        raise ValueError('Expected eight BS16 device invocations in the profiled graph')
    pairs = []
    for first, second in zip(samples[::2], samples[1::2]):
        gap = second['start_us'] - first['end_us']
        if gap < 0:
            raise ValueError('The pair of BS16 invocations must share ordered graph execution')
        stages = dict(between_halves_us=gap, group1_score_overlaps_group0_terminal_us=0.0,
                      group0_terminal_us=first['stages_us']['topk_resolve_update'],
                      group1_li_us=sum(end - start for start, end in second['intervals_us']['li']))
        for item in (first, second):
            li = item['intervals_us']['li']
            if len(li) != 3:
                raise ValueError('Expected Hot, Threshold and Cold LI phases for main BS16')
            for key, (start, end) in zip(('hot_us', 'threshold_us', 'cold_service_us'), li):
                stages[key] = stages.get(key, 0) + end - start
            stages['terminal_us'] = stages.get('terminal_us', 0) + item['stages_us']['topk_resolve_update']
        pairs.append(stages)
    return {key: mean(row[key] for row in pairs) for key in pairs[0]}


def split_traffic(states, expected_windows=4):
    halves = []
    for state in states:
        rotating = state.rotating
        if (state.batch, rotating.rounds) != (16, expected_windows):
            raise ValueError(f'Expected BS16 with {expected_windows} actual windows per half')
        rows = rotating.rows.cpu().tolist()
        posts = rotating.final_posts[:, :, 0].cpu().tolist()
        if len(rows) != 16 or len(posts) != 16:
            raise ValueError('Incomplete BS16 traffic table')
        counts = []
        for row, final_by_q in zip(rows, posts):
            windows, prefetch, final = row[16:20], row[9], row[247]
            if min(prefetch, final, *windows, *final_by_q) < 0 or sum(windows) != prefetch or sum(final_by_q) != final:
                raise ValueError('Inconsistent main per-request Get counters')
            if expected_windows == 0 and prefetch:
                raise ValueError('Exact Get must not post a window prefetch')
            counts.append(dict(windows=windows, prefetch=prefetch, final=final))
        halves.append(counts)
    return [first + second for first, second in zip(halves[::2], halves[1::2])]


def measure_split(torch, states, stream, inputs, mode, directory, replay, graph, validate,
                  *, arm=None, diagnostic_forward=None):
    from performance import profile_graph_batch
    from reporting import timing_summary

    if len(states) != (2 if mode == 'trace' else 8):
        raise ValueError('Unexpected number of independent BS16 cache states')
    windows = 0 if arm in ('group_exact', 'group_exact_overlap') else 4
    groups = None
    parser = None
    w0_progress = False
    if arm:
        from group16_ab import OVERLAP, REQUESTS, W0, WINDOW_ARMS, exact_overlap_invocations

        if arm in WINDOW_ARMS:
            library = Path(states[0].rotating.library._name)
            receipt = json.loads(library.with_name('complete.json').read_text())
            w0_progress = receipt.get('KVIP_GROUP16_W0_PROGRESS') == 'ON'
            if w0_progress != (arm == W0):
                raise ValueError(f'W0 build option does not match {arm}: {library}')

        groups = [[int(identity[1]) for identity in state.initial.identities] for state in states]
        if any(tuple(rows) != REQUESTS[i % 2] for i, rows in enumerate(groups)):
            raise ValueError('Group16 request IDs changed or were duplicated')
        groups = groups[:2]
        if arm == OVERLAP:
            parser = exact_overlap_invocations

    def restore():
        for state in states:
            state.reset()
            state.prepare(state.initial if arm else inputs)
        stream.synchronize()

    if mode == 'trace':
        import torch_npu

        restore()
        marker = f'LIFETCH_BS32_{arm.upper()}_REPLAY' if arm else 'LIFETCH_MAIN_BS16_PLUS_BS16_REPLAY'
        marker_id = torch_npu.npu.mstx.range_start(marker, stream)
        if not marker_id:
            raise RuntimeError(f'Could not start {marker}')
        try:
            graph.replay()
        finally:
            torch_npu.npu.mstx.range_end(marker_id)
        stream.synchronize()
        graph.completed()
        validate(inputs, 'measured')
        traffic = split_traffic(states, windows)
        audit = grouped_diagnostic_replay(states, diagnostic_forward, directory, windows) if arm else None
        return dict(timing_protocol='external_msprof', replay_marker=marker, traffic=traffic, graph_calls=1,
                    actual_windows=windows, request_groups=groups, window_membership_audit=audit,
                    group16_w0_progress=w0_progress)

    start, finish = [torch.npu.Event(enable_timing=True) for _ in range(2)]
    samples, traffic = [], []
    for _ in range(5):
        restore()
        start.record(stream)
        replay()
        finish.record(stream)
        finish.synchronize()
        graph.completed()
        samples.append(start.elapsed_time(finish) * 1000 / (len(states) // 2))
        validate(inputs, 'measured')
        traffic.extend(split_traffic(states, windows))
    restore()
    profile = profile_graph_batch(torch, graph, calls=len(states) // 2 if parser else len(states),
                                  folder=directory / 'stage_profile', stream=stream, invocation_parser=parser)
    validate(inputs, 'stage_profile')
    stages = profile['stages'] if parser else split_profile(profile['samples'])
    return dict(**timing_summary(samples), timing_protocol='event_only', graph_calls=len(states) // 2,
                measured_graphs=len(samples), traffic=traffic, profiler_traffic=split_traffic(states, windows),
                stages=stages, stage_trace=profile['trace'], actual_windows=windows,
                request_groups=groups, group16_w0_progress=w0_progress)


def grouped_diagnostic_replay(states, diagnostic_forward, directory, windows):
    from diagnostics import algorithm_after, algorithm_before
    from reporting import atomic_json

    requests, terminal, service = [], [], []
    for group, state in enumerate(states):
        state.reset()
        state.forward.set_diagnostics(True)
        before = algorithm_before(state.rotating) if windows else None
        if before is not None:
            before['logical_ids'] = state.input_layout.copy()
        diagnostic_forward(state)
        if before is not None:
            result = algorithm_after(state.rotating, before, admissions=state.forward.events_src.cpu().numpy())
            if 'error' in result:
                raise ValueError(f'Prefetch identity audit failed: {result}')
            events = state.rotating.events.cpu().numpy().reshape(-1, 128).view('<u8')
            lanes = state.rotating.service_lanes
            for window in range(windows):
                for lane in range(lanes):
                    event = events[window * lanes + lane]
                    service.append(dict(group=group, window=window, lane=lane,
                                        posted_count=int(event[10]),
                                        predecessor_begin_tick=int(event[4]),
                                        advance_begin_tick=int(event[13]), advance_end_tick=int(event[14]),
                                        post_ticks=int(event[7]),
                                        first_doorbell_tick=int(event[11]) or None,
                                        last_doorbell_tick=int(event[12]) or None))
            for row in result['requests']:
                row.pop('prefetch_transfers', None)
                row['request'] = int(state.initial.identities[row['request']][1])
                requests.append(row)
        for identity, query_stamps in zip(state.initial.identities, state.forward.terminal.times.cpu().tolist()):
            terminal.append(dict(request=int(identity[1]), queries=[
                dict(query=q, count=stamp[20], get_commit_begin_tick=stamp[15],
                     get_commit_end_tick=stamp[4], final_cq_wait_begin_tick=stamp[16],
                     final_cq_wait_end_tick=stamp[24], prefetch_join_end_tick=stamp[17])
                for q, stamp in enumerate(query_stamps)
            ]))
        state.validate(state.initial)
        state.forward.set_diagnostics(False)
    result = dict(requests=requests, unused=sum(row['unused_prefetch'] for row in requests),
                  terminal=terminal, service=service, source='separate serial instrumented replay, raw device counter ticks')
    atomic_json(directory / 'group16_diagnostics.json', result)
    return result


def initialize(case, mode, device, kvaf_root, server):
    from workloads import configuration
    from reporting import atomic_json

    if mode not in ('trace', 'timing'):
        raise ValueError(f'Invalid mode {mode}')
    args = ['bench', '--batches', '16', '--device', device, '--kvaf-root', kvaf_root,
            '--kvaf-server', server, '--output', str(case),
            '--iterations', '2' if mode == 'trace' else '8', '--warmup', '0' if mode == 'trace' else '2']
    for key, value in FIXTURE.items():
        args.extend(('--' + key.replace('_', '-'), str(value)))
    config = vars(configuration(args)) | {'bs32_split_baseline': mode}
    atomic_json(case / 'config.json', {key: str(value) if isinstance(value, Path) else value
                                       for key, value in config.items()})


def checked(case, arm, mode, *, grouped=False):
    config = json.loads((case / 'config.json').read_text())
    exact = arm in ('group_exact', 'group_exact_overlap')
    expected = FIXTURE | {'intermediate_fetches': 0} if grouped and exact else FIXTURE
    if any(config[key] != value for key, value in expected.items()):
        raise ValueError(f'Unexpected fixture settings for {arm}: {case}')
    main = arm == 'main_split' or grouped
    batch = 16 if arm == 'main_split' else 32
    receipt = json.loads((case / 'worker-result.json').read_text())
    report = json.loads((case / f'miss10/case-b{batch}/report.json').read_text())
    if receipt['exit_code'] or report['execution'] != 'COMPLETED' or report['correctness'] != 'PASS':
        raise ValueError(f'Incomplete or incorrect {arm} replay: {case}')
    timing = report['timing']['native_chain' if arm == 'serial' else 'prototype_with_update']
    if grouped and (config.get('group16_arm') != arm or timing.get('request_groups') != [
        list(range(16)), list(range(16, 32))
    ] or timing.get('actual_windows') != expected['intermediate_fetches']):
        raise ValueError(f'Mismatched grouped route or request coverage for {arm}: {case}')
    if not main and (config.get('qk_pipeline_arm') != arm or timing.get('qk_pipeline_arm') != arm):
        raise ValueError(f'Mismatched wide route for {arm}: {case}')
    protocol = 'external_msprof' if mode == 'trace' else 'event_only'
    if timing['timing_protocol'] != protocol:
        raise ValueError(f'Unexpected timing protocol for {arm}')
    expected_calls = 1 if mode == 'trace' else 4
    if timing['graph_calls'] != expected_calls:
        raise ValueError(f'Unexpected logical graph size for {arm}')
    counts = timing['traffic']
    if mode == 'timing':
        if len(counts) != 20 or len(timing['samples_us']) != 5 or len(timing['profiler_traffic']) != 4:
            raise ValueError(f'Incomplete event or profiler samples for {arm}')
        counts = counts + timing['profiler_traffic']
    if not counts or any(len(call) != 32 for call in counts):
        raise ValueError(f'Incomplete traffic vectors for {arm}')
    if grouped and expected['intermediate_fetches'] == 0 and any(row['prefetch'] for call in counts for row in call):
        raise ValueError(f'Exact route posted window prefetch: {arm}')
    if mode == 'trace' and len(counts) != 1:
        raise ValueError(f'Expected one 32-request trace call for {arm}')
    timelines = sorted((case / 'msprof').rglob('msprof_[0-9]*.json'))
    if mode == 'trace' and not timelines:
        raise ValueError(f'msprof did not export a timeline for {arm}')
    if mode == 'trace' and main:
        marker = timing['replay_marker']
        names = set()
        for path in timelines:
            trace = json.loads(path.read_text())
            events = trace['traceEvents'] if isinstance(trace, dict) else trace
            names.update(event.get('name') or '' for event in events if event.get('ph') != 'M')
        if marker not in names:
            raise ValueError(f'msprof is missing {marker}: {case}')
        suffix = r'(?:_(?:mix_ai[cv]|ai[cv]|[0-9]+))*'
        for kernel in ('v9_li_kernel', 'v9_li_kernel_1', 'v9_li_kernel_2', 'v9_parallel_terminal'):
            if not any(re.fullmatch(kernel + suffix, name.lower()) for name in names):
                raise ValueError(f'msprof is missing {kernel}: {case}')
    fixture = case / 'miss10/fixture'
    if grouped and arm in ('group_window', 'group_window_w0'):
        expected_w0 = arm == 'group_window_w0'
        if timing.get('group16_w0_progress', False) is not expected_w0:
            raise ValueError(f'Unexpected compiled W0 switch for {arm}: {case}')
    return dict(arm=arm, case=str(case), timing=timing, device=config['device'],
                fixture={name: sha256((fixture / name).read_bytes()).hexdigest() for name in FILES},
                traffic_stable=all(call == counts[0] for call in counts),
                timelines=list(map(str, timelines)),
                op_summary=sorted(str(path) for path in (case / 'msprof').rglob('op_summary_*.csv')),
                business_trace=(str(case / 'lifetch_business_trace.json')
                                if (case / 'lifetch_business_trace.json').is_file() else None))


def compare(output, mode, paths):
    order = ORDER if mode == 'trace' else (*ORDER, *reversed(ORDER))
    if len(paths) != len(order):
        raise ValueError('Incomplete route comparison')
    legs = [checked(case, arm, mode) for case, arm in zip(paths, order)]
    write_comparison(output, mode, legs, ORDER)


def write_comparison(output, mode, legs, arms, *, baseline_arm='native'):
    if any(leg['fixture'] != legs[0]['fixture'] or leg['device'] != legs[0]['device'] for leg in legs):
        raise ValueError('Input fixture hashes or visible NPU differ between routes')
    rows = []
    for arm in arms:
        group = [leg for leg in legs if leg['arm'] == arm]
        times = [leg['timing'] for leg in group]
        traffic = times[0]['traffic'][0]
        stable = all(leg['traffic_stable'] and leg['timing']['traffic'][0] == traffic for leg in group)
        prefetch, final = (sum(row[key] for row in traffic) for key in ('prefetch', 'final'))
        stages = {key: median(t['stages'][key] for t in times) for key in times[0].get('stages', {})}
        if 'li23_us' in stages:
            stages['threshold_cold_service_us'] = stages['li23_us']
        elif 'threshold_us' in stages:
            stages['threshold_cold_service_us'] = stages['threshold_us'] + stages['cold_service_us']
        samples = [value for t in times for value in t.get('samples_us', [])]
        audit = times[0].get('window_membership_audit')
        unused = audit['unused'] if audit else 0 if not prefetch else None
        row = dict(arm=arm, kv_ready_p50_us=median(samples) if samples else None,
                         prefetch=prefetch, final_get=final, total_get=prefetch + final,
                         get_payload_bytes=(prefetch + final) * 656, unused_prefetch_in_audit=unused,
                         traffic_stable=stable, **stages,
                         **{f'prefetch_w{w}': sum(row['windows'][w] for row in traffic) for w in range(4)})
        if len(arms) == 2:
            calls = [call for t in times for call in t['traffic']]
            for name, getter in (
                ('prefetch_w0', lambda request: request['windows'][0]),
                ('final_get', lambda request: request['final']),
                ('total_get', lambda request: request['prefetch'] + request['final']),
            ):
                per_call = [sum(map(getter, call)) for call in calls]
                row[f'{name}_min'] = min(per_call)
                row[f'{name}_max'] = max(per_call)
        rows.append(row)
    ratios = []
    if mode == 'timing' and any(row['arm'] == baseline_arm for row in rows):
        baseline = next(row['kv_ready_p50_us'] for row in rows if row['arm'] == baseline_arm)
        delta = 'delta_vs_native_us' if baseline_arm == 'native' else 'delta_vs_baseline_us'
        for row in rows:
            row[delta] = row['kv_ready_p50_us'] - baseline
        if len(arms) == 2:
            for block in (legs[:2], legs[2:]):
                medians = {leg['arm']: median(leg['timing']['samples_us']) for leg in block}
                ratios.append(medians[arms[1]] / medians[arms[0]])
    result = dict(mode=mode, baseline_arm=baseline_arm, rows=rows, legs=legs)
    if len(arms) == 2:
        result['forward_reverse_ratios'] = ratios
        result['traffic_match'] = all(
            call == legs[0]['timing']['traffic'][0]
            for leg in legs for call in leg['timing']['traffic']
        )
    output.write_text(json.dumps(result, indent=2) + '\n')
    with output.with_suffix('.csv').open('w', newline='') as stream:
        fields = dict.fromkeys(key for row in rows for key in row)
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f'SUMMARY={output}')
    for row in rows:
        print(json.dumps(row))


if __name__ == '__main__':
    command, *args = sys.argv[1:]
    if command == 'init':
        case, *config = args
        initialize(Path(case), *config)
    elif command == 'compare':
        output, mode, *cases = args
        compare(Path(output), mode, list(map(Path, cases)))
    else:
        raise SystemExit(f'Unknown command {command}')
