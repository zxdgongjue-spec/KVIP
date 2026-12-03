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
        stages = dict(between_halves_us=gap)
        for item in (first, second):
            li = item['intervals_us']['li']
            if len(li) != 3:
                raise ValueError('Expected Hot, Threshold and Cold LI phases for main BS16')
            for key, (start, end) in zip(('hot_us', 'threshold_us', 'cold_service_us'), li):
                stages[key] = stages.get(key, 0) + end - start
            stages['terminal_us'] = stages.get('terminal_us', 0) + item['stages_us']['topk_resolve_update']
        pairs.append(stages)
    return {key: mean(row[key] for row in pairs) for key in pairs[0]}


def split_traffic(states):
    halves = []
    for state in states:
        rotating = state.rotating
        if (state.batch, rotating.rounds) != (16, 4):
            raise ValueError('Expected two 16-request halves with four windows per logical call')
        rows = rotating.rows.cpu().tolist()
        posts = rotating.final_posts[:, :, 0].cpu().tolist()
        if len(rows) != 16 or len(posts) != 16:
            raise ValueError('Incomplete BS16 traffic table')
        counts = []
        for row, final_by_q in zip(rows, posts):
            windows, prefetch, final = row[16:20], row[9], row[247]
            if min(prefetch, final, *windows, *final_by_q) < 0 or sum(windows) != prefetch or sum(final_by_q) != final:
                raise ValueError('Inconsistent main per-request Get counters')
            counts.append(dict(windows=windows, prefetch=prefetch, final=final))
        halves.append(counts)
    return [first + second for first, second in zip(halves[::2], halves[1::2])]


def measure_split(torch, states, stream, inputs, mode, directory, replay, graph, validate):
    from performance import profile_graph_batch
    from reporting import timing_summary

    if len(states) != (2 if mode == 'trace' else 8):
        raise ValueError('Unexpected number of independent BS16 cache states')

    def restore():
        for state in states:
            state.reset()
            state.prepare(inputs)
        stream.synchronize()

    if mode == 'trace':
        import torch_npu

        restore()
        marker = 'LIFETCH_MAIN_BS16_PLUS_BS16_REPLAY'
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
        return dict(timing_protocol='external_msprof', replay_marker=marker,
                    traffic=split_traffic(states), graph_calls=1)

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
        traffic.extend(split_traffic(states))
    restore()
    profile = profile_graph_batch(torch, graph, calls=len(states), folder=directory / 'stage_profile', stream=stream)
    validate(inputs, 'stage_profile')
    return dict(**timing_summary(samples), timing_protocol='event_only', graph_calls=len(states) // 2,
                measured_graphs=len(samples), traffic=traffic, profiler_traffic=split_traffic(states),
                stages=split_profile(profile['samples']), stage_trace=profile['trace'])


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


def checked(case, arm, mode):
    config = json.loads((case / 'config.json').read_text())
    if any(config[key] != value for key, value in FIXTURE.items()):
        raise ValueError(f'Unexpected fixture settings for {arm}: {case}')
    main = arm == 'main_split'
    batch = 16 if main else 32
    receipt = json.loads((case / 'worker-result.json').read_text())
    report = json.loads((case / f'miss10/case-b{batch}/report.json').read_text())
    if receipt['exit_code'] or report['execution'] != 'COMPLETED' or report['correctness'] != 'PASS':
        raise ValueError(f'Incomplete or incorrect {arm} replay: {case}')
    timing = report['timing']['native_chain' if arm == 'serial' else 'prototype_with_update']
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
    if any(leg['fixture'] != legs[0]['fixture'] or leg['device'] != legs[0]['device'] for leg in legs):
        raise ValueError('Input fixture hashes or visible NPU differ between routes')
    rows = []
    for arm in ORDER:
        group = [leg for leg in legs if leg['arm'] == arm]
        times = [leg['timing'] for leg in group]
        traffic = times[0]['traffic'][0]
        stable = all(leg['traffic_stable'] and leg['timing']['traffic'][0] == traffic for leg in group)
        prefetch, final = (sum(row[key] for row in traffic) for key in ('prefetch', 'final'))
        stages = {key: median(t['stages'][key] for t in times) for key in times[0].get('stages', {})}
        samples = [value for t in times for value in t.get('samples_us', [])]
        rows.append(dict(arm=arm, kv_ready_p50_us=median(samples) if samples else None,
                         prefetch=prefetch, final_get=final, total_get=prefetch + final,
                         traffic_stable=stable, **stages,
                         **{f'prefetch_w{w}': sum(row['windows'][w] for row in traffic) for w in range(4)}))
    output.write_text(json.dumps(dict(mode=mode, rows=rows, legs=legs), indent=2) + '\n')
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
