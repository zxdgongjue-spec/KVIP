# SPDX-License-Identifier: Apache-2.0
"""Capture one native SDK LI from a checked BS32 fixture, without LIDU or KVAF."""

import csv
from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys

from report import MAIN, SUPPORT, case_path, csv_rows, decimal_time, device_scopes, git, load, require, save, serial_label


KERNEL = 'QuantLightningIndexer|quant_lightning_indexer'
PIPES = 'cube|fixp|vector|mte1|mte2|mte3'


def collector(mode, raw, help_text):
    if mode == 'blocks':
        require('--task-block' in help_text, 'Installed msprof does not advertise --task-block')
        return ['--output=' + str(raw), '--task-time=l1', '--task-block=on',
                '--ai-core=on', '--aic-mode=task-based', '--aic-metrics=PipeUtilization']
    metrics = {'pipes': 'PipeTimeline', 'instructions': 'InstrTimeline'}
    metric = metrics.get(mode)
    require(metric, 'Choose blocks, pipes or instructions')
    required = ('--kernel-name', '--launch-count', '--replay-mode', '--warm-up', 'application', metric)
    if mode == 'instructions':
        required += ('--instr-timeline-pipe',)
    missing = [item for item in required if item.lower() not in help_text.lower()]
    require(not missing, f'Installed msOpProf lacks {missing}. Set KVIP_MSOPPROF to a compatible tool.')
    metric = re.search(re.escape(metric), help_text, flags=re.I).group()
    options = ['--output=' + str(raw), '--kernel-name=' + KERNEL, '--launch-count=8',
               '--warm-up=0', '--replay-mode=application', '--aic-metrics=Default,' + metric]
    if mode == 'instructions':
        options.append('--instr-timeline-pipe=' + PIPES)
    return options


def replay(plan_path):
    import numpy as np
    import torch
    import torch_npu

    plan = load(plan_path)
    fixture = Path(plan['fixture'])
    main = Path(plan['main'])
    sys.path[:0] = [str(main / SUPPORT), str(main / 'python')]
    from execution import native_li
    from kvip.runtime.device import query_device_resources

    batch, history, heads, queries = 32, 131072, 32, 4
    torch.npu.set_device(plan['device'])
    device = f"npu:{plan['device']}"
    resources = query_device_resources(plan['cann'], plan['device'], requested=32)
    require((resources['aic'], resources['aiv']) == (32, 64), f'Expected 32/64, got {resources}')

    def rows(array):
        value = torch.from_numpy(array).to(device)
        return value.unsqueeze(0).expand(batch, *value.shape).contiguous()

    weights = np.fromfile(fixture / 'arg2.bin', np.float32).view(np.uint32)
    native = dict(
        sparse_mode=0,
        query=rows(np.fromfile(fixture / 'arg0.bin', np.uint8).reshape(queries, heads, 128))
        .view(torch.float8_e4m3fn),
        key=rows(np.fromfile(fixture / 'arg1.bin', np.uint8).reshape(history, 128))
        .view(torch.float8_e4m3fn).reshape(-1, 128, 1, 128),
        actual_key=torch.full((batch,), history, dtype=torch.int32, device=device),
        li_query_lengths=torch.full((batch,), queries, dtype=torch.int32, device=device),
        block_table=torch.arange(batch * history // 128, dtype=torch.int32, device=device).reshape(batch, -1),
        native_inputs=dict(
            weights=rows((weights >> 16).astype(np.int16).reshape(queries, heads)).view(torch.bfloat16),
            query_scale=rows(np.fromfile(fixture / 'arg3.bin', np.float32).reshape(queries, heads)),
            key_scale=rows(np.fromfile(fixture / 'arg4.bin', np.float32)).reshape(-1, 128, 1),
        ),
    )
    torch.npu.synchronize()
    # Exactly one invocation per application replay. The compiled SDK owns tiling.
    selected = native_li(torch_npu, native).cpu().numpy().reshape(batch, queries, 2048)
    score_order = np.load(fixture / 'physical_to_logical.npy', allow_pickle=False)
    scores = np.load(fixture / 'logical_scores.npy', allow_pickle=False)[:, score_order]
    for query, values in enumerate(scores):
        cutoff = np.partition(values, -2048)[-2048]
        strict = np.count_nonzero(values > cutoff)
        for ids in selected[:, query]:
            require(np.all((ids >= 0) & (ids < history)) and len(np.unique(ids)) == 2048,
                    f'Invalid Top2048 indices for Q{query}')
            actual = values[ids]
            require(np.min(actual) == cutoff and np.count_nonzero(actual > cutoff) == strict,
                    f'Top2048 differs from checked fixture for Q{query}')
    maps = Path('/proc/self/maps').read_text().splitlines()
    mapped = sorted({line.split()[-1] for line in maps
                     if any(name in line for name in ('libopapi', 'liboptiling', 'libtorch_npu', 'libascendcl'))
                     and line.split()[-1].startswith('/')})
    toolkit = Path(plan['cann'])
    opp_path = os.environ.get('ASCEND_OPP_PATH')
    version_files = [toolkit / 'version.info', toolkit / 'aarch64-linux/ascend_toolkit_install.info']
    if opp_path:
        version_files.append(Path(opp_path) / 'version.info')
    versions = {str(path): path.read_text(errors='replace') for path in version_files if path.is_file()}
    save(plan_path.parent / f'qli-replay-{os.getpid()}.json', dict(
        correctness='PASS', li_invocations=1, device=plan['device'], resources=resources,
        selected_sha256=sha256(selected.tobytes()).hexdigest(), torch=str(torch.__version__),
        torch_npu=str(torch_npu.__version__), torch_npu_path=torch_npu.__file__, mapped_libraries=mapped,
        ascend_opp_path=opp_path, custom_opp_path=os.environ.get('ASCEND_CUSTOM_OPP_PATH'),
        toolkit_version_files=versions,
    ))


def summarize_pipe_csv(paths, output):
    rows = []
    for path in paths:
        for row in csv_rows(path):
            block = row.get('blockid')
            if not block:
                continue
            for core in ('aic', 'aiv'):
                duration = decimal_time(row.get(f'{core}timeus'))
                if duration is None or duration <= 0:
                    continue
                counters = {name: value for name, value in row.items() if name and name.startswith(core)}
                rows.append(dict(capture=str(path), core_type=core.upper(), block=block,
                                 subblock=row.get('subblockid'), execution_us=float(duration),
                                 raw_metrics=counters))
    if rows:
        with output.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return {name: len({(row['capture'], row['block'], row['subblock'])
                       for row in rows if row['core_type'] == name}) for name in ('AIC', 'AIV')}


def block_anchors(timeline, isolated):
    document = json.loads(timeline.read_text(), parse_float=Decimal)
    events = document['traceEvents'] if isinstance(document, dict) else document
    tracks = {(event.get('pid'), event.get('tid')): event.get('args', {}).get('name', '')
              for event in events if event.get('ph') == 'M' and event.get('name') == 'thread_name'}
    bounds = set() if isolated else device_scopes(timeline.parent)
    if not isolated and len(bounds) != 1:
        return []
    anchors = []
    for event in events:
        if event.get('ph') != 'X':
            continue
        label = re.sub(r'^Stream\s+\d+\s+', '', event.get('name') or '', flags=re.I)
        if serial_label(label) != 'LI Top2048':
            continue
        track = tracks.get((event.get('pid'), event.get('tid')), '')
        core_type = {'AIC Earliest': 0, 'AIC Latest': 0, 'AIV Earliest': 1, 'AIV Latest': 1}.get(track)
        stamp = decimal_time(event.get('ts'))
        if core_type is None or stamp is None or (bounds and not any(a <= stamp < b for a, b in bounds)):
            continue
        args = event.get('args', {})
        values = [args.get(key) for key in ('Physic Stream Id', 'Task Id', 'Subtask Id', 'Core Id')]
        batch_id = args.get('Batch Id')
        if all(str(value).isdigit() for value in values) and (batch_id is None or str(batch_id).isdigit()):
            stream, task, subtask, core = map(int, values)
            batch = int(batch_id) if batch_id is not None else None
            anchors.append((stamp, (stream, task, subtask, batch), core_type, core))
    return anchors


def block_ranges(database, anchors):
    resolved_keys = {}
    with sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True) as connection:
        fields = {row[1] for row in connection.execute('PRAGMA table_info(V6BlockPmu)')}
        required = {'stream_id', 'task_id', 'subtask_id', 'batch_id', 'start_time', 'duration', 'core_type', 'core_id'}
        if not required <= fields:
            return []
        rows = defaultdict(set)
        for key in dict.fromkeys(anchor[1] for anchor in anchors):
            query = '''SELECT start_time, duration, core_type, core_id FROM V6BlockPmu
                       WHERE stream_id=? AND task_id=? AND subtask_id=? AND batch_id IS ?'''
            group = list(connection.execute(query, key))
            actual_key = key
            if not group and key[3] == 0:
                # The C++ exporter renders a nullable PMU batch ID as numeric zero.
                actual_key = (*key[:3], None)
                group = list(connection.execute(query, actual_key))
            resolved_keys[key] = actual_key
            rows[actual_key].update(group)
    offsets = []
    for stamp, key, core_type, core in anchors:
        found = [start for start, _, role, number in rows[resolved_keys[key]] if (role, number) == (core_type, core)]
        require(len(found) == 1, f'Ambiguous or missing Block Detail match for {key}, core={core}')
        offsets.append(stamp - Decimal(str(found[0])) / 1000)
    require(max(offsets) - min(offsets) <= Decimal('0.005'), 'Inconsistent Block Detail clock anchors')
    # start_time is ns; duration is already us in V6BlockPmu.
    origin = min(Decimal(str(start)) for group in rows.values() for start, _, _, _ in group) / 1000
    return [dict(stream=key[0], task=key[1], subtask=key[2], batch_id=key[3], core=core,
                 core_type='AIC' if role == 0 else 'AIV',
                 start_us=float(Decimal(str(start)) / 1000 - origin),
                 duration_us=float(duration))
            for key, group in rows.items() for start, duration, role, core in sorted(group)
            if role in (0, 1) and duration > 0]


def export_blocks(timelines, output, isolated=False):
    candidates = []
    for filename in timelines:
        timeline = Path(filename)
        anchors = block_anchors(timeline, isolated)
        if not anchors:
            continue
        databases = sorted(timeline.parent.parent.glob('device_*/sqlite/metric_summary.db'))
        require(len(databases) == 1, f'Expected one profiled NPU database for {timeline}')
        ranges = block_ranges(databases[0], anchors)
        if ranges:
            candidates.append((timeline, databases[0], ranges))
    require(len(candidates) == 1, 'No unique QLI Block Detail plus V6BlockPmu record set')
    timeline, database, ranges = candidates[0]
    roles = {'AIC': 1, 'AIV': 2}
    events = [dict(ph='M', pid=pid, tid=0, name='process_name', args=dict(name=role))
              for role, pid in roles.items()]
    for role, core in sorted({(row['core_type'], row['core']) for row in ranges}):
        events.append(dict(ph='M', pid=roles[role], tid=core, name='thread_name',
                           args=dict(name=f'{role} core {core}')))
    for row in ranges:
        pid = roles[row['core_type']]
        events.append(dict(ph='X', pid=pid, tid=row['core'], name='QLI kernel block', cat='measured core lifetime',
                           ts=row['start_us'], dur=row['duration_us'], args=row))
    coverage = {role: len({row['core'] for row in ranges if row['core_type'] == role}) for role in roles}
    with (output / 'qli_core_blocks.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ranges[0]))
        writer.writeheader()
        writer.writerows(ranges)
    save(output / 'qli_core_trace.json', dict(traceEvents=events, metadata=dict(
        msprof=str(timeline), block_database=str(database), observed_cores=coverage,
        time_zero='first recorded QLI core start', stage_labels='kernel block lifecycle only',
    )))
    return coverage


def capture(main, ab, out, mode, cann, device):
    require(git(main, 'rev-parse', 'HEAD') == MAIN, 'Main serial SDK adapter revision differs')
    timing = load(ab / 'timing-summary.json')
    fixture = timing['fixture']
    require(tuple(fixture[key] for key in ('batches', 'history', 'resident', 'queries', 'index_heads',
                                           'miss_percent', 'seed', 'device')) ==
            ([32], 131072, 16384, 4, 32, 10, 43, device), 'Expected the original BS32 LI case and device')
    original = load(ab / 'provenance.json')
    require(str(cann) == original['cann'], 'Use the CANN toolkit from the original replay')
    fixture_path = case_path(ab, 'timing-1') / 'miss10/fixture'
    checksums = timing['fixture_sha256']
    names = [f'arg{i}.bin' for i in range(5)] + ['logical_scores.npy', 'physical_to_logical.npy']
    for name in names:
        require(sha256((fixture_path / name).read_bytes()).hexdigest() == checksums.get(name),
                f'Original fixture bytes differ: {name}')

    raw = out / 'raw'
    raw.mkdir()
    if mode == 'blocks' or not os.environ.get('KVIP_MSOPPROF'):
        program = shutil.which('msprof')
        require(program, 'msprof is not on PATH')
        tool = [program] if mode == 'blocks' else [program, 'op']
    else:
        program = shutil.which(os.environ['KVIP_MSOPPROF'])
        require(program, 'KVIP_MSOPPROF executable is missing')
        tool = [program]
    help_result = subprocess.run([*tool, '--help'], capture_output=True, text=True, timeout=20)
    help_text = help_result.stdout + help_result.stderr
    (out / 'profiler-help.txt').write_text(help_text)
    options = collector(mode, raw, help_text)
    config = out / 'capture.json'
    save(config, dict(main=str(main), fixture=str(fixture_path), fixture_sha256=checksums,
                      cann=str(cann), device=device, mode=mode, ab_root=str(ab)))
    command = [*tool, *options, sys.executable, '-B', '-u', __file__, 'replay', str(config)]
    save(out / 'command.json', command)
    with (out / 'profiler.log').open('w') as stream:
        subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT,
                       timeout=int(os.environ.get('KVIP_A5_TRACE_TIMEOUT', '1800')))
    receipts = [load(path) for path in out.glob('qli-replay-*.json')]
    require(receipts and all(replay['correctness'] == 'PASS' and replay['li_invocations'] == 1
                             for replay in receipts), 'No completed LI Top2048 device check')
    artifacts = [path for path in raw.rglob('*') if path.is_file()]
    paths = {
        'msprof_timeline': sorted(str(path) for path in artifacts if path.match('msprof_[0-9]*.json')),
        'block_database': sorted(str(path) for path in artifacts if path.name == 'metric_summary.db'),
        'pipe_csv': sorted(str(path) for path in artifacts if path.name == 'PipeUtilization.csv'),
        'insight': sorted(str(path) for path in artifacts if path.name == 'visualize_data.bin' and path.stat().st_size),
        'instruction_json': sorted(str(path) for path in artifacts if path.name == 'trace.json' and path.stat().st_size),
    }
    if mode == 'blocks':
        require(paths['msprof_timeline'], 'No device timeline export')
    else:
        require(paths['insight'] or paths['instruction_json'], 'No native operator pipeline artifact')
    coverage = summarize_pipe_csv(map(Path, paths['pipe_csv']), out / 'qli_core_metrics.csv')
    block_status = {}
    if mode == 'blocks':
        try:
            block_status['observed_cores'] = export_blocks(paths['msprof_timeline'], out, isolated=True)
        except (ValueError, sqlite3.Error) as error:
            block_status['error'] = str(error)
    save(out / 'qli_profile_summary.json', dict(
        correctness='PASS', capture_status='INCOMPLETE' if 'error' in block_status else 'CAPTURED',
        label='one stock SDK LI invocation per profiler application replay',
        artifacts=paths, core_metric_records=coverage, block_export=block_status,
        timed_business_stages='not emitted by the stock SDK kernel',
        trace_clock_scope='separate diagnostic replay', receipts=receipts,
    ))
    print(f'QLI_PROFILE_SUMMARY={out / "qli_profile_summary.json"}', flush=True)
    require('error' not in block_status, f'Raw profile saved; core trace incomplete: {block_status.get("error")}')


if __name__ == '__main__':
    if sys.argv[1] == 'replay':
        replay(Path(sys.argv[2]))
    elif sys.argv[1] == 'extract':
        serial, out = map(Path, sys.argv[2:])
        timelines = (serial / 'timelines.txt').read_text().splitlines()
        print('Observed QLI cores:', export_blocks(timelines, out))
    else:
        main, ab, out, mode, cann, device = sys.argv[1:]
        capture(Path(main), Path(ab), Path(out), mode, Path(cann), int(device))
