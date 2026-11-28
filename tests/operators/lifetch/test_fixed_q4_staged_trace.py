# SPDX-License-Identifier: Apache-2.0
"""Check the per-core ring decoder and preservation of the paired trace tracks."""

import json
from pathlib import Path
import struct
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / 'support'))
from fixed_q4_pressure_msprof import PHASES, _label_capture, _source_comparison
from fixed_q4_staged_trace import CAPACITY, EVENT, HEADER_BYTES, LANE_BYTES, LANES, MAGIC, VERSION, decode, render, verify


def test_staged_ring_preserves_core_roles_and_detects_overflow():
    stride = LANE_BYTES + CAPACITY * EVENT.size
    data = bytearray(HEADER_BYTES + LANES * stride)
    struct.pack_into('<Q4I', data, 0, MAGIC, VERSION, LANES, CAPACITY, EVENT.size)
    for lane, phase in ((0, 191), (64, 184)):
        offset = HEADER_BYTES + lane * stride
        struct.pack_into('<2I', data, offset, 1, 0)
        EVENT.pack_into(data, offset + LANE_BYTES, 100, 105, 78, 22, phase, 0, 0, 1, 0, 1, 0, 0)
    result = decode(data)
    assert [(item['core_type'], item['phase'], item['core']) for item in result] == [
        ('AIV', 191, 78), ('AIC', 184, 78),
    ]
    struct.pack_into('<2I', data, HEADER_BYTES + 64 * stride, 1, 1)
    with pytest.raises(ValueError, match='overflow at lane 64'):
        decode(data)


@pytest.mark.parametrize('marked', (False, True))
def test_pair_preserves_vendor_payload_and_all_source_lane_events(tmp_path, marked):
    kernels = ('v9_li_fixed_hot', 'v9_li_kernel_1', 'v9_li_fixed_cold', 'v9_parallel_terminal')
    timeline = tmp_path / 'msprof_1.json'
    sentinel = dict(ph='X', ts=1001, dur=0.1, pid=9, tid=2, name='ACL wait', cat='ACL', args={})
    vendor = [sentinel, *(dict(name=kernel, ph='X', cat='Kernel', pid=10, tid=2,
                              ts=1000 + n * 20, dur=8, args={}) for n, kernel in enumerate(kernels))]
    if marked:
        for index, (stage, _, _) in enumerate(PHASES):
            for side, delta in (('BEGIN', -1), ('END', 9)):
                vendor.append(dict(ph='i', s='t', ts=1000 + index * 20 + delta, pid=10, tid=2,
                                   name=f'KVIP_LIFETCH_{stage}_{side}',
                                   args={'Physic Stream Id': 2, 'Task Id': index * 2 + (side == 'END')}))
        for task in vendor[1:5]:
            task['args']['Physic Stream Id'] = 2
    timeline.write_text(json.dumps(dict(traceEvents=vendor)))
    source = [dict(lane=0, block=0, subblock=0, core=78, phase=1,
                   kernel=k, begin=100 + 50 * k, end=120 + 50 * k, detail=0,
                   core_type='AIV', iteration=0) for k in range(20, 24)]
    source.append(dict(source[2], phase=192, iteration=2, begin=1201, end=1209))
    captures = {}
    for label in ('baseline', 'optimized'):
        path = tmp_path / label
        path.mkdir()
        capture = _label_capture([timeline], path, label, {}, lambda p, x: p.write_text(json.dumps(x)))
        assert capture['attribution'] == 'VERIFIED'
        rendered = json.loads(Path(capture['trace']).read_text())
        assert rendered['traceEvents'][:len(vendor)] == vendor
        assert len(capture['device_handoffs']) == 3
        assert capture['attribution_source'] == ('device_marks' if marked else 'kernel_names')
        if marked:
            handoff = capture['device_handoffs'][0]
            assert (handoff['kernel_to_end_mark_us'], handoff['between_marks_us'],
                    handoff['begin_mark_to_kernel_us'], handoff['stream_id']) == (1, 10, 1, '2')
        document, _ = render(source, 50)
        assert any(event.get('args', {}).get('phase_id') == 192 for event in document['traceEvents'])
        business = path / 'lifetch_business_trace.json'
        business.write_text(json.dumps(document))
        captures[label] = dict(capture, arm=label, business_trace=str(business))
    compared = _source_comparison(captures)
    spans = [event for event in compared['traceEvents'] if event.get('args', {}).get('phase_id') == 192]
    assert len(spans) == 2 and len({event['pid'] for event in spans}) == 2
    assert spans[0]['ts'] == spans[1]['ts']


def test_four_phase_only_capture_is_rejected():
    with pytest.raises(ValueError, match='Hot Score missing staged scopes'):
        verify([], batch=4, windows=4, service_lanes=4, hot_groups=32, cold_groups=32, prefetch=1, final_get=1)


def test_staged_suite_keeps_q_policy_and_cold_split_separate():
    from fixed_q4_combo import supports_pressure_arm
    from fixed_q4_combo_a5 import staged_suite

    cases, comparisons = staged_suite('all', 15, 4)
    arms = {case['arm']: case for case in cases}
    assert len(arms) == len(cases) == 7
    assert [arms[arm]['q_policy'] for arm in comparisons['q1']] == ['none', 'last', 'all_cold', 'all_windows']
    assert {arms[arm]['cold_score_groups'] for arm in comparisons['q1']} == {32}
    assert [arms[arm]['cold_score_groups'] for arm in comparisons['cold']] == [32, 16, 8]
    assert {arms[arm]['q_policy'] for arm in comparisons['cold']} == {'last'}
    assert all(supports_pressure_arm(case['binding_arm'], case['pressure_mode']) for case in cases)
    assert not supports_pressure_arm('fixed_q4', 'all_cold_q1')
    native = arms['native_p2_q4']
    assert (native['score_groups'], native['cold_score_groups'], native['hot_kernel'], native['cold_kernel']) == (
        8, 8, 'v9_li_kernel', 'v9_li_kernel_2')


@pytest.mark.parametrize(('policy', 'epochs'), [
    ('none', ()), ('last', (3,)), ('all_cold', (1, 2, 3)), ('all_windows', (0, 1, 2, 3)),
])
def test_window_q_coverage_rejects_missing_or_wrong_epoch(policy, epochs):
    events = []

    def add(kernel, phase, lane=0, epoch=0, detail=0):
        events.append(dict(kernel=kernel, phase=phase, lane=lane, iteration=epoch, detail=detail))

    mixes = [*range(64), *range(64, 96)]
    for kernel, lanes in ((20, mixes), (21, range(16)), (22, mixes), (23, range(16))):
        for lane in lanes:
            add(kernel, 1, lane)
    for phase in (2, 21, 22, 183, 184, 185, 191, 192):
        add(20, phase)
    for phase in (2, 23, 196, 197, 198):
        add(21, phase)
    for phase in (2, 25, 151, 152, 155, 183, 184, 185, 191):
        add(22, phase)
    for phase in (2, 160, 161, 163, 166, 169, 210, 213, 214, 216):
        add(23, phase)
    for window in range(4):
        for row in range(4):
            add(22, 150, lane=row * 4, epoch=window, detail=row)
        if window:
            for phase in (21, 22, 180, 192, 218):
                add(22, phase, epoch=window)
    for window in epochs:
        for row in range(4):
            add(22, 251, lane=row * 4, epoch=window, detail=row)
            add(22, 252, lane=row * 4, epoch=window, detail=row)
            for query in range(4):
                add(22, 253, lane=row * 4 + query, epoch=window, detail=row * 4 + query)
                if query:
                    add(22, 254, lane=row * 4 + query, epoch=window, detail=row * 4 + query)
    options = dict(batch=4, windows=4, service_lanes=4, hot_groups=32, cold_groups=32, prefetch=0, final_get=0)
    verify(events, q_policy=policy, **options)
    if epochs:
        wrong = [dict(event, lane=0) if event['phase'] == 253 else event for event in events]
        with pytest.raises(ValueError, match='requires four distinct AIVs'):
            verify(wrong, q_policy=policy, **options)
        events.pop()
    else:
        add(22, 253, epoch=3, detail=0)
    with pytest.raises(ValueError, match='disagrees with Q1 policy'):
        verify(events, q_policy=policy, **options)


def test_native_baseline_distinguishes_numbered_kernel_stems():
    from fixed_q4_pressure_msprof import _stage_intervals

    kernels = ('v9_li_kernel', 'v9_li_kernel_1', 'v9_li_kernel_2', 'v9_parallel_terminal')
    suffixes = ('_mix_aic', '_mix_aiv', '_mix_aic_0', '')
    timeline = [dict(name=kernel + suffix, ph='X', cat='Kernel', pid=10, tid=2,
                     ts=1000 + n * 20, dur=8, args={})
                for n, (kernel, suffix) in enumerate(zip(kernels, suffixes, strict=True))]
    assert tuple(row['kernel'] for row in _stage_intervals(
        timeline, hot_kernel=kernels[0], cold_kernel=kernels[2])) == kernels


@pytest.mark.parametrize(('batch', 'groups', 'windows'), [(1, 8, 2), (2, 16, 4), (4, 32, 4), (8, 32, 4), (16, 32, 4)])
def test_wide_matrix_keeps_q_policy_independent_of_score(batch, groups, windows):
    from fixed_q4_combo import supports_pressure_arm
    from fixed_q4_combo_a5 import staged_suite

    cases, comparisons = staged_suite('q1', 15, batch)
    expected_policies = ['none', 'last']
    if windows == 4:
        expected_policies.append('all_cold')
    expected_policies.append('all_windows')
    assert [case['q_policy'] for case in cases] == expected_policies
    assert comparisons == {'q1': tuple(case['arm'] for case in cases)}
    for case in cases:
        assert case['score_groups'] == case['cold_score_groups'] == groups
        assert case['windows'] == windows
        assert case['service_lanes'] == max(2, batch)
        assert supports_pressure_arm(case['binding_arm'], case['pressure_mode'])
        assert (case['hot_kernel'] == 'v9_li_kernel') == (batch == 16)


def test_event_only_cli_uses_same_nineteen_arms(capsys):
    from fixed_q4_combo_a5 import main

    shared = ['--pressure', '--staged-suite', 'q1', '--warmup', '1', '--iterations', '3', '--dry-run']
    assert main([*shared, '--msprof-miss', '15']) == 0
    marked = json.loads(capsys.readouterr().out)
    assert main([*shared, '--skip-msprof', '--miss-percent', '15']) == 0
    event = json.loads(capsys.readouterr().out)
    assert len(marked['cases']) == 19
    assert event['cases'] == marked['cases']
    assert event['trace_only'] is False and event['event_only'] is True
    assert event['iterations'] == 3 and marked['iterations'] == 1
    assert 'msprof_pair' not in event


def test_event_only_bs1_comparison_does_not_require_four_arms():
    from fixed_q4_combo_a5 import compare_staged_timing, staged_suite

    cases, comparisons = staged_suite('q1', 15, 1)
    arms = {}
    completed = []
    counts = [[dict(prefetch_per_window=[1, 2], final_per_q=[1, 0, 2, 0])]]
    for case, elapsed in zip(cases, [200., 190., 180.], strict=True):
        row = dict(case, kv_ready_us=elapsed, counts=counts, library_sha256='library', fixture_sha256='fixture')
        arms[row['arm']] = row
        completed.extend(compare_staged_timing(arms, row, comparisons))
    assert [row['savings_us'] for row in completed] == [10, 20]
    assert all(row['get_match'] == 'same_window_and_final_q_counts' for row in completed)


def test_fast_timing_waits_for_graph_completion_without_profiler():
    from contextlib import nullcontext
    from types import SimpleNamespace
    from performance import time_graph_batch

    audit = []
    stream = object()

    class Event:
        def record(self, actual_stream):
            assert actual_stream is stream
            audit.append('record')

        def synchronize(self):
            audit.append('synchronize')

        def elapsed_time(self, finish):
            assert isinstance(finish, Event)
            return 0.9

    torch = SimpleNamespace(npu=SimpleNamespace(
        Event=lambda *, enable_timing: Event(),
        stream=nullcontext,
    ))
    graph = SimpleNamespace(replay=lambda: audit.append('replay'),
                            completed=lambda: audit.append('completed'))
    timing = time_graph_batch(torch, graph, calls=3, stream=stream)
    assert audit == ['record', 'replay', 'record', 'synchronize', 'completed']
    assert timing['event_mean_us'] == 300 and timing['measured_graphs'] == 1
    assert 'p50_us' not in timing


def test_large_fast_cli_has_exact_bs30_and_matched_deferred_comparison(capsys):
    from fixed_q4_combo import supports_pressure_arm
    from fixed_q4_combo_a5 import main, native_arguments
    from types import SimpleNamespace
    from workloads import configuration

    assert main(['--pressure', '--staged-suite', 'large', '--skip-msprof', '--dry-run']) == 0
    result = json.loads(capsys.readouterr().out)
    cases = result['cases']
    assert len(cases) == 16 and result['event_only']
    assert {case['batch'] for case in cases} == {20, 24, 28, 30}
    assert result['staged_comparisons']['30']['deferred_window'] == ['deferred_q4', 'deferred_q2', 'deferred_q1']
    case = cases[-1]
    assert case['batch'] == 30 and case['q_workers'] == 4
    assert supports_pressure_arm(case['binding_arm'], case['pressure_mode'])
    args = SimpleNamespace(kvaf_root='/tmp/kvaf', kvaf_server='127.0.0.1:28987',
                           device=0, timeout_seconds=240, warmup=1)
    config = configuration(native_arguments(args, case, iterations=1))
    assert (config.batches, config.prefetch_tokens, config.intermediate_fetches) == ((30,), 512, 4)


def test_bridge_prebuild_and_worker_share_cache(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from kvip.runtime import build

    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if '--build' in command:
            (Path(command[2]) / 'libv9_bridge.so').write_bytes(b'bridge')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(build.subprocess, 'run', run)
    options = dict(cache_dir=tmp_path / 'lifetch', cann=tmp_path / 'cann',
                   headers=tmp_path / 'headers', soc='Ascend950PR_9599')
    libraries = build.build_libraries(**options, jobs=1)
    assert build.build_libraries(**options) == libraries
    assert len(commands) == 2 and commands[-1][-2:] == ['--parallel', '1']


def test_large_failed_prebuild_stops_before_workers(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    import fixed_q4_combo_a5 as runner

    commands = []

    def run(command, *, env):
        commands.append(command)
        assert env['KVIP_KVAF_ROOT'] == str(tmp_path)
        return SimpleNamespace(returncode=2)

    monkeypatch.setenv('KVIP_KVAF_ROOT', str(tmp_path))
    monkeypatch.setattr(runner.subprocess, 'run', run)
    output = tmp_path / 'results'
    assert runner.main(['--pressure', '--staged-suite', 'large', '--skip-msprof',
                        '--batch', '20', '--device', '2', '--output', str(output)]) == 1
    assert commands[0][-5:] == ['--build-only', '--device', '2', '--build-jobs', '1']
    assert not output.exists()
    assert 'prebuild failed before starting' in capsys.readouterr().err
