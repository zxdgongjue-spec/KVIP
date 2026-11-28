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


def test_cold_window_q_matrix_uses_same_cases_for_timing_and_trace(capsys):
    from fixed_q4_combo_a5 import main

    main(['--window-q-matrix', '--dry-run'])
    timing = json.loads(capsys.readouterr().out)
    main(['--window-q-matrix', '--trace-only', '--dry-run'])
    capture = json.loads(capsys.readouterr().out)
    assert timing['iterations'] == 5 and capture['iterations'] == 1 and capture['trace_only']
    assert timing['cases'] == capture['cases'] and len(timing['cases']) == 14
    assert (timing['prefetch_tokens'], timing['prefetch_window_limit']) == (512, 128)
    for batch, groups in {1: 8, 2: 16, 4: 32, 8: 32, 16: 32}.items():
        arms = [case for case in timing['cases'] if case['batch'] == batch]
        assert [case['q_policy'] for case in arms] == (
            ['none', 'last'] if batch == 1 else ['none', 'last', 'all_cold'])
        assert {case['windows'] for case in arms} == {2 if batch == 1 else 4}
        assert {case['miss_percent'] for case in arms} == {10}
        assert {(case['score_groups'], case['cold_score_groups']) for case in arms} == {(groups, groups)}


def test_last_window_q_granularity_keeps_score_geometry_fixed(capsys):
    from fixed_q4_combo import supports_pressure_arm
    from fixed_q4_combo_a5 import main

    main(['--last-window-q-granularity', '--dry-run'])
    timing = json.loads(capsys.readouterr().out)
    main(['--last-window-q-granularity', '--trace-only', '--dry-run'])
    capture = json.loads(capsys.readouterr().out)
    assert timing['iterations'] == 5 and capture['iterations'] == 1
    assert timing['cases'] == capture['cases']
    assert sorted(timing['window_q_comparisons']) == ['16:10', '8:10']
    assert (timing['history'], timing['resident'], timing['queries']) == (131072, 16384, 4)
    assert (timing['prefetch_tokens'], timing['prefetch_window_limit'], timing['prefetch_rank_start']) == (
        512, 128, 1024)
    for batch, prefix in ((8, 'fixed'), (16, 'p2')):
        arms = [case for case in timing['cases'] if case['batch'] == batch]
        assert [case['binding_arm'] for case in arms] == [f'{prefix}_q4', f'{prefix}_q2', f'{prefix}_q1']
        assert [case['q_policy'] for case in arms] == ['none', 'last_pair', 'last']
        assert [case['q_workers'] for case in arms] == [1, 2, 4]
        assert {(case['windows'], case['service_lanes'], case['score_groups'], case['cold_score_groups'])
                for case in arms} == {(4, batch, 32, 32)}
        assert all(supports_pressure_arm(case['binding_arm'], case['pressure_mode']) for case in arms)
    with pytest.raises(SystemExit) as error:
        main(['--last-window-q-granularity', '--batch', '4', '--dry-run'])
    assert error.value.code == 2


def test_last_window_q3_remap_keeps_score_geometry_and_measured_baselines(capsys):
    from fixed_q4_combo import supports_pressure_arm
    from fixed_q4_combo_a5 import compare_window_q_cell, main

    main(['--last-window-q3-remap', '--dry-run'])
    timing = json.loads(capsys.readouterr().out)
    main(['--last-window-q3-remap', '--trace-only', '--dry-run'])
    trace = json.loads(capsys.readouterr().out)
    assert timing['cases'] == trace['cases']
    assert (timing['history'], timing['resident'], timing['queries']) == (131072, 16384, 4)
    assert (timing['prefetch_tokens'], timing['prefetch_window_limit'], timing['prefetch_rank_start']) == (
        512, 128, 1024)
    presets = ((8, 'last_pair', 'fixed_last_q2', (2, 4, 4)),
               (16, 'none', 'native_p2_q4', (1, 4, 3)))
    for batch, best_policy, best_arm, workers in presets:
        cases = [case for case in timing['cases'] if case['batch'] == batch]
        assert [case['q_policy'] for case in cases] == [best_policy, 'last', 'last_q3_remap']
        assert [case['q_workers'] for case in cases] == list(workers)
        assert all(supports_pressure_arm(case['binding_arm'], case['pressure_mode']) for case in cases)
        assert {(case['miss_percent'], case['windows'], case['score_groups'], case['cold_score_groups'])
                for case in cases} == {(10, 4, 32, 32)}
        metrics = dict.fromkeys(('hot_us', 'threshold_us', 'cold_service_us', 'terminal_us',
                                 'prefetch_per_call', 'final_get_per_call', 'total_get_per_call'), 1)
        arms = {case['arm']: dict(case, kv_ready_us=time, fixture_sha256='f', library_sha256='l',
                                 counts=[], **metrics)
                for case, time in zip(cases, (10, 14, 9), strict=True)}
        result = compare_window_q_cell(arms)
        assert result['best_baseline_arm'] == best_arm
        assert (result['remap_vs_best_savings_us'], result['remap_vs_last_savings_us']) == (1, 5)
    with pytest.raises(SystemExit, match='2'):
        main(['--last-window-q3-remap', '--miss-percent', '5', '--dry-run'])


def test_last_window_q_dynamic_compares_the_six_pinned_arms(capsys):
    from fixed_q4_combo import supports_pressure_arm
    from fixed_q4_combo_a5 import compare_window_q_cell, main

    flag = '--last-window-q-dynamic'
    main([flag, '--dry-run'])
    timing = json.loads(capsys.readouterr().out)
    main([flag, '--trace-only', '--dry-run'])
    capture = json.loads(capsys.readouterr().out)
    assert len(timing['cases']) == 6 and timing['cases'] == capture['cases']
    assert (timing['history'], timing['resident'], timing['queries'], timing['requested_windows']) == (131072, 16384, 4, 4)
    assert (timing['prefetch_tokens'], timing['prefetch_window_limit'], timing['prefetch_rank_start']) == (512, 128, 1024)
    for batch, prefix, baseline in ((8, 'fixed', 'fixed_last_q2'), (16, 'native', 'native_p2_q4')):
        cases = [case for case in timing['cases'] if case['batch'] == batch]
        assert [case['arm'] for case in cases] == [baseline, f'{prefix}_last_q3_remap', f'{prefix}_last_q_dynamic']
        assert all(supports_pressure_arm(case['binding_arm'], case['pressure_mode']) for case in cases)
        assert all(case['expected_cold_score_groups_by_window'] == [32] * 3 for case in cases)
        assert {(case['miss_percent'], case['score_groups'], case['cold_score_groups']) for case in cases} == {(10, 32, 32)}
        assert cases[-1]['q_workers'] is None
        metrics = dict.fromkeys(('hot_us', 'threshold_us', 'cold_service_us', 'terminal_us',
                                'prefetch_per_call', 'final_get_per_call', 'total_get_per_call'), 1)
        arms = {case['arm']: dict(case, kv_ready_us=time, fixture_sha256='f', library_sha256='l',
                                 counts=[], **metrics)
                for case, time in zip(cases, (11, 10, 8), strict=True)}
        result = compare_window_q_cell(arms)
        assert result['best_baseline_arm'] == baseline
        assert (result['dynamic_vs_best_savings_us'], result['dynamic_vs_remap_savings_us']) == (3, 2)
    with pytest.raises(SystemExit, match='2'):
        main([flag, '--last-window-q3-remap', '--dry-run'])


def test_last_window_requests_keep_q3_local_score_and_shared_wait():
    from fixed_q4_pressure_msprof import last_window_q_requests

    def event(phase, detail, lane, begin, end, epoch=3):
        return dict(ph='X', tid=lane, args=dict(kernel_id=22, phase_id=phase, detail=detail,
                    iteration=epoch, begin_tick=begin, end_tick=end, raw_core_id=lane + 20))

    trace = dict(metadata={'counter_mhz': 2}, traceEvents=[
        event(1, 0, 0, 100, 300, epoch=0),
        event(22, 5, 0, 110, 160), event(254, 1, 0, 162, 170),
        event(253, 3, 0, 185, 220), event(155, 3, 0, 190, 211), event(202, 3, 0, 214, 218),
        event(253, 2, 4, 177, 228), event(150, 0, 8, 115, 280),
        event(251, 0, 8, 153, 157), event(252, 0, 8, 175, 230), event(154, 0, 8, 265, 279),
    ])
    row = next(last_window_q_requests(trace, 1, 3))
    assert (row['owner_aiv'], row['q3_aiv'], row['q3_raw_core'], row['q3_aiv_score_request']) == (8, 0, 20, 5)
    assert (row['q3_score_scan_end_us'], row['q3_wait_for_query'], row['q3_wait_for_snapshot_start_us']) == (30, 1, 31)
    assert (row['q3_last_mte3_end_us'], row['q3_worker_end_us'], row['last_worker_query']) == (59, 60, 2)
    assert (row['last_worker_end_us'], row['join_end_us'], row['wqe_end_us'], row['service_end_us']) == (64, 65, 89.5, 90)
    assert (row['last_q_writeback_source'], row['last_q_writeback_query'], row['last_q_writeback_end_us']) == (
        'per_query_mte3', 3, 59)


def test_last_window_requests_distinguish_dynamic_waits_and_serial_writeback():
    from fixed_q4_pressure_msprof import last_window_q_requests

    def event(phase, detail, lane, begin, end, epoch=3):
        return dict(ph='X', tid=lane, args=dict(kernel_id=22, phase_id=phase, detail=detail,
                    iteration=epoch, begin_tick=begin, end_tick=end, raw_core_id=lane + 20))

    trace = dict(metadata={'counter_mhz': 2}, traceEvents=[
        event(1, 0, 0, 100, 360, epoch=0), event(150, 0, 8, 120, 300), event(150, 1, 9, 120, 340),
        event(253, 3, 0, 180, 220), event(155, 3, 0, 182, 215), event(202, 3, 0, 214, 218),
        event(254, 3, 0, 178, 179), event(254, 5, 0, 222, 224),
        event(253, 2, 4, 187, 228), event(202, 2, 4, 225, 227),
        event(155, 7, 9, 234, 255), event(202, 7, 9, 250, 254), event(244, 1, 9, 256, 260),
    ])
    dynamic, serial = last_window_q_requests(trace, 2, 3)
    assert dynamic['q3_wait_for_snapshot_start_us'] == 39
    assert (dynamic['last_q_writeback_query'], dynamic['last_q_writeback_aiv'],
            dynamic['last_q_writeback_end_us'], dynamic['query_worker_aivs']) == (2, 4, 63.5, 2)
    assert (serial['last_q_writeback_source'], serial['last_q_writeback_query'], serial['last_q_writeback_end_us']) == (
        'serial_row_flush', None, 80)


def test_last_window_scope_summary_covers_only_w3_and_preserves_absent_scopes():
    from fixed_q4_pressure_msprof import last_window_scope_metrics

    def scope(kernel, phase, epoch, total, critical):
        return dict(kernel_id=kernel, phase_id=phase, window_epoch=epoch, envelope_us=total,
                    max_core_envelope_us=critical, events=4, logical_aiv_lanes=2)

    report = dict(windows=4, q_workers=2, stages=[
        scope(22, 155, 2, 80, 45), scope(22, 155, 3, 60, 30), scope(22, 252, 3, 20, 12),
        scope(22, 154, 2, 10, 4), scope(23, 155, 3, 90, 50),
    ])
    metrics = last_window_scope_metrics(report, [[dict(prefetch_per_window=[0, 4, 9, 0])]])
    assert (metrics['window_epoch'], metrics['query_workers_per_request']) == (3, 2)
    assert (metrics['top2048_envelope_us'], metrics['top2048_max_core_us']) == (60, 30)
    assert (metrics['join_envelope_us'], metrics['join_max_core_us']) == (20, 12)
    assert metrics['wqe_submit_envelope_us'] is None and metrics['window_prefetch'] == 0


def test_cold_window_q_comparison_separates_last_and_earlier_window_savings():
    from fixed_q4_combo_a5 import compare_window_q_cell

    arm = dict(batch=4, miss_percent=10, windows=4, score_groups=32, fixture_sha256='test-fixture',
               library_sha256='test-library', counts=[[dict(prefetch_per_window=[0, 20, 8, 8],
                                                         final_per_q=[1, 2, 3, 4])]])
    result = compare_window_q_cell({policy: dict(arm, q_policy=policy, kv_ready_us=time)
                                    for policy, time in [('none', 100), ('last', 85), ('all_cold', 90)]})
    assert result['last_vs_serial_savings_us'] == 15
    assert result['all_cold_vs_last_savings_us'] == -5
    assert result['all_cold_vs_serial_get_match'] == 'same_window_and_final_q_counts'


def test_score_reassign_uses_same_pair_for_timing_and_trace(capsys):
    from fixed_q4_combo import supports_pressure_arm
    from fixed_q4_combo_a5 import main

    main(['--score-reassign', '--dry-run'])
    timing = json.loads(capsys.readouterr().out)
    main(['--score-reassign', '--trace-only', '--dry-run'])
    trace = json.loads(capsys.readouterr().out)
    assert timing['iterations'] == 5 and trace['iterations'] == 1 and trace['trace_only']
    assert timing['cases'] == trace['cases']
    baseline, candidate = timing['cases']
    assert (baseline['arm'], candidate['arm']) == ('fixed_q1', 'score_reassign_q1')
    assert {arm['binding_arm'] for arm in timing['cases']} == {'fixed_q1'}
    for key, value in {'batch': 4, 'miss_percent': 10, 'q_policy': 'last', 'windows': 4,
                       'score_groups': 32, 'cold_score_groups': 32}.items():
        assert all(arm[key] == value for arm in timing['cases'])
    assert baseline['expected_cold_score_groups_by_window'] == [32, 32, 32]
    assert candidate['expected_cold_score_groups_by_window'] == [32, 30, 30]
    assert baseline['score_reassign'] is False and candidate['score_reassign'] is True
    assert supports_pressure_arm('fixed_q1', candidate['pressure_mode'])
    assert not supports_pressure_arm('fixed_q4', candidate['pressure_mode'])


def test_score_reassign_comparison_keeps_stage_and_get_deltas():
    from fixed_q4_combo_a5 import compare_score_reassign_cell

    baseline = dict(batch=4, miss_percent=10, windows=4, score_groups=32, fixture_sha256='fixture',
                    library_sha256='library', kv_ready_us=200, hot_us=20, threshold_us=20,
                    cold_service_us=120, terminal_us=40, prefetch_per_call=20, final_get_per_call=8,
                    total_get_per_call=28,
                    counts=[[dict(prefetch_per_window=[0, 8, 6, 6], final_per_q=[2, 2, 2, 2])]])
    candidate = dict(baseline, kv_ready_us=190, cold_service_us=110)
    result = compare_score_reassign_cell({'fixed_q1': baseline, 'score_reassign_q1': candidate})
    assert result['kv_ready_savings_percent'] == 5
    assert result['cold_service_savings_us'] == 10
    assert result['baseline_total_get_per_call'] == result['reassign_total_get_per_call'] == 28
    assert result['get_match'] == 'same_window_and_final_q_counts'


def test_score_reassign_verifies_owner_groups_in_the_following_window():
    from fixed_q4_staged_trace import verify_score_reassignment

    skipping = ((), (2, 3), (4, 5))
    scans = [dict(phase=21, iteration=epoch, lane=64 + group)
             for epoch, skipped in enumerate(skipping, 1) for group in range(32) if group not in skipped]
    owner_scopes = [dict(phase=150, iteration=epoch, lane=group * 2 + lane)
                    for epoch, groups in enumerate(skipping[1:], 1) for group in groups for lane in (0, 1)]
    verify_score_reassignment(scans + owner_scopes, 4, 32)
    wrong = [dict(event, lane=64 + 2) if event == dict(phase=21, iteration=2, lane=64 + 4)
             else event for event in scans]
    with pytest.raises(ValueError, match='W2 Score lanes'):
        verify_score_reassignment(wrong + owner_scopes, 4, 32)


@pytest.mark.parametrize(('policy', 'epochs', 'batch'), [
    ('none', (), 4), ('last', (3,), 4), ('last_pair', (3,), 4), ('all_cold', (1, 2, 3), 4),
    ('all_windows', (0, 1, 2, 3), 4), ('last_q3_remap', (3,), 8), ('last_q3_remap', (3,), 16),
    ('last_q_dynamic', (3,), 8), ('last_q_dynamic', (3,), 16),
])
def test_window_q_coverage_rejects_missing_or_wrong_epoch(policy, epochs, batch):
    events = []
    remap = policy == 'last_q3_remap'
    dynamic = policy == 'last_q_dynamic'

    def service_owner(window, row):
        if not (remap or dynamic):
            return row * 4
        rank = window * (batch // 2) + row // 2
        return 2 * (2 * (rank % batch) + rank // batch) + row % 2

    def add(kernel, phase, lane=0, epoch=0, detail=0):
        events.append(dict(kernel=kernel, phase=phase, lane=lane, iteration=epoch, detail=detail))

    mixes = [*range(64), *range(64, 96)]
    for kernel, lanes in ((20, mixes), (21, range(batch * 4)), (22, mixes), (23, range(batch * 4))):
        for lane in lanes:
            add(kernel, 1, lane)
    for phase in (2, 21, 22, 183, 184, 185, 191, 192):
        add(20, phase)
    for phase in (2, 23, 196, 197, 198):
        add(21, phase)
    for phase in (2, 25, 151, 152, 155, 183, 184, 185, 191):
        add(22, phase)
    for phase in (2, 163, 166, 169, 213, 214, 216):
        add(23, phase)
    for query in range(batch * 4):
        for phase in (160, 161):
            add(23, phase, lane=query, detail=query)
    for window in range(4):
        for row in range(batch):
            add(22, 150, lane=service_owner(window, row), epoch=window, detail=row)
        if window:
            for phase in (21, 22, 180, 192, 218):
                if dynamic and phase == 21:
                    for lane in range(64, 96):
                        add(22, phase, lane=lane, epoch=window)
                else:
                    add(22, phase, epoch=window)
    for window in epochs:
        if dynamic:
            for group in range(batch // 2):
                dispatcher = service_owner(0, group * 2) + (32 if batch == 8 else 0)
                add(22, 255, lane=dispatcher, epoch=window, detail=group)
        for row in range(batch):
            owner = service_owner(window, row)
            add(22, 251, lane=owner, epoch=window, detail=row)
            add(22, 252, lane=owner, epoch=window, detail=row)
            if dynamic:
                q1 = service_owner(1, row ^ 1)
                q3 = service_owner(2, row) + (32 if batch == 8 else 0)
                worker_lanes = (owner, q1, q1, q3)
            elif remap:
                q1, q2 = service_owner(0, row), service_owner(1, row)
                worker_lanes = (owner, q1, q2, q1 + (32 if batch == 8 else 0))
            elif policy == 'last_pair':
                worker_lanes = (owner, owner, owner + 1, owner + 1)
            else:
                worker_lanes = range(owner, owner + 4)
            helper_queries = (2,) if policy == 'last_pair' else (1, 2, 3)
            if remap and batch == 16:
                helper_queries = (1, 2)
            for query, lane in enumerate(worker_lanes):
                add(22, 253, lane=lane, epoch=window, detail=row * 4 + query)
                if dynamic:
                    add(22, 202, lane=lane, epoch=window, detail=row * 4 + query)
                if query in helper_queries:
                    add(22, 254, lane=lane, epoch=window, detail=row * 4 + query)
    options = dict(batch=batch, windows=4, service_lanes=batch, hot_groups=32, cold_groups=32,
                   prefetch=0, final_get=0, fixed_score=batch != 16)
    # Terminal can reuse the W3 ranked GM inputs with no sampled phase 210.
    verify(events, q_policy=policy, **options)
    incomplete_terminal = [event for event in events
                           if not (event['kernel'] == 23 and event['phase'] == 160 and event['detail'] == 15)]
    with pytest.raises(ValueError, match='must cover each Terminal query exactly once'):
        verify(incomplete_terminal, q_policy=policy, **options)
    if dynamic:
        dispatcher = service_owner(0, 0) + (32 if batch == 8 else 0)
        wrong = [dict(event, lane=dispatcher) if event['phase'] in (253, 254) and event['detail'] == 1
                 else event for event in events]
        with pytest.raises(ValueError, match='outside its helper group'):
            verify(wrong, q_policy=policy, **options)
        wrong = [dict(event, lane=service_owner(1, 2)) if event['phase'] in (253, 254) and event['detail'] == 1
                 else event for event in events]
        with pytest.raises(ValueError, match='outside its helper group'):
            verify(wrong, q_policy=policy, **options)
        with pytest.raises(ValueError, match='changed the WQE submission owner'):
            verify(events + [dict(kernel=22, phase=154, lane=dispatcher, iteration=3, detail=0)],
                   q_policy=policy, **options)
        events.pop()
    elif epochs:
        wrong = [dict(event, lane=0) if event['phase'] == 253 else event for event in events]
        with pytest.raises(ValueError, match='requires [234] distinct AIVs'):
            verify(wrong, q_policy=policy, **options)
        if policy == 'last_pair':
            wrong = [dict(event, lane=1) if event['phase'] == 253 and event['detail'] == 1 else event
                     for event in events]
            with pytest.raises(ValueError, match='requires owner Q0/Q1 and helper Q2/Q3'):
                verify(wrong, q_policy=policy, **options)
        if remap:
            wrong = [dict(event, lane=service_owner(2, 0)) if event['phase'] == 253 and event['detail'] == 3
                     else event for event in events]
            with pytest.raises(ValueError, match='Q3 remap violates|requires 3 distinct'):
                verify(wrong, q_policy=policy, **options)
        events.pop()
    else:
        add(22, 253, epoch=3, detail=0)
    with pytest.raises(ValueError, match='disagrees with window TopK policy'):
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


def test_mr44_score_matrix_pins_mr41_and_preserves_hot_and_q1(capsys):
    from mr44_score_matrix_a5 import MR41, main
    from fixed_q4_combo_a5 import native_arguments
    from types import SimpleNamespace

    assert main(['--dry-run']) == 0
    timing = json.loads(capsys.readouterr().out)
    assert main(['--dry-run', '--trace-only']) == 0
    trace = json.loads(capsys.readouterr().out)
    assert timing['cases'] == trace['cases']
    assert trace['iterations'] == 1 and trace['warmup'] == 0
    pairs = timing['cases']
    assert [pair['batch'] for pair in pairs] == [1, 2, 4, 8, 16]
    assert [pair['candidate']['expected_cold_score_groups_by_window'] for pair in pairs] == [
        [16], [32, 32, 32], [32, 30, 30], [32, 28, 28], [32, 24, 24],
    ]
    assert [pair['baseline']['score_groups'] for pair in pairs] == [8, 16, 32, 32, 32]
    settings = SimpleNamespace(kvaf_root='/deps', kvaf_server='127.0.0.1:28986',
                               device=0, timeout_seconds=5, warmup=2)
    for pair in pairs:
        before, after = pair['baseline'], pair['candidate']
        args = native_arguments(settings, before, iterations=5)
        assert args == native_arguments(settings, after, iterations=5)
        assert args[args.index('--prefetch-tokens') + 1] == '1024'
        assert before['source_commit'] == MR41
        assert before['score_groups'] == after['score_groups']
        assert before['q_policy'] == after['q_policy'] == 'last'


def test_mr41_bs16_trace_accepts_pinned_q1_kernel_names():
    from fixed_q4_pressure_msprof import _stage_intervals

    kernels = ('v9_li_kernel', 'v9_li_window_q1_threshold', 'v9_li_window_q1_cold', 'v9_parallel_terminal')
    timeline = [dict(name=kernel, ph='X', cat='Kernel', pid=10, tid=2,
                     ts=100 + i * 10, dur=2, args={}) for i, kernel in enumerate(kernels)]
    assert tuple(row['kernel'] for row in _stage_intervals(
        timeline, hot_kernel=kernels[0], threshold_kernel=kernels[1], cold_kernel=kernels[2])) == kernels
