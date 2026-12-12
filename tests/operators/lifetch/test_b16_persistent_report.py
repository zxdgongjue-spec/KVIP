# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from b16_ccu_probe import PERSISTENT_ARMS
from b16_persistent_report import persistent_report, print_persistent_report
from b16_stage_diagnostics import diagnostic_report
from reporting import timing_summary


# The first node activates all four or six workers. The second uses one.
# The last has a real resolver/join stamp and a zero count.
COUNTS = [112, 111, 113, 112, 0, 1, 0, 0, 70, 20, 0, 0, 2, 0, 3, 0, 0, 0, 0, 0]


def stage_sample(arm, offset, *, no_early_get=False):
    fused = arm in ('historical-aiv', 'aiv')
    single_mix = arm.startswith('ccu-persistent4')
    workers = 6 if arm.endswith('w6') else 4
    raw = np.zeros((20, 4, 9), dtype=np.int64)
    shards = np.zeros((20, 1, 5), dtype=np.int64)
    for row in range(20):
        base = offset + 100 + row//4 * 40
        commit = offset + 320 if single_mix or fused else base + 22
        raw[row] = [base+8, base+10, base+12, base+15, base+20, offset+310 if fused else 0,
                    commit, base, base+8]
        shards[row, 0] = [1, base, base+8, 0, 3]
    if fused:
        lanes = [[[2, offset+120, offset+124, 0], [3, offset+124, offset+308, 0]]]
        return diagnostic_report(raw, COUNTS, 4, 130, fetch=(lanes, [[0, 0, sum(COUNTS), 2]]),
                                 score_shards=shards)
    if arm in ('historical-ccu', 'ccu'):
        ranges = [(0, 20)]
    elif arm == 'ccu-stagger4-8-8':
        ranges = [(0, 4), (4, 12), (12, 20)]
    else:
        ranges = [(i, i+4) for i in range(0, 20, 4)]
    profiles, releases = [], []
    previous_join = 0
    for begin, end in ranges:
        release = int(raw[begin:end, 1, 3].max()) + 2
        earliest = release if single_mix else int(raw[begin:end, :, 6].max())
        start = max(earliest+1, previous_join+2, offset+301 if no_early_get else 0)
        done = start + 50
        reads = sum(COUNTS[begin:end])
        profiles.append((begin, end, [dict(kernel_start_cycle=start, kernel_finish_cycle=done, active_requests=reads,
                                          ccu=dict(reads=reads, resolve_cycles=3, device_ccu_cycles=47,
                                                   missions=min((reads + 63)//64, workers), reads_per_mission=64))]))
        releases.append(release)
        previous_join = done
    return diagnostic_report(raw, COUNTS, 4, 150, ccu_profiles=profiles, score_shards=shards,
                             gather_stamps=raw[:, 1, [3, 4]], round_release_ticks=releases if single_mix else None)


@pytest.fixture
def measured():
    audit = dict(correctness='PASS', logical_output_match='MATCH', reads=sum(COUNTS), timing={})
    records = {}
    for i, arm in enumerate(PERSISTENT_ARMS):
        fused = arm in ('aiv', 'historical-aiv')
        old_a = arm == 'historical-aiv'
        us = 140 if old_a else (100 if arm == 'ccu-persistent4' else 160)
        audit['timing'][arm] = timing_summary([us + j/10 for j in range(10)])
        traces = [stage_sample(arm, 10000*i + j*500) for j in range(5)]
        gets = [] if fused else [[n['row_begin'], n['row_end']] for n in traces[0]['get_nodes']]
        mix = [[0,20]] if fused or arm.startswith('ccu-persistent4') else [span.copy() for span in gets]
        records[arm] = dict(checked=[dict(counts=COUNTS.copy()) for _ in range(10)], diagnostic_samples=traces,
                            captured_launches=dict(mix=mix, ccu_get=gets),
                            producer_aics=31 if arm.startswith(('ccu-persistent','ccu-stagger')) or arm.endswith('resolver2') else 32,
                            ccu_ready=None if fused else dict(workers=6 if arm.endswith('w6') else 4,
                                                             wave_reads=64, aiv_cores=2),
                            producer_only=None if fused else dict(timing=timing_summary([70 + j/10 for j in range(10)])))
    return audit, records


def test_round_handoff_and_nonempty_tail_bounds_come_from_same_replay(measured, capsys):
    report = persistent_report(*measured)
    arm = report['profiles']['ccu-persistent4']
    first, second, _, last_payload, empty = arm['node_medians']
    assert [first['reads'], first['active_ccu_workers']] == [448, 4]
    assert [second['reads'], second['active_ccu_workers']] == [1, 1]
    assert report['profiles']['ccu-persistent4-w6']['node_medians'][0]['active_ccu_workers'] == 6
    assert first['publish_to_resolver_ticks'] == 1
    assert second['prior_join_after_publication_ticks'] == 11
    assert second['after_publication_and_prior_join_ticks'] == 2
    assert [n['reads'] for n in report['profiles']['ccu-stagger4-8-8']['node_medians']] == [448, 91, 5]
    assert arm['median_last_payload_done_bound_tick'] == last_payload['completion_bound_tick']
    assert arm['median_all_nodes_done_bound_tick'] == empty['completion_bound_tick']
    assert empty['reads'] == empty['active_ccu_workers'] == 0
    assert arm['traces_with_resolver_before_later_release'] == arm['traces_with_later_release_inside_stage1_end_to_join'] == 5
    assert report['complete_graph']['persistent_vs_five_mix']['reference'] == 'ccu-overlap4-resolver2'
    assert report['complete_graph']['six_vs_four_workers']['delta_mean_us'] == pytest.approx(60)
    effect = report['controls']['persistent_vs_five_mix']
    assert effect['graph_separation'] == 'faster' and effect['producer_separation'] == 'overlap'
    assert effect['graph_delta_minus_producer_delta_mean_us'] == pytest.approx(-60)
    assert report['acceptance']['ccu-persistent4']['faster_than_both_in_all_clean_samples']
    assert not report['acceptance']['ccu-persistent4-w6']['beats_both_historical_mean_and_p50']
    assert len(report['producer_stages']['ccu-persistent4_vs_historical_aiv']['queries']['locations']) == 80
    print_persistent_report(report)
    out = capsys.readouterr().out
    assert out.count('PERSISTENT_TIMELINE arm=') == len(PERSISTENT_ARMS)
    assert 'PERSISTENT_GET arm=ccu-persistent4 rows=[16,20) reads=0 active_workers=0' in out
    assert 'PERSISTENT_ACCEPT arm=ccu-persistent4 logical_correctness=PASS beats_historical_A_and_C_mean_and_P50=True' in out
    assert 'PRODUCER_CHECK control=ccu-persistent4_vs_historical_aiv scope=score_shards matched=20' in out


@pytest.mark.parametrize('damage, message', [
    ('workers', 'allocation'), ('missions', 'allocation'), ('scope', 'ranges'), ('late', 'publication-to-join'),
    ('reads', 'ledger'), ('releases', 'release stamp'), ('final', 'final join'), ('stale', 'independent'),
    ('clean', 'ten clean'), ('producer', 'ten clean'), ('check_rows', 'audited row ledger')])
def test_incomplete_per_node_or_replay_evidence_is_rejected(measured, damage, message):
    audit, records = measured
    arm = records['ccu-persistent4']
    trace = arm['diagnostic_samples'][3]
    node = trace['get_nodes'][2]
    if damage == 'workers': arm['ccu_ready']['workers'] = 6
    if damage == 'missions': node['active_ccu_workers'] += 1
    if damage == 'scope': node['row_end'] -= 1
    if damage == 'late': node['round_release_tick'] = node['get_start_tick'] + 1
    if damage == 'reads': node['reads'] -= 1
    if damage == 'releases': del node['round_release_tick']
    if damage == 'final': trace['all_get_done_bound_tick'] -= 1
    if damage == 'stale': arm['diagnostic_samples'][3] = arm['diagnostic_samples'][2]
    if damage == 'clean': audit['timing']['ccu-persistent4']['samples_us'].pop()
    if damage == 'producer': arm['producer_only']['timing']['samples_us'].pop()
    if damage == 'check_rows': arm['checked'][5]['counts'][1] += 1
    with pytest.raises(ValueError, match=message):
        persistent_report(audit, records)


def test_a_correct_release_protocol_may_have_no_cross_round_execution_witness(measured):
    audit, records = measured
    records['ccu-persistent4']['diagnostic_samples'] = [stage_sample('ccu-persistent4', 500*j, no_early_get=True)
                                                       for j in range(5)]
    trial = persistent_report(audit, records)['profiles']['ccu-persistent4']
    assert trial['traces_with_resolver_before_later_release'] == 0
    assert trial['traces_with_later_release_inside_stage1_end_to_join'] == 0


@pytest.mark.parametrize('arm, column, spans', [
    ('historical-aiv', 'ccu_get', [[0,20]]),
    ('aiv', 'mix', []),
    ('historical-ccu', 'mix', [[0,4], [4,20]]),
    ('ccu', 'ccu_get', [[0,19]]),
    ('ccu-overlap4-resolver2', 'mix', [[0,20]]),
    ('ccu-stagger4-8-8', 'ccu_get', [[0,4], [12,20], [4,12]]),
    ('ccu-persistent4', 'mix', [[i, i+4] for i in range(0,20,4)]),
    ('ccu-persistent4-w6', 'ccu_get', [[0,20]]),
    ('ccu-persistent4', 'mix', [[False,20]]),
])
def test_clean_capture_topology_must_match_even_when_all_profile_nodes_are_valid(measured, arm, column, spans):
    audit, records = measured
    records[arm]['captured_launches'][column] = spans
    with pytest.raises(ValueError, match='captured MIX/CCU GET ranges'):
        persistent_report(audit, records)


def test_missing_clean_capture_cannot_be_reconstructed_from_profile(measured):
    audit, records = measured
    del records['ccu-persistent4']['captured_launches']
    with pytest.raises(ValueError, match='captured MIX/CCU GET ranges'):
        persistent_report(audit, records)
