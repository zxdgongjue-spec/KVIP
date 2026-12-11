# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from b16_cause_report import root_cause_report, print_root_cause
from b16_stage_diagnostics import diagnostic_report
from reporting import timing_summary


def samples(us):
    return timing_summary([us + (i % 3) * .1 for i in range(10)])


COUNTS = [2, 1, 0, 1, 1]


def stage_sample(offset, with_gather):
    raw = np.array([[[110, 111, 113, 116, 118, 0, 125, 100, 110]]*4 for _ in COUNTS])
    raw += offset
    raw[:, :, 5] = 0
    shards = np.array([[[1, 100+offset, 110+offset, 0, 3]]] * len(COUNTS))
    gather = raw[:, 1, [3, 4]] if with_gather else None
    if not with_gather:
        raw[:, :, 5] = 137+offset
        raw[:, :, 6] = 140+offset
        lane = [[2, 117+offset, 120+offset, 0], [3, 120+offset, 135+offset, 0]]
        fetch = [[lane], [[0, 0, 5, 2]]]
        return diagnostic_report(raw, COUNTS, 4, 1.3, fetch=fetch, score_shards=shards)
    prof = [dict(kernel_start_cycle=126+offset, kernel_finish_cycle=140+offset, active_requests=5,
                 ccu=dict(reads=5, resolve_cycles=3, device_ccu_cycles=11))]
    return diagnostic_report(raw, COUNTS, 4, 1.3, ccu_profiles=[(0, 5, prof)], score_shards=shards, gather_stamps=gather)


def transport(wave):
    p = dict(ledger_sha256='1'*64, oracle_sha256='2'*64, same_order=True,
             ledger_mode='captured' if wave == 64 else 'reused', row_counts=COUNTS,
             reads=5, payload_bytes=3280, measurements={})
    means = {'aiv_whole': 40, 'aiv_rows4': 50, 'ccu_whole': 60, 'ccu_rows4': 95} if wave == 64 else {'ccu_whole': 52}
    for name, mean in means.items():
        width = 4 if name.endswith('rows4') else len(COUNTS)
        chunks, nodes = [], []
        for begin in range(0, len(COUNTS), width):
            part = dict(begin_row=begin, end_row=min(begin+width, len(COUNTS)), reads=sum(COUNTS[begin:begin+width]))
            chunks.append(part)
            if name.startswith('ccu'):
                timing = dict(resolver_entry_tick=1, stage1_end_tick=3, join_stamp_tick=7,
                              resolver_ticks=2, stage1_end_to_join_ticks=4)
            else:
                timing = dict(first_worker_entry_tick=1, first_doorbell_tick=2,
                              last_cq_observed_tick=7, last_worker_finish_tick=8,
                              entry_to_first_doorbell_ticks=1, first_doorbell_to_last_cq_ticks=5)
            nodes.append(dict(**part, clock_status='observed', **timing))
        t = samples(mean)
        p['measurements'][name] = dict(**t, effective_GBps=3280/(1000*t['mean_us']), chunks=chunks, correctness='PASS',
                                       profile=dict(replays=1, clock='GetSystemCycle', unit='device ticks', event_us=mean,
                                                    nodes=nodes, bounds='independent device stages'))
    return p


def fixture():
    arm_us = {'historical-aiv': 140, 'aiv': 140, 'historical-ccu': 160, 'ccu-fixed': 164, 'ccu': 160,
              'historical-ccu-overlap4': 185, 'ccu-overlap4': 180, 'ccu-serial4': 200,
              'ccu-overlap4-local': 184, 'ccu-overlap4-unordered': 174, 'ccu-wave32': 152}
    producer_us = {'historical-ccu': 104, 'ccu-fixed': 107, 'ccu': 104, 'historical-ccu-overlap4': 120,
                   'ccu-overlap4': 115, 'ccu-serial4': 115, 'ccu-overlap4-local': 119,
                   'ccu-overlap4-unordered': 110, 'ccu-wave32': 104}
    audit = dict(correctness='PASS', reads=sum(COUNTS), timing={key: samples(v) for key, v in arm_us.items()})
    traces = {flag: [stage_sample(i*1000, flag) for i in range(5)] for flag in [True, False]}
    records = {key: dict(checked=[dict(counts=COUNTS)], diagnostic_samples=list(traces[key in producer_us]),
                         producer_only=dict(timing=samples(producer_us[key])) if key in producer_us else None,
                         transport_probe=None) for key in arm_us}
    records['ccu']['transport_probe'] = transport(64)
    records['ccu-wave32']['transport_probe'] = transport(32)
    return audit, records


def test_signed_clean_ablations_stage_coordinates_and_fixed_ledger(capsys):
    audit, records = fixture()
    r = root_cause_report(audit, records)
    assert r['complete_graph']['fixed_topology_vs_historical_aiv']['reference'] == 'historical-aiv'
    assert r['producer_only']['restore_four_score_aivs']['delta_p50_us'] == pytest.approx(-3)
    assert r['complete_graph']['cross_stream_overlap']['delta_p50_us'] == pytest.approx(-20)
    assert r['producer_only']['split_serial']['delta_mean_us'] == pytest.approx(11)
    assert r['change_after_producer_delta']['split_serial']['delta_mean_us'] == pytest.approx(29)
    assert r['complete_graph']['unordered_export']['reference'] == 'ccu-overlap4-local'
    assert r['complete_graph']['unordered_vs_historical_aiv']['delta_mean_us'] == pytest.approx(34)
    assert set(r['attribution']['supported_classes']) == {'STANDALONE_TRANSFER_CONTRIBUTES', 'WAVE_CONFIGURATION_SENSITIVITY'}
    assert r['complete_minus_producer']['ccu']['delta_mean_us'] == pytest.approx(56)
    assert 'historical-aiv' not in r['complete_minus_producer']
    assert r['transport']['comparisons']['ccu_wave32']['delta_mean_us'] == pytest.approx(-8)
    assert r['transport']['comparisons']['ccu_vs_aiv_whole']['delta_p50_us'] == pytest.approx(20)
    assert r['transport']['effective_payload_throughput']['ccu_whole_wave64']['mean_effective_GBps'] == pytest.approx(3.28/samples(60)['mean_us'])
    assert len(r['producer_stages']['aiv_revision']['queries']['locations']) == 20
    assert r['attribution']['status'] == 'MIXED'
    print_root_cause(r)
    out = capsys.readouterr().out
    assert 'ROOT_CAUSE status=MIXED' in out and 'effective_payload_GBps=' in out
    assert 'candidate_minus_reference_mean_us=-20.00' in out and 'unmatched_candidate=0' in out
    assert 'PRODUCER_CHECK scope=coverage' in out and 'AIC_busy_cycles=unmeasured' in out
    assert 'range_slower=' in out and 'p50_only_slower=' in out
    assert 'baseline_samples_ticks' not in out


def test_overlapping_samples_do_not_claim_a_single_cause():
    audit, records = fixture()
    for key in audit['timing']:
        audit['timing'][key] = samples(150)
    r = root_cause_report(audit, records)
    assert r['attribution']['status'] == 'INCONCLUSIVE'
    assert not r['attribution']['observed_effects']
    assert r['attribution']['paired_flow_direction'] == 'equal'
    assert r['attribution']['paired_flow_sample_ranges'] == 'overlap'


@pytest.mark.parametrize('damage, message', [
    ('hash', 'ledger_sha256'), ('order', 'transport ledger'), ('chunks', 'coverage'),
    ('bytes', 'transport ledger'), ('throughput', 'throughput'), ('ticks', 'device stage stamps'),
    ('replays', 'five independent'), ('stale', 'five independent'), ('shards', 'score shard evidence'),
    ('gather', 'descriptor publication'), ('producer', 'fused AIV'), ('timing', 'clean samples')])
def test_incomplete_or_different_ledger_rejected_before_attribution(damage, message):
    audit, records = fixture()
    probe = records['ccu-wave32']['transport_probe']
    sample = probe['measurements']['ccu_whole']
    if damage == 'hash': probe['ledger_sha256'] = '3'*64
    if damage == 'order': probe['same_order'] = False
    if damage == 'chunks': sample['chunks'][0]['end_row'] -= 1
    if damage == 'bytes': probe['payload_bytes'] += 656
    if damage == 'throughput': sample['effective_GBps'] *= 2
    if damage == 'ticks': sample['profile']['nodes'][0]['resolver_ticks'] += 1
    if damage == 'replays': records['ccu']['diagnostic_samples'].pop()
    if damage == 'stale': records['ccu']['diagnostic_samples'][0] = records['ccu']['diagnostic_samples'][1]
    if damage == 'shards': records['historical-aiv']['diagnostic_samples'][0]['producer_stages']['score_shards'] = None
    if damage == 'gather': records['ccu']['diagnostic_samples'][0]['producer_stages']['gather_rows'] = None
    if damage == 'producer': records['historical-aiv']['producer_only'] = records['ccu']['producer_only']
    if damage == 'timing': sample['mean_us'] += 1
    with pytest.raises(ValueError, match=message):
        root_cause_report(audit, records)



def test_transfer_faster_but_paired_complete_graph_slower_identifies_integration_gap():
    audit, records = fixture()
    item = records['ccu']['transport_probe']['measurements']['ccu_whole']
    item.update(samples(30))
    item['effective_GBps'] = 3280/(1000*item['mean_us'])
    result = root_cause_report(audit, records)['attribution']
    assert result['supported_class'] == 'INTEGRATION_OR_SCHEDULING_GAP'
    assert (result['paired_flow_direction'], result['transport_direction']) == ('slower', 'faster')
    gap = result['ccu_minus_aiv_flow_gap_minus_fixed_transfer_gap_us']
    assert gap['delta_mean_us'] == pytest.approx(30) and gap['delta_p50_us'] == pytest.approx(30)


def test_five_trace_log_exposes_critical_path_gap_and_later_round_bounds(capsys):
    audit, records = fixture()
    traces = []
    for i in range(5):
        offset = i*1000
        raw = np.array([[[110, 111, 113, 116, 118, 0, 125, 100, 110]]*4 for _ in COUNTS])
        raw[4] += 50
        raw += offset
        raw[:, :, 5] = 0
        shards = np.array([[[1, row[0, 7], row[0, 0], 0, 3]] for row in raw])
        nodes = []
        for begin, end, reads, start, done in [(0, 4, 4, 126+i, 170), (4, 5, 1, 179, 190)]:
            p = dict(kernel_start_cycle=start+offset, kernel_finish_cycle=done+offset, active_requests=reads,
                     ccu=dict(reads=reads, resolve_cycles=2, device_ccu_cycles=done-start-2))
            nodes.append((begin, end, [p]))
        traces.append(diagnostic_report(raw, COUNTS, 4, 1.3, ccu_profiles=nodes, score_shards=shards,
                                        gather_stamps=raw[:, 1, [3, 4]]))
    records['ccu-overlap4']['diagnostic_samples'] = traces
    report = root_cause_report(audit, records)
    path = report['critical_paths']['ccu-overlap4']
    assert [x['first_chunk_last_post_stamp_to_resolver'] for x in path['samples_ticks']] == [1, 2, 3, 4, 5]
    assert path['median']['max_node_round_score_overlap_bound'] == 10
    assert path['median']['max_node_round_post_overlap_bound'] == 7
    assert path['median']['post_end_stamped_during_get_pairs'] == 1
    assert report['critical_paths']['ccu']['median']['eligible_node_round_pairs'] == 0
    print_root_cause(report)
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith('CAUSE_TIMELINE ')]
    assert len(lines) == len(records)
    line = next(line for line in lines if 'arm=ccu-overlap4 ' in line)
    assert 'first_active_get_start_bound=28' in line and 'final_graph_get_done_bound=90' in line
    assert 'first_chunk_last_post_stamp_to_resolver=3' in line and 'max_node_round_post_overlap_bound=7' in line
    fused = next(line for line in lines if 'arm=aiv ' in line)
    assert 'first_chunk_last_post_stamp_to_resolver=NA' in fused and 'GET_has_no_row_attribution' in fused
