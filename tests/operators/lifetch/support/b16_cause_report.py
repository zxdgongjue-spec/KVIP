# SPDX-License-Identifier: Apache-2.0
"""Compare B16 controls, keeping clean event time and instrumented device time separate."""
import math
from statistics import median

from b16_stage_diagnostics import compare_producer_stages
from reporting import timing_summary


# Each pair lists the reference first. Positive deltas mean the candidate is slower.
_PAIRS = {
    'aiv_revision': ('historical-aiv', 'aiv'),
    'ccu_revision': ('historical-ccu', 'ccu'),
    'overlap4_revision': ('historical-ccu-overlap4', 'ccu-overlap4'),
    'whole_ccu_vs_historical_aiv': ('historical-aiv', 'ccu'),
    'fixed_topology_vs_historical_aiv': ('historical-aiv', 'ccu-fixed'),
    'restore_four_score_aivs': ('ccu-fixed', 'ccu'),
    'whole_ccu_vs_aiv': ('aiv', 'ccu'),
    'split_serial': ('ccu', 'ccu-serial4'),
    'cross_stream_overlap': ('ccu-serial4', 'ccu-overlap4'),
    'split_and_overlap': ('ccu', 'ccu-overlap4'),
    'coalesced_reset': ('ccu-overlap4-local', 'ccu-overlap4'),
    'unordered_export': ('ccu-overlap4-local', 'ccu-overlap4-unordered'),
    'unordered_vs_historical_aiv': ('historical-aiv', 'ccu-overlap4-unordered'),
    'wave32': ('ccu', 'ccu-wave32'),
}


def _checked_timing(item):
    if len(item['samples_us']) != 10:
        raise ValueError('B16 cause comparison requires ten clean graph samples')
    result = timing_summary(item['samples_us'])
    for field in ('mean_us', 'p50_us'):
        if not math.isclose(item[field], result[field], rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f'{field} differs from recorded clean samples')
    return result


def _delta(a, b, before, after):
    mean = b['mean_us'] - a['mean_us']
    p50 = b['p50_us'] - a['p50_us']
    if min(b['samples_us']) > max(a['samples_us']):
        separation = 'slower'
    elif max(b['samples_us']) < min(a['samples_us']):
        separation = 'faster'
    else:
        separation = 'overlap'
    if mean > 0 and p50 > 0:
        direction = 'slower'
    elif mean < 0 and p50 < 0:
        direction = 'faster'
    elif mean == p50 == 0:
        direction = 'equal'
    else:
        direction = 'mean_p50_disagree'
    return dict(reference=before, candidate=after, delta_mean_us=mean, delta_p50_us=p50,
                direction=direction, sample_ranges=separation)


def _transport(by_key, counts):
    first = by_key['ccu']['transport_probe']
    second = by_key['ccu-wave32']['transport_probe']
    reads = sum(counts)
    size = reads * 656
    batch = len(counts)
    timings, profile_bounds, throughput = {}, {}, {}
    for wave, probe, mode, names in (
        (64, first, 'captured', {'aiv_whole', 'ccu_whole', 'aiv_rows4', 'ccu_rows4'}),
        (32, second, 'reused', {'ccu_whole'}),
    ):
        if (probe['ledger_mode'] != mode or probe['same_order'] is not True or probe['row_counts'] != counts
                or probe['reads'] != reads or probe['payload_bytes'] != size or set(probe['measurements']) != names):
            raise ValueError(f'Invalid controlled transport ledger at wave {wave}')
        for field in ('ledger_sha256', 'oracle_sha256'):
            value = probe[field]
            if (not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value)
                    or value != first[field]):
                raise ValueError(f'Captured and reused transport {field} must match')
        for name, item in probe['measurements'].items():
            key = f'{name}_wave{wave}' if name.startswith('ccu') else name
            timing = _checked_timing(item)
            effective = size / (1000 * timing['mean_us'])
            if item['correctness'] != 'PASS' or not math.isclose(item['effective_GBps'], effective, rel_tol=1e-6):
                raise ValueError(f'{key}: transport payload or effective throughput disagrees')
            chunk_size = 4 if name.endswith('rows4') else batch
            expected = [dict(begin_row=i, end_row=min(i+chunk_size, batch), reads=sum(counts[i:i+chunk_size]))
                        for i in range(0, batch, chunk_size)]
            profile = item['profile']
            if (item['chunks'] != expected or profile['replays'] != 1 or profile['clock'] != 'GetSystemCycle'
                    or profile['unit'] != 'device ticks' or not isinstance(profile['bounds'], str) or not profile['bounds']
                    or not math.isfinite(profile['event_us'])
                    or profile['event_us'] <= 0 or len(profile['nodes']) != len(expected)):
                raise ValueError(f'{key}: isolated transfer coverage or profile metadata differs')
            observed = []
            for chunk, node in zip(expected, profile['nodes']):
                if any(node[field] != value for field, value in chunk.items()):
                    raise ValueError(f'{key}: transport profile does not cover the same rows and reads')
                if node['clock_status'] == 'unavailable':
                    continue
                if node['clock_status'] != 'observed':
                    raise ValueError(f'{key}: unknown device clock status')
                if name.startswith('ccu'):
                    fields = ('resolver_entry_tick', 'stage1_end_tick', 'join_stamp_tick')
                    phases = ('resolver_ticks', 'stage1_end_to_join_ticks')
                else:
                    fields = ('first_worker_entry_tick', 'first_doorbell_tick', 'last_cq_observed_tick', 'last_worker_finish_tick')
                    phases = ('entry_to_first_doorbell_ticks', 'first_doorbell_to_last_cq_ticks')
                stamps = [node[field] for field in fields]
                if (any(type(t) is not int or t < 0 for t in stamps) or stamps != sorted(stamps)
                        or any(node[field] != end - begin for field, begin, end in zip(phases, stamps, stamps[1:]))):
                    raise ValueError(f'{key}: inconsistent device stage stamps')
                observed.append({**chunk, **{field: node[field] for field in phases}})
            timings[key] = timing
            throughput[key] = dict(mean_effective_GBps=effective, p50_effective_GBps=size/(1000*timing['p50_us']))
            profile_bounds[key] = dict(profile_samples=1, graph_event_us=profile['event_us'], observed_nodes=observed,
                                       unavailable_nodes=len(expected)-len(observed), bounds=profile['bounds'])
    pairs = {'ccu_vs_aiv_whole': ('aiv_whole', 'ccu_whole_wave64'),
             'ccu_vs_aiv_rows4': ('aiv_rows4', 'ccu_rows4_wave64'),
             'aiv_split': ('aiv_whole', 'aiv_rows4'),
             'ccu_split': ('ccu_whole_wave64', 'ccu_rows4_wave64'),
             'ccu_wave32': ('ccu_whole_wave64', 'ccu_whole_wave32')}
    return dict(ledger_sha256=first['ledger_sha256'], oracle_sha256=first['oracle_sha256'], reads=reads,
                payload_bytes=size, timings=timings, comparisons={k: _delta(timings[a], timings[b], a, b)
                                                                  for k, (a, b) in pairs.items()},
                effective_payload_throughput=throughput, device_stage_bounds=profile_bounds,
                throughput_unit='decimal GB/s of delivered payload over the complete timed graph',
                stage_scope='independent profile replay; CCU stage-1 end and join stamp bound payload activity',
                aiv_scope='isolated AIV runs the SDK GET on fixed descriptors; the fused AIV graph also includes its FIFO producer and Fetch scheduling')


def _critical_path(reports, backend):
    samples = []
    for trace in reports:
        nodes = trace['get_nodes']
        if not nodes or any(node['kind'] != backend for node in nodes):
            raise ValueError('GET timeline backend differs from the measured arm')
        active = [node for node in nodes if node['reads'] > 0]
        if not active:
            raise ValueError('Missing payload-bearing GET on the profiled critical path')
        first = min(active, key=lambda node: node['get_start_tick'])
        pairs = [pair for node in active for pair in node['producer_overlap']]
        metrics = dict(first_active_get_start_bound=first['get_start_tick'],
                       final_graph_get_done_bound=trace['all_get_done_bound_tick'],
                       last_post=trace['last_post_tick'],
                       final_get_minus_last_post=trace['get_done_minus_last_post_ticks'],
                       max_node_round_score_overlap_bound=max((pair['score_envelope_ticks'] for pair in pairs), default=0),
                       max_node_round_post_overlap_bound=max((pair['post_envelope_ticks'] for pair in pairs), default=0),
                       eligible_node_round_pairs=len(pairs),
                       post_end_stamped_during_get_pairs=sum(pair['last_post_during_get'] for pair in pairs))
        if backend == 'ccu':
            if 'round_release_tick' in first:
                metrics['first_chunk_release_stamp_to_resolver'] = first['round_release_to_resolver_start_ticks']
            else:
                metrics['first_chunk_last_post_stamp_to_resolver'] = first['producer_stamp_to_resolver_start_ticks']
        samples.append(metrics)
    return dict(samples_ticks=samples, median={key: median(item[key] for item in samples) for key in samples[0]},
                clock='GetSystemCycle', origin='first_LI_score_start', kind=backend,
                start_bound='resolver_entry' if backend == 'ccu' else 'first_observed_AIV_submit_phase',
                done_bound='post_CCU_worker_and_resolver_join_stamp' if backend == 'ccu' else 'first_Post_observation_of_all_Fetch_receipts',
                overlap_scope='later_LI_rounds' if backend == 'ccu' else 'all_fused_LI_rounds_GET_has_no_row_attribution')


def root_cause_report(audit, by_key):
    """Consume one identity-, schedule-, payload- and correctness-verified compare_audit result."""
    expected = {arm for pair in _PAIRS.values() for arm in pair}
    if set(by_key) != expected or set(audit['timing']) != expected or audit['correctness'] != 'PASS':
        raise ValueError('Incomplete audited B16 cause controls')
    counts = by_key['aiv']['checked'][0]['counts']
    if sum(counts) != audit['reads']:
        raise ValueError('Miss ledger differs from audited graph reads')
    clean, producer, critical_paths = {}, {}, {}
    for key, record in by_key.items():
        clean[key] = _checked_timing(audit['timing'][key])
        traces = record['diagnostic_samples']
        if len(traces) != 5 or len({report['origin_cycle'] for report in traces}) != 5:
            raise ValueError(f'{key}: expected five independent producer-stage traces with distinct device origins')
        backend = 'aiv_fused' if key in ('aiv', 'historical-aiv') else 'ccu'
        critical_paths[key] = _critical_path(traces, backend)
        if any(not report['producer_stages']['score_shards'] for report in traces):
            raise ValueError(f'{key}: missing active score shard evidence')
        if key in ('aiv', 'historical-aiv'):
            if record['producer_only'] is not None:
                raise ValueError(f'{key}: fused AIV has no separate producer-only capture')
        else:
            if any(not rep['producer_stages']['gather_rows']
                   or len(rep['producer_stages']['gather_rows']) != len(counts) for rep in traces):
                raise ValueError(f'{key}: missing per-row descriptor publication evidence')
            producer[key] = _checked_timing(record['producer_only']['timing'])
        if key not in ('ccu', 'ccu-wave32') and record.get('transport_probe') is not None:
            raise ValueError(f'{key}: unexpected isolated transport probe')

    full_delta, producer_delta, stages = {}, {}, {}
    for label, (base, candidate) in _PAIRS.items():
        full_delta[label] = _delta(clean[base], clean[candidate], base, candidate)
        if base in producer and candidate in producer:
            producer_delta[label] = _delta(producer[base], producer[candidate], base, candidate)
        stages[label] = compare_producer_stages(by_key[base]['diagnostic_samples'], by_key[candidate]['diagnostic_samples'])
    net_get = {key: _delta(timing, clean[key], key+' producer only', key+' complete graph')
               for key, timing in producer.items()}
    net_change = {label: dict(reference=item['reference'], candidate=item['candidate'],
                              delta_mean_us=full_delta[label]['delta_mean_us']-item['delta_mean_us'],
                              delta_p50_us=full_delta[label]['delta_p50_us']-item['delta_p50_us'])
                  for label, item in producer_delta.items()}
    transport = _transport(by_key, counts)
    effects = []

    def evidence(label, comparisons):
        directions = [item['sample_ranges'] for item in comparisons]
        if directions[0] != 'overlap' and len(set(directions)) == 1:
            effects.append(dict(control=label, direction=directions[0], comparisons=comparisons))

    # An observation needs nonoverlapping clean sample ranges in every listed
    # control. Effects are scoped to those paths; they are not additive causes.
    t = transport['comparisons']
    evidence('ccu_vs_aiv_transfer_whole', [t['ccu_vs_aiv_whole'], full_delta['whole_ccu_vs_aiv']])
    evidence('split_transfer_submission', [t['ccu_split'], full_delta['split_serial']])
    evidence('split_producer', [producer_delta['split_serial'], full_delta['split_serial']])
    evidence('cross_stream_schedule', [full_delta['cross_stream_overlap']])
    evidence('restore_four_score_aivs', [producer_delta['restore_four_score_aivs'], full_delta['restore_four_score_aivs']])
    for key in ('coalesced_reset', 'unordered_export'):
        evidence(key, [producer_delta[key], full_delta[key]])
    evidence('wave32_on_fixed_ledger', [t['ccu_wave32'], full_delta['wave32']])
    flow = full_delta['whole_ccu_vs_aiv']
    transfer = t['ccu_vs_aiv_whole']
    gap = {field: flow[field] - transfer[field] for field in ('delta_mean_us', 'delta_p50_us')}
    isolated, integrated = transfer['sample_ranges'], flow['sample_ranges']
    measured = {
        ('faster', 'slower'): 'INTEGRATION_OR_SCHEDULING_GAP',
        ('slower', 'slower'): 'STANDALONE_TRANSFER_CONTRIBUTES',
        ('slower', 'faster'): 'INTEGRATION_OFFSETS_ISOLATED_TRANSFER_COST',
        ('faster', 'faster'): 'STANDALONE_TRANSFER_AND_PAIRED_FLOW_FASTER',
    }
    supported = []
    if (isolated, integrated) in measured:
        supported.append(measured[isolated, integrated])
    if any(item['control'] == 'wave32_on_fixed_ledger' for item in effects):
        supported.append('WAVE_CONFIGURATION_SENSITIVITY')
    classification = 'MIXED' if len(supported) > 1 else supported[0] if supported else 'INCONCLUSIVE'
    return dict(correctness='PASS', reads=audit['reads'], baseline='historical-aiv',
                sign='candidate minus reference; positive means slower', complete_graph_timing=clean,
                complete_graph=full_delta, producer_only_timing=producer, producer_only=producer_delta,
                complete_minus_producer=net_get, change_after_producer_delta=net_change,
                net_scope='net wall-time difference across independent graph runs, including scheduling and overlap; P50 differences subtract separate medians',
                producer_stages=stages, critical_paths=critical_paths, transport=transport,
                control_scope=dict(
                    unordered_export='both arms reset per chunk; row reservation can change cross-row GET issue order and locality in the complete graph, while producer-only captures omit GET',
                    wave32='both arms prime eight waves; 32 versus 64 reads per wave changes wave count and initially primed read coverage at fixed ledger order'),
                attribution=dict(status=classification, supported_class=classification, supported_classes=supported,
                                 transport_direction=transfer['direction'], paired_flow_direction=flow['direction'],
                                 transport_sample_ranges=isolated, paired_flow_sample_ranges=integrated,
                                 ccu_minus_aiv_flow_gap_minus_fixed_transfer_gap_us=gap, observed_effects=effects,
                                 criterion='direction is the common sign of mean and P50; supported classes require nonoverlapping clean sample ranges',
                                 gap_scope='difference of independent complete graph and fixed-ledger contrasts; includes changes in producer topology, submission, scheduling and overlap',
                                 scope='wave and transfer effects refer to whole graphs; split controls are separately scoped to four-row graph variants'))


def print_producer_checks(comparisons):
    for label, data in comparisons.items():
        for scope in ('rounds', 'rows', 'queries', 'score_shards', 'gather_rows'):
            part = data[scope]
            notes = []
            for stage, worst in part['worst_by_stage'].items():
                coord = ','.join(f'{k}={worst[k]}' for k in ('row_begin','row_end','row','q','aiv','tile_begin','tile_end') if k in worst)
                observation = part['stage_observations'][stage]
                notes.append(f"{stage}={worst['delta_p50_ticks']:+.1f}({coord},status={observation['status']},"
                             f"range_slower={observation['candidate_min_above_baseline_max']},"
                             f"p50_only_slower={observation['slower_p50_without_range_separation']})")
            prefix = 'PRODUCER_CHECK' if scope in ('score_shards', 'queries') else 'CAUSE_STAGE'
            print(f"{prefix} control={label} scope={scope} matched={len(part['locations'])} "
                  f"unmatched_baseline={part['baseline_only']} unmatched_candidate={part['candidate_only']} "
                  f"worst_delta_median_ticks={' '.join(notes) or 'NO_COMPARABLE_COORDINATES'}")
    print("PRODUCER_CHECK scope=coverage elapsed_score_ranges=active_AIV_only "
          "AIC_busy_cycles=unmeasured unmatched_tile_assignments=excluded "
          "criterion=candidate_min_above_baseline_max finite_profile_samples_per_arm=5")


def print_root_cause(report):
    for arm, path in report['critical_paths'].items():
        values = path['median']
        print(f"CAUSE_TIMELINE arm={arm} profile_replays={len(path['samples_ticks'])} median units=GetSystemCycle_ticks "
              f"origin={path['origin']} first_active_get_start_bound={values['first_active_get_start_bound']} "
              f"start_bound={path['start_bound']} final_graph_get_done_bound={values['final_graph_get_done_bound']} "
              f"done_bound={path['done_bound']} last_post={values['last_post']} final_get_minus_last_post={values['final_get_minus_last_post']} "
              f"first_chunk_last_post_stamp_to_resolver={values.get('first_chunk_last_post_stamp_to_resolver', 'NA')} "
              f"overlap_scope={path['overlap_scope']} eligible_node_round_pairs={values['eligible_node_round_pairs']} "
              f"max_node_round_score_overlap_bound={values['max_node_round_score_overlap_bound']} "
              f"max_node_round_post_overlap_bound={values['max_node_round_post_overlap_bound']} "
              f"post_end_stamped_during_get_pairs={values['post_end_stamped_during_get_pairs']}")
    for scope, items in (('complete_graph', report['complete_graph']), ('producer_only', report['producer_only']),
                         ('complete_minus_producer', report['complete_minus_producer']),
                         ('isolated_transfer', report['transport']['comparisons'])):
        for label, value in items.items():
            print(f"CAUSE_DELTA scope={scope} control={label} candidate_minus_reference_mean_us={value['delta_mean_us']:+.2f} "
                  f"p50_us={value['delta_p50_us']:+.2f} sample_ranges={value['sample_ranges']}")
    for label, value in report['change_after_producer_delta'].items():
        print(f"CAUSE_DELTA scope=change_after_producer_delta control={label} "
              f"candidate_minus_reference_mean_us={value['delta_mean_us']:+.2f} p50_us={value['delta_p50_us']:+.2f}")
    for label, value in report['transport']['effective_payload_throughput'].items():
        profile = report['transport']['device_stage_bounds'][label]
        observed = profile['observed_nodes']
        phases = ('resolver_ticks', 'stage1_end_to_join_ticks') if label.startswith('ccu') else (
            'entry_to_first_doorbell_ticks', 'first_doorbell_to_last_cq_ticks')
        ticks = ' '.join(f"observed_node_sum_{name}={sum(n[name] for n in observed)}" for name in phases) if observed else 'ticks=unavailable'
        print(f"CAUSE_TRANSFER mode={label} effective_payload_GBps={value['mean_effective_GBps']:.3f} "
              f"observed_nodes={len(observed)} unavailable_nodes={profile['unavailable_nodes']} {ticks}")
    print_producer_checks(report['producer_stages'])
    print("CAUSE_SCOPE unordered_export=local_reset_both complete_graph_includes_cross_row_GET_order "
          "producer_only_excludes_GET wave32=8_primed_waves_with_changed_reads_per_wave_and_initial_coverage")
    print("CAUSE_SCOPE fixed_topology_vs_historical_aiv=64_first_round_44_later_score_AIVs_16_Post_AIVs "
          "restore_four_score_aivs=44_to_48_later_rounds")
    attribution = report['attribution']
    effects = ','.join(f"{effect['control']}:{effect['direction']}" for effect in attribution['observed_effects']) or 'none'
    gap = attribution['ccu_minus_aiv_flow_gap_minus_fixed_transfer_gap_us']
    classes = ','.join(attribution['supported_classes']) or 'none'
    print(f"ROOT_CAUSE status={attribution['status']} supported_class={attribution['supported_class']} evidence={classes} "
          f"paired_flow_direction={attribution['paired_flow_direction']} transport_direction={attribution['transport_direction']} "
          f"paired_flow_sample_ranges={attribution['paired_flow_sample_ranges']} transport_sample_ranges={attribution['transport_sample_ranges']} "
          f"flow_gap_minus_transfer_gap_mean_us={gap['delta_mean_us']:+.2f} p50_us={gap['delta_p50_us']:+.2f} "
          f"observed_controls={effects} physical_link_rate=unmeasured", flush=True)
