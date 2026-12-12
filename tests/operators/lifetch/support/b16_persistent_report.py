# SPDX-License-Identifier: Apache-2.0
"""Validate and compare the same-card B16 round-publication traces and clean graph samples."""
from statistics import median

from b16_ccu_probe import OPTIMIZED_ARMS, PERSISTENT_ARMS, PERSISTENT_CANDIDATES
from b16_cause_report import _checked_timing, _critical_path, _delta, print_producer_checks
from b16_stage_diagnostics import compare_producer_stages


_EXTRA = tuple(arm for arm in OPTIMIZED_ARMS if arm not in PERSISTENT_ARMS)
_PERSISTENT = ('ccu-persistent4', 'ccu-persistent4-w6', *_EXTRA)
_CONTROLS = {
    'ccu_revision': ('historical-ccu', 'ccu'),
    'overlap4_revision': ('historical-ccu-overlap4', 'ccu-overlap4'),
    'reserve_resolver_pair': ('ccu-overlap4', 'ccu-overlap4-resolver2'),
    'persistent_vs_five_mix': ('ccu-overlap4-resolver2', 'ccu-persistent4'),
    'stagger_vs_five_mix': ('ccu-overlap4-resolver2', 'ccu-stagger4-8-8'),
    'persistent_vs_stagger': ('ccu-stagger4-8-8', 'ccu-persistent4'),
    'six_vs_four_workers': ('ccu-persistent4', 'ccu-persistent4-w6'),
    'single_mix_4_8_8_vs_stagger': ('ccu-stagger4-8-8', 'ccu-persistent4-8-8'),
    'group_4_8_8_vs_five': ('ccu-persistent4', 'ccu-persistent4-8-8'),
    'group_4_16_vs_five': ('ccu-persistent4', 'ccu-persistent4-16'),
    'group_8_12_vs_five': ('ccu-persistent4', 'ccu-persistent8-12'),
    'first_8_vs_first_4': ('ccu-persistent4-16', 'ccu-persistent8-12'),
    'lookahead_vs_serial_five': ('ccu-persistent4', 'ccu-lookahead4'),
    'lookahead_vs_serial_4_8_8': ('ccu-persistent4-8-8', 'ccu-lookahead4-8-8'),
    'lookahead_4_8_8_vs_five': ('ccu-lookahead4', 'ccu-lookahead4-8-8'),
    'prepared_vs_lookahead_five': ('ccu-lookahead4', 'ccu-prepared4'),
    'prepared_vs_lookahead_4_8_8': ('ccu-lookahead4-8-8', 'ccu-prepared4-8-8'),
    'prepared_4_8_8_vs_five': ('ccu-prepared4', 'ccu-prepared4-8-8'),
}
_EFFECT_SCOPES = {
    'reserve_resolver_pair': 'MIX_geometry_32_to_31_with_two_free_AIVs_and_changed_score_shards',
    'persistent_vs_five_mix': 'five_MIX_to_one_MIX_with_device_round_publication_same_GET_partitions',
    'stagger_vs_five_mix': 'five_MIX_and_GET_nodes_to_three_with_changed_GET_batch_sizes',
    'six_vs_four_workers': 'worker_count_and_primed_capacity_at_fixed_31_AIC_single_MIX_64_reads_8_waves',
    'single_mix_4_8_8_vs_stagger': 'three_MIX_to_one_MIX_with_device_publication_same_4_8_8_GET_partitions',
    'group_4_8_8_vs_five': 'GET_partition_4_8_8_at_fixed_31_AIC_single_MIX',
    'group_4_16_vs_five': 'GET_partition_4_16_at_fixed_31_AIC_single_MIX',
    'group_8_12_vs_five': 'GET_partition_8_12_at_fixed_31_AIC_single_MIX',
    'first_8_vs_first_4': '4_16_to_8_12_at_fixed_31_AIC_single_MIX_two_GETs',
    'lookahead_vs_serial_five': 'independent_resolver_stream_at_fixed_single_MIX_five_GETs',
    'lookahead_vs_serial_4_8_8': 'independent_resolver_stream_at_fixed_single_MIX_4_8_8_GETs',
    'lookahead_4_8_8_vs_five': 'GET_partition_4_8_8_at_fixed_31_AIC_single_MIX_with_lookahead',
    'prepared_vs_lookahead_five': 'prepared_addresses_at_fixed_lookahead_single_MIX_five_GETs',
    'prepared_vs_lookahead_4_8_8': 'prepared_addresses_at_fixed_lookahead_single_MIX_4_8_8_GETs',
    'prepared_4_8_8_vs_five': 'GET_partition_4_8_8_at_fixed_31_AIC_single_MIX_prepared_descriptors',
}


def _expected_ranges(key):
    if key in ('aiv', 'historical-aiv', 'ccu', 'historical-ccu'):
        return [(0, 20)]
    if key in ('ccu-stagger4-8-8', 'ccu-persistent4-8-8', 'ccu-lookahead4-8-8', 'ccu-prepared4-8-8'):
        return [(0, 4), (4, 12), (12, 20)]
    if key == 'ccu-persistent4-16':
        return [(0, 4), (4, 20)]
    if key == 'ccu-persistent8-12':
        return [(0, 8), (8, 20)]
    return [(i, i + 4) for i in range(0, 20, 4)]


def _ccu_timing(key, node, previous, persistent, lookahead, workers, wave):
    start, finish = node['get_start_tick'], node['get_done_tick']
    release = node['round_release_tick'] if persistent else node['producer_last_stamp_tick']
    resolved = node['resolver_stage1_end_tick']
    prior_join = previous['get_done_tick'] if previous else 0
    prior_resolver = previous['resolver_stage1_end_tick'] if previous and lookahead else prior_join
    expected_active = min(workers, (node['reads'] + wave - 1) // wave)
    consume_bound = max(resolved, prior_join)
    if (node.get('active_ccu_workers') != expected_active or node.get('wave_reads') != wave
            or node.get('resolver_lookahead', False) is not lookahead
            or (lookahead and node.get('consumer_eligible_tick') != consume_bound)
            or not 0 <= release <= start <= resolved < finish
            or start < prior_resolver or finish < prior_join
            or node['resolver_stage1_ticks'] != resolved - start
            or node['stage1_end_to_join_stamp_ticks'] != finish - resolved
            or node['producer_stamp_to_resolver_start_ticks'] != start - release
            or (persistent and node['round_release_to_resolver_start_ticks'] != start - release)):
        raise ValueError(f"{key}: invalid CCU worker allocation or publication-to-join evidence "
                         f"at [{node['row_begin']},{node['row_end']})")

    # Stage 1 may run ahead of the previous join. The consumer still needs
    # both the resolved descriptor and exclusive use of the payload workers.
    hidden = max(0, min(resolved, prior_join) - start)
    return dict(active_ccu_workers=node['active_ccu_workers'], publish_bound_tick=release,
                publish_to_resolver_ticks=start-release, stage1_end_tick=resolved,
                stage1_dispatch_ticks=start-max(prior_resolver, release),
                stage1_ticks=resolved-start, stage1_hidden_until_prior_join_ticks=hidden,
                stage1_exposed_ticks=resolved-start-hidden,
                stage1_end_to_join_ticks=finish-resolved,
                consumer_eligible_tick=consume_bound, consumer_window_ticks=finish-consume_bound,
                supply_gap_ticks=max(release-prior_join, 0) if previous else 0,
                prior_join_after_publication_ticks=max(prior_join-release, 0),
                after_publication_and_prior_join_ticks=max(start-max(prior_join, release), 0))


def _get_budget(nodes):
    """Decompose one replay on its device clock, including empty GETs.

    A list published before the previous join is queued behind that node.
    Such time overlaps the preceding service and cannot be charged twice.
    """
    budget = dict(first_publication_tick=nodes[0]['publish_bound_tick'],
                  first_dispatch_ticks=nodes[0]['after_publication_and_prior_join_ticks'],
                  supply_gap_ticks=sum(n['supply_gap_ticks'] for n in nodes[1:]),
                  redispatch_ticks=sum(n['after_publication_and_prior_join_ticks'] for n in nodes[1:]),
                  stage1_exposed_ticks=sum(n['stage1_exposed_ticks'] for n in nodes),
                  consumer_window_ticks=sum(n['consumer_window_ticks'] for n in nodes))
    if sum(budget.values()) != nodes[-1]['completion_bound_tick']:
        raise ValueError('GET budget does not reconstruct the final join')
    budget['stage1_hidden_until_prior_join_ticks'] = sum(n['stage1_hidden_until_prior_join_ticks'] for n in nodes)
    budget['stage1_ticks'] = sum(n['stage1_ticks'] for n in nodes)
    budget['prior_join_after_publication_ticks'] = sum(n['prior_join_after_publication_ticks'] for n in nodes[1:])
    return budget


def _profile_arm(key, record, counts):
    reports = record['diagnostic_samples']
    if len(reports) != 5 or len({r['origin_cycle'] for r in reports}) != 5:
        raise ValueError(f'{key}: expected five independent traces with distinct device origins')
    fused = key in ('aiv', 'historical-aiv')
    persistent = key in _PERSISTENT
    lookahead = key.startswith(('ccu-lookahead', 'ccu-prepared'))
    prepared = key.startswith('ccu-prepared')
    if (record.get('resolver_lookahead', False) is not lookahead
            or record.get('prepared_addresses', False) is not prepared):
        raise ValueError(f'{key}: resolver or address mode differs from the requested control')
    workers = None if fused else record['ccu_ready']['workers']
    wave = None if fused else record['ccu_ready']['wave_reads']
    expected_workers = 6 if key == 'ccu-persistent4-w6' else 4
    expected_aics = 31 if persistent or key in ('ccu-stagger4-8-8', 'ccu-overlap4-resolver2') else 32
    if (record['producer_aics'] != expected_aics
            or (not fused and (workers != expected_workers or wave != 64 or record['ccu_ready']['aiv_cores'] != 2))):
        raise ValueError(f'{key}: producer or CCU allocation differs from the requested B16 control')
    ranges = _expected_ranges(key)
    get_ranges = [] if fused else [list(span) for span in ranges]
    mix_ranges = [[0, len(counts)]] if persistent or fused else get_ranges
    captured = record.get('captured_launches')
    if (captured != dict(mix=mix_ranges, ccu_get=get_ranges)
            or any(type(row) is not int for spans in captured.values() for span in spans for row in span)):
        raise ValueError(f'{key}: clean captured MIX/CCU GET ranges differ from the prescribed graph')
    rounds = [(i, i + 4) for i in range(0, 20, 4)]
    rows = list(range(len(counts)))
    queries = {(row, q) for row in rows for q in range(4)}
    samples = []
    for report in reports:
        nodes = report['get_nodes']
        stages = report['producer_stages']
        if (report['clock'] != 'AscendC GetSystemCycle' or not stages['score_shards']
                or [(r['row_begin'], r['row_end']) for r in report['rounds']] != rounds
                or [r['reads'] for r in report['rounds']] != [sum(counts[i:j]) for i, j in rounds]
                or [r['row'] for r in stages['rows']] != rows
                or {(q['row'], q['q']) for q in stages['queries']} != queries
                or (not fused and [r['row'] for r in (stages['gather_rows'] or [])] != rows)):
            raise ValueError(f'{key}: incomplete score, query, round or descriptor evidence')
        if [(n['row_begin'], n['row_end']) for n in nodes] != ranges:
            raise ValueError(f'{key}: GET profile ranges differ from the prescribed graph')

        per_node = []
        for index, (node, (begin, end)) in enumerate(zip(nodes, ranges)):
            reads = sum(counts[begin:end])
            if node['reads'] != reads or ('round_release_tick' in node) != persistent:
                raise ValueError(f'{key}: GET ledger or release stamp disagrees at rows [{begin},{end})')
            start, finish = node['get_start_tick'], node['get_done_tick']
            if not 0 <= start < finish:
                raise ValueError(f'{key}: invalid GET bounds at rows [{begin},{end})')
            info = dict(resolver_entry_or_submit_tick=start, completion_bound_tick=finish)
            if not fused:
                previous = nodes[index - 1] if index else None
                info.update(_ccu_timing(key, node, previous, persistent, lookahead, workers, wave))
            per_node.append(info)
        payload = [n for n in nodes if n['reads'] > 0]
        if not payload or report['all_get_done_bound_tick'] != max(n['get_done_tick'] for n in nodes):
            raise ValueError(f'{key}: missing payload or inconsistent final join bound')
        sample = dict(nodes=per_node, last_payload_done_bound_tick=max(n['get_done_tick'] for n in payload),
                      all_nodes_done_bound_tick=report['all_get_done_bound_tick'])
        if not fused:
            sample['get_budget'] = _get_budget(per_node)
        if persistent:
            # The producer and consumer share the cycle counter within this replay.
            # A later pre-ready store stamp inside these bounds locates producer progress.
            later = [(per_node[i], other['round_release_tick']) for i, n in enumerate(nodes) if n['reads']
                     for other in nodes[i + 1:]]
            sample.update(resolver_entries_before_later_releases=sum(n['resolver_entry_or_submit_tick'] < t for n, t in later),
                          later_releases_within_stage1_end_to_join=sum(
                              n['consumer_eligible_tick'] <= t <= n['completion_bound_tick'] for n, t in later))
        samples.append(sample)
    node_medians = []
    for i, (begin, end) in enumerate(ranges):
        node_medians.append(dict(row_begin=begin, row_end=end, reads=sum(counts[begin:end]),
                                 **{field: median(s['nodes'][i][field] for s in samples)
                                    for field in samples[0]['nodes'][i]}))
    evidence = dict(samples=samples, node_medians=node_medians, captured_launches=captured, producer_aics=record['producer_aics'],
                    resolver_lookahead=lookahead, prepared_addresses=prepared,
                    ccu_workers=workers, wave_reads=wave, publication_bound=(
                        'Q1_tick_before_ready_store' if persistent else 'MIX_commitDone' if not fused else 'fused_AIV'),
                    median_last_payload_done_bound_tick=median(s['last_payload_done_bound_tick'] for s in samples),
                    median_all_nodes_done_bound_tick=median(s['all_nodes_done_bound_tick'] for s in samples))
    if not fused:
        evidence['median_get_budget'] = {field: median(s['get_budget'][field] for s in samples)
                                         for field in samples[0]['get_budget']}
        evidence['traces_with_stage1_before_prior_join'] = sum(
            s['get_budget']['stage1_hidden_until_prior_join_ticks'] > 0 for s in samples)
    if persistent:
        early = sum(s['resolver_entries_before_later_releases'] > 0 for s in samples)
        witness = sum(s['later_releases_within_stage1_end_to_join'] > 0 for s in samples)
        evidence.update(traces_with_resolver_before_later_release=early,
                        traces_with_later_release_inside_stage1_end_to_join=witness)
    return evidence


def persistent_report(audit, by_key):
    """Build the acceptance result from a successful same-card compare_audit."""
    arms = OPTIMIZED_ARMS if set(by_key) == set(OPTIMIZED_ARMS) else PERSISTENT_ARMS
    if (set(by_key) != set(arms) or set(audit['timing']) != set(by_key)
            or audit['correctness'] != 'PASS' or audit.get('logical_output_match') != 'MATCH'):
        raise ValueError('Incomplete audited persistent controls or logical-output verification')
    counts = by_key['historical-aiv']['checked'][0]['counts']
    if len(counts) != 20 or sum(counts) != audit['reads']:
        raise ValueError('Expected the audited BS20 row ledger')
    clean, producer, profiles, paths = {}, {}, {}, {}
    for key in arms:
        record = by_key[key]
        if len(record['checked']) != 10 or any(step['counts'] != counts for step in record['checked']):
            raise ValueError(f'{key}: independent checked replays differ from the audited row ledger')
        clean[key] = _checked_timing(audit['timing'][key])
        profiles[key] = _profile_arm(key, record, counts)
        fused = key in ('aiv', 'historical-aiv')
        paths[key] = _critical_path(record['diagnostic_samples'], 'aiv_fused' if fused else 'ccu')
        if fused:
            if record['producer_only'] is not None:
                raise ValueError(f'{key}: fused AIV has no producer-only sample')
        else:
            producer[key] = _checked_timing(record['producer_only']['timing'])

    pairs = {f'{key}_vs_historical_aiv': ('historical-aiv', key) for key in arms if key != 'historical-aiv'}
    pairs.update({label: pair for label, pair in _CONTROLS.items() if all(key in arms for key in pair)})
    full = {label: _delta(clean[a], clean[b], a, b) for label, (a, b) in pairs.items()}
    isolated = {label: _delta(producer[a], producer[b], a, b) for label, (a, b) in pairs.items() if a in producer}
    effects = {}
    for label, scope in _EFFECT_SCOPES.items():
        if label not in pairs:
            continue
        graph, standalone = full[label], isolated[label]
        effects[label] = dict(scope=scope, clean_graph_direction=graph['direction'],
                              graph_separation=graph['sample_ranges'], producer_separation=standalone['sample_ranges'],
                              graph_delta_minus_producer_delta_mean_us=graph['delta_mean_us']-standalone['delta_mean_us'],
                              graph_delta_minus_producer_delta_p50_us=graph['delta_p50_us']-standalone['delta_p50_us'])
    stages = {label: compare_producer_stages(by_key[a]['diagnostic_samples'], by_key[b]['diagnostic_samples'])
              for label, (a, b) in pairs.items()}
    acceptance = {}
    for key in (*PERSISTENT_CANDIDATES, *_EXTRA):
        if key not in arms:
            continue
        controls = {base: _delta(clean[base], clean[key], base, key)
                    for base in ('historical-aiv', 'historical-ccu', 'historical-ccu-overlap4', 'aiv', 'ccu')}
        old = ('historical-aiv', 'historical-ccu')
        acceptance[key] = dict(contrasts=controls, beats_both_historical_mean_and_p50=all(
            controls[base]['direction'] == 'faster' for base in old), faster_than_both_in_all_clean_samples=all(
            controls[base]['sample_ranges'] == 'faster' for base in old))
    return dict(correctness='PASS', reads=sum(counts), counts=counts, complete_graph_timing=clean,
                producer_only_timing=producer, complete_graph=full, producer_only=isolated,
                profiles=profiles, critical_paths=paths, producer_stages=stages, acceptance=acceptance, controls=effects,
                profile_scope='Each trace has its own first LI score start. The release tick precedes the ready store. '
                              'Resolver entry bounds GET start. Stage-1 end and the post-join stamp enclose payload activity and idle time. '
                              'Only nonempty GET nodes contribute to the last payload completion bound. '
                              'Each GET budget reconstructs one final join. Consumer windows start at the later of '
                              'stage-1 end and prior join. Hidden stage-1 time precedes prior join and need not overlap DMA. '
                              'Independently aggregated median fields need not sum to the median final join.')


def print_persistent_report(report):
    for key, profile in report['profiles'].items():
        path = report['critical_paths'][key]['median']
        print(f"PERSISTENT_TIMELINE arm={key} traces=5 unit=GetSystemCycle_ticks origin=first_LI_score_start "
              f"producer_aics={profile['producer_aics']} ccu_workers={profile['ccu_workers']} "
              f"clean_captured_MIX={len(profile['captured_launches']['mix'])} clean_captured_CCU_GET={len(profile['captured_launches']['ccu_get'])} "
              f"publication_bound={profile['publication_bound']} median_first_get_bound={path['first_active_get_start_bound']} "
              f"last_post={path['last_post']} last_payload_done_bound={profile['median_last_payload_done_bound_tick']} "
              f"all_nodes_done_bound={profile['median_all_nodes_done_bound_tick']} "
              f"later_post_end_within_node_pairs={path['post_end_stamped_during_get_pairs']} "
              f"traces_resolver_before_later_release={profile.get('traces_with_resolver_before_later_release','NA')} "
              f"traces_later_release_within_stage1_end_to_join={profile.get('traces_with_later_release_inside_stage1_end_to_join','NA')}")
        if profile['ccu_workers'] is not None:
            budget = profile['median_get_budget']
            print(f"PERSISTENT_BUDGET arm={key} median_ticks "
                  f"lookahead={profile['resolver_lookahead']} prepared={profile['prepared_addresses']} "
                  f"first_publish={budget['first_publication_tick']} first_dispatch={budget['first_dispatch_ticks']} "
                  f"supply_gap={budget['supply_gap_ticks']} redispatch={budget['redispatch_ticks']} "
                  f"stage1_sum={budget['stage1_ticks']} exposed_stage1={budget['stage1_exposed_ticks']} "
                  f"hidden_stage1={budget['stage1_hidden_until_prior_join_ticks']} "
                  f"traces_with_hidden_stage1={profile['traces_with_stage1_before_prior_join']} "
                  f"consumer_window_sum={budget['consumer_window_ticks']} "
                  f"prior_join_after_publish_nonadditive={budget['prior_join_after_publication_ticks']}")
            for node in profile['node_medians']:
                print(f"PERSISTENT_GET arm={key} rows=[{node['row_begin']},{node['row_end']}) reads={node['reads']} "
                      f"active_workers={node['active_ccu_workers']} wave_reads={profile['wave_reads']} median_ticks "
                      f"release_or_commit={node['publish_bound_tick']} resolver={node['resolver_entry_or_submit_tick']} "
                      f"stage1_end={node['stage1_end_tick']} join={node['completion_bound_tick']} "
                      f"publish_to_resolver={node['publish_to_resolver_ticks']} "
                      f"stage1_dispatch={node['stage1_dispatch_ticks']} "
                      f"hidden_stage1={node['stage1_hidden_until_prior_join_ticks']} "
                      f"consumer_eligible={node['consumer_eligible_tick']} "
                      f"supply_gap={node['supply_gap_ticks']} "
                      f"prior_join_after_publish={node['prior_join_after_publication_ticks']} "
                      f"after_publish_and_prior_join={node['after_publication_and_prior_join_ticks']}")
    for scope in ('complete_graph', 'producer_only'):
        for label, item in report[scope].items():
            print(f"PERSISTENT_DELTA scope={scope} control={label} candidate_minus_reference_mean_us={item['delta_mean_us']:+.2f} "
                  f"p50_us={item['delta_p50_us']:+.2f} sample_ranges={item['sample_ranges']}")
    for label, effect in report['controls'].items():
        print(f"PERSISTENT_CONTROL control={label} changed={effect['scope']} graph_direction={effect['clean_graph_direction']} "
              f"graph_ranges={effect['graph_separation']} producer_ranges={effect['producer_separation']} "
              f"graph_delta_minus_producer_delta_mean_us={effect['graph_delta_minus_producer_delta_mean_us']:+.2f} "
              f"p50_us={effect['graph_delta_minus_producer_delta_p50_us']:+.2f} "
              "scope=independent_graph_and_producer_contrasts_including_schedule_and_overlap")
    print_producer_checks(report['producer_stages'])
    for key, result in report['acceptance'].items():
        for baseline, delta in result['contrasts'].items():
            print(f"PERSISTENT_TARGET arm={key} baseline={baseline} mean_us={delta['delta_mean_us']:+.2f} "
                  f"p50_us={delta['delta_p50_us']:+.2f} sample_ranges={delta['sample_ranges']}")
        print(f"PERSISTENT_ACCEPT arm={key} logical_correctness=PASS "
              f"beats_historical_A_and_C_mean_and_P50={result['beats_both_historical_mean_and_p50']} "
              f"faster_than_both_in_all_clean_samples={result['faster_than_both_in_all_clean_samples']}")
    print("PERSISTENT_SCOPE release=stamp_before_ready_store stage1_end_to_join=payload_window_upper_bound "
          "active_workers=SDK_observed_missions per_worker_read_counters=unavailable", flush=True)
