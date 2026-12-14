# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy

import numpy as np
import pytest

from b16_stage_diagnostics import diagnostic_report, post_worker_reads, print_diagnostic


def post_trace(export=True):
    rows = []
    for first in (100, 110, 150, 165):
        q = [first+10, first+11, first+14, first+20, first+25, 0 if export else 235,
             first+30 if export else 240, first, first+10]
        rows.append([q.copy() for _ in range(4)])
    return np.array(rows)


def ccu_profile(start, resolved, finish, reads):
    return [dict(kernel_start_cycle=start, kernel_finish_cycle=finish, active_requests=reads,
                 ccu=dict(reads=reads, resolve_cycles=resolved-start, device_ccu_cycles=finish-resolved))]


def _shards(trace):
    shards = np.zeros((len(trace), 3, 5), dtype=np.int64)
    for row, q in enumerate(trace[:, 0]):
        shards[row, 0] = [1, q[7], q[0] - 1, 7, 11]
        shards[row, 1] = [0, q[7] - 1, q[0] + 1, 0, 4]  # stale, inactive
        shards[row, 2] = [1, q[7] + 2, q[0], 0, 7]
    return shards


def test_device_events_use_measured_score_post_and_fetch_intervals_only():
    import json
    offset = 2**54 + 1
    trace = post_trace(export=False) + offset
    shards = _shards(trace)
    # One row bypasses ScoreRange and one Q has no selection duration.
    trace[2, :, 7] = trace[2, :, 0]
    shards[2, :, 0] = 0
    trace[1, 3, 2] = trace[1, 3, 1]
    lanes = np.array([[[1, 96, 111, 0], [2, 111, 140, 0], [4, 140, 141, 0], [3, 141, 230, 0]],
                      [[2, 110, 125, 0], [3, 125, 125, 0], [3, 125, 210, 0], [4, 210, 234, 0]]])
    lanes[:, :, 1:3] += offset
    fetch = lanes, np.array([[0, 0, 8, 4], [0, 0, 5, 3]])
    base = diagnostic_report(trace, [1, 8, 4, 0], 2, 1.5, fetch=fetch)
    assert "device_events" not in base
    report = diagnostic_report(trace, [1, 8, 4, 0], 2, 1.5, fetch=fetch, score_shards=shards)
    events = report["device_events"]
    assert json.loads(json.dumps(events)) == events
    assert report["origin_cycle"] == offset + 100
    assert all(e["end_tick"] > e["start_tick"] for e in events)
    assert events == sorted(events, key=lambda e: e["start_tick"])
    assert [e for e in events if "worker" in e] == [
        dict(stage=phase, start_tick=start, end_tick=end, worker=w, ordinal=i)
        for phase, start, end, w, i in [("fifo_wait", -4, 11, 0, 0), ("submit", 10, 25, 1, 0),
                                       ("submit", 11, 40, 0, 1), ("cq_poll", 25, 110, 1, 2),
                                       ("pacing", 40, 41, 0, 2), ("cq_poll", 41, 130, 0, 3)]]
    score = [e for e in events if e["stage"] == "score"]
    assert len(score) == 6 and {e["row"] for e in score} == {0, 1, 3}
    assert score[:2] == [dict(stage="score", start_tick=0, end_tick=9, row=0, aiv=0, tile_begin=7, tile_end=11),
                         dict(stage="score", start_tick=2, end_tick=10, row=0, aiv=2, tile_begin=0, tile_end=7)]
    post = [e for e in events if "q" in e]
    assert len(post) == 4 * 4 * 3 - 1
    assert [e for e in post if e["row"] == 0 and e["q"] == 3] == [
        dict(stage=stage, start_tick=start, end_tick=end, row=0, q=3)
        for stage, start, end in [("topk", 11, 14), ("lidu", 14, 20), ("plan_install", 20, 25)]]
    assert report["producer_stages"]["queries"] == base["producer_stages"]["queries"]
    assert report["get_nodes"] == base["get_nodes"]
    from b16_trace_export import export_trace
    result = export_trace([dict(audit_key="aiv", diagnostic_samples=[report])], 1, 1000)
    assert result["metadata"]["first_score_display_tick"] == 4
    spans = [e for e in result["traceEvents"] if e.get("cat") == "device"]
    assert len(spans) == len(events)
    assert all(e["ts"] >= 0 and e["dur"] == e["args"]["ticks"] / 1000 for e in spans)
    assert min(e["ts"] for e in spans if e["name"] == "score") == .004


@pytest.mark.parametrize("stripe", [None, False, True])
def test_device_events_only_use_recorded_descriptor_lanes(stripe):
    trace = np.pad(post_trace(), ((0, 0), (0, 0), (0, 7)))
    trace[:, :, 13] = trace[:, :, 3]
    trace[:, :, 14] = trace[:, :, 13] + [1, 2, 3, 4]
    profile = ccu_profile(201, 209, 220, 13)
    options = {}
    if stripe is not None:
        profile[0]["ccu"].update(missions=1 if stripe else 3, reads_per_mission=64)
        options.update(round_release_ticks=[195], resolver_lookahead=True, mix_ccu=True,
                       post_ccu=True, post_stripe=stripe, ccu_workers=6 if stripe else 4,
                       worker_lookahead=stripe)
    report = diagnostic_report(trace, [1, 8, 4, 0], 4, 1.3, score_shards=_shards(trace),
                               gather_stamps=trace[:, 1, 3:5], ccu_profiles=[(0, 4, profile)], **options)
    events = report["device_events"]
    assert all("worker" not in e for e in events)
    assert [e for e in events if e["stage"] == "gather"] == [
        dict(stage="gather", row=r, q=1, start_tick=start, end_tick=start + 5)
        for r, start in enumerate([20, 30, 70, 85])]
    queries = range(4) if stripe else [2] if stripe is False else []
    assert [e for e in events if e["stage"] == "post_descriptor"] == [
        dict(stage="post_descriptor", row=r, q=q, start_tick=start, end_tick=start + q + 1)
        for r, start in enumerate([20, 30, 70, 85]) for q in queries]


def test_fast_assignment_advances_physical_quota_until_the_last_complete_cycle():
    from b16_stage_diagnostics import fast_worker_reads

    for cuts in ([2944, 2944, 2816, 3328, 2467], [0, 128, 0, 128, 63], [128, 0, 0, 0, 769],
                 [0] * 5, [32768] * 5):
        for i, count in enumerate(cuts):
            logical = fast_worker_reads(cuts, i)
            shift = i * 3 % 7
            physical = logical[shift:] + logical[:shift]
            # Independent, request-by-request physical worker oracle.
            offset = sum(cuts[:i])
            prefix = count if i < 4 else min(count, (-offset) % 896)
            expected = [0] * 7
            for j in range(count):
                worker = ((j + offset) // 128 if j < prefix else (j - prefix) // 64) % 7
                expected[worker] += 1
            assert physical == expected
    with pytest.raises(ValueError, match="lease cuts"):
        fast_worker_reads([64, 0, 0, 0, 1], 0)


@pytest.mark.parametrize("alignment,prefetch,issued", [
    (64, False, [2944, 2944, 2816, 3328, 2467]),
    (128, True, [2944, 2944, 2816, 3328, 2467]),
    (448, False, [2688, 3136, 2688, 3136, 2851]),
    (896, False, [2688, 2688, 2688, 3584, 2851]),
    (896, True, [2688, 2688, 2688, 3584, 2851]),
])
def test_seven_worker_chain_preserves_row_counts_and_reports_issued_intervals(alignment, prefetch, issued):
    trace = np.pad(np.tile(post_trace(), (5, 1, 1)), ((0, 0), (0, 0), (0, 7)))
    trace[:, :, 13:15] = trace[:, :, 3:5]
    gathered = [2953, 2981, 2830, 3271, 2464]
    counts = [n for total in gathered for n in (total, 0, 0, 0)]
    profiles = []
    for i, reads in enumerate(issued):
        start = 210 + i * 10
        p = ccu_profile(start, start+5, 320 if i == 4 else start+5, reads)
        p[0]["ccu"].update(missions=7, reads_per_mission=64)
        profiles.append((4*i, 4*i+4, p))

    release = [200] * 5
    gather = trace[:, 1, 3:5].copy()
    commits = packed = None
    if prefetch:
        # Fast publication can elect any lane. Q1 may finish its map
        # installation later even though every descriptor is already ready.
        gather[3, 1] = 220
        trace[3, 1, 4] = 225
        trace[3, 1, 6] = 230
        release = [210 + 10*i for i in range(5)]
        commits = trace[:, :, 14].copy()
        commits[3::4, 3] = release
        trace[3::4, 3, 4] = commits[3::4, 3] + 7
        trace[3::4, 3, 6] = commits[3::4, 3] + 8
        packed = np.ones_like(commits)
        packed[0, 2] = 0

    def check(width=alignment, aligned=True):
        return diagnostic_report(trace, counts, 4, 1.1, ccu_profiles=profiles, round_release_ticks=release,
                                 gather_stamps=gather,
                                 resolver_lookahead=True, worker_lookahead=True, mix_ccu=True, post_ccu=True,
                                 post_stripe=True, post_chain=True, ccu_workers=7, post_aligned=aligned,
                                 post_alignment=width, post_prefetch=prefetch,
                                 post_commit_stamps=commits, post_ub_packed=packed)

    report = check()
    assert ("Q1 local" in report["stage_meaning"]["export_ticks"]) is prefetch
    nodes = report["get_nodes"]
    if prefetch:
        release[0] = int(trace[3, 3, 14]) - 1
        with pytest.raises(ValueError, match="precedes descriptor production"):
            check()
        release[0] = 210
        assert nodes[0]["post_commit_q_ticks"][-1][-1] == 110
        assert nodes[0]["post_ub_packed_q"][0] == [1, 1, 0, 1]
        packed[0, 2] = 2
        with pytest.raises(ValueError, match="UB path markers"):
            check()
        packed[0, 2] = 0
        commits[3, 3] -= 1
        with pytest.raises(ValueError, match="latest Fast Post vote"):
            check()
        commits[3, 3] += 1
    assert [n["gathered_reads"] for n in nodes] == gathered
    assert [n["reads"] for n in nodes] == issued
    assert [(n["request_begin"], n["request_end"]) for n in nodes] == [
        (sum(issued[:i]), sum(issued[:i+1])) for i in range(5)]
    for width, flag in ((0, True), (384, True), (alignment, False), (True, True)):
        with pytest.raises(ValueError, match="alignment"):
            check(width, flag)
    profiles[0][2][0]["ccu"]["reads"] = gathered[0]
    with pytest.raises(ValueError, match="resolver/consumer"):
        check()


@pytest.mark.parametrize("aligned,workers", [(False, 6), (True, 6), (False, 7)])
def test_post_chain_one_shared_join_and_zero_intermediate_stamps(aligned, workers):
    trace = np.pad(np.tile(post_trace(), (5, 1, 1)), ((0, 0), (0, 0), (0, 7)))
    trace[:, :, 13:15] = trace[:, :, 3:5]
    profiles = []
    for i in range(5):
        start = 210 + i * 10
        issued = [384, 384, 384, 384, 464][i] if aligned else 400
        p = ccu_profile(start, start+5, 320 if i == 4 else start+5, issued)
        p[0]["ccu"].update(missions=workers, reads_per_mission=64)
        profiles.append((4*i, 4*i+4, p))

    def check():
        return diagnostic_report(trace, [100]*20, 4, 1.1, ccu_profiles=profiles, round_release_ticks=[200]*5,
                                 resolver_lookahead=True, worker_lookahead=True, mix_ccu=True, post_ccu=True,
                                 post_stripe=True, post_chain=True, ccu_workers=workers, post_aligned=aligned)

    report = check()
    assert report["all_get_done_bound_tick"] == 220
    assert all(n["get_done_tick"] == 220 and n["join_scope"] == "chain" and not n["producer_overlap"]
               for n in report["get_nodes"])
    from b16_trace_export import export_trace
    trace_events = export_trace([dict(audit_key="chain", diagnostic_samples=[report])], 1, 1000)["traceEvents"]
    bounds = [e for e in trace_events if e.get("cat") == "bound"]
    assert len(bounds) == 1 and bounds[0]["args"]["end_tick"] == 220
    assert all(e.get("cat") != "device" for e in trace_events)
    if aligned:
        headers = [e["args"] for e in trace_events if e.get("name", "").endswith(" finalize")]
        assert [(h["gathered_reads"], h["reads"]) for h in headers] == [(400, 384)] * 4 + [(400, 464)]
        assert [(n["gathered_reads"], n["request_begin"], n["request_end"]) for n in report["get_nodes"]] == [
            (400, 0, 384), (400, 384, 768), (400, 768, 1152), (400, 1152, 1536), (400, 1536, 2000)]
        for evidence in (profiles[0][2][0], profiles[0][2][0]["ccu"]):
            field = "reads" if "reads" in evidence else "active_requests"
            evidence[field] = 400
            with pytest.raises(ValueError, match="resolver/consumer"):
                check()
            evidence[field] = 384
    profiles[0][2][0]["ccu"]["device_ccu_cycles"] = 1
    with pytest.raises(ValueError, match="intermediate completion"):
        check()
    profiles[0][2][0]["ccu"]["device_ccu_cycles"] = 0
    profiles[-1][2][0]["ccu"]["device_ccu_cycles"] = 0
    with pytest.raises(ValueError, match="resolver/consumer"):
        check()


@pytest.mark.parametrize("batch", (16, 24, 32))
@pytest.mark.parametrize("alignment", (0, 448, 896))
def test_paired_score_rounds_use_real_header_stamps_and_one_chain_join(batch, alignment):
    groups = batch // 4
    trace = np.pad(np.tile(post_trace(), (groups, 1, 1)), ((0, 0), (0, 0), (0, 7)))
    trace[:, :, 13:15] = trace[:, :, 3:5]
    counts = [125] * batch
    releases = [201 + 10 * i for i in range(groups)]
    commits = trace[:, :, 14].copy()
    commits[3::4, 2] = releases
    trace[3::4, 2, 4] = commits[3::4, 2] + 1
    trace[3::4, 2, 6] = commits[3::4, 2] + 2
    profiles = []
    # Official local mode issues all 500 reads. The aligned modes carry
    # short tails, and can even publish zero reads for individual groups.
    width = alignment or 1
    cuts = [500*i // width * width for i in range(groups)] + [sum(counts)]
    for i, start in enumerate(releases):
        issued = cuts[i+1] - cuts[i]
        p = ccu_profile(start, start + 5, 400 if i == groups-1 else start + 5, issued)
        p[0]["ccu"].update(missions=min((issued+63)//64, 7), reads_per_mission=64)
        profiles.append((4*i, 4*i+4, p))

    def decode(size=2):
        return diagnostic_report(trace, counts, size, 0.8, ccu_profiles=profiles, round_release_ticks=releases,
                                 resolver_lookahead=True, worker_lookahead=True, mix_ccu=True, post_ccu=True,
                                 post_stripe=True, post_chain=True, ccu_workers=7, post_aligned=bool(alignment),
                                 post_alignment=alignment, post_prefetch=True, post_commit_stamps=commits,
                                 post_ub_packed=np.ones_like(commits), score_shards=_shards(trace),
                                 gather_stamps=trace[:, 1, 3:5], paired=True)

    report = decode()
    assert len(report["rounds"]) == 2 * groups
    assert len(report["get_nodes"]) == groups
    assert len([e for e in report["device_events"] if e["stage"] == "post_descriptor"]) == batch * 4
    for i, node in enumerate(report["get_nodes"]):
        assert node["get_start_tick"] == node["round_release_tick"] == releases[i] - 100
        assert node["resolver_stage1_end_tick"] == releases[i] + 5 - 100
        assert node["get_done_tick"] == 300 and node["join_scope"] == "chain"
        assert node["gathered_reads"] == 500
        assert (node["request_begin"], node["request_end"]) == (cuts[i], cuts[i+1])
    with pytest.raises(ValueError, match="Paired Post"):
        decode(4)
    profiles[-2][2][0]["ccu"]["device_ccu_cycles"] = 5
    with pytest.raises(ValueError, match="intermediate completion"):
        decode()
    profiles[-2][2][0]["ccu"]["device_ccu_cycles"] = 0
    profiles[-1][2][0]["ccu"]["device_ccu_cycles"] = 0
    with pytest.raises(ValueError, match="resolver/consumer"):
        decode()


def test_ccu_chunk_observes_later_producer_and_join_bound(capsys):
    profiles = [(0, 2, ccu_profile(146, 158, 200, 9)), (2, 4, ccu_profile(205, 214, 220, 4))]
    r = diagnostic_report(post_trace(), [1, 8, 4, 0], 2, 1.1, ccu_profiles=profiles)
    first, last = r["get_nodes"]
    assert first["producer_last_stamp_tick"] == 40
    assert first["get_start_tick"] == 46 and first["resolver_stage1_ticks"] == 12
    assert first["stage1_end_to_join_stamp_ticks"] == 42
    assert first["producer_overlap"] == [dict(row_begin=2, row_end=4, envelope_intersection_ticks=40,
                                              last_post_during_get=True, score_envelope_ticks=25,
                                              post_envelope_ticks=29, stage1_with_post_ticks=0,
                                              stage1_end_to_join_with_post_ticks=29)]
    assert last["producer_overlap"] == []
    print_diagnostic("ccu-pipeline", r)
    lines = capsys.readouterr().out
    assert "max_round_post_overlap_bound=0" in lines
    assert "stage1_with_post_bound=0 stage1_end_to_join_with_post_bound=29" in lines
    assert r["last_post_tick"] == 90 and r["all_get_done_bound_tick"] == 120
    assert r["get_done_minus_last_post_ticks"] == 30

    serial = [(0, 4, ccu_profile(201, 209, 220, 13))]
    assert diagnostic_report(post_trace(), [1, 8, 4, 0], 2, 1.3, ccu_profiles=serial)["get_nodes"][0]["producer_overlap"] == []
    for field, wrong in [("kernel_start_cycle", 135), ("active_requests", 8), ("kernel_finish_cycle", 201)]:
        damaged = deepcopy(profiles)
        damaged[0][2][0][field] = wrong
        with pytest.raises(ValueError, match="Invalid CCU"):
            diagnostic_report(post_trace(), [1, 8, 4, 0], 2, 1.1, ccu_profiles=damaged)


def test_aiv_does_not_assign_shared_cq_receipts_to_individual_rows():
    lane = [[1, 102, 120, 0], [2, 120, 152, 0], [3, 152, 230, 0], [0, 0, 0, 0]]
    fetch = [[lane], [[0, 0, 13, 3]]]
    r = diagnostic_report(post_trace(export=False), [1, 8, 4, 0], 2, 1.5, fetch=fetch)
    node, = r["get_nodes"]
    assert (node["row_begin"], node["row_end"], node["reads"]) == (0, 4, 13)
    assert node["get_start_tick"] == 20 and node["get_done_tick"] == 135
    assert node["last_observed_cq_poll_end_tick"] == 130
    assert node["workers"][0]["cq_poll_ticks"] == 78
    assert node["producer_overlap"][0]["submit_with_post_ticks"] == 15
    assert node["producer_overlap"][1]["cq_poll_with_post_ticks"] == 29
    assert [x["envelope_intersection_ticks"] for x in node["producer_overlap"]] == [15, 40]
    with pytest.raises(ValueError, match="CQ and submitted"):
        diagnostic_report(post_trace(export=False), [1, 7, 4, 0], 2, 1.5, fetch=fetch)


def producer_report(*, offset=0, delay=0, tiles=8, gather=False):
    trace = post_trace() + offset
    trace[:, :, 5] = 0
    # Delay a single TopK lane, consume less of its LIDU interval, and keep
    # all end-of-graph timestamps constant to catch hidden local regressions.
    trace[0, 3, 2] += delay
    shards = np.zeros((4, 2, 5), dtype=np.int64)
    for row, stamp in enumerate(trace[:, 0]):
        shards[row, 0] = [1, stamp[7], stamp[0], 0, tiles]
        shards[row, 1] = [1, stamp[7]+1, stamp[0]-1, 0, tiles]
    intervals = trace[:, 1, [3, 4]] if gather else None
    return diagnostic_report(trace, [1, 8, 4, 0], 2, 1.3,
                             ccu_profiles=[(0, 4, ccu_profile(201+offset, 209+offset, 220+offset, 13))],
                             score_shards=shards, gather_stamps=intervals)


def test_producer_stage_samples_detect_local_change_at_equal_graph_time():
    from b16_stage_diagnostics import compare_producer_stages

    baseline = [producer_report(offset=t, delay=d) for t, d in [(0, 0), (1000, 0), (2000, 4)]]
    trial = [producer_report(offset=t, delay=d) for t, d in [(10, 1), (200, 3), (70, 2)]]
    assert baseline[0]['graph_event_us'] == trial[1]['graph_event_us']
    result = compare_producer_stages(baseline, trial)
    worst = result['queries']['worst_by_stage']['topk_ticks']
    assert (worst['row'], worst['q']) == (0, 3)
    assert result['queries']['median_slower_locations']['topk_ticks'] == 1
    assert result['queries']['separated_slower_locations']['topk_ticks'] == 0
    assert result['queries']['stage_observations']['topk_ticks'] == dict(
        status='NO_SEPARATED_SLOWDOWN_IN_OBSERVED_SAMPLES', candidate_min_above_baseline_max=0,
        slower_p50_without_range_separation=1)
    assert result['queries']['worst_relative_by_stage']['topk_ticks'] == worst
    assert worst['baseline_samples_ticks'] == [3, 3, 7]
    assert worst['candidate_samples_ticks'] == [4, 6, 5]
    assert worst['delta_p50_ticks'] == 2 and worst['delta_p50_pct'] == pytest.approx(200/3)
    assert result['rows']['locations'][0]['durations']['topk_ticks']['candidate_p50_ticks'] == 5
    # The slow lane in row 0 is hidden inside the two-row envelope.
    assert result['rounds']['locations'][0]['durations']['topk_ticks']['delta_p50_ticks'] == 0
    assert len(result['score_shards']['locations']) == 8
    shard = result['score_shards']['locations'][1]
    assert (shard['row'], shard['aiv'], shard['tile_begin'], shard['tile_end']) == (0, 1, 0, 8)
    assert shard['durations']['score_range_ticks']['baseline_samples_ticks'] == [8, 8, 8]
    assert not result['gather_rows']['baseline_available']
    assert not result['gather_rows']['worst_by_stage']


def test_shards_only_compare_matching_tile_ranges_and_measure_gather_only_where_available():
    from b16_stage_diagnostics import compare_producer_stages

    base = producer_report()
    other = producer_report(tiles=7, gather=True)
    assert other['producer_stages']['gather_rows'] == [dict(row=i, export_ticks=5) for i in range(4)]
    summary = compare_producer_stages([base, deepcopy(base)], [other, deepcopy(other)])
    assert not summary['score_shards']['locations']
    assert summary['score_shards']['baseline_only'] == summary['score_shards']['candidate_only'] == 8
    assert summary['gather_rows']['candidate_available'] and summary['gather_rows']['candidate_only'] == 4
    with pytest.raises(ValueError, match='at least two'):
        compare_producer_stages([base], [other])
    damaged = deepcopy(base)
    damaged['producer_stages']['queries'].pop()
    with pytest.raises(ValueError, match='Unstable queries'):
        compare_producer_stages([base, damaged], [other, other])
    with pytest.raises(ValueError, match='Missing gather_rows'):
        compare_producer_stages([base, producer_report(gather=True)], [other, other])


def test_score_shards_and_gather_durations_must_match_device_stamps():
    trace = post_trace()
    kwargs = dict(ccu_profiles=[(0, 4, ccu_profile(201, 209, 220, 13))])
    stamps = trace[:, 1, [3, 4]].copy()
    stamps[0, 0] -= 1
    with pytest.raises(ValueError, match='descriptor publication'):
        diagnostic_report(trace, [1, 8, 4, 0], 2, 1.3, gather_stamps=stamps, **kwargs)
    bad = np.zeros((4, 1, 5), dtype=np.int64)
    bad[0, 0] = [1, 0, 999, 0, 2]
    with pytest.raises(ValueError, match='shard timestamps'):
        diagnostic_report(trace, [1, 8, 4, 0], 2, 1.3, score_shards=bad, **kwargs)
    with pytest.raises(ValueError, match='Missing score shards'):
        diagnostic_report(trace, [1, 8, 4, 0], 2, 1.3, score_shards=np.zeros_like(bad), **kwargs)


def test_short_row_local_ready_placeholders_do_not_extend_round_score_envelope():
    trace = post_trace()
    for q in range(4):
        trace[1, q, :5] += q
        trace[1, q, 7] = trace[1, q, 8] = trace[1, q, 0]
    report = diagnostic_report(trace, [1, 8, 4, 0], 2, 1.3,
                               ccu_profiles=[(0, 4, ccu_profile(201, 209, 220, 13))])
    assert report['producer_stages']['rows'][1]['score_envelope_ticks'] == 0
    assert report['producer_stages']['rounds'][0]['score_envelope_ticks'] == 10


def test_separated_stage_slowdown_names_the_specific_query():
    from b16_stage_diagnostics import compare_producer_stages

    base = [producer_report(offset=t, delay=0) for t in (0, 100)]
    other = [producer_report(offset=t, delay=2) for t in (20, 500)]
    q = compare_producer_stages(base, other)['queries']
    assert q['stage_observations']['topk_ticks'] == dict(
        status='SEPARATED_SLOWDOWN_OBSERVED', candidate_min_above_baseline_max=1,
        slower_p50_without_range_separation=0)
    assert q['worst_by_stage']['topk_ticks']['q'] == 3


def test_persistent_round_release_can_precede_gather_return_and_mix_tail():
    trace = post_trace()
    trace[:, :, 6] = 300
    gather = trace[:, 1, [3, 4]].copy()
    first_release, second_release = map(int, (gather[:2, 0].max(), gather[2:, 0].max()))
    nodes = [(0, 2, ccu_profile(first_release+1, first_release+5, second_release+8, 9)),
             (2, 4, ccu_profile(second_release+9, second_release+11, second_release+17, 4))]
    params = dict(ccu_profiles=nodes, gather_stamps=gather)
    r = diagnostic_report(trace, [1, 8, 4, 0], 2, 1.1,
                          round_release_ticks=np.array([first_release, second_release], dtype=np.uint64), **params)
    assert r['get_nodes'][0]['round_release_to_resolver_start_ticks'] == 1
    assert r['get_nodes'][0]['get_start_tick'] < r['get_nodes'][0]['producer_last_stamp_tick']
    assert r['get_nodes'][0]['round_release_tick'] < gather[:2, 1].max() - r['origin_cycle']
    with pytest.raises(ValueError, match='Invalid CCU'):
        diagnostic_report(trace, [1, 8, 4, 0], 2, 1.1, **params)
    for releases, message in [([first_release], 'one positive'), ([0, second_release], 'one positive'),
                              ([first_release-1, second_release], 'precedes descriptor'),
                              ([first_release+2, second_release], 'Invalid CCU')]:
        with pytest.raises(ValueError, match=message):
            diagnostic_report(trace, [1, 8, 4, 0], 2, 1.1, round_release_ticks=releases, **params)


def test_mix_resolver_profiles_leader_and_requires_ordered_resolution():
    trace = post_trace()
    trace[:, :, 6] = 300
    profiles = [(0, 2, ccu_profile(146, 195, 222, 9)), (2, 4, ccu_profile(196, 203, 229, 4))]
    options = dict(ccu_profiles=profiles, round_release_ticks=[135, 190], resolver_lookahead=True, mix_ccu=True)
    report = diagnostic_report(trace, [1, 8, 4, 0], 2, 1.1, **options)
    assert "MIX leader" in report["ccu_bound"]
    first, last = report["get_nodes"]
    assert first["resolver_scope"] == last["resolver_scope"] == "mix_full_leader"
    assert last["resolver_stage1_ticks"] == 7
    assert last["get_start_tick"] < first["get_done_tick"]
    with pytest.raises(ValueError, match="MIX resolution"):
        diagnostic_report(trace, [1, 8, 4, 0], 2, 1.1, worker_lookahead=True, **options)
    profiles[1] = (2, 4, ccu_profile(194, 203, 229, 4))
    with pytest.raises(ValueError, match="Invalid CCU resolver"):
        diagnostic_report(trace, [1, 8, 4, 0], 2, 1.1, **options)


def test_post_finalizers_can_overlap_but_must_publish_before_ordered_joins():
    profiles = [(0, 2, ccu_profile(146, 201, 222, 9)), (2, 4, ccu_profile(190, 196, 229, 4))]
    for group, workers in zip(profiles, [2, 1]):
        group[2][0]["ccu"].update(missions=workers, reads_per_mission=64)
    options = dict(ccu_profiles=profiles, round_release_ticks=[146, 190], resolver_lookahead=True, post_ccu=True)
    trace = post_trace()
    trace[:, :, 6] = 300
    with pytest.raises(ValueError, match="Post finalization requires MIX"):
        diagnostic_report(trace, [1, 8, 4, 0], 2, 1.1, **options)
    options["mix_ccu"] = True
    with pytest.raises(ValueError, match="Q2 descriptor"):
        diagnostic_report(trace, [1, 8, 4, 0], 2, 1.1, **options)
    trace = np.pad(trace, ((0, 0), (0, 0), (0, 7)))
    trace[:, 2, 13] = trace[:, 2, 3] + 1
    trace[:, 2, 14] = trace[:, 2, 4] - 1
    report = diagnostic_report(trace, [1, 8, 4, 0], 2, 1.1, **options)
    assert "Post finalization" in report["ccu_bound"]
    first, last = report["get_nodes"]
    assert first["post_descriptor_ticks"] == [3, 3]
    assert first["resolver_scope"] == last["resolver_scope"] == "post_finalize"
    assert last["resolver_stage1_ticks"] == 6
    assert last["consumer_eligible_tick"] == first["get_done_tick"]
    profiles[1][2][0]["ccu"]["missions"] = 2
    with pytest.raises(ValueError, match="nonempty rows"):
        diagnostic_report(trace, [1, 8, 4, 0], 2, 1.1, **options)
    for broken in (ccu_profile(189, 196, 229, 4), ccu_profile(190, 196, 221, 4)):
        profiles[1] = (2, 4, broken)
        with pytest.raises(ValueError, match="Invalid CCU resolver"):
            diagnostic_report(trace, [1, 8, 4, 0], 2, 1.1, **options)


@pytest.mark.parametrize("workers,independent", [(4, False), (4, True), (6, True), (7, True)])
def test_striped_post_all_q_stamps_and_active_workers(workers, independent):
    reads = 385 if workers == 7 else 321
    profiles = [(0, 2, ccu_profile(146, 201, 222, reads)), (2, 4, ccu_profile(190, 196, 229, 0))]
    for group, active in zip(profiles, (workers, 0)):
        group[2][0]["ccu"].update(missions=active, reads_per_mission=64)
    options = dict(ccu_profiles=profiles, round_release_ticks=[146, 190], resolver_lookahead=True, mix_ccu=True,
                   worker_lookahead=independent, post_ccu=True, post_stripe=True, ccu_workers=workers)
    trace = np.pad(post_trace(), ((0, 0), (0, 0), (0, 7)))
    trace[:, :, 6] = 300
    trace[:, :, 13] = trace[:, :, 3]
    trace[:, :, 14] = trace[:, :, 13] + [1, 2, 3, 4]
    trace[1, 0, 14] = trace[1, 0, 4]

    def check(**changes):
        return diagnostic_report(trace, [reads, 0, 0, 0], 2, 1.1, **dict(options, **changes))

    first, last = check()["get_nodes"]
    assert first["active_ccu_workers"] == workers and last["active_ccu_workers"] == 0
    assert first["post_descriptor_ticks"] == [4, 5]
    assert first["post_descriptor_q_ticks"] == [[1, 2, 3, 4], [5, 2, 3, 4]]
    assert ("consumer_eligible_tick" in last) is not independent
    assert ("eligible_to_join_with_post_ticks" in first["producer_overlap"][0]) is not independent
    with pytest.raises(ValueError, match="Striped Post"):
        check(post_ccu=False)
    if workers in (6, 7):
        with pytest.raises(ValueError, match="independent streams"):
            check(worker_lookahead=False)
    for q in range(4):
        original = trace[2, q, 13]
        trace[2, q, 13] -= 1
        with pytest.raises(ValueError, match="Q0-Q3 descriptor"):
            check()
        trace[2, q, 13] = original
    profiles[1][2][0]["ccu"]["missions"] = 1
    with pytest.raises(ValueError, match="striped waves"):
        check()
    profiles[1][2][0]["ccu"]["missions"] = 0
    trace[3, 3, 4] = trace[3, 3, 14] = 191
    with pytest.raises(ValueError, match="Post finalized"):
        check()


@pytest.mark.parametrize("workers", [4, 6, 7])
def test_striped_loads_include_only_one_partial_wave(workers):
    for n in [0, 1, 63, 64, 65, 255, 256, 257, 383, 384, 385, 447, 448, 449, 2953, 2981, 2830, 3271, 2464, 32768]:
        expected = [0] * workers
        for i in range(n):
            expected[i // 64 % workers] += 1
        counts = [min(8192, max(0, n - i * 8192)) for i in range(4)]
        assert post_worker_reads(counts, workers, True) == expected
    assert post_worker_reads([0, 65, 3], 4, False) == [0, 65, 3, 0]
    with pytest.raises(ValueError, match="geometry"):
        post_worker_reads([8193], workers, True)
