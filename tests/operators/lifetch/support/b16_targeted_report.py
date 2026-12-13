# SPDX-License-Identifier: Apache-2.0
"""Verify the targeted same-card controls and compare their ten clean graph replays."""
from statistics import mean, median

from b16_cause_report import _checked_timing, _delta
from b16_stage_diagnostics import compare_producer_stages, fast_worker_reads, post_worker_reads, striped_worker_reads
from b16_ccu_probe import (BANK_CCU_PREFILLED, CALLS, FAST_CCU_PATCH, FLOW_CCU_PATCH, FLOW_CCU_PREFILLED, FOCUSED_SUITES, MIX_CCU_PATCHES,
                           POST_CCU_LEGACY_ARMS, POST_CCU_PAIRS, POST_CCU_PREFILLED, POST_CCU_STRIPED,
                           SCALE_CCU_PATCH, SCALE_CCU_PREFILLED, STREAM_CCU_GRID, STREAM_CCU_PATCH,
                           STREAM_CCU_PREFILLED, STREAM_CCU_TUNE_PATCH, STRIPE_CCU_PREFILLED,
                           Probe, check_post_headers, is_digest, mix_entries, post_alignment_for_order, post_partitions)


_POST_PREVIOUS = dict(zip(POST_CCU_STRIPED, ("ccu-post4-tail", *POST_CCU_STRIPED[:-1])))
_POST_PREVIOUS["ccu-post6-publish"] = "ccu-post6-stream"
_POST_PREVIOUS["ccu-post6-fastchain"] = "ccu-post6-reset"
_POST_PREVIOUS["ccu-post6-align"] = "ccu-post6-fastchain"
_FLOW_REFS = {
    "ccu-post6-publish": (),
    "ccu-post6-fastchain": ("ccu-post6-publish",),
    "ccu-post6-overlap": ("ccu-post6-fastchain",),
    "ccu-post6-gsa8": ("ccu-post6-fastchain",),
    "ccu-post6-flow": ("ccu-post6-fastchain", "ccu-post6-overlap", "ccu-post6-gsa8", "ccu-post6-publish"),
    "ccu-post6-credit16": ("ccu-post6-flow", "ccu-post6-fastchain"),
}
_SCALE_REFS = {
    "ccu-post6-overlap": (),
    "ccu-post6-balance": ("ccu-post6-overlap",),
    "ccu-post7-overlap": ("ccu-post6-overlap",),
    "ccu-post7-balance": ("ccu-post6-overlap", "ccu-post7-overlap", "ccu-post6-balance"),
    "ccu-post7-pivot": ("ccu-post7-balance", "ccu-post6-overlap"),
}
_STREAM_REFS = {
    "ccu-post7-balance": (),
    "ccu-post7-stripe1": ("ccu-post7-balance",),
    "ccu-post7-stripe8": ("ccu-post7-balance",),
    "ccu-post7-rolling": ("ccu-post7-balance",),
    "ccu-post7-stream": ("ccu-post7-rolling", "ccu-post7-balance"),
    # Hold the stripe fixed, hold the issue program fixed, then measure
    # the combined change against the unmodified seven-worker baseline.
    "ccu-post7-stream1": ("ccu-post7-stripe1", "ccu-post7-stream", "ccu-post7-balance"),
    "ccu-post7-stream8": ("ccu-post7-stripe8", "ccu-post7-stream", "ccu-post7-balance"),
    # Stream covers (16, 0). For non-default pairs, also show each
    # one-variable contrast against the row and column defaults.
    **{key: ("ccu-post7-stream", "ccu-post7-balance",
             *(ref for ref, pair in STREAM_CCU_GRID.items() if ref != key and pair in ((credit, 0), (16, ahead))))
       for key, (credit, ahead) in STREAM_CCU_GRID.items()},
}
# Each edge of the three-factor wave experiment changes only one setting.
_STRIPE_REFS = {
    "ccu-post7-stripe1": (),
    "ccu-post7-ragged": ("ccu-post7-stripe1",),
    "ccu-post7-fused": ("ccu-post7-stripe1",),
    "ccu-post7-fused-ragged": ("ccu-post7-fused", "ccu-post7-ragged"),
    "ccu-post7-stream1": ("ccu-post7-stripe1",),
    "ccu-post7-join": ("ccu-post7-stripe1",),
    "ccu-post7-join-ragged": ("ccu-post7-join", "ccu-post7-ragged"),
    "ccu-post7-join-fused": ("ccu-post7-join", "ccu-post7-fused"),
    "ccu-post7-join-full": ("ccu-post7-join-fused", "ccu-post7-join-ragged",
                            "ccu-post7-fused-ragged", "ccu-post7-stripe1"),
    "ccu-post7-full-c16-a0": ("ccu-post7-join-full", "ccu-post7-stream1"),
    "ccu-post7-full-c8-a0": ("ccu-post7-full-c16-a0", "ccu-post7-join-full"),
    "ccu-post7-full-c32-a0": ("ccu-post7-full-c16-a0", "ccu-post7-join-full"),
    "ccu-post7-full-c32-a4": ("ccu-post7-full-c32-a0", "ccu-post7-join-full"),
    "ccu-post7-full-c16-a8": ("ccu-post7-full-c16-a0", "ccu-post7-join-full"),
}
# Hold the CCU program fixed while comparing the cuts. The two early896
# controls isolate early publication and two-bank alignment separately.
_BANK_REFS = {
    "ccu-post7-join-full": (),
    "ccu-post7-full-c16-a8": ("ccu-post7-join-full",),
    "ccu-post7-early": ("ccu-post7-join-full",),
    "ccu-post7-early-c16-a8": ("ccu-post7-full-c16-a8", "ccu-post7-early"),
    "ccu-post7-bank64": ("ccu-post7-join-full",),
    "ccu-post7-bank64-c16-a8": ("ccu-post7-full-c16-a8", "ccu-post7-bank64"),
    "ccu-post7-bank448": ("ccu-post7-join-full", "ccu-post7-bank64"),
    "ccu-post7-bank448-c16-a8": ("ccu-post7-full-c16-a8", "ccu-post7-bank64-c16-a8", "ccu-post7-bank448"),
    "ccu-post7-bank896": ("ccu-post7-join-full", "ccu-post7-bank448"),
    "ccu-post7-bank896-c16-a8": ("ccu-post7-full-c16-a8", "ccu-post7-bank448-c16-a8", "ccu-post7-bank896"),
    "ccu-post7-early896": ("ccu-post7-early", "ccu-post7-bank896", "ccu-post7-join-full"),
    "ccu-post7-early896-c16-a8": ("ccu-post7-early-c16-a8", "ccu-post7-bank896-c16-a8",
                                 "ccu-post7-full-c16-a8", "ccu-post7-early896"),
    "ccu-post7-bank896-c16-a0": ("ccu-post7-bank896-c16-a8", "ccu-post7-bank896"),
    "ccu-post7-bank896-c8-a0": ("ccu-post7-bank896-c16-a8", "ccu-post7-bank896-c16-a0"),
    "ccu-post7-bank896-c8-a8": ("ccu-post7-bank896-c16-a8", "ccu-post7-bank896-c8-a0"),
    "ccu-post7-bank896-c16-a15": ("ccu-post7-bank896-c16-a8", "ccu-post7-bank896-c16-a0"),
}
_GATED_SUITES = {
    "flow-ccu": ("flow_get", FLOW_CCU_PREFILLED, _FLOW_REFS),
    "scale-ccu": ("scale_get", SCALE_CCU_PREFILLED, _SCALE_REFS),
    "stream-ccu": ("stream_get", STREAM_CCU_PREFILLED, _STREAM_REFS),
    "stripe-ccu": ("stripe_get", STRIPE_CCU_PREFILLED, _STRIPE_REFS),
    "bank-ccu": ("bank_get", BANK_CCU_PREFILLED, _BANK_REFS),
}


def _post_references(key):
    if key == "ccu-post6-align":
        return (_POST_PREVIOUS[key], "ccu-post6-publish")
    if key in _POST_PREVIOUS:
        return (_POST_PREVIOUS[key],)
    return (POST_CCU_PAIRS[key],) if key in POST_CCU_PAIRS else ()


def _trace_samples(key, record, counts, probe):
    resolver_scope = "post_finalize" if probe.post_ccu else ("mix_full_leader" if probe.mix_ccu else None)
    ranges = probe.export_ranges(len(counts)) if probe.persistent else [(0, len(counts))]
    aligned = post_partitions(counts, probe.post_alignment)["aligned"] if probe.post_aligned else None
    gets = [list(part) for part in ranges] if probe.uses_ccu else []
    mixes = [[0, 4], [4, len(counts)]] if probe.split_first else [[0, len(counts)]]
    if record["captured_launches"] != dict(mix=mixes, ccu_get=gets):
        raise ValueError(f"{key}: clean capture did not submit the prescribed MIX/GET groups")
    evidence = record["diagnostic_samples"]
    if len(evidence) != 5 or len({r["origin_cycle"] for r in evidence}) != 5:
        raise ValueError(f"{key}: expected five independent diagnostic replays")
    samples = []
    for report in evidence:
        origin, nodes = report["origin_cycle"], report["get_nodes"]
        if (type(origin) is not int or origin <= 0 or report["clock"] != "AscendC GetSystemCycle"
                or [(n["row_begin"], n["row_end"]) for n in nodes] != ranges):
            raise ValueError(f"{key}: missing driver clock or invalid GET ranges")
        observed = []
        for node, (begin, end) in zip(nodes, ranges):
            start, finish = node["get_start_tick"], node["get_done_tick"]
            gathered = sum(counts[begin:end])
            reads = aligned[begin // 4] if aligned is not None else gathered
            if type(node.get("reads")) is not int or node["reads"] != reads or not 0 <= start < finish:
                raise ValueError(f"{key}: invalid GET count or device timestamps at rows [{begin},{end})")
            item = dict(rows=[begin, end], reads=reads, done_bound_cycle=origin + finish)
            if aligned is not None:
                # A suffix moves to the next launch. Check the issued
                # interval and the original row ledger independently.
                offset = sum(aligned[:begin // 4])
                for field, value in (("gathered_reads", gathered), ("request_begin", offset),
                                     ("request_end", offset + reads)):
                    if type(node.get(field)) is not int or node[field] != value:
                        raise ValueError(f"{key}: invalid aligned {field} at rows [{begin},{end})")
                    item[field] = value
            if probe.uses_ccu:
                if probe.post_chain:
                    if node.get("join_scope") != "chain" or finish != report["all_get_done_bound_tick"]:
                        raise ValueError(f"{key}: expected one shared Post chain join")
                    item["join_scope"] = "chain"
                release = node["round_release_tick"] if probe.persistent else node["producer_last_stamp_tick"]
                stage_end = node["resolver_stage1_end_tick"]
                expected_workers = min(probe.ccu_workers, (node["reads"] + probe.wave_reads - 1) // probe.wave_reads)
                if probe.post_ccu:
                    loads = (fast_worker_reads(aligned, begin // 4) if probe.post_alignment == 128 else
                             striped_worker_reads(reads, probe.ccu_workers) if aligned is not None else
                             post_worker_reads(counts[begin:end], probe.ccu_workers, probe.post_stripe))
                    if probe.post_rotate:
                        # The mission keeps its own channel and Xns. Only the
                        # descriptor header selected by the CCU changes.
                        shift = (begin // 4 * probe.post_step) % probe.ccu_workers
                        loads = loads[shift:] + loads[:shift]
                    item["planned_worker_reads"] = loads
                    expected_workers = sum(n > 0 for n in loads)
                if (node["kind"] != "ccu" or not 0 <= release <= start <= stage_end < finish
                        or node.get("resolver_scope") != resolver_scope
                        or node.get("resolver_lookahead", False) is not probe.resolver_lookahead
                        or node.get("worker_lookahead", False) is not probe.worker_lookahead
                        or (probe.worker_lookahead and "consumer_eligible_tick" in node)
                        or node["resolver_stage1_ticks"] != stage_end - start
                        or node["stage1_end_to_join_stamp_ticks"] != finish - stage_end
                        or node["wave_reads"] != probe.wave_reads
                        or node["active_ccu_workers"] != expected_workers):
                    raise ValueError(f"{key}: publication, stage1 or worker evidence differs at rows [{begin},{end})")
                if probe.post_ccu:
                    pack = node.get("post_descriptor_ticks")
                    if (not isinstance(pack, list) or len(pack) != end - begin or
                            any(type(t) is not int or t < 0 for t in pack)):
                        raise ValueError(f"{key}: invalid Post descriptor times at rows [{begin},{end})")
                    item["post_descriptor_ticks"] = pack
                    if probe.post_stripe:
                        lanes = node.get("post_descriptor_q_ticks")
                        if (not isinstance(lanes, list) or len(lanes) != end - begin
                                or any(not isinstance(row, list) or len(row) != 4
                                       or any(type(t) is not int or t < 0 for t in row) for row in lanes)
                                or [max(row) for row in lanes] != pack):
                            raise ValueError(f"{key}: invalid striped Post descriptor times at rows [{begin},{end})")
                        item["post_descriptor_q_ticks"] = lanes
                    if probe.post_prefetch:
                        for name in ("post_commit_q_ticks", "post_ub_packed_q"):
                            matrix = node.get(name)
                            bound = start if name == "post_commit_q_ticks" else 1
                            if (not isinstance(matrix, list) or len(matrix) != 4
                                    or any(not isinstance(row, list) or len(row) != 4
                                           or any(type(v) is not int or not 0 <= v <= bound for v in row)
                                           for row in matrix)):
                                raise ValueError(f"{key}: invalid {name} at rows [{begin},{end})")
                            item[name] = matrix
                        if release != start or max(map(max, item["post_commit_q_ticks"])) != start:
                            raise ValueError(f"{key}: invalid latest Fast Post vote at rows [{begin},{end})")
                        item["post_ub_hits"] = sum(map(sum, item["post_ub_packed_q"]))
                    prior = observed[-1]["done_bound_cycle"] - origin if observed else 0
                    if finish < prior or (not probe.worker_lookahead
                                          and node.get("consumer_eligible_tick") != max(prior, stage_end)):
                        raise ValueError(f"{key}: invalid Post consumer/join order at rows [{begin},{end})")
                item.update(active_ccu_workers=expected_workers, producer_publication_bound_cycle=origin + release,
                            stage1_start_cycle=origin + start, stage1_end_cycle=origin + stage_end)
                if probe.early_resolver_wait:
                    if node.get("ready_observation_bound_tick") != start:
                        raise ValueError(f"{key}: missing ready-observation timestamp at rows [{begin},{end})")
                    entry, acquired = node["core0_entry_cycle"], node["core0_acquired_cycle"]
                    if not 0 < entry <= acquired or acquired < origin + release:
                        raise ValueError(f"{key}: invalid core0 ready-wait timestamps at rows [{begin},{end})")
                    item.update(ready_observation_bound_cycle=origin + start, core0_entry_cycle=entry,
                                core0_acquired_cycle=acquired)
                elif "ready_observation_bound_tick" in node:
                    raise ValueError(f"{key}: unexpected early ready-observation timestamp")
            else:
                if node["kind"] != "aiv_fused":
                    raise ValueError(f"{key}: expected fused AIV transport evidence")
                item["first_observed_submit_cycle"] = origin + start
            observed.append(item)
        final_tick = report["all_get_done_bound_tick"]
        if final_tick != max(node["get_done_tick"] for node in nodes):
            raise ValueError(f"{key}: final completion bound differs from GET observations")
        samples.append(dict(origin_cycle=origin, final_done_bound_cycle=origin + final_tick, nodes=observed))
    return samples


def _mix_geometry(record, settings):
    key = record["audit_key"]
    if record.get("fetch_aiv_count") != settings.fetch_aiv_count or record.get("post_aiv_count") != 16:
        raise ValueError(f"{key}: incorrect Fetch/resolver or Post lane allocation")
    first = 2 * record["producer_aics"]
    later = first - record["post_aiv_count"] - record["fetch_aiv_count"]
    observed = []
    for sample in record["diagnostic_samples"]:
        shards = sample["producer_stages"]["score_shards"]
        if not shards or any(not 0 <= item["aiv"] < (first if item["row"] < 4 else later) for item in shards):
            raise ValueError(f"{key}: score shard outside the allocated AIV range")
        if not settings.uses_ccu and len(sample["get_nodes"][0]["workers"]) != settings.fetch_aiv_count:
            raise ValueError(f"{key}: incorrect AIV Fetch worker count")
        # The pinned G7 BS20 case has enough tiles in every round. Count
        # actual ScoreRange writers, including both lanes returned to scoring.
        observed.append([len({s["aiv"] for s in shards if s["row"] // 4 == r}) for r in range(5)])
    if settings.post_ccu and any(counts != [64, 48, 48, 48, 48] for counts in observed):
        raise ValueError(f"{key}: missing active score lanes in Post CCU trace {observed}")
    return dict(first_score_aivs=first, later_score_aivs=later, post_aivs=record["post_aiv_count"],
                mix_resolver_aivs=settings.fetch_aiv_count if settings.mix_ccu else 0,
                fetch_aivs=0 if settings.uses_ccu else settings.fetch_aiv_count,
                min_observed_score_aivs_per_round=[min(group) for group in zip(*observed)])


def _round_stamps(record):
    """Expose existing device stamps in run.log without adding work to a replay."""
    runs = [report["rounds"] for report in record["diagnostic_samples"]]
    ranges = [(i, i + 4) for i in range(0, 20, 4)]
    for groups in runs:
        if [(g["row_begin"], g["row_end"]) for g in groups] != ranges:
            raise ValueError(f"{record['audit_key']}: incomplete producer swimlanes")
        for g in groups:
            # A fast row may already be in Post while another row is scoring.
            if not (0 <= g["score_start_tick"] <= g["score_ready_tick"] <= g["last_post_tick"]
                    and g["score_start_tick"] <= g["first_post_start_tick"] <= g["last_topk_tick"]
                    <= g["last_lidu_tick"] <= g["last_post_tick"]):
                raise ValueError(f"{record['audit_key']}: invalid producer swimlane stamp")
    return {name: [median(group[name] for group in items) for items in zip(*runs)]
            for name in ("score_start_tick", "score_ready_tick", "first_post_start_tick",
                         "last_topk_tick", "last_lidu_tick", "last_post_tick")}


def _aiv_budget_report(record):
    data = record.get("aiv_budgets", {})
    if data.get("order") != "ABBA" * 5:
        raise ValueError("Missing paired AIV budget control")
    result = {"order": data["order"]}
    for key, budget in (("A", 1280), ("B", 896)):
        entry = data.get(key, {})
        completed = entry.get("cq_completed", [])
        if (entry.get("limit") != budget or entry.get("checked") != CALLS or len(completed) != CALLS
                or any(type(n) is not int or not 0 < n <= record["reads"] for n in completed)):
            raise ValueError(f"Invalid AIV budget evidence at {budget}")
        result[key] = dict(limit=budget, checked=CALLS, cq_completed=completed, **_checked_timing(entry))
    a, b = (result[key]["samples_us"] for key in "AB")
    result["block_deltas_us"] = [(sum(b[i:i+2]) - sum(a[i:i+2])) / 2 for i in range(0, CALLS, 2)]
    return result


def _print_aiv_budget(result):
    a, b = result["A"], result["B"]
    print(f"STREAM_AIV_BUDGET arm=historical-aiv control_only=1 order={result['order']} checked=20/20 "
          f"limit1280_mean/P50_us={a['mean_us']:.2f}/{a['p50_us']:.2f} "
          f"limit896_mean/P50_us={b['mean_us']:.2f}/{b['p50_us']:.2f} "
          f"limit896_minus_1280_mean_us={b['mean_us'] - a['mean_us']:+.2f} "
          f"p50_us={b['p50_us'] - a['p50_us']:+.2f} "
          f"median_cq_completed={median(a['cq_completed'])}/{median(b['cq_completed'])} "
          f"abba_block_delta_mean_us={','.join(f'{d:+.2f}' for d in result['block_deltas_us'])}")


def _bank_profile(loads, bounds, wave):
    """Use physical lanes after rotation. Only the first four lists have a successor."""
    # A partial wave also uses a bank. This counts odd list lengths in
    # waves, not observed stalls. The stamps bound completion and may tie.
    latest = list(map(max, bounds))
    return dict(
        odd_waves_first4_per_worker=[sum(((n + wave - 1) // wave) % 2 for n in lane)
                                     for lane in zip(*loads[:-1])],
        last_finish_count_per_worker=[sum(t == last for t, last in zip(lane, latest)) for lane in zip(*bounds)],
        median_to_last_finish_bound_ticks=[median(last - t for t, last in zip(lane, latest))
                                           for lane in zip(*bounds)])


def _join_slot_intervals(replays):
    """Compare through plan installation when slot emission moves across the LIDU stamp."""
    joined = []
    for replay in replays:
        stages = replay["producer_stages"].copy()
        for scope in ("queries", "rows", "rounds"):
            entries = []
            for raw in stages[scope]:
                item = raw.copy()
                lidu, plan = item.pop("lidu_ticks"), item.pop("plan_install_ticks")
                if any(type(t) is not int or t < 0 for t in (lidu, plan)):
                    raise ValueError("Invalid LIDU or plan duration")
                # Only an individual query has two contiguous intervals.
                # Row and round envelopes overlap across their Q lanes.
                if scope == "queries":
                    item["lidu_and_plan_ticks"] = lidu + plan
                entries.append(item)
            stages[scope] = entries
        joined.append(dict(replay, producer_stages=stages))
    return joined


def targeted_report(audit, records, *, split_first=False, mix_ccu=False, post_ccu=False,
                    flow_ccu=False, scale_ccu=False, stream_ccu=False, stripe_ccu=False, bank_ccu=False,
                    fast_ccu=False):
    suite = "split-first" if split_first else "targeted"
    stripe_ccu = stripe_ccu or bank_ccu or fast_ccu
    stream_ccu = stream_ccu or stripe_ccu
    worker_bounds = scale_ccu or stream_ccu
    gated = flow_ccu or worker_bounds
    if gated:
        suite = "stream-ccu" if stream_ccu else "scale-ccu" if scale_ccu else "flow-ccu"
        if stripe_ccu:
            suite = "fast-ccu" if fast_ccu else "bank-ccu" if bank_ccu else "stripe-ccu"
        post_ccu = True
    elif mix_ccu or post_ccu:
        suite = "post-ccu" if post_ccu else "mix-ccu"
    mix_suite = mix_ccu or post_ccu
    arms = FOCUSED_SUITES[suite]
    if gated:
        if records.keys() != set(arms):
            raise ValueError(f"Expected a complete {suite.split('-')[0].title()} CCU suite")
    elif post_ccu:
        if records.keys() == set(POST_CCU_LEGACY_ARMS):
            if any("post_aligned" in r for r in records.values()):
                raise ValueError("Legacy Post CCU records must not contain post_aligned evidence")
            arms = POST_CCU_LEGACY_ARMS
        elif records.keys() != set(arms):
            raise ValueError("Expected a complete current or legacy Post CCU suite")
    controls = arms[:1] if fast_ccu else arms[:3]
    candidates = arms[len(controls):]
    if fast_ccu:
        # The three seven-worker graphs share one historical AIV reference.
        # Compare both new paths to bank896, then isolate the 128 cursor.
        post_refs = {key: candidates[:i] for i, key in enumerate(candidates)}
    elif gated:
        get_key, prefilled, post_refs = _GATED_SUITES[suite]
    else:
        post_refs = {key: _post_references(key) for key in candidates}
    identity = audit["identity"]
    if (identity["group"] != 7 or identity["batch"] != 20
            or identity["donors"] != list(range(16)) + [2, 6, 10, 14]):
        raise ValueError("Expected G7 BS20 with donor phase 2")
    patches = identity["targeted_sdk_patches_sha256"]
    expected_patches = {"kvaf-ccu-ready-wait", "kvaf-ccu-worker-lookahead"}
    flags = ["early_resolver_wait", "worker_lookahead"]
    if split_first or mix_suite:
        expected_patches.add("kvaf-ccu-rolling-cke")
        flags.extend(("split_first", "rolling_cke"))
    if mix_suite:
        if identity.get("device") != 0 or identity.get("physical_npu") not in tuple(map(str, range(8))):
            raise ValueError("Expected logical device 0 and one visible physical NPU")
        flags.extend(("mix_ccu", "fused_tail"))
        expected_patches.update(MIX_CCU_PATCHES)
    if post_ccu:
        flags.extend(("post_ccu", "post_stripe", "post_chain", "post_rotate", "combined_reset", "fast_publish"))
        if arms != POST_CCU_LEGACY_ARMS:
            flags.append("post_aligned")
    if gated:
        expected_patches.add(FLOW_CCU_PATCH)
        flags.extend(("post_overlap", "post_gsa8"))
    if worker_bounds:
        expected_patches.add(SCALE_CCU_PATCH)
        flags.append("post_pivot")
    if stream_ccu:
        expected_patches.update((STREAM_CCU_PATCH, STREAM_CCU_TUNE_PATCH))
    if fast_ccu:
        expected_patches.add(FAST_CCU_PATCH)
    if set(patches) != expected_patches or not all(map(is_digest, patches.values())):
        raise ValueError("Targeted SDK patch digests are missing or invalid")
    counts = records["historical-aiv"]["checked"][0]["counts"]
    if len(counts) != 20 or sum(counts) != 14499 or audit["reads"] != sum(counts):
        raise ValueError("Targeted comparison requires the G7 BS20 ledger with 14499 GETs")
    timing, profiles, geometry = {}, {}, {}
    for key in arms:
        record = records[key]
        settings = Probe(record["arm"])
        if fast_ccu:
            settings.enable_fast_suite()
            if any(record.get(k) is not None for k in ("aiv_budgets", "producer_only", "transport_probe")):
                raise ValueError(f"{key}: unexpected separate control in fast CCU measurement")
        elif stream_ccu:
            settings.enable_stream_suite()
        elif scale_ccu:
            settings.enable_scale_suite()
        elif flow_ccu:
            settings.enable_flow_suite()
        for name in flags:
            if record.get(name) is not getattr(settings, name):
                raise ValueError(f"{key}: missing or incorrect {name} evidence")
        expected = dict(disjoint_worker_lookahead=int(settings.worker_lookahead), workers=settings.ccu_workers,
                        ready_wait=settings.early_resolver_wait) if settings.uses_ccu else None
        if settings.mix_ccu:
            captures = 2 + (1 if gated else 2) * int(settings.prefilled)
            expected.update(mix_leases=5 * captures + int(settings.prefill_whole),
                            resolver_blocks=settings.fetch_aiv_count)
        if settings.post_stripe:
            expected.update(post_stripe=1)
        if settings.post_chain:
            if stripe_ccu and record.get("direct_join") is not settings.direct_join:
                raise ValueError(f"{key}: incorrect direct_join capture evidence")
            if stream_ccu:
                if record.get("post_stream") is not settings.post_stream:
                    raise ValueError(f"{key}: missing or incorrect post_stream evidence")
                for name in ("stripe_block", "post_credit", "post_ahead"):
                    if type(record.get(name)) is not int or record[name] != getattr(settings, name):
                        raise ValueError(f"{key}: missing or incorrect {name} evidence")
            expected.update(missions_per_graph=settings.ccu_workers, joins_per_graph=1, chain_captures=captures)
            if settings.fast_publish:
                headers = record.get("post_headers", [])
                if len(headers) != CALLS + 1:
                    raise ValueError(f"{key}: missing clean or retained Post CCU headers")
                for i, groups in enumerate(headers):
                    check_post_headers(groups, headers[i - 1] if i else None,
                                       counts if i < CALLS else [0] * len(counts), settings.post_aligned,
                                       workers=settings.ccu_workers,
                                       stripe_block=settings.stripe_block if stream_ccu else None)
        if "graph_order" not in record or record["graph_order"] != expected:
            raise ValueError(f"{key}: incorrect SDK GRAPH_ORDER/GRAPH_READY_WAIT/GRAPH_MIX evidence")
        if settings.uses_ccu:
            ready = record["ccu_ready"]
            if post_ccu and (ready.get("device") != 0 or ready.get("physical") != int(identity["physical_npu"])):
                raise ValueError(f"{key}: READY device does not match the physical NPU in the audit")
            microcode = settings.microcode_flags(split_first, mix_suite)
            if settings.mix_ccu:
                microcode.update(mix_entries(settings.fused_tail, settings.rolling_cke, settings.ccu_workers,
                                            settings.post_chain, settings.post_rotate,
                                            settings.post_overlap, settings.post_gsa8, settings.post_pivot,
                                            settings.post_stream, settings.post_credit, settings.post_ahead,
                                            settings.post_prefetch))
            if fast_ccu:
                microcode["static_instructions"] = microcode["mix_start"] + settings.ccu_workers * microcode["mix_count"]
            for field, required in microcode.items():
                if type(ready.get(field)) is not int or ready[field] != int(required):
                    raise ValueError(f"{key}: READY.{field} does not match the requested microcode")
            expected_budget = (settings.ccu_workers, settings.wave_reads, settings.sq_wqe_blocks,
                               settings.sq_wqe_blocks // 4, settings.sq_wqe_blocks // 2)
            if tuple(ready[k] for k in ("workers", "wave_reads", "sq_wqe_blocks", "sq_depth", "cq_depth")) != expected_budget:
                raise ValueError(f"{key}: actual CCU worker, wave or queue settings differ from the control")
        timing[key] = _checked_timing(record["timing"])
        profiles[key] = _trace_samples(key, record, counts, settings)
        if mix_suite:
            geometry[key] = _mix_geometry(record, settings)
            if (bank_ccu or fast_ccu) and settings.post_chain:
                geometry[key].update(post_alignment=settings.post_alignment,
                                     early_post=int(bool(settings.stripe_block & 0x100)))

    stage_comparisons = {}
    for key in candidates:
        stage_comparisons[key] = {}
        producer_refs = ["historical-aiv"] if fast_ccu else ["historical-aiv", "ccu-lookahead4"]
        if post_ccu:
            producer_refs.extend(post_refs[key])
        elif mix_ccu and key.startswith("ccu-mix4"):
            producer_refs.append("ccu-split-first4")
            if key != "ccu-mix4":
                producer_refs.append("ccu-mix4")
        for ref in producer_refs:
            try:
                base, candidate = records[ref]["diagnostic_samples"], records[key]["diagnostic_samples"]
                shifted = (bank_ccu or fast_ccu) and geometry[key]["early_post"] != geometry[ref].get("early_post", 0)
                if shifted:
                    base, candidate = _join_slot_intervals(base), _join_slot_intervals(candidate)
                stages = compare_producer_stages(base, candidate)
                if shifted:
                    stages["scope"] += (" Early Post includes slot emission in descriptor generation. "
                                        "Compare LIDU through plan installation per query only.")
            except (KeyError, ValueError) as error:
                stage_comparisons[key][ref] = dict(status="NOT_COMPARED", reason=str(error))
            else:
                stage_comparisons[key][ref] = dict(status="COMPARED", stages=stages)
    summaries = {}
    for key, samples in profiles.items():
        first = [sample["nodes"][0] for sample in samples]
        final = [s["final_done_bound_cycle"] - s["origin_cycle"] for s in samples]
        if key == "historical-aiv":
            receipts = records[key]["diagnostic_samples"]
            summaries[key] = dict(fetch_lanes=len(receipts[0]["get_nodes"][0]["workers"]),
                first_observed_submit_ticks=[n["first_observed_submit_cycle"] - s["origin_cycle"] for n, s in zip(first, samples)],
                last_completion_bound_ticks=final)
        else:
            ready = records[key]["ccu_ready"]
            summaries[key] = dict(workers=ready["workers"], wave_reads=ready["wave_reads"],
                first_release_bound_ticks=[n["producer_publication_bound_cycle"] - s["origin_cycle"] for n, s in zip(first, samples)],
                first_release_to_stage1_ticks=[n["stage1_start_cycle"] - n["producer_publication_bound_cycle"] for n in first],
                first_stage1_end_ticks=[n["stage1_end_cycle"] - s["origin_cycle"] for n, s in zip(first, samples)],
                last_completion_bound_ticks=final)
            if post_ccu:
                summaries[key]["active_workers_per_group"] = [node["active_ccu_workers"] for node in samples[0]["nodes"]]
            if records[key].get("mix_ccu"):
                summaries[key]["resolver_scope"] = records[key]["diagnostic_samples"][0]["get_nodes"][0]["resolver_scope"]
            if records[key].get("post_ccu"):
                groups = list(zip(*(sample["nodes"] for sample in samples)))
                if fast_ccu and ready["post_prefetch"]:
                    summaries[key]["ub_packed_queries_per_replay"] = [
                        sum(n["post_ub_hits"] for n in s["nodes"]) for s in samples]
                    summaries[key]["ub_packed_queries_per_group_over_5_replays"] = [
                        sum(n["post_ub_hits"] for n in g) for g in groups]
                # Rows and Q lanes run in parallel. Never add up their times.
                summaries[key]["median_max_row_pack_ticks_per_group"] = [
                    median(max(n["post_descriptor_ticks"]) for n in g) for g in groups]
                loads = [g[0]["planned_worker_reads"] for g in groups]
                summaries[key]["planned_worker_reads_per_group"] = loads
                totals = [sum(lane) for lane in zip(*loads)]
                summaries[key].update(planned_reads_per_worker=totals, max_planned_worker_reads=max(totals))
                summaries[key]["max_worker_reads_per_group"] = list(map(max, loads))
                summaries[key]["total_reads_per_group"] = [g[0]["reads"] for g in groups]
                if "post_headers" in records[key]:
                    summaries[key].update(clean_headers_checked=CALLS, retained_headers_checked=1)
                if records[key].get("post_aligned"):
                    summaries[key].update(post_aligned=1,
                                          gathered_reads_per_group=[g[0]["gathered_reads"] for g in groups],
                                          request_offsets=[0] + [g[0]["request_end"] for g in groups])
                # Compare stamps within the same replay before taking medians.
                # A positive gap is time after the previous join stamp when
                # this group's header still cannot have released its gate.
                # A negative gap does not prove concurrent payload execution.
                summaries[key]["median_header_ticks"] = [
                    median(n["stage1_end_cycle"] - s["origin_cycle"] for n, s in zip(g, samples))
                    for g in groups]
                if records[key]["post_chain"]:
                    if worker_bounds:
                        # The diagnostic graph schedules one observer after each mission.
                        # The clean and prefilled graphs contain no stamp launches.
                        bounds, spread, after_workers = [], [], []
                        for replay in records[key]["diagnostic_samples"]:
                            ticks = replay.get("worker_finish_bound_ticks")
                            last_header = replay["get_nodes"][-1]["resolver_stage1_end_tick"]
                            join = replay["all_get_done_bound_tick"]
                            if (not isinstance(ticks, list) or len(ticks) != ready["workers"]
                                    or any(type(t) is not int or not last_header <= t <= join for t in ticks)):
                                raise ValueError(f"{key}: invalid worker completion bounds")
                            bounds.append(ticks)
                            spread.append(max(ticks) - min(ticks))
                            after_workers.append(join - max(ticks))
                        summaries[key].update(
                            post_step=ready["post_step"], post_pivot=ready["post_pivot"],
                            median_worker_finish_bound_ticks=[median(lane) for lane in zip(*bounds)],
                            median_worker_spread_ticks=median(spread),
                            median_last_worker_to_join_ticks=median(after_workers))
                        geometry[key].update(workers=ready["workers"], post_rotate=ready["post_rotate"],
                                             post_step=ready["post_step"], post_pivot=ready["post_pivot"],
                                             planned_reads_per_worker=totals, max_planned_worker_reads=max(totals))
                    if stream_ccu:
                        layout = dict(post_stream=ready["post_stream"], stripe_block=records[key]["stripe_block"],
                                      post_credit=ready["post_credit"], post_ahead=ready["post_ahead"])
                        if stripe_ccu:
                            order = layout["stripe_block"]
                            layout.update(direct_join=int(records[key]["direct_join"]), packet=order & 15,
                                          ragged=int(bool(order & 16)), fused_publish=int(bool(order & 32)))
                        if fast_ccu:
                            layout.update(post_prefetch=ready["post_prefetch"])
                        if bank_ccu or fast_ccu:
                            layout.update(post_alignment=geometry[key]["post_alignment"],
                                          early_post=geometry[key]["early_post"],
                                          **_bank_profile(loads, bounds, ready["wave_reads"]))
                        summaries[key].update(layout)
                        geometry[key].update(layout, rolling_cke=ready["rolling_cke"])
                    if gated:
                        summaries[key].update(post_overlap=int(records[key]["post_overlap"]),
                                              post_gsa8=int(records[key]["post_gsa8"]),
                                              rolling_cke=int(records[key]["rolling_cke"]))
                    summaries[key].update(join_scope="chain", median_chain_join_bound_ticks=median(final),
                                          missions=ready["workers"], joins=1,
                                          combined_reset=int(records[key]["combined_reset"]),
                                          post_rotate=int(records[key]["post_rotate"]))
                    continue
                summaries[key]["median_join_bound_ticks"] = [
                    median(n["done_bound_cycle"] - s["origin_cycle"] for n, s in zip(g, samples))
                    for g in groups]
                summaries[key]["median_header_minus_prev_join_ticks"] = [
                    median(n["stage1_end_cycle"] - p["done_bound_cycle"] for p, n in zip(prev, group))
                    for prev, group in zip(groups, groups[1:])]
            if records[key]["early_resolver_wait"]:
                summaries[key].update(
                    first_core0_entry_ticks=[n["core0_entry_cycle"] - s["origin_cycle"] for n, s in zip(first, samples)],
                    first_core0_acquired_ticks=[n["core0_acquired_cycle"] - s["origin_cycle"] for n, s in zip(first, samples)],
                    first_core0_wait_ticks=[n["core0_acquired_cycle"] - n["core0_entry_cycle"] for n in first],
                    first_core0_entered_before_publication=[int(n["core0_entry_cycle"] < n["producer_publication_bound_cycle"])
                                                          for n in first])
    comparisons = {}
    for key in candidates:
        # Include the same microcode's two-lane reference when Post resolves in place.
        refs = list(controls)
        if mix_ccu:
            refs = arms[:arms.index(key)]
        elif post_ccu:
            refs.extend(post_refs[key])
            if not gated and key.endswith("-rolling"):
                refs.append(key.removesuffix("-rolling"))
        if key == "ccu-early-worker4":
            refs += ["ccu-early4", "ccu-worker4"]
        elif key == "ccu-early-worker4-wide":
            refs += ["ccu-early-worker4"]
        elif key == "ccu-split-first4-rolling":
            refs += ["ccu-split-first4", "ccu-rolling4"]
        comparisons[key] = {ref: _delta(timing[ref], timing[key], ref, key) for ref in refs}
    winners = [key for key, refs in comparisons.items()
               if all(refs[ref]["direction"] == "faster" for ref in controls)]
    result = dict(timing=timing, comparisons=comparisons, beats_three_controls=winners,
                clock="AscendC GetSystemCycle", diagnostic_samples=profiles, timelines=summaries, producer_stages=stage_comparisons,
                timestamp_scope="Stage1 starts after the ready observation in the early-wait arms. "
                                "GET completion is a join bound. Individual worker start cycles are unavailable.")
    if fast_ccu:
        result["beats_aiv"] = result.pop("beats_three_controls")
    elif stream_ccu:
        result["aiv_budgets"] = _aiv_budget_report(records["historical-aiv"])
    if worker_bounds:
        # Heavy, untimed validation separates samples 2..10 from the initial
        # warmup. Keep the primary comparison over all ten measured graphs.
        result["replay_split"] = {
            key: dict(first_us=t["samples_us"][0], later_mean_us=mean(t["samples_us"][1:]),
                      later_p50_us=median(t["samples_us"][1:])) for key, t in timing.items()}
    if mix_suite:
        result["geometry"] = geometry
        result["timestamp_scope"] = ("For MIX, Stage1 covers the leader's ready observation through full resolution. "
                                     "GET completion is an AIV join stamp and may include AIV scheduling delay.")
    if post_ccu:
        if gated and not fast_ccu:
            result[get_key] = _flow_get(records, counts, prefilled, post_refs, bank_ccu=bank_ccu)
        elif not gated:
            result["prefilled_get"] = _prefilled_get(records, counts)
        if "ccu-post6-align" in records:
            # Changing the cuts changes worker assignment. Compare each
            # transport to itself, using the same ordered global ledger.
            frozen = result["prefilled_get"]["timing"]
            result["prefilled_get"]["alignment"] = {
                key: _delta(frozen[key], frozen[key + "-aligned"], key, key + "-aligned")
                for key in POST_CCU_PREFILLED}
        result["producer_swimlanes"] = {key: _round_stamps(records[key]) for key in arms
                                        if key == "historical-aiv" or key.startswith(("ccu-post6-", "ccu-post7-"))}
        result["timestamp_scope"] += (" For Post, Stage1 covers only finalization from observing the last "
                                      "row publication to publishing the CCU header. Per-row descriptor "
                                      "generation is inside Post and precedes this interval. Chained groups "
                                      "share only a final join bound. No intermediate completion is measured.")
        if bank_ccu or fast_ccu:
            result["timestamp_scope"] += (" Early Post descriptor generation includes slot emission, so isolated "
                                          "LIDU times cannot be compared across modes. Odd wave counts include "
                                          "partial waves. Last-finish counts include ties between worker bounds.")
        if not gated:
            pairs = {}
            for key, reference in POST_CCU_PAIRS.items():
                delta = comparisons[key][reference]
                faster = delta["direction"] == "faster"
                pairs[key] = dict(**delta, beats_two_resolvers=faster, beats_pair_and_controls=faster and key in winners)
            result["post_pairs"] = pairs
    if fast_ccu:
        result["timestamp_scope"] = (
            "The bank896 reference uses the original Q1 publication. For fast896 and fast128 any Q lane "
            "can publish. Stage1 spans the latest of 16 commit entry stamps through the stamp preceding "
            "the final gate release. Q1 gather is local and slot emission is inside descriptor generation. "
            "Compare LIDU and plan together across protocols. Only the final join and worker observer bounds "
            "are measured. Per-group GET completions and worker starts are unavailable.")
        return result
    if split_first or mix_suite:
        # Contrast independent same-card traces using device deltas within each
        # replay. The clean mean/P50 comparisons above use a separate event graph.
        producer_only = {key: _checked_timing(records[key]["producer_only"]["timing"])
                         for key in arms if key != "historical-aiv"}
        result["isolated_producer_timing"] = producer_only
        if post_ccu:
            for key, timing_only in producer_only.items():
                embedded = records[key]["producer_only"].get("embedded_descriptors")
                if embedded is not records[key]["mix_ccu"]:
                    raise ValueError(f"{key}: producer-only capture must preserve embedded descriptor generation")
                timing_only["embedded_descriptors"] = embedded
            for key, pair in result.get("post_pairs", {}).items():
                reference = pair["reference"]
                pair["producer_delta"] = _delta(producer_only[reference], producer_only[key], reference, key)
            steps = {}
            for key, refs in post_refs.items():
                if not refs or key in POST_CCU_PAIRS:
                    continue
                reference = refs[0]
                aiv = comparisons[key]["historical-aiv"]
                steps[key] = dict(**comparisons[key][reference],
                                  producer_delta=_delta(producer_only[reference], producer_only[key], reference, key),
                                  aiv_delta=aiv, beats_aiv=aiv["direction"] == "faster",
                                  beats_three_controls=key in winners)
            result["post_steps"] = steps
            if gated:
                result["producer_comparisons"] = {
                    key: {ref: _delta(producer_only[ref], producer_only[key], ref, key) for ref in refs}
                    for key, refs in post_refs.items() if refs}
        if split_first:
            result["get_only_control"] = _compare_get_only(records, counts)
        gates = {}
        for key in ("ccu-lookahead4", *candidates):
            if records[key].get("post_ccu"):
                gates[key] = ["post_finalize_to_ccu"] * 5
            elif records[key].get("mix_ccu"):
                gates[key] = ["mix_resolver_to_ccu"] * 5
            else:
                gates[key] = ["producer_value_wait"] * 5
                if records[key]["split_first"]:
                    gates[key][0] = "first_mix_complete_event"
        result["configured_gates"] = gates
        matched = {}
        for key, refs in comparisons.items():
            matched[key] = {}
            for ref in refs:
                if ref.startswith("historical-"):
                    continue
                matched[key][ref] = _first_get_contrast(profiles[ref], profiles[key])
        result["first_get_contrasts"] = matched
    return result


def _checked_post_get(key, probe, reference, counts, lengths, gates, *, captured=False):
    if (not isinstance(probe, dict) or probe.get("checked") != CALLS or probe.get("correctness") != "PASS"
            or type(probe.get("gates_open")) is not int or probe["gates_open"] != gates
            or probe.get("reads") != sum(counts) or probe.get("group_reads") != lengths
            or probe.get("ledger_mode") != ("captured" if captured else "reused")
            or probe.get("payload_bytes") != 656 * sum(counts) or probe.get("row_counts") != counts):
        raise ValueError(f"{key}: incomplete prefilled Post GET evidence")
    for field in ("ledger_sha256", "source_sha256", "oracle_sha256"):
        if not is_digest(probe.get(field)) or probe[field] != reference[field]:
            raise ValueError(f"{key}: prefilled GET {field} differs from the captured ledger")
    return _checked_timing(probe["timing"])


def _flow_get(records, counts, prefilled=FLOW_CCU_PREFILLED, references=_FLOW_REFS, *, bank_ccu=False):
    """Compare release schedules within each program and programs under the same schedule."""
    from b16_transport_probe import GATE_DELAY_TICKS, GATE_ORDER, check_gate_stamps

    reference = records["historical-aiv"].get("transport_probe")
    lengths = post_partitions(counts)["rows"]
    direct = _checked_post_get("aiv-direct-whole", reference, reference, counts, [sum(counts)], 0, captured=True)
    timing, stamps, gate_effect = {}, {}, {}
    group_reads_by_arm = {}
    modes = ("open", "delayed")
    for key in prefilled:
        issued = lengths
        if bank_ccu:
            width = post_alignment_for_order(records[key]["stripe_block"])
            if width:
                issued = post_partitions(counts, width)["aligned"]
            group_reads_by_arm[key] = issued
        probe = records[key].get("transport_probe")
        if (not isinstance(probe, dict) or probe.get("order") != GATE_ORDER
                or probe.get("delayed_ticks") != list(GATE_DELAY_TICKS)
                or any(type(t) is not int for t in probe["delayed_ticks"])):
            raise ValueError(f"{key}: incorrect ABBA order or delay targets")
        timing[key], stamps[key] = {}, {}
        for mode in modes:
            trial = probe.get(mode)
            timing[key][mode] = _checked_post_get(f"{key}/{mode}", trial, reference, counts, issued, 0)
            raw, anchors = trial.get("release_ticks"), trial.get("first_done_ticks")
            if any(not isinstance(values, list) or len(values) != CALLS for values in (raw, anchors)):
                raise ValueError(f"{key}/{mode}: missing gate release samples")
            for ticks, done in zip(raw, anchors):
                check_gate_stamps(ticks, done, mode == "delayed")
            # The first gate stamp precedes its DMA completion fence. Preserve
            # that signed offset and the actual release times of all four later gates.
            relative = [[t - done for t in ticks] for ticks, done in zip(raw, anchors)]
            stamps[key][mode] = dict(release_ticks=raw, first_done_ticks=anchors, relative_ticks=relative,
                                     median_relative_ticks=list(map(median, zip(*relative))))
        # Reconstruct device order before accepting the two separated sample lists.
        by_letter = {letter: iter(stamps[key][mode]["release_ticks"]) for letter, mode in zip("AB", modes)}
        last = 0
        for letter in GATE_ORDER:
            ticks = next(by_letter[letter])
            if ticks[0] <= last:
                raise ValueError(f"{key}: gate release samples out of ABBA order")
            last = ticks[-1]
        # Each ABBA block contains two consecutive samples of each schedule.
        # Only pair samples within this process, never between CCU programs.
        immediate, delayed = (timing[key][mode] for mode in modes)
        gate_effect[key] = _delta(immediate, delayed, "open", "delayed")
        gate_effect[key]["abba_block_delta_mean_us"] = [
            mean(delayed["samples_us"][i:i+2]) - mean(immediate["samples_us"][i:i+2])
            for i in range(0, CALLS, 2)]
    comparison = {
        mode: [_delta(timing[ref][mode], timing[key][mode], ref, key)
               for key in prefilled for ref in references[key] if ref in timing]
        for mode in modes}
    result = dict(order=GATE_ORDER, delayed_ticks=list(GATE_DELAY_TICKS), group_reads=lengths, gates_open=0,
                  origin="first gate DMA completion", clock="AscendC GetSystemCycle", stamps=stamps,
                  same_source=True, same_ledger=True, ledger_sha256=reference["ledger_sha256"],
                  source_sha256=reference["source_sha256"], oracle_sha256=reference["oracle_sha256"],
                  payload_bytes=reference["payload_bytes"], aiv_direct_whole=direct, timing=timing,
                  gate_effect=gate_effect, mode_comparisons=comparison)
    if bank_ccu:
        result["group_reads_by_arm"] = group_reads_by_arm
    return result


def _prefilled_get(records, counts):
    timings, groups = {}, {}
    before, after = POST_CCU_PREFILLED
    whole = "ccu-post6-whole"
    direct = "aiv-direct-whole"
    layouts = post_partitions(counts)
    a, b = (records[key].get("transport_probe") or {} for key in POST_CCU_PREFILLED)
    reference = records["historical-aiv"].get("transport_probe") or {}
    for key, layout, probe in (
            (direct, "whole", reference),
            (before, "rows", a), (after, "rows", b),
            (before + "-aligned", "aligned", a.get("aligned")),
            (after + "-aligned", "aligned", b.get("aligned")), (whole, "whole", a.get("whole"))):
        lengths = layouts[layout]
        gates = 0 if key == direct else len(lengths)
        groups[key] = lengths
        timings[key] = _checked_post_get(key, probe, reference, counts, lengths, gates, captured=key == direct)
    # Aligned cuts never restart a partial wave or a partial six-worker cycle.
    # The whole control and both aligned graphs have identical per-worker lists.
    split = {key: _delta(timings[whole], timings[key], whole, key)
             for key in (before + "-aligned", after + "-aligned")}
    return dict(timing=timings, group_reads=groups, payload_bytes=a["payload_bytes"],
                same_source=True, same_ledger=True, ledger_sha256=a["ledger_sha256"],
                whole_comparison=_delta(timings[direct], timings[whole], direct, whole),
                comparison=_delta(timings[before], timings[after], before, after), split=split)


def _compare_get_only(records, counts):
    original, rolling = "ccu-lookahead4", "ccu-rolling4"
    expected_chunks = [dict(begin_row=i, end_row=i+4, reads=sum(counts[i:i+4])) for i in range(0, len(counts), 4)]
    source = records[original]["transport_probe"]
    timing = {}
    for key, mode in ((original, "captured"), (rolling, "reused")):
        probe = records[key]["transport_probe"]
        if (probe["ledger_mode"] != mode or probe["same_order"] is not True or probe["row_counts"] != counts
                or probe["reads"] != sum(counts) or probe["payload_bytes"] != 656 * sum(counts)
                or set(probe["measurements"]) != {"ccu_rows4"}):
            raise ValueError(f"{key}: incomplete GET-only ledger or five-group graph evidence")
        for field in ("ledger_sha256", "oracle_sha256"):
            if not is_digest(probe[field]) or probe[field] != source[field]:
                raise ValueError(f"{key}: captured/reused GET-only {field} differs")
        item = probe["measurements"]["ccu_rows4"]
        if item["correctness"] != "PASS" or item["chunks"] != expected_chunks:
            raise ValueError(f"{key}: GET-only byte oracle or five-group row coverage failed")
        timing[key] = _checked_timing(item)
    return dict(ledger_sha256=source["ledger_sha256"], oracle_sha256=source["oracle_sha256"],
                reads=sum(counts), chunks=expected_chunks, timing=timing,
                comparison=_delta(timing[original], timing[rolling], original, rolling))


def _first_get_contrast(reference, candidate):
    def boundaries(samples):
        points = []
        for sample in samples:
            first, origin = sample["nodes"][0], sample["origin_cycle"]
            payload = [n for n in sample["nodes"] if n["reads"]]
            finish = sample["final_done_bound_cycle"]
            last_payload = payload[-1]["done_bound_cycle"]
            points.append(dict(
                first_release=first["producer_publication_bound_cycle"] - origin,
                first_release_to_stage1=first["stage1_start_cycle"] - first["producer_publication_bound_cycle"],
                first_stage1_start=first["stage1_start_cycle"] - origin,
                first_stage1_end=first["stage1_end_cycle"] - origin,
                first_join=first["done_bound_cycle"] - origin,
                last_payload_join=last_payload - origin,
                final_join=finish - origin,
                tail_after_first_stage1_end=finish - first["stage1_end_cycle"],
                tail_after_last_payload_join=finish - last_payload))
        return {field: [point[field] for point in points] for field in points[0]}
    left, right = boundaries(reference), boundaries(candidate)
    return {field: dict(reference_ticks=left[field], candidate_ticks=right[field],
                        median_delta_ticks=median(right[field]) - median(left[field])) for field in left}


def _print_flow_get(control, prefix):
    direct = control["aiv_direct_whole"]
    print(f"{prefix}_LEDGER same_source=1 same_ledger=1 ledger={control['ledger_sha256']} "
          f"group_reads={','.join(map(str, control['group_reads']))} order={control['order']} "
          f"delayed_ticks={','.join(map(str, control['delayed_ticks']))}")
    print(f"{prefix}_GET arm=aiv-direct-whole producer=off checked=10/10 "
          f"mean_us={direct['mean_us']:.2f} p50_us={direct['p50_us']:.2f}")
    for key, modes in control["timing"].items():
        cuts = ""
        if "group_reads_by_arm" in control:
            cuts = " group_reads=" + ",".join(map(str, control["group_reads_by_arm"][key]))
        for mode, timing in modes.items():
            offsets = control["stamps"][key][mode]["median_relative_ticks"]
            print(f"{prefix}_GET arm={key} producer=off mode={mode} gates_open=0 checked=10/10 "
                  f"mean_us={timing['mean_us']:.2f} p50_us={timing['p50_us']:.2f} "
                  f"effective_GBps={control['payload_bytes']/timing['mean_us']/1000:.3f} "
                  f"origin=first_gate_dma_done median_release_ticks={','.join(map(str, offsets))}{cuts}")
        delta = control["gate_effect"][key]
        blocks = ",".join(f"{value:+.2f}" for value in delta["abba_block_delta_mean_us"])
        print(f"{prefix}_GATE arm={key} delayed_minus_open_mean_us={delta['delta_mean_us']:+.2f} "
              f"p50_us={delta['delta_p50_us']:+.2f} sample_ranges={delta['sample_ranges']} "
              f"abba_block_delta_mean_us={blocks}")
    for mode, comparisons in control["mode_comparisons"].items():
        for delta in comparisons:
            print(f"{prefix}_GET_DELTA mode={mode} arm={delta['candidate']} reference={delta['reference']} "
                  f"candidate_minus_reference_mean_us={delta['delta_mean_us']:+.2f} p50_us={delta['delta_p50_us']:+.2f} "
                  f"sample_ranges={delta['sample_ranges']}")


def print_targeted_report(report):
    prefix = "POST_CCU" if "post_pairs" in report else ("MIX_CCU" if "geometry" in report else "SPLIT_FIRST")
    gated_get = None
    if "beats_aiv" in report:
        prefix = "FAST_CCU"
        print("FAST_CCU_SCOPE fast_group_start=latest_commit_entry "
              "prefetch_header_end=before_final_gate_release prefetch_q1_gather=local_interval "
              "last_finish=observer_bounds post_comparison=combined_lidu_and_plan")
    for suite, (name, _, _) in _GATED_SUITES.items():
        if name in report:
            prefix = suite.replace("-", "_").upper()
            gated_get = report[name]
            break
    if "aiv_budgets" in report:
        _print_aiv_budget(report["aiv_budgets"])
    if "bank_get" in report:
        print("BANK_CCU_SCOPE odd_waves=first_four_groups_including_partial "
              "last_finish=observer_bounds_including_ties gap=paired_median_ticks "
              "early_post_descriptor_includes_slot_emit=1 lidu_alone_comparable_across_modes=0")
    for key, geometry in report.get("geometry", {}).items():
        fields = " ".join(f"{name}=" + (",".join(map(str, value)) if isinstance(value, list) else str(value))
                          for name, value in geometry.items())
        print(f"{prefix}_PLAN arm={key} {fields}")
    for key, timing in report["timing"].items():
        print(f"TARGETED_GRAPH arm={key} samples={timing['samples']} mean_us={timing['mean_us']:.2f} "
              f"p50_us={timing['p50_us']:.2f}")
    for key, split in report.get("replay_split", {}).items():
        print(f"{prefix}_REPLAY arm={key} first_us={split['first_us']:.2f} "
              f"replays_2_to_10_mean_us={split['later_mean_us']:.2f} p50_us={split['later_p50_us']:.2f} "
              "primary_samples=10")
    for key, data in report["timelines"].items():
        values = []
        for field, value in data.items():
            if field == "planned_worker_reads_per_group":
                value = "/".join(",".join(map(str, group)) for group in value)
            elif isinstance(value, list):
                value = ",".join(map(str, value))
            values.append(f"{field}={value}")
        print(f"TARGETED_TRACE arm={key} samples=5 unit=device_ticks origin=first_score_start " + " ".join(values))
    for key, lanes in report.get("producer_swimlanes", {}).items():
        fields = " ".join(name + "=" + ",".join(map(str, stamps)) for name, stamps in lanes.items())
        print(f"{prefix}_LANES arm={key} origin=first_score_start unit=device_ticks samples=5 stat=median {fields}")
    for key, refs in report["producer_stages"].items():
        for ref, entry in refs.items():
            if entry["status"] == "NOT_COMPARED":
                print(f"TARGETED_PRODUCER arm={key} reference={ref} status=NOT_COMPARED reason={entry['reason']}")
                continue
            for scope in ("score_shards", "queries"):
                stage = entry["stages"][scope]
                counts = ",".join(f"{name}={count}" for name, count in stage["separated_slower_locations"].items())
                print(f"TARGETED_PRODUCER arm={key} reference={ref} scope={scope} matched={len(stage['locations'])} "
                      f"range_separated_slower={counts or 'NO_MATCHED_LOCATIONS'}")
    for key, contrasts in report["comparisons"].items():
        for ref, delta in contrasts.items():
            print(f"TARGETED_DELTA arm={key} reference={ref} candidate_minus_reference_mean_us="
                  f"{delta['delta_mean_us']:+.2f} p50_us={delta['delta_p50_us']:+.2f} "
                  f"sample_ranges={delta['sample_ranges']}")
    if gated_get is not None:
        _print_flow_get(gated_get, prefix)
    if "prefilled_get" in report:
        control = report["prefilled_get"]
        for key, timing in control["timing"].items():
            lengths = control["group_reads"][key]
            gates = 0 if key == "aiv-direct-whole" else len(lengths)
            print(f"POST_CCU_PREFILLED arm={key} producer=off gates_open={gates} checked=10/10 "
                  f"group_reads={','.join(map(str, lengths))} "
                  f"mean_us={timing['mean_us']:.2f} p50_us={timing['p50_us']:.2f} "
                  f"effective_GBps={control['payload_bytes']/timing['mean_us']/1000:.3f}")
        delta = control["whole_comparison"]
        print(f"POST_CCU_WHOLE same_ledger=1 ccu_prefilled_minus_aiv_direct_mean_us={delta['delta_mean_us']:+.2f} "
              f"p50_us={delta['delta_p50_us']:+.2f} sample_ranges={delta['sample_ranges']}")
        delta = control["comparison"]
        print(f"POST_CCU_FLOW same_source=1 same_ledger=1 chain_minus_stream_mean_us={delta['delta_mean_us']:+.2f} "
              f"p50_us={delta['delta_p50_us']:+.2f} sample_ranges={delta['sample_ranges']} "
              f"ledger={control['ledger_sha256']}")
        for key, delta in control.get("alignment", {}).items():
            print(f"POST_CCU_ALIGNMENT reference={key} producer=off same_ledger=1 "
                  f"aligned_minus_rows_mean_us={delta['delta_mean_us']:+.2f} "
                  f"p50_us={delta['delta_p50_us']:+.2f} sample_ranges={delta['sample_ranges']}")
        for key, delta in control["split"].items():
            print(f"POST_CCU_SPLIT arm={key} reference={delta['reference']} same_worker_order=1 "
                  f"split_minus_whole_mean_us={delta['delta_mean_us']:+.2f} "
                  f"p50_us={delta['delta_p50_us']:+.2f} sample_ranges={delta['sample_ranges']}")
    if "get_only_control" in report:
        control = report["get_only_control"]
        for key, timing in control["timing"].items():
            print(f"GET_ONLY_CONTROL arm={key} rows_per_group=4 reads={control['reads']} samples={timing['samples']} "
                  f"mean_us={timing['mean_us']:.2f} p50_us={timing['p50_us']:.2f} ledger={control['ledger_sha256']}")
        delta = control["comparison"]
        print(f"GET_ONLY_DELTA arm={delta['candidate']} reference={delta['reference']} "
              f"candidate_minus_reference_mean_us={delta['delta_mean_us']:+.2f} p50_us={delta['delta_p50_us']:+.2f} "
              f"sample_ranges={delta['sample_ranges']}")
    for key, timing in report.get("isolated_producer_timing", {}).items():
        embedded = f" embedded_descriptors={int(timing['embedded_descriptors'])}" if "embedded_descriptors" in timing else ""
        print(f"{prefix}_PRODUCER_ONLY arm={key} samples={timing['samples']} mean_us={timing['mean_us']:.2f} "
              f"p50_us={timing['p50_us']:.2f}{embedded}")
    for key, refs in report.get("first_get_contrasts", {}).items():
        for ref, phases in refs.items():
            deltas = " ".join(f"{name}={data['median_delta_ticks']:+g}" for name, data in phases.items())
            print(f"{prefix}_TIMELINE arm={key} reference={ref} candidate_minus_reference_median_ticks {deltas}")
            window = phases["tail_after_first_stage1_end"]
            print(f"{prefix}_WINDOW arm={key} reference={ref} scope=first_stage1_end_to_final_join_including_later_groups "
                  f"reference_median_ticks={median(window['reference_ticks']):g} "
                  f"candidate_median_ticks={median(window['candidate_ticks']):g} "
                  f"delta_median_ticks={window['median_delta_ticks']:+g}")
    for key, pair in report.get("post_pairs", {}).items():
        producer = pair["producer_delta"]
        print(f"POST_CCU_PAIR arm={key} reference={pair['reference']} resolver_aivs=0 reference_resolver_aivs=2 "
              f"candidate_minus_reference_mean_us={pair['delta_mean_us']:+.2f} p50_us={pair['delta_p50_us']:+.2f} "
              f"producer_only_delta_mean_us={producer['delta_mean_us']:+.2f} "
              f"producer_only_delta_p50_us={producer['delta_p50_us']:+.2f} "
              f"beat_same_config={'YES' if pair['beats_two_resolvers'] else 'NO'} "
              f"beat_pair_and_controls={'YES' if pair['beats_pair_and_controls'] else 'NO'}")
    for key, step in report.get("post_steps", {}).items():
        aiv = step["aiv_delta"]
        refs = (report["producer_comparisons"][key] if "replay_split" in report else
                {step["reference"]: step["producer_delta"]})
        for ref, producer in refs.items():
            delta = report["comparisons"][key][ref]
            print(f"{prefix}_STEP arm={key} reference={ref} "
                  f"candidate_minus_reference_mean_us={delta['delta_mean_us']:+.2f} "
                  f"p50_us={delta['delta_p50_us']:+.2f} producer_only_delta_mean_us={producer['delta_mean_us']:+.2f} "
                  f"producer_only_delta_p50_us={producer['delta_p50_us']:+.2f} "
                  f"candidate_minus_aiv_mean_us={aiv['delta_mean_us']:+.2f} "
                  f"candidate_minus_aiv_p50_us={aiv['delta_p50_us']:+.2f} "
                  f"beat_aiv={'YES' if step['beats_aiv'] else 'NO'} "
                  f"beat_all={'YES' if step['beats_three_controls'] else 'NO'}")
    if "beats_aiv" in report:
        print("TARGET metric=mean_and_p50 references=historical-aiv beat_aiv="
              + (",".join(report["beats_aiv"]) or "NONE") + " reads=14499 logical_output_match=MATCH correctness=PASS")
        return
    print("TARGET metric=mean_and_p50 references=historical-aiv,historical-ccu,ccu-lookahead4 beat_all="
          + (",".join(report["beats_three_controls"]) or "NONE") + " reads=14499 logical_output_match=MATCH correctness=PASS")
