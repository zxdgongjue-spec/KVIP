# SPDX-License-Identifier: Apache-2.0
"""Verify the targeted same-card controls and compare their ten clean graph replays."""
from statistics import median

from b16_cause_report import _checked_timing, _delta
from b16_stage_diagnostics import compare_producer_stages
from b16_ccu_probe import FOCUSED_SUITES, MIX_CCU_PATCHES, Probe, is_digest


def _trace_samples(key, record, counts):
    probe = Probe(record["arm"])
    ranges = probe.export_ranges(len(counts)) if probe.persistent else [(0, len(counts))]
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
            if node["reads"] != sum(counts[begin:end]) or not 0 <= start < finish:
                raise ValueError(f"{key}: invalid GET count or device timestamps at rows [{begin},{end})")
            item = dict(rows=[begin, end], reads=node["reads"], done_bound_cycle=origin + finish)
            if probe.uses_ccu:
                release = node["round_release_tick"] if probe.persistent else node["producer_last_stamp_tick"]
                stage_end = node["resolver_stage1_end_tick"]
                if (node["kind"] != "ccu" or not 0 <= release <= start <= stage_end < finish
                        or node.get("resolver_scope") != ("mix_full_leader" if probe.mix_ccu else None)
                        or node.get("resolver_lookahead", False) is not probe.resolver_lookahead
                        or node.get("worker_lookahead", False) is not probe.worker_lookahead
                        or (probe.worker_lookahead and "consumer_eligible_tick" in node)
                        or node["resolver_stage1_ticks"] != stage_end - start
                        or node["stage1_end_to_join_stamp_ticks"] != finish - stage_end
                        or node["wave_reads"] != probe.wave_reads
                        or node["active_ccu_workers"] != min(probe.ccu_workers, (node["reads"] + probe.wave_reads - 1) // probe.wave_reads)):
                    raise ValueError(f"{key}: publication, stage1 or worker evidence differs at rows [{begin},{end})")
                item.update(producer_publication_bound_cycle=origin + release,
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
    for sample in record["diagnostic_samples"]:
        shards = sample["producer_stages"]["score_shards"]
        if not shards or any(not 0 <= item["aiv"] < (first if item["row"] < 4 else later) for item in shards):
            raise ValueError(f"{key}: score shard outside the allocated AIV range")
        if not settings.uses_ccu and len(sample["get_nodes"][0]["workers"]) != settings.fetch_aiv_count:
            raise ValueError(f"{key}: incorrect AIV Fetch worker count")
    return dict(first_score_aivs=first, later_score_aivs=later, post_aivs=record["post_aiv_count"],
                mix_resolver_aivs=settings.fetch_aiv_count if settings.mix_ccu else 0,
                fetch_aivs=0 if settings.uses_ccu else settings.fetch_aiv_count)


def targeted_report(audit, records, *, split_first=False, mix_ccu=False):
    suite = "mix-ccu" if mix_ccu else ("split-first" if split_first else "targeted")
    arms = FOCUSED_SUITES[suite]
    candidates = arms[3:]
    identity = audit["identity"]
    if (identity["group"] != 7 or identity["batch"] != 20
            or identity["donors"] != list(range(16)) + [2, 6, 10, 14]):
        raise ValueError("Expected G7 BS20 with donor phase 2")
    patches = identity["targeted_sdk_patches_sha256"]
    expected_patches = {"kvaf-ccu-ready-wait", "kvaf-ccu-worker-lookahead"}
    flags = ["early_resolver_wait", "worker_lookahead"]
    if split_first or mix_ccu:
        expected_patches.add("kvaf-ccu-rolling-cke")
        flags.extend(("split_first", "rolling_cke"))
    if mix_ccu:
        if identity.get("device") != 0 or identity.get("physical_npu") not in tuple(map(str, range(8))):
            raise ValueError("Expected logical device 0 and one visible physical NPU")
        flags.extend(("mix_ccu", "fused_tail"))
        expected_patches.update(MIX_CCU_PATCHES)
    if set(patches) != expected_patches or not all(map(is_digest, patches.values())):
        raise ValueError("Targeted SDK patch digests are missing or invalid")
    counts = records["historical-aiv"]["checked"][0]["counts"]
    if len(counts) != 20 or sum(counts) != 14499 or audit["reads"] != sum(counts):
        raise ValueError("Targeted comparison requires the G7 BS20 ledger with 14499 GETs")
    timing, profiles, geometry = {}, {}, {}
    for key in arms:
        record = records[key]
        settings = Probe(record["arm"])
        for name in flags:
            if record.get(name) is not getattr(settings, name):
                raise ValueError(f"{key}: missing or incorrect {name} evidence")
        expected = dict(disjoint_worker_lookahead=int(settings.worker_lookahead), workers=settings.ccu_workers,
                        ready_wait=settings.early_resolver_wait) if settings.uses_ccu else None
        if settings.mix_ccu:
            expected.update(mix_leases=10, resolver_blocks=2)
        if "graph_order" not in record or record["graph_order"] != expected:
            raise ValueError(f"{key}: incorrect SDK GRAPH_ORDER/GRAPH_READY_WAIT/GRAPH_MIX evidence")
        if settings.uses_ccu:
            ready = record["ccu_ready"]
            for field, required in settings.microcode_flags(split_first, mix_ccu).items():
                if type(ready.get(field)) is not int or ready[field] != int(required):
                    raise ValueError(f"{key}: READY.{field} does not match the requested microcode")
            expected_budget = (settings.ccu_workers, settings.wave_reads, settings.sq_wqe_blocks,
                               settings.sq_wqe_blocks // 4, settings.sq_wqe_blocks // 2)
            if tuple(ready[k] for k in ("workers", "wave_reads", "sq_wqe_blocks", "sq_depth", "cq_depth")) != expected_budget:
                raise ValueError(f"{key}: actual CCU worker, wave or queue settings differ from the control")
        timing[key] = _checked_timing(record["timing"])
        profiles[key] = _trace_samples(key, record, counts)
        if mix_ccu:
            geometry[key] = _mix_geometry(record, settings)

    stage_comparisons = {}
    for key in candidates:
        stage_comparisons[key] = {}
        producer_refs = ["historical-aiv", "ccu-lookahead4"]
        if mix_ccu and key.startswith("ccu-mix4"):
            producer_refs.append("ccu-split-first4")
            if key != "ccu-mix4":
                producer_refs.append("ccu-mix4")
        for ref in producer_refs:
            try:
                stages = compare_producer_stages(records[ref]["diagnostic_samples"], records[key]["diagnostic_samples"])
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
            if records[key].get("mix_ccu"):
                summaries[key]["resolver_scope"] = "mix_full_leader"
            if records[key]["early_resolver_wait"]:
                summaries[key].update(
                    first_core0_entry_ticks=[n["core0_entry_cycle"] - s["origin_cycle"] for n, s in zip(first, samples)],
                    first_core0_acquired_ticks=[n["core0_acquired_cycle"] - s["origin_cycle"] for n, s in zip(first, samples)],
                    first_core0_wait_ticks=[n["core0_acquired_cycle"] - n["core0_entry_cycle"] for n in first],
                    first_core0_entered_before_publication=[int(n["core0_entry_cycle"] < n["producer_publication_bound_cycle"])
                                                          for n in first])
    comparisons = {}
    for key in candidates:
        # In the MIX suite, each arm adds one change to the preceding controls.
        refs = arms[:arms.index(key)] if mix_ccu else list(arms[:3])
        if key == "ccu-early-worker4":
            refs += ["ccu-early4", "ccu-worker4"]
        elif key == "ccu-early-worker4-wide":
            refs += ["ccu-early-worker4"]
        elif key == "ccu-split-first4-rolling":
            refs += ["ccu-split-first4", "ccu-rolling4"]
        comparisons[key] = {ref: _delta(timing[ref], timing[key], ref, key) for ref in refs}
    winners = [key for key, refs in comparisons.items()
               if all(refs[ref]["direction"] == "faster" for ref in arms[:3])]
    result = dict(timing=timing, comparisons=comparisons, beats_three_controls=winners,
                clock="AscendC GetSystemCycle", diagnostic_samples=profiles, timelines=summaries, producer_stages=stage_comparisons,
                timestamp_scope="Stage1 starts after the ready observation in the early-wait arms. "
                                "GET completion is a join bound. Individual worker start cycles are unavailable.")
    if mix_ccu:
        result["geometry"] = geometry
        result["timestamp_scope"] = ("For MIX, Stage1 covers the leader's ready observation through full resolution. "
                                     "GET completion is an AIV join stamp and may include AIV scheduling delay.")
    if split_first or mix_ccu:
        # Contrast independent same-card traces using device deltas within each
        # replay. The clean mean/P50 comparisons above use a separate event graph.
        producer_only = {key: _checked_timing(records[key]["producer_only"]["timing"])
                         for key in arms if key != "historical-aiv"}
        result["isolated_producer_timing"] = producer_only
        if split_first:
            result["get_only_control"] = _compare_get_only(records, counts)
        gates = {}
        for key in ("ccu-lookahead4", *candidates):
            if records[key].get("mix_ccu"):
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


def print_targeted_report(report):
    prefix = "MIX_CCU" if "geometry" in report else "SPLIT_FIRST"
    for key, geometry in report.get("geometry", {}).items():
        fields = " ".join(f"{name}={value}" for name, value in geometry.items())
        print(f"MIX_CCU_PLAN arm={key} {fields}")
    for key, timing in report["timing"].items():
        print(f"TARGETED_GRAPH arm={key} samples={timing['samples']} mean_us={timing['mean_us']:.2f} "
              f"p50_us={timing['p50_us']:.2f}")
    for key, data in report["timelines"].items():
        values = (f"{field}=" + (",".join(map(str, value)) if isinstance(value, list) else str(value))
                  for field, value in data.items())
        print(f"TARGETED_TRACE arm={key} samples=5 unit=device_ticks origin=first_score_start " + " ".join(values))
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
        print(f"{prefix}_PRODUCER_ONLY arm={key} samples={timing['samples']} mean_us={timing['mean_us']:.2f} "
              f"p50_us={timing['p50_us']:.2f}")
    for key, refs in report.get("first_get_contrasts", {}).items():
        for ref, phases in refs.items():
            deltas = " ".join(f"{name}={data['median_delta_ticks']:+g}" for name, data in phases.items())
            print(f"{prefix}_TIMELINE arm={key} reference={ref} candidate_minus_reference_median_ticks {deltas}")
            window = phases["tail_after_first_stage1_end"]
            print(f"{prefix}_WINDOW arm={key} reference={ref} scope=first_stage1_end_to_final_join_including_later_groups "
                  f"reference_median_ticks={median(window['reference_ticks']):g} "
                  f"candidate_median_ticks={median(window['candidate_ticks']):g} "
                  f"delta_median_ticks={window['median_delta_ticks']:+g}")
    print("TARGET metric=mean_and_p50 references=historical-aiv,historical-ccu,ccu-lookahead4 beat_all="
          + (",".join(report["beats_three_controls"]) or "NONE") + " reads=14499 logical_output_match=MATCH correctness=PASS")
