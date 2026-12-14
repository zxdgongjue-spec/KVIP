# SPDX-License-Identifier: Apache-2.0
"""Decode one independently instrumented B16 graph on the GetSystemCycle counter."""
import math

import numpy as np


def _overlap(start, end, other_start, other_end):
    return max(0, min(end, other_end) - max(start, other_start))


def _union(spans):
    result = []
    for begin, end in sorted(spans):
        if result and begin <= result[-1][1]:
            result[-1] = result[-1][0], max(result[-1][1], end)
        else:
            result.append((begin, end))
    return result


# PostTrace fields in score_bindings.h. Each pair names the device stamps
# bounding one interval. A row's ScoreRange spans are shared by its four Qs.
_STAGE_BOUNDS = {"score_envelope_ticks": (7, 0), "ready_to_post_ticks": (0, 1),
                 "topk_ticks": (1, 2), "lidu_ticks": (2, 3), "plan_install_ticks": (3, 4)}
_COORDINATES = {"rows": ("row",), "queries": ("row", "q"), "rounds": ("row_begin", "row_end"),
                "score_shards": ("row", "aiv", "tile_begin", "tile_end"), "gather_rows": ("row",)}


def _producer_stages(raw, batch_per_round, score_shards, gather_stamps):
    def intervals(stamps):
        durations = {name: int(stamps[..., end].max()) - int(stamps[..., begin].min())
                     for name, (begin, end) in _STAGE_BOUNDS.items()}
        # Short rows skip scoring and Post fills start=ready with its local clock.
        # Those placeholders do not extend a row's or round's score envelope.
        starts, ends = stamps[..., 7], stamps[..., 0]
        scored = ends > starts
        durations["score_envelope_ticks"] = int(ends[scored].max()) - int(starts[scored].min()) if scored.any() else 0
        return durations

    samples = {"rows": [], "queries": [], "rounds": [], "score_shards": None, "gather_rows": None}
    for row, stamps in enumerate(raw):
        samples["rows"].append(dict(row=row, **intervals(stamps)))
        for q, item in enumerate(stamps):
            samples["queries"].append(dict(row=row, q=q, **intervals(item)))
    for begin in range(0, len(raw), batch_per_round):
        end = min(begin + batch_per_round, len(raw))
        samples["rounds"].append(dict(row_begin=begin, row_end=end, **intervals(raw[begin:end])))

    if score_shards is not None:
        shards = np.asarray(score_shards)
        if (shards.ndim != 3 or shards.shape[0] != len(raw) or shards.shape[2] < 5
                or not np.issubdtype(shards.dtype, np.integer) or not np.isin(shards[:, :, 0], [0, 1]).all()):
            raise ValueError("Invalid score-ready shard trace")
        samples["score_shards"] = []
        for row, lanes in enumerate(shards):
            active = lanes[lanes[:, 0] == 1]
            if active.size:
                if (np.any(raw[row, :, 7] != active[:, 1].min())
                        or np.any(raw[row, :, 0] != active[:, 2].max())):
                    raise ValueError(f"Score shard timestamps disagree with Post at row {row}")
            elif np.any(raw[row, :, 7] != raw[row, :, 0]):
                raise ValueError(f"Missing score shards at row {row}")
            for aiv in np.flatnonzero(lanes[:, 0]):
                start, finish, first, end = map(int, lanes[aiv, 1:5])
                if not (0 < start <= finish and 0 <= first < end):
                    raise ValueError(f"Invalid score shard row {row}, AIV {aiv}")
                samples["score_shards"].append(dict(row=row, aiv=int(aiv), tile_begin=first,
                                                    tile_end=end, score_range_ticks=finish - start))

    if gather_stamps is not None:
        gather = np.asarray(gather_stamps)
        # The Q=1 lane stamps BuildFollowerRow around prefix reservation, column
        # writes and publication. Other Qs never publish this pair.
        if (gather.shape != (len(raw), 2) or not np.issubdtype(gather.dtype, np.integer)
                or np.any(gather[:, 0] < raw[:, 1, 3]) or np.any(gather[:, 1] < gather[:, 0])
                or np.any(gather[:, 1] > raw[:, 1, 4])):
            raise ValueError("Invalid follower descriptor publication interval")
        samples["gather_rows"] = [dict(row=row, export_ticks=int(end) - int(begin))
                                  for row, (begin, end) in enumerate(gather)]
    return samples


def _device_events(raw, origin, stages, score_shards, gather_stamps, fetch, post_ccu, post_stripe):
    """Keep measured spans on a single clock. Add origin_cycle to recover absolute cycles."""
    events = []

    def emit(stage, begin, end, **coordinates):
        begin, end = int(begin), int(end)
        # Unwritten stamps and zero-duration placeholders do not establish a
        # span. A real Fetch wait may start before the first scoring AIV.
        if 0 < begin < end:
            events.append(dict(stage=stage, start_tick=begin - origin, end_tick=end - origin, **coordinates))

    shards = np.asarray(score_shards)
    for shard in stages["score_shards"]:
        row, aiv = shard["row"], shard["aiv"]
        emit("score", *shards[row, aiv, 1:3], row=row, aiv=aiv,
             tile_begin=shard["tile_begin"], tile_end=shard["tile_end"])
    for row, lanes in enumerate(raw):
        for q, stamps in enumerate(lanes):
            for name in ("topk", "lidu", "plan_install"):
                first, last = _STAGE_BOUNDS[name + "_ticks"]
                emit(name, stamps[first], stamps[last], row=row, q=q)
            # Descriptor generation and publication are nested inside the
            # plan interval. Striped Q1 also overlaps the gather interval.
            if post_ccu and (post_stripe or q == 2):
                emit("post_descriptor", stamps[13], stamps[14], row=row, q=q)
    if gather_stamps is not None:
        for row, (start, finish) in enumerate(gather_stamps):
            emit("gather", start, finish, row=row, q=1)
    if fetch is not None:
        # Only the recorded receipt prefix is valid. The shared Fetch queues
        # have no measured per-row ownership or per-CCU-worker timestamps.
        names = {1: "fifo_wait", 2: "submit", 3: "cq_poll", 4: "pacing", 5: "ccu_pack"}
        for worker, (lane, receipt) in enumerate(zip(*fetch)):
            for ordinal, (phase, start, end, _) in enumerate(lane[:int(receipt[3])]):
                emit(names[int(phase)], start, end, worker=worker, ordinal=ordinal)
    return sorted(events, key=lambda event: event["start_tick"])


def compare_producer_stages(base_reports, candidate_reports):
    """Compare medians of independent traces at matched zero-based coordinates."""
    if min(len(base_reports), len(candidate_reports)) < 2:
        raise ValueError("Stage comparison requires at least two independent reports per arm")
    if any(report.get("clock") != "AscendC GetSystemCycle" for report in [*base_reports, *candidate_reports]):
        raise ValueError("Stage reports must use the same device cycle clock")
    result = dict(baseline_samples=len(base_reports), candidate_samples=len(candidate_reports), unit="device ticks",
                  comparison="candidate median minus baseline median, across independent replays",
                  coordinates="zero-based rows, Qs and physical AIVs, half-open tile and row ranges",
                  scope="Profiled producer intervals. Score shard comparisons require the same row, AIV and tile range.")

    for scope, coordinates in _COORDINATES.items():
        def collect(reports):
            by_location = {}
            for index, report in enumerate(reports):
                records = report["producer_stages"][scope]
                if records is None:
                    if any(r["producer_stages"][scope] is not None for r in reports):
                        raise ValueError(f"Missing {scope} evidence in some replays of an arm")
                    return None
                seen = set()
                for item in records:
                    key = tuple(item[field] for field in coordinates)
                    if key in seen:
                        raise ValueError(f"Duplicate {scope} coordinate {key}")
                    seen.add(key)
                    if index and key not in by_location:
                        raise ValueError(f"Unstable {scope} coordinates within a replay series")
                    stages = {name: ticks for name, ticks in item.items() if name not in coordinates}
                    entries = by_location.setdefault(key, {name: [] for name in stages})
                    if not stages or entries.keys() != stages.keys():
                        raise ValueError(f"Inconsistent {scope} stage names")
                    for name, ticks in stages.items():
                        if type(ticks) is not int or ticks < 0:
                            raise ValueError(f"Invalid duration for {scope} {key} {name}")
                        entries[name].append(ticks)
                if seen != by_location.keys():
                    raise ValueError(f"Unstable {scope} coordinates within a replay series")
            return by_location

        base = collect(base_reports)
        candidate = collect(candidate_reports)
        available = {"baseline_available": base is not None, "candidate_available": candidate is not None}
        base, candidate = base or {}, candidate or {}
        left, right = base.keys() - candidate.keys(), candidate.keys() - base.keys()
        if scope in ("rows", "queries", "rounds") and (not base or left or right):
            raise ValueError(f"Different {scope} coordinates between arms")
        worst, worst_relative, slower, separated_slower = {}, {}, {}, {}
        locations = []
        for key in sorted(base.keys() & candidate.keys()):
            coordinate = dict(zip(coordinates, key))
            durations = {}
            if base[key].keys() != candidate[key].keys():
                raise ValueError(f"Different {scope} stage names between arms")
            for name, baseline_ticks in base[key].items():
                candidate_ticks = candidate[key][name]
                baseline_p50, candidate_p50 = float(np.median(baseline_ticks)), float(np.median(candidate_ticks))
                delta = candidate_p50 - baseline_p50
                stats = dict(baseline_samples_ticks=baseline_ticks, candidate_samples_ticks=candidate_ticks,
                             baseline_p50_ticks=baseline_p50, candidate_p50_ticks=candidate_p50,
                             delta_p50_ticks=delta, delta_p50_pct=100 * delta / baseline_p50 if baseline_p50 else None)
                durations[name] = stats
                slower[name] = slower.get(name, 0) + int(delta > 0)
                separated_slower[name] = separated_slower.get(name, 0) + int(min(candidate_ticks) > max(baseline_ticks))
                if name not in worst or delta > worst[name]["delta_p50_ticks"]:
                    worst[name] = {**coordinate, **stats}
                relative = stats["delta_p50_pct"]
                if relative is not None and (name not in worst_relative or relative > worst_relative[name]["delta_p50_pct"]):
                    worst_relative[name] = {**coordinate, **stats}
            locations.append({**coordinate, "durations": durations})
        stages = {}
        for name in worst:
            if separated_slower[name]:
                observed = "SEPARATED_SLOWDOWN_OBSERVED"
            elif left or right:
                observed = "NO_SEPARATED_SLOWDOWN_AT_MATCHED_COORDINATES"
            else:
                observed = "NO_SEPARATED_SLOWDOWN_IN_OBSERVED_SAMPLES"
            stages[name] = dict(status=observed, candidate_min_above_baseline_max=separated_slower[name],
                                slower_p50_without_range_separation=slower[name] - separated_slower[name])
        result[scope] = dict(**available, baseline_only=len(left), candidate_only=len(right),
                             locations=locations, worst_by_stage=worst, worst_relative_by_stage=worst_relative,
                             median_slower_locations=slower, separated_slower_locations=separated_slower,
                             stage_observations=stages)
    return result


def post_worker_reads(counts, workers, striped):
    """Compute the assignment implied by the checked row counts, including an incomplete last wave."""
    if (not 1 <= len(counts) <= 4 or workers not in ((4, 6, 7) if striped else (4,))
            or any(not isinstance(n, (int, np.integer)) or not 0 <= n <= 8192 for n in counts)):
        raise ValueError("Invalid Post CCU worker or row geometry")
    if not striped:
        return [int(n) for n in counts] + [0] * (workers - len(counts))
    return striped_worker_reads(sum(map(int, counts)), workers)


def striped_worker_reads(total, workers):
    """A striped lease may include a prefix carried from another row group."""
    if (workers not in (4, 6, 7) or not isinstance(total, (int, np.integer)) or not 0 <= total <= 4 * 8192):
        raise ValueError("Invalid striped Post CCU lease size")
    cycles, remaining = divmod(int(total), 64 * workers)
    return [64 * cycles + min(64, max(0, remaining - 64 * w)) for w in range(workers)]


def fast_worker_reads(lengths, index):
    """Logical prologue counts before the SDK rotates its seven channels."""
    if (len(lengths) != 5 or index not in range(5)
            or any(not isinstance(n, (int, np.integer)) or not 0 <= n <= 32768 for n in lengths)
            or any(n % 128 for n in lengths[:-1])):
        raise ValueError("Invalid fast Post lease cuts")
    cursor = (int(sum(lengths[:index])) // 128 + 3 * index) % 7
    count = int(lengths[index])
    # The last group first closes the partial 7 x 128 cycle. Physical
    # worker zero (logical 5 on the last group) then starts the W64 tail.
    fill = min(count, ((5 - cursor) % 7) * 128) if index == 4 else count
    cycles, extra = divmod(fill, 7 * 128)
    tail = striped_worker_reads(count - fill, 7)
    return [128 * cycles + min(128, max(0, extra - 128 * ((w - cursor) % 7))) + tail[(w - 5) % 7]
            for w in range(7)]


def diagnostic_report(trace, counts, batch_per_round, graph_us, *, ccu_profiles=(), fetch=None,
                      score_shards=None, gather_stamps=None, round_release_ticks=None, resolver_lookahead=False,
                      worker_lookahead=False, early_resolver_wait=False, resolver_wait_cycles=None,
                      mix_ccu=False, post_ccu=False, post_stripe=False, ccu_workers=4, post_chain=False,
                      post_aligned=False, post_alignment=0, post_prefetch=False,
                      post_commit_stamps=None, post_ub_packed=None, paired=False):
    if not isinstance(batch_per_round, (int, np.integer)) or batch_per_round <= 0 or not len(counts):
        raise ValueError("Invalid score round geometry")
    if not math.isfinite(graph_us) or graph_us <= 0:
        raise ValueError("Invalid diagnostic graph event duration")
    raw = np.asarray(trace, dtype=np.int64)
    if raw.ndim != 3 or raw.shape[:2] != (len(counts), 4) or raw.shape[2] < 9:
        raise ValueError("Incomplete LIFetch Post trace")
    score_begin, ready = raw[:, :, 7], raw[:, :, 0]
    if (np.any(score_begin <= 0) or np.any(score_begin > ready) or np.any(raw[:, :, 8] != ready)
            or np.any(np.diff(raw[:, :, :5], axis=2) < 0) or np.any(raw[:, :, 6] < raw[:, :, 4])):
        raise ValueError("Invalid LI/Post device timestamps")
    if bool(ccu_profiles) == (fetch is not None):
        raise ValueError("Each diagnostic arm must supply either CCU profiles or Fetch receipts")
    if (worker_lookahead or early_resolver_wait) and not resolver_lookahead:
        raise ValueError("Independent worker ordering and early ready waiting require resolver lookahead")
    if post_ccu and not mix_ccu:
        raise ValueError("Post finalization requires MIX transport")
    if post_stripe and not post_ccu:
        raise ValueError("Striped Post descriptors require Post finalization")
    if post_stripe and ccu_workers in (6, 7) and not worker_lookahead:
        raise ValueError("Six or seven striped CCU workers require independent streams")
    if paired:
        if (not post_chain or not post_stripe or not post_prefetch or ccu_workers != 7
                or batch_per_round != 2 or len(counts) not in (16, 24, 32)
                or len(ccu_profiles) != len(counts) // 4 or any(len(ps) != 1 for _, _, ps in ccu_profiles)
                or post_alignment not in (0, 448, 896)
                or post_aligned != bool(post_alignment) or round_release_ticks is None):
            raise ValueError("Paired Post needs two score rounds per four-row lease on seven CCU workers")
    elif post_chain and (not post_stripe or ccu_workers not in (6, 7) or batch_per_round != 4 or len(counts) != 20
                         or len(ccu_profiles) != 5 or any(len(ps) != 1 for _, _, ps in ccu_profiles)):
        raise ValueError("Post chain requires exactly five striped groups on six or seven CCU workers")
    if (type(post_prefetch) is not bool or (post_prefetch and not paired and post_alignment not in (128, 896))
            or (post_alignment == 128 and not post_prefetch)):
        raise ValueError("Fast publication requires 128 or 896 Post alignment")
    if type(post_alignment) is not int or (post_alignment and not post_aligned):
        raise ValueError("Inconsistent Post alignment")
    if post_aligned:
        if (not post_chain or (ccu_workers == 6 and post_alignment not in (0, 384))
                or (ccu_workers == 7 and post_alignment not in (64, 128, 448, 896))):
            raise ValueError("Aligned Post needs a matching chain and worker alignment")
        from b16_ccu_probe import post_partitions
        aligned_lengths = post_partitions(counts, alignment=post_alignment or 384)["aligned"]
    if mix_ccu and (not resolver_lookahead or (worker_lookahead and not post_stripe) or early_resolver_wait):
        raise ValueError("Invalid MIX resolution order or producer release")
    if resolver_lookahead and round_release_ticks is None:
        raise ValueError("Resolver lookahead requires per-batch publication stamps")
    if round_release_ticks is not None:
        releases = np.asarray(round_release_ticks)
        if (not ccu_profiles or releases.shape != (len(ccu_profiles),)
                or not np.issubdtype(releases.dtype, np.integer) or np.any(releases <= 0)):
            raise ValueError("Expected one positive round release cycle per CCU GET node")
    if early_resolver_wait:
        waits = np.asarray(resolver_wait_cycles)
        if (waits.shape != (len(ccu_profiles), 2) or not np.issubdtype(waits.dtype, np.integer)
                or np.any(waits <= 0) or np.any(waits[:, 0] > waits[:, 1]) or np.any(releases > waits[:, 1])):
            raise ValueError("Invalid core0 entry/ready-acquire timestamps")
    elif resolver_wait_cycles is not None:
        raise ValueError("Unexpected core0 ready-wait timestamps in a control")
    stages = _producer_stages(raw, batch_per_round, score_shards, gather_stamps)
    if post_ccu:
        # The row-local kernel only stamps Q2. In striped mode every Q
        # contributes a slice and must finish before the group header commit.
        pack = raw if post_stripe else raw[:, 2:3]
        if (pack.shape[2] < 15 or np.any(pack[:, :, 13] < pack[:, :, 3])
                or np.any(pack[:, :, 14] < pack[:, :, 13]) or np.any(pack[:, :, 14] > pack[:, :, 4])):
            lanes = "striped Q0-Q3" if post_stripe else "Q2"
            raise ValueError(f"Invalid {lanes} descriptor generation timestamps")
    if post_prefetch:
        commits, packed = np.asarray(post_commit_stamps), np.asarray(post_ub_packed)
        if (commits.shape != raw.shape[:2] or not np.issubdtype(commits.dtype, np.integer)
                or np.any(commits < raw[:, :, 14]) or np.any(commits > raw[:, :, 4])):
            raise ValueError("Invalid Fast Post commit entry timestamps")
        if (packed.shape != raw.shape[:2] or not np.issubdtype(packed.dtype, np.integer)
                or np.any((packed != 0) & (packed != 1))):
            raise ValueError("Invalid Fast Post UB path markers")
    elif post_commit_stamps is not None or post_ub_packed is not None:
        raise ValueError("Unexpected Fast Post markers in a control")

    origin = int(score_begin.min())
    def mark(first, last, column, reduction=max):
        return int(reduction(raw[first:last, :, column].ravel())) - origin

    rounds = []
    for begin in range(0, len(counts), batch_per_round):
        end = min(begin + batch_per_round, len(counts))
        rounds.append(dict(row_begin=begin, row_end=end, reads=sum(counts[begin:end]),
                           score_start_tick=mark(begin, end, 7, min), score_ready_tick=mark(begin, end, 0),
                           first_post_start_tick=mark(begin, end, 1, min),
                           last_topk_tick=mark(begin, end, 2), last_lidu_tick=mark(begin, end, 3),
                           last_post_tick=mark(begin, end, 4)))
    nodes = []
    observed_submit, observed_cq = [], []
    if fetch is not None:
        if np.any(raw[:, :, 5] < raw[:, :, 4]) or np.any(raw[:, :, 6] < raw[:, :, 5]):
            raise ValueError("Invalid Post observation of AIV Fetch completion")
        spans, receipts = fetch
        if len(spans) != len(receipts) or not len(receipts):
            raise ValueError("Missing AIV Fetch worker timelines")
        submitted, completions, reads, workers = [], [], 0, []
        for i, (lane, receipt) in enumerate(zip(spans, receipts)):
            error, posted, size = map(int, receipt[1:4])
            if error or size > len(lane) or size < 0:
                raise ValueError("Invalid AIV Fetch completion receipt")
            reads += posted
            phases = [0] * 5
            for phase, start, end, _ in lane[:size]:
                if phase not in (1, 2, 3, 4) or end < start:
                    raise ValueError("Invalid AIV Fetch trace phase")
                phases[phase] += int(end - start)
                interval = int(start) - origin, int(end) - origin
                if phase == 2:
                    submitted.append(int(start))
                    observed_submit.append(interval)
                if phase == 3:
                    completions.append(int(end))
                    observed_cq.append(interval)
            workers.append(dict(worker=i, reads=posted, fifo_wait_ticks=phases[1],
                                submit_ticks=phases[2], cq_poll_ticks=phases[3], pacing_ticks=phases[4],
                                trace_capacity_reached=size == len(lane)))
        observed_submit, observed_cq = _union(observed_submit), _union(observed_cq)
        # Each Post worker checks every Fetch worker's completion receipt before stamping CQ.
        done = mark(0, len(counts), 5, min)
        if reads != sum(counts) or not submitted or not completions or done < max(completions) - origin:
            raise ValueError("AIV CQ and submitted-request evidence disagree")
        nodes.append(dict(row_begin=0, row_end=len(counts), reads=reads, kind="aiv_fused",
                          get_start_tick=min(submitted) - origin, get_done_tick=done,
                          last_observed_cq_poll_end_tick=max(completions) - origin,
                          workers=workers))
    else:
        if np.any(raw[:, :, 5] != 0):
            raise ValueError("CCU export unexpectedly recorded an AIV Fetch completion")
        expected_begin = 0
        for index, (begin, end, profiles) in enumerate(ccu_profiles):
            if begin != expected_begin or not begin < end <= len(counts) or len(profiles) != 1:
                raise ValueError("CCU graph profile does not cover its requested row block")
            expected_begin = end
            p = profiles[0]
            c = p["ccu"]
            gathered = sum(counts[begin:end])
            reads = aligned_lengths[index] if post_aligned else gathered
            start = int(p["kernel_start_cycle"]) - origin
            resolved = start + int(c["resolve_cycles"])
            done = int(p["kernel_finish_cycle"]) - origin
            cycles = int(c["device_ccu_cycles"])
            intermediate = post_chain and index < len(ccu_profiles) - 1
            if intermediate:
                # No per-group stamp is issued. KVAF reports max(start+1,
                # header_end) and zero CCU cycles for intermediate statuses.
                if (cycles or done != max(start + 1, resolved) or (begin, end) != (4 * index, 4 * index + 4)):
                    raise ValueError("Unexpected intermediate completion stamp or range in Post chain")
                done = int(ccu_profiles[-1][2][0]["kernel_finish_cycle"]) - origin
            # commitDone is the last stamp of each Post lane before its mixed kernel returns.
            last_post_mark = mark(begin, end, 6)
            publish_bound = last_post_mark
            if round_release_ticks is not None:
                # The last Q1 stamps just before ready, or on entry to Post
                # finalization when it still needs to publish the CCU headers.
                # Other lanes can sample their Gather returns after this stamp.
                writer_starts = (raw[begin:end, 1, 3] if gather_stamps is None
                                 else np.asarray(gather_stamps)[begin:end, 0])
                publish_bound = int(releases[index]) - origin
                if post_prefetch:
                    # The publisher can be any Q lane. Q1's gather stamp
                    # covers its own work and need not precede election.
                    writer_starts = pack[begin:end, :, 14]
                if publish_bound < int(writer_starts.max()) - origin:
                    raise ValueError(f"Round release precedes descriptor production for rows [{begin}, {end})")
            # MIX leaders and separate resolver launches serialize their work.
            # Different Post lanes can finalize different groups concurrently.
            # The worker joins still follow graph order in both cases.
            previous_boundary = "resolver_stage1_end_tick" if resolver_lookahead else "get_done_tick"
            if (int(c["reads"]) != reads or int(p["active_requests"]) != reads or start < publish_bound
                    or (nodes and not post_ccu and start < nodes[-1][previous_boundary])
                    or (nodes and done < nodes[-1]["get_done_tick"])
                    or resolved < start
                    or done <= resolved or (not intermediate and done - resolved != cycles)):
                raise ValueError(f"Invalid CCU resolver/consumer evidence for rows [{begin}, {end})")
            node = dict(row_begin=begin, row_end=end, reads=reads, kind="ccu",
                        producer_last_stamp_tick=last_post_mark,
                        get_start_tick=start, resolver_stage1_end_tick=resolved,
                        get_done_tick=done, resolver_stage1_ticks=resolved - start,
                        stage1_end_to_join_stamp_ticks=done - resolved,
                        producer_stamp_to_resolver_start_ticks=start - publish_bound)
            if post_chain:
                node["join_scope"] = "chain"
            if post_aligned or paired:
                offset = sum(aligned_lengths[:index]) if post_aligned else sum(counts[:begin])
                node.update(gathered_reads=gathered, request_begin=offset, request_end=offset + reads)
            if round_release_ticks is not None:
                node["round_release_tick"] = publish_bound
                node["round_release_to_resolver_start_ticks"] = start - publish_bound
            if mix_ccu:
                node["resolver_scope"] = "post_finalize" if post_ccu else "mix_full_leader"
            if post_ccu:
                if int(pack[begin:end, :, 14].max()) > start + origin:
                    raise ValueError("Post finalized before all row descriptors were ready")
                times = pack[begin:end, :, 14] - pack[begin:end, :, 13]
                node["post_descriptor_ticks"] = times.max(axis=1).tolist()
                if post_stripe:
                    node["post_descriptor_q_ticks"] = times.tolist()
                if post_prefetch:
                    votes = commits[begin:end] - origin
                    if int(votes.max()) != start or start != publish_bound:
                        raise ValueError(f"Incorrect latest Fast Post vote for rows [{begin}, {end})")
                    node["post_commit_q_ticks"] = votes.tolist()
                    node["post_ub_packed_q"] = packed[begin:end].tolist()
            if early_resolver_wait:
                node["ready_observation_bound_tick"] = start
                node["core0_entry_cycle"], node["core0_acquired_cycle"] = map(int, waits[index])
            if resolver_lookahead:
                node["resolver_lookahead"] = True
                if worker_lookahead:
                    node["worker_lookahead"] = True
                else:
                    node["consumer_eligible_tick"] = max(resolved, nodes[-1]["get_done_tick"] if nodes else 0)
            if "missions" in c and "reads_per_mission" in c:
                node.update(active_ccu_workers=int(c["missions"]), wave_reads=int(c["reads_per_mission"]))
            if post_ccu:
                loads = (fast_worker_reads(aligned_lengths, index) if post_alignment == 128 else
                         striped_worker_reads(reads, ccu_workers) if post_aligned else
                         post_worker_reads(counts[begin:end], ccu_workers, post_stripe))
                if node.get("active_ccu_workers") != sum(n > 0 for n in loads) or node.get("wave_reads") != 64:
                    scope = "striped waves" if post_stripe else "nonempty rows"
                    raise ValueError(f"Post CCU workers do not match {scope} [{begin}, {end})")
            nodes.append(node)
        if expected_begin != len(counts):
            raise ValueError("CCU graph profile row blocks are incomplete")

    for node in nodes:
        start, end = node["get_start_tick"], node["get_done_tick"]
        intersections = []
        for block in ([] if post_chain else rounds):
            if node["kind"] == "ccu" and block["row_begin"] < node["row_end"]:
                continue
            post_begin, post_end = block["first_post_start_tick"], block["last_post_tick"]
            score_begin, score_end = block["score_start_tick"], block["score_ready_tick"]
            entry = dict(row_begin=block["row_begin"], row_end=block["row_end"],
                         envelope_intersection_ticks=_overlap(start, end, score_begin, post_end),
                         score_envelope_ticks=_overlap(start, end, score_begin, score_end),
                         post_envelope_ticks=_overlap(start, end, post_begin, post_end),
                         last_post_during_get=start <= post_end <= end)
            if node["kind"] == "ccu":
                resolved = node["resolver_stage1_end_tick"]
                entry.update(stage1_with_post_ticks=_overlap(start, resolved, post_begin, post_end),
                             stage1_end_to_join_with_post_ticks=_overlap(resolved, end, post_begin, post_end))
                if resolver_lookahead and not worker_lookahead:
                    entry["eligible_to_join_with_post_ticks"] = _overlap(
                        node["consumer_eligible_tick"], end, post_begin, post_end)
            else:
                entry.update(submit_with_post_ticks=sum(_overlap(a, b, post_begin, post_end) for a, b in observed_submit),
                             cq_poll_with_post_ticks=sum(_overlap(a, b, post_begin, post_end) for a, b in observed_cq))
            intersections.append(entry)
        node["producer_overlap"] = intersections
    last_post = max(block["last_post_tick"] for block in rounds)
    last_get = max(node["get_done_tick"] for node in nodes)
    report = dict(producer_stages=stages,
                stage_meaning=dict(score_envelope_ticks="earliest active ScoreRange start to latest ScoreRange end for the row, shared by Qs",
                                   ready_to_post_ticks="observed score-ready stamp to this Post lane starting selection, including scheduling",
                                   topk_ticks="selection start through selected-ID write and wait",
                                   lidu_ticks="TopK done through miss packing, slot resolution, validation and result writes",
                                   plan_install_ticks="LIDU done through the Q-lane validation join, plan/descriptor path and assigned map installation, before the Posted join",
                                   score_range_ticks="elapsed ScoreRange on the scoring AIV, includes waiting for its paired cube",
                                   export_ticks="Q=1 follower reservation, descriptor writes and publication",
                                   row_round="earliest start to latest finish across participating Q lanes; overlapping stages and wait time are included"),
                graph_event_us=graph_us, clock="AscendC GetSystemCycle", origin_cycle=origin,
                first_get_tick=min(node["get_start_tick"] for node in nodes),
                last_post_tick=last_post, all_get_done_bound_tick=last_get,
                get_done_minus_last_post_ticks=last_get - last_post,
                unit="ticks relative to first LI score start", rounds=rounds, get_nodes=nodes,
                producer_envelope="first score start through last Post plan/map-write stamp per round",
                ccu_bound=("All header stamps share one final chain join bound. Per-group completions are unavailable."
                           if paired else "Five header stamps share one final chain join bound. Per-group completions are unavailable."
                           if post_chain else "Post finalization start to the AIV stamp after the CCU workers rejoin"
                           if post_ccu else "MIX leader's ready observation to the AIV stamp after the CCU workers rejoin"
                           if mix_ccu else "resolver stage 1 start to the AIV stamp after all CCU workers and resolver stage 2 rejoin"),
                aiv_bound="first observed submit phase start to first Post observation of every Fetch receipt",
                overlap_bound="intersection of enclosing intervals, including idle time, gives an upper bound on concurrent work",
                measurement="one independently profiled replay, excluded from clean graph samples")
    if post_prefetch:
        report["stage_meaning"].update(
            export_ticks="Q1 local interval only, independent of the final publishing lane",
            post_commit_q_ticks="FastCommit entry per row and Q, relative to the first score start",
            post_ub_packed_q="EmitPacked used this Q's UB address pairs (1), or fallback emission (0)",
            lidu_ticks="TopK done through miss packing, address preparation and validation, excluding slot emission",
            plan_install_ticks="Slot emission, descriptors, validation join and assigned map installation before Posted")
    if paired:
        report["stage_meaning"].update(
            get_start_tick="Latest FastCommit entry across sixteen Q lanes, before final header publication",
            resolver_stage1_end_tick="Post stamp after header preparation, before FastRelease opens the final gate",
            get_done_tick="Chain-wide join observation shared by all groups, not per-group completion",
            worker_finish_bound_ticks="Per physical worker, post-mission stamp after the final group only")
    if score_shards is not None:
        report["device_events"] = _device_events(raw, origin, stages, score_shards, gather_stamps,
                                                 fetch, post_ccu, post_stripe)
    return report


def print_diagnostic(arm, report):
    print(f"STAGE arm={arm} independent_profile_replay=1 graph_event_us={report['graph_event_us']:.2f} "
          f"clock=GetSystemCycle units=ticks first_get_bound={report['first_get_tick']} last_post={report['last_post_tick']} "
          f"all_get_done_bound={report['all_get_done_bound_tick']} "
          f"get_done_minus_last_post={report['get_done_minus_last_post_ticks']}", flush=True)
    for node in report["get_nodes"]:
        chunk = f"{node['row_begin'] + 1}-{node['row_end']}"
        if node["kind"] == "ccu":
            phases = (f"producer_last_stamp={node['producer_last_stamp_tick']} "
                      f"resolver_start={node['get_start_tick']} stage1_end={node['resolver_stage1_end_tick']} "
                      f"post_join_stamp={node['get_done_tick']}")
            if "resolver_scope" in node:
                phases += f" resolver_scope={node['resolver_scope']}"
            if "round_release_tick" in node:
                phases += (f" round_ready_store_lower_bound={node['round_release_tick']} "
                           f"release_stamp_to_resolver={node['round_release_to_resolver_start_ticks']}")
        else:
            phases = (f"first_submit_phase={node['get_start_tick']} "
                      f"last_observed_cq_poll_end={node['last_observed_cq_poll_end_tick']} "
                      f"all_receipts_seen={node['get_done_tick']} "
                      f"fetch_trace_capacity_reached={int(any(w['trace_capacity_reached'] for w in node['workers']))}")
        overlaps = node["producer_overlap"]
        max_post = max((span["post_envelope_ticks"] for span in overlaps), default=0)
        print(f"STAGE arm={arm} get_rows={chunk} reads={node['reads']} {phases} "
              f"overlap_rounds_checked={len(overlaps)} max_round_post_overlap_bound={max_post}", flush=True)
        for span in node["producer_overlap"]:
            other = f"{span['row_begin'] + 1}-{span['row_end']}"
            if node["kind"] == "ccu":
                by_phase = (f"stage1_with_post_bound={span['stage1_with_post_ticks']} "
                            f"stage1_end_to_join_with_post_bound={span['stage1_end_to_join_with_post_ticks']}")
            else:
                by_phase = (f"observed_submit_with_post_bound={span['submit_with_post_ticks']} "
                            f"observed_cq_poll_with_post_bound={span['cq_poll_with_post_ticks']}")
            print(f"STAGE arm={arm} get_rows={chunk} producer_rows={other} "
                  f"score_overlap_bound={span['score_envelope_ticks']} post_overlap_bound={span['post_envelope_ticks']} "
                  f"{by_phase} last_post_during_get={int(span['last_post_during_get'])}", flush=True)
