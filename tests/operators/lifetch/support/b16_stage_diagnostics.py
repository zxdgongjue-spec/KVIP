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


def diagnostic_report(trace, counts, batch_per_round, graph_us, *, ccu_profiles=(), fetch=None):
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
        for begin, end, profiles in ccu_profiles:
            if begin != expected_begin or not begin < end <= len(counts) or len(profiles) != 1:
                raise ValueError("CCU graph profile does not cover its requested row block")
            expected_begin = end
            p = profiles[0]
            c = p["ccu"]
            reads = sum(counts[begin:end])
            start = int(p["kernel_start_cycle"]) - origin
            resolved = start + int(c["resolve_cycles"])
            done = int(p["kernel_finish_cycle"]) - origin
            # commitDone is the last stamp of each Post lane before its mixed kernel returns.
            last_post_mark = mark(begin, end, 6)
            if (int(c["reads"]) != reads or int(p["active_requests"]) != reads or start < last_post_mark
                    or (nodes and start < nodes[-1]["get_done_tick"]) or resolved < start
                    or done <= resolved or done - resolved != int(c["device_ccu_cycles"])):
                raise ValueError(f"Invalid CCU resolver/consumer evidence for rows [{begin}, {end})")
            nodes.append(dict(row_begin=begin, row_end=end, reads=reads, kind="ccu",
                              producer_last_stamp_tick=last_post_mark,
                              get_start_tick=start, resolver_stage1_end_tick=resolved,
                              get_done_tick=done, resolver_stage1_ticks=resolved - start,
                              stage1_end_to_join_stamp_ticks=done - resolved,
                              producer_stamp_to_resolver_start_ticks=start - last_post_mark))
        if expected_begin != len(counts):
            raise ValueError("CCU graph profile row blocks are incomplete")

    for node in nodes:
        start, end = node["get_start_tick"], node["get_done_tick"]
        intersections = []
        for block in rounds:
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
            else:
                entry.update(submit_with_post_ticks=sum(_overlap(a, b, post_begin, post_end) for a, b in observed_submit),
                             cq_poll_with_post_ticks=sum(_overlap(a, b, post_begin, post_end) for a, b in observed_cq))
            intersections.append(entry)
        node["producer_overlap"] = intersections
    last_post = max(block["last_post_tick"] for block in rounds)
    last_get = max(node["get_done_tick"] for node in nodes)
    return dict(graph_event_us=graph_us, clock="AscendC GetSystemCycle", origin_cycle=origin,
                first_get_tick=min(node["get_start_tick"] for node in nodes),
                last_post_tick=last_post, all_get_done_bound_tick=last_get,
                get_done_minus_last_post_ticks=last_get - last_post,
                unit="ticks relative to first LI score start", rounds=rounds, get_nodes=nodes,
                producer_envelope="first score start through last Post plan/map-write stamp per round",
                ccu_bound="resolver stage 1 start to the AIV stamp after all CCU workers and resolver stage 2 rejoin",
                aiv_bound="first observed submit phase start to first Post observation of every Fetch receipt",
                overlap_bound="intersection of enclosing intervals, including idle time, gives an upper bound on concurrent work",
                measurement="one independently profiled replay, excluded from clean graph samples")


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
