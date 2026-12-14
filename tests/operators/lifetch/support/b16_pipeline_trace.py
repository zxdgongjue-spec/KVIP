# SPDX-License-Identifier: Apache-2.0
"""Chrome/Perfetto event export for the paired LIFetch V2 profiles."""
from math import isfinite
from pathlib import Path
from statistics import median

from reporting import atomic_json


TICKS_PER_DISPLAY_US = 1000


def select_sample(record):
    """Return the one-based replay number and a real sample, never a composite."""
    samples = record["diagnostic_samples"]
    times = [s["graph_event_us"] for s in samples]
    if not times or any(not isfinite(t) or t <= 0 for t in times):
        raise ValueError("Expected positive profile graph timings")
    middle = median(times)
    index = min(range(len(samples)), key=lambda i: abs(times[i] - middle))
    return index + 1, samples[index]


def _lanes(report):
    """Separate device intervals, phase envelopes and observation bounds."""
    rounds = report["rounds"]
    stages = report["producer_stages"]["rounds"]
    if not rounds or len(rounds) != len(stages):
        raise ValueError("Missing producer rounds")
    for i, (block, stage) in enumerate(zip(rounds, stages), 1):
        rows = {k: block[k] for k in ("row_begin", "row_end")}
        if any(stage[k] != v for k, v in rows.items()):
            raise ValueError("Profile round and phase rows differ")
        fields = dict(round=i, reads=block["reads"], **rows)
        yield ("Compare", "Score", f"R{i} Score", block["score_start_tick"], block["score_ready_tick"],
               "envelope", fields)
        for label, elapsed, finish in (("TopK", "topk_ticks", "last_topk_tick"),
                                       ("LIDU", "lidu_ticks", "last_lidu_tick"),
                                       ("Plan + map", "plan_install_ticks", "last_post_tick")):
            end = block[finish]
            yield "Compare", label, f"R{i} {label}", end - stage[elapsed], end, "envelope", fields

    nodes = report["get_nodes"]
    join = report["all_get_done_bound_tick"]
    if not nodes or any(n["get_done_tick"] != join for n in nodes):
        raise ValueError("Expected a single final completion observation")
    if nodes[0]["kind"] == "aiv_fused":
        node = nodes[0]
        if len(nodes) != 1:
            raise ValueError("Unexpected AIV Fetch node count")
        truncated = any(w["trace_capacity_reached"] for w in node["workers"])
        yield ("Compare", "Fetch bound", "First submit to receipt observation", node["get_start_tick"], join,
               "bound", dict(reads=node["reads"], trace_capacity_reached=truncated))
        cq = node["last_observed_cq_poll_end_tick"]
        yield "Compare", "Fetch bound", "Last recorded CQ poll", cq, cq, "marker", {}
    else:
        first = None
        for i, node in enumerate(nodes, 1):
            if node["kind"] != "ccu" or node.get("join_scope") != "chain":
                raise ValueError("Expected chained CCU nodes")
            start, stamp = node["get_start_tick"], node["resolver_stage1_end_tick"]
            if node["reads"] and first is None:
                first = stamp
            fields = {k: node[k] for k in ("row_begin", "row_end", "reads", "gathered_reads", "request_begin",
                                           "request_end", "active_ccu_workers", "physical_worker_reads",
                                           "worker_reads", "sequence") if k in node}
            fields.update(group=i, observer="Last FastCommit entry to FastStamp, before final gate release")
            yield "Compare", "Publish", f"G{i} · {node['reads']} GET", start, stamp, "envelope", fields
            yield "Compare", "Publish", f"G{i} FastStamp", stamp, stamp, "marker", fields
            for r, votes in enumerate(node["post_commit_q_ticks"]):
                row = node["row_begin"] + r
                for q, tick in enumerate(votes):
                    packed = node["post_ub_packed_q"][r][q]
                    yield ("Post", f"Descriptor {row % 4} Q{q}", f"G{i} FastCommit entry", tick, tick,
                           "marker", dict(row=row, q=q, group=i, ub_packed=packed))
        if first is not None:
            yield ("Compare", "CCU bound", "First nonempty FastStamp to shared join", first, join, "bound",
                   dict(reads=sum(n["reads"] for n in nodes), includes_waits=True))
        bounds = report["worker_finish_bound_ticks"]
        if len(bounds) != 7:
            raise ValueError("Expected seven CCU completion bounds")
        for worker, tick in enumerate(bounds):
            if not 0 <= tick <= join:
                raise ValueError("Worker completion bound outside the chain")
            yield ("CCU", f"Worker {worker}", f"W{worker} completion upper bound", tick, tick, "bound",
                   dict(worker=worker, observer="AIV stamp after this worker's entire mission, before join"))
    yield "Compare", "Completion", "Final completion observation", join, join, "bound", {}
    last = report["last_post_tick"]
    if last < join:
        yield "Compare", "Completion", "Last Post to final observation", last, join, "bound", {}

    yield from _device_lanes(report)


def _device_lanes(report):
    for event in report["device_events"]:
        stage = event["stage"]
        if "aiv" in event:
            group, lane = "Score", f"AIV {event['aiv']:02d}"
        elif "worker" in event:
            group, lane = "Fetch", f"Worker {event['worker']}"
        else:
            # A given Post group owns every fourth row across the two-row
            # score rounds. Gather and descriptor generation can overlap.
            name = {"post_descriptor": "Descriptor", "gather": "Gather"}.get(stage, "Post")
            group, lane = "Post", f"{name} {event['row'] % 4} Q{event['q']}"
        fields = {k: v for k, v in event.items() if k not in ("stage", "start_tick", "end_tick")}
        yield group, lane, stage, event["start_tick"], event["end_tick"], "device", fields


def write_trace(folder, records):
    """Align independent first scores. Use graph_event_us only for replay selection."""
    selected = [(case, key, *select_sample(record))
                for case, arms in records.items() for key, record in arms.items()]
    if not selected or any(s["clock"] != "AscendC GetSystemCycle" for _, _, _, s in selected):
        raise ValueError("Expected AscendC GetSystemCycle profiles")
    processes, samples = {}, []
    offset = 0
    for case, key, replay, sample in selected:
        samples.append(dict(case=case, arm=key, replay=replay, graph_event_us=sample["graph_event_us"],
                            origin_cycle=sample["origin_cycle"]))
        label = f"{key} · replay {replay}"
        for group, lane, name, start, end, category, fields in _lanes(sample):
            if type(start) is not int or type(end) is not int or end < start:
                raise ValueError(f"Invalid profile interval for {case}/{key}/{name}")
            offset = max(offset, -start)
            if group == "Compare":
                process, lane = (case, "Compare"), f"{label} · {lane}"
            else:
                process = (case, f"{label} · {group}")
            tracks = processes.setdefault(process, {})
            args = dict(start_tick=start, end_tick=end, ticks=end-start, replay=replay, arm=key, **fields)
            tracks.setdefault(lane, []).append((name, category, args))

    return _save_tracks(folder, processes, samples, offset)


def _check_hybrid_bounds(report, workers, join):
    aiv = report["aiv_completion_bound_tick"]
    if (len(workers) != 7 or type(join) is not int or any(
            type(t) is not int or not 0 < t <= join for t in (*workers, aiv))):
        raise ValueError("Missing or out-of-order hybrid completion bounds")


def attach_hybrid_bounds(report, workers, tail):
    """Read only the last lease's post-join stamp. HybridPack has no resolver clock."""
    if (len(tail) != 1 or not report["ccu_reads"]
            or tail[0]["ccu"]["reads"] != report["ccu_reads"][-1]):
        raise ValueError("Hybrid profile does not match the final CCU lease")
    join = tail[0]["kernel_finish_cycle"] - report["origin_cycle"]
    _check_hybrid_bounds(report, workers, join)
    report.update(worker_finish_bound_ticks=workers, ccu_join_bound_tick=join,
                  scope="Untimed profiled replay. AIV stamps follow each worker mission and the shared "
                        "MIX + CCU join. These are completion bounds. ccu_pack measures publication only.")


def _hybrid_lanes(report):
    yield from _device_lanes(report)
    if "worker_finish_bound_ticks" not in report and "ccu_join_bound_tick" not in report:
        return
    workers = report["worker_finish_bound_ticks"]
    join = report["ccu_join_bound_tick"]
    _check_hybrid_bounds(report, workers, join)
    for i, tick in enumerate(workers):
        yield ("Fetch", f"CCU W{i}", f"CCU W{i} completion upper bound", tick, tick, "bound",
               dict(worker=i, observer="AIV stamp after the complete worker mission, before done event"))
    aiv = report["aiv_completion_bound_tick"]
    yield ("Fetch", "Completion", "AIV Fetch receipt upper bound", aiv, aiv, "bound",
           dict(observer="First Post observation of all four Fetch receipts"))
    yield ("Fetch", "Completion", "MIX + CCU join upper bound", join, join, "bound",
           dict(observer="AIV stamp on the capture root after MIX and all worker joins"))


def write_hybrid_trace(folder, profiles):
    """Place the two independent confirmation replays on the same relative scale."""
    processes, samples, offset = {}, [], 0
    for case, key, report in profiles:
        samples.append(dict(case=case, arm=key, origin_cycle=report["origin_cycle"],
                            aiv_reads=report["aiv_reads"], ccu_reads=report["ccu_reads"]))
        if "ccu_join_bound_tick" in report:
            for field in ("aiv_completion_bound_tick", "worker_finish_bound_ticks", "ccu_join_bound_tick"):
                samples[-1][field] = report[field]
        for group, lane, name, start, end, category, fields in _hybrid_lanes(report):
            offset = max(offset, -start)
            if group == "Fetch":
                process, lane = (case, "Compare"), f"{key} · {lane}"
            else:
                process = (case, f"{key} · {group}")
            args = dict(start_tick=start, end_tick=end, ticks=end-start, arm=key, **fields)
            tracks = processes.setdefault(process, {})
            tracks.setdefault(lane, []).append((name, category, args))
    return _save_tracks(folder, processes, samples, offset, hybrid=True)


def _save_tracks(folder, processes, samples, offset, *, hybrid=False):
    events = []
    tid = 0
    # List comparisons first, then independently collapsible device groups.
    ordered = sorted(processes, key=lambda p: p[1] != "Compare")
    for pid, process in enumerate(ordered, 1):
        events.append(dict(ph="M", pid=pid, tid=0, name="process_name", args=dict(name=" · ".join(process))))
        events.append(dict(ph="M", pid=pid, tid=0, name="process_sort_index", args=dict(sort_index=pid)))
        for label, items in processes[process].items():
            # Adjacent rounds may be active together. Partial overlaps on
            # one thread would be truncated by a stack-based trace reader.
            lanes = {}
            for name, category, args in sorted(items, key=lambda item: item[2]["start_tick"]):
                start, ticks = args["start_tick"], args["ticks"]
                track = next((t for t, end in lanes.items() if end <= start or not ticks), None)
                if track is None:
                    tid += 1
                    track = tid
                    title = f"{label} [{len(lanes)+1}]" if lanes else label
                    events.append(dict(ph="M", pid=pid, tid=tid, name="thread_name", args=dict(name=title)))
                    events.append(dict(ph="M", pid=pid, tid=tid, name="thread_sort_index", args=dict(sort_index=tid)))
                event = dict(pid=pid, tid=track, name=name, cat=category,
                             ts=(start + offset) / TICKS_PER_DISPLAY_US, args=args)
                if ticks:
                    event.update(ph="X", dur=ticks / TICKS_PER_DISPLAY_US)
                else:
                    event.update(ph="i", s="t")
                lanes[track] = max(args["end_tick"], lanes.get(track, start))
                events.append(event)
    metadata = dict(samples=samples, ticks_per_display_us=TICKS_PER_DISPLAY_US, first_score_display_tick=offset,
                    selection="Nearest to median of independent graph_event_us profiles; replay is one-based",
                    origin="Each arm starts at its own first score. Display scale is uncalibrated.",
                    bounds="CCU FastStamp precedes gate release. No per-group GET timestamps. "
                           "Worker markers and join bound the whole chain. AIV Fetch phases are device observations.")
    if hybrid:
        metadata.update(selection="Separate untimed replay of each confirmation arm",
                        bounds="ccu_pack includes packing and release, not CCU DMA. CQ polling is AIV-only.")
        if any("ccu_join_bound_tick" in s for s in samples):
            metadata["bounds"] += (" Worker and join stamps are completion upper bounds on the profiled "
                                   "graph. Marker intervals cannot establish payload DMA overlap.")
    path = Path(folder) / "trace.json"
    atomic_json(path, dict(traceEvents=events, displayTimeUnit="ns", metadata=metadata))
    return path
