# SPDX-License-Identifier: Apache-2.0
"""Export one measured replay per arm to the Chrome Trace Event format."""
import argparse
import json
from pathlib import Path


def export_trace(records, replay, ticks_per_us):
    """Compare separate replays relative to first score. Retain the original tick units in args."""
    if ticks_per_us <= 0 or replay < 1:
        raise ValueError("Use a positive counter frequency and a one-based replay number")
    samples = [(r["audit_key"], r["diagnostic_samples"][replay-1]) for r in records]
    offset = max([0] + [-e["start_tick"] for _, sample in samples for e in sample.get("device_events", [])])
    events = []
    for pid, (key, report) in enumerate(samples, 1):
        tracks = {}
        if report["clock"] != "AscendC GetSystemCycle":
            raise ValueError("Cannot align different device clocks")
        events.append(dict(ph="M", name="process_name", pid=pid, tid=0,
                           args=dict(name=f"{key}  /  replay {replay}  /  {ticks_per_us} ticks per display µs")))

        def span(track, name, start, end, category, **fields):
            if end < start:
                raise ValueError(f"{key}: invalid {name} timestamps")
            if track not in tracks:
                tid = tracks[track] = len(tracks) + 1
                events.append(dict(ph="M", name="thread_name", pid=pid, tid=tid, args=dict(name=track)))
            item = dict(ph="X", pid=pid, tid=tracks[track], name=name, cat=category,
                        ts=(start + offset) / ticks_per_us, dur=(end - start) / ticks_per_us,
                        args=dict(start_tick=start, end_tick=end, ticks=end-start, **fields))
            if start == end:
                item.update(ph="i", s="t")
                del item["dur"]
            events.append(item)

        if len(report["rounds"]) != len(report["producer_stages"]["rounds"]):
            raise ValueError("Missing stage envelopes")
        for i, (g, stage) in enumerate(zip(report["rounds"], report["producer_stages"]["rounds"]), 1):
            if (stage["row_begin"], stage["row_end"]) != (g["row_begin"], g["row_end"]):
                raise ValueError("Stage envelope references a different round")
            span("Score", f"R{i} Score", g["score_start_tick"], g["score_ready_tick"], "envelope")
            # Each recorded duration is max(end) - min(start) for that phase.
            # Adjacent phase envelopes may overlap across the sixteen Q lanes.
            for name, elapsed, finish in (("TopK", "topk_ticks", "last_topk_tick"),
                                           ("LIDU", "lidu_ticks", "last_lidu_tick"),
                                           ("Plan + map", "plan_install_ticks", "last_post_tick")):
                span(name, f"R{i} {name}", g[finish]-stage[elapsed], g[finish], "envelope")
        for i, node in enumerate(report["get_nodes"], 1):
            start, end = node["get_start_tick"], node["get_done_tick"]
            if node["kind"] == "aiv_fused":
                span("AIV GET", "First submit → receipts", start, end, "bound", reads=node["reads"])
                cq = node["last_observed_cq_poll_end_tick"]
                span("AIV CQ", "Last observed CQ", cq, cq, "marker")
                continue
            header = node["resolver_stage1_end_tick"]
            details = {}
            if "gathered_reads" in node:
                details = {name: node[name] for name in ("gathered_reads", "reads", "request_begin", "request_end")}
            span("Header", f"G{i} finalize", start, header, "envelope", **details)
            if node.get("join_scope") == "chain":
                if i == 1:
                    span("CCU chain", "First header → shared join", header, end, "bound")
            else:
                span(f"CCU G{i}", f"G{i} header → join", header, end, "bound", reads=node["reads"])
        for lane, stamp in enumerate(report.get("worker_finish_bound_ticks", [])):
            span(f"CCU worker {lane}", f"W{lane} completion upper bound", stamp, stamp,
                 "marker", worker=lane, observer="AIV stamp on mission stream before join")
        for e in report.get("device_events", []):
            name = e["stage"]
            if "aiv" in e:
                track = f"Score AIV {e['aiv']:02d}"
            elif "worker" in e:
                track = f"Fetch {e['worker']}"
            else:
                group = "Post" if name in ("topk", "lidu", "plan_install") else name
                track = f"{group} {e['row'] % 4} Q{e['q']}"
            fields = {k: v for k, v in e.items() if k not in ("stage", "start_tick", "end_tick")}
            span(track, name, e["start_tick"], e["end_tick"], "device", **fields)
    return dict(traceEvents=events, displayTimeUnit="ns",
                metadata=dict(ticks_per_display_us=ticks_per_us, first_score_display_tick=offset,
                              origin="Independent replays aligned to first score. Display scale is not a calibration.",
                              bounds="Header to join includes waits. Worker markers are completion upper bounds, including AIV scheduling."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--ticks-per-us", type=int, default=1000, help="Display scale, KVAF default 1000 MHz")
    args = parser.parse_args()
    trace = export_trace([json.loads(p.read_text()) for p in args.records], args.replay, args.ticks_per_us)
    args.out.write_text(json.dumps(trace, ensure_ascii=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
