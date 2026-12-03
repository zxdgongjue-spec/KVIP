# SPDX-License-Identifier: Apache-2.0
"""Export one checked BS32 V2 diagnostic replay per MR55 revision to Perfetto."""

import argparse
import csv
import json
import math
from pathlib import Path
import re
from statistics import median


REVISIONS = {
    "before": "fcfd921f38b0dda2c8a59cf6b2e0ce06bed2f917",
    "after": "4cf47e95d8df6d9e62a4fc96c8e50fe4fe6a2618",
}
GEOMETRY = dict(batch=32, history=131072, resident=16384, miss_percent=10,
                batch_per_round=4, post_aiv_count=16, operator="lifetchv2")
DIAGNOSTIC_MARKER = "LIFETCH_MR55_V2_DIAGNOSTIC"
V2_KERNEL = re.compile(r"lifetch_v2(?:_(?:mix_ai[cv]|ai[cv]|[0-9]+))*", re.IGNORECASE)
QUERY_PHASES = ("Score ready to Post start", "TopK and ID writeback", "LIDU / Resolve",
                "WQE preparation and publication", "Post to CQ completion", "Status commit")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                       encoding="utf-8")
    pending.replace(path)


def native_exports(directory):
    timelines = sorted((directory / "msprof").rglob("msprof_*.json"))
    op_summaries = sorted((directory / "msprof").rglob("op_summary_*.csv"))
    phases = set()
    for path in timelines:
        data = read_json(path)
        events = data["traceEvents"] if isinstance(data, dict) else data
        for event in events:
            name = str(event.get("name", "")).strip()
            if name == DIAGNOSTIC_MARKER and event.get("ph") != "M":
                phases.add("marker")
            if event.get("ph") == "X" and V2_KERNEL.fullmatch(name):
                phases.add("kernel")
    if phases != {"marker", "kernel"}:
        raise ValueError(f"{directory}: msprof exports lack the V2 kernel or diagnostic MSTX marker")
    for path in op_summaries:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            reader.fieldnames = [re.sub("[^a-z]", "", name.lower()) for name in reader.fieldnames or ()]
            if any(V2_KERNEL.fullmatch((row.get("opname") or "").strip()) for row in reader):
                return dict(timelines=list(map(str, timelines)), op_summary=list(map(str, op_summaries)))
    raise ValueError(f"{directory}: msprof op_summary has no lifetch_v2 device task")


def counter_vector(value, size, label):
    if not isinstance(value, list) or len(value) != size or any(type(x) is not int or x < 0 for x in value):
        raise ValueError(f"Invalid {label}, expected {size} nonnegative integers")
    return value


class BusinessTrace:
    def __init__(self, arm, pid, ticks_per_us):
        self.pid = pid
        self.ticks_per_us = ticks_per_us
        self.events = [dict(ph="M", name="process_name", pid=pid, tid=0, args=dict(name=arm))]
        self.tracks = {}

    def span(self, track, name, start, stop, **args):
        if start < 0 or stop < start:
            raise ValueError(f"Invalid {name} span on {track}: {start} -> {stop}")
        if track not in self.tracks:
            tid = self.tracks[track] = len(self.tracks) + 1
            self.events.append(dict(ph="M", name="thread_name", pid=self.pid, tid=tid, args=dict(name=track)))
        event = dict(name=name, ph="X", cat="V2 business", pid=self.pid, tid=self.tracks[track],
                     ts=start / self.ticks_per_us, dur=(stop - start) / self.ticks_per_us,
                     args=dict(begin_tick=start, end_tick=stop, **args))
        if start == stop:
            del event["dur"]
            event.update(ph="i", s="t")
        self.events.append(event)


def read_arm(root, arm, pid, ticks_per_us):
    directory = root / arm
    if (directory / "revision.txt").read_text().strip() != REVISIONS[arm]:
        raise ValueError(f"{arm}: unexpected checkout SHA")
    fixture = read_json(directory / "fixture.json")
    if not re.fullmatch(r"[0-9a-f]{64}", fixture.get("input_sha256", "")):
        raise ValueError(f"{arm}: missing or invalid input SHA-256")
    profile = native_exports(directory)
    case = directory / "miss10/case-b32"
    report = read_json(case / "report.json")
    if (any(report.get(key) != value for key, value in GEOMETRY.items())
            or report.get("execution") != "COMPLETED" or report.get("correctness") != "PASS"
            or report.get("input") != "synthetic"):
        raise ValueError(f"{arm}: expected a complete checked BS32 V2 fixed fixture")
    timing = report["timing"]
    checked = {}
    for key in ("prototype_with_update", "native_chain"):
        value = timing[key]["p50_us"]
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{arm}: invalid profiled NPU Event p50 for {key}")
        checked[key] = value
    detail = read_json(case / "v2_timeline.json")
    batch = GEOMETRY["batch"]
    raw, producers, rounds, rows = (detail[key] for key in ("raw", "score_producers", "rounds", "rows"))
    batch_per_round = GEOMETRY["batch_per_round"]
    groups = GEOMETRY["post_aiv_count"] // 4
    if (detail.get("unit") != "ticks" or len(raw) != batch or len(rows) != batch
            or len(rounds) != batch // batch_per_round
            or any(len(queries) != 4 for queries in raw)):
        raise ValueError(f"{arm}: incomplete diagnostic round or request/Q records")
    for q, fields in enumerate(q for row in raw for q in row):
        counter_vector(fields, 16, f"{arm} query record {q}")
        ready, start, topk, lidu, post, cq, commit, score_start, score_end = fields[:9]
        if not 0 < score_start <= score_end == ready <= start <= topk <= lidu <= post <= cq <= commit:
            raise ValueError(f"{arm}: invalid phase order for query record {q}")
        if fields[13] and not lidu <= fields[13] <= post:
            raise ValueError(f"{arm}: first WQE falls outside the post scope")
    origin = min(q[7] for row in raw for q in row)
    last_commit = max(q[6] for row in raw for q in row) - origin
    if last_commit <= 0 or last_commit != detail["last_commit"]:
        raise ValueError(f"{arm}: invalid commit envelope")

    trace = BusinessTrace(arm, pid, ticks_per_us)
    trace.span("Invocation", "Score start to last status commit", 0, last_commit)
    for i, span in enumerate(rounds, 1):
        trace.span("Score rounds", f"Round {i} Score envelope", span["start_at"], span["ready_at"], round=i)
    lanes = {}
    for shard in producers:
        request, lane = shard["request"], shard["aiv"]
        if not (type(request) is int and 1 <= request <= batch and type(lane) is int
                and 0 <= lane < 2 * detail["score_aics"]):
            raise ValueError(f"{arm}: invalid score producer identity {shard}")
        if lane in lanes.setdefault(request, set()):
            raise ValueError(f"{arm}: duplicate score producer for request {request}, AIV {lane}")
        lanes[request].add(lane)
        if shard["published_at"] > last_commit:
            raise ValueError(f"{arm}: score producer ends after final commit")
        trace.span(f"Score AIV {lane:02d}", "Score shard to publication", shard["start_at"],
                   shard["published_at"], request=request, aiv=lane, paired_aic_inferred=lane // 2)
    if len(lanes) != batch:
        raise ValueError(f"{arm}: score producer tracks are missing for some requests")

    phase_medians = {name: [] for name in QUERY_PHASES}
    queue_dispatch = {"queue": [], "dispatch": []}
    previous_post = [0] * groups
    first_wqes = []
    for request, (q_timings, row) in enumerate(zip(raw, rows), 1):
        round_index, local = divmod(request - 1, batch_per_round)
        post_group = local % groups
        ready = max(q[0] for q in q_timings) - origin
        start = min(q[1] for q in q_timings) - origin
        available = max(ready, previous_post[post_group])
        expected = dict(request=request, round=round_index + 1, service=post_group + 1, ready_at=ready,
                        start_at=start, queue=available - ready, dispatch=start - available,
                        published_at=max(q[4] for q in q_timings) - origin)
        if start < available or any(row.get(key) != value for key, value in expected.items()):
            raise ValueError(f"{arm}: request {request} queue/dispatch disagrees with raw timestamps")
        previous_post[post_group] = row["published_at"]
        # Requests may queue concurrently at one group. Keep each request on
        # its own track so that overlapping waits do not hide one another.
        track = f"Post group {post_group + 1:02d} / Request {request:02d}"
        for key, begin, end in (("queue", ready, available), ("dispatch", available, start)):
            queue_dispatch[key].append(row[key] / ticks_per_us)
            if row[key]:
                trace.span(track, key.capitalize(), begin, end, request=request, post_group=post_group + 1)
        for query, fields in enumerate(q_timings):
            track = f"Request {request:02d} / Q{query}"
            for phase, start, finish in zip(QUERY_PHASES, fields[:6], fields[1:7]):
                phase_medians[phase].append((finish - start) / ticks_per_us)
                trace.span(track, phase, start - origin, finish - origin, request=request, query=query,
                           round=round_index + 1, post_group=post_group + 1)
            if fields[13]:
                first_wqes.append(fields[13] - origin)
                trace.span(track, "First WQE / doorbell publication", fields[13] - origin,
                           fields[13] - origin, request=request, query=query)
    summary = dict(arm=arm, revision=REVISIONS[arm], **checked,
                   v2_get_per_request=counter_vector(report["v2_misses"], batch, f"{arm} V2 Get"),
                   serial_get_per_request=counter_vector(report["serial_misses"], batch, f"{arm} serial Get"),
                   diagnostic_span_us=last_commit / ticks_per_us,
                   query_phase_median_us={name: median(values) for name, values in phase_medians.items()},
                   request_wait_median_us={name: median(values) for name, values in queue_dispatch.items()},
                   last_post_to_last_cq_us=(max(q[5] for row in raw for q in row)
                                           - max(q[4] for row in raw for q in row)) / ticks_per_us,
                   first_wqe_observed_us=min(first_wqes) / ticks_per_us if first_wqes else None,
                   score_producer_spans=len(producers), business_trace=str(directory / "lifetch_business_trace.json"),
                   raw_diagnostic=str(case / "v2_timeline.json"), **profile)
    return fixture, trace.events, summary


def export(root, ticks_per_us):
    if not math.isfinite(ticks_per_us) or ticks_per_us <= 0:
        raise ValueError("--ticks-per-us must be finite and positive")
    collected = [read_arm(root, arm, pid, ticks_per_us) for pid, arm in enumerate(REVISIONS, 1)]
    fixture, _, before = collected[0]
    other_fixture, _, after = collected[1]
    if fixture != other_fixture:
        raise ValueError("Before/after fixture manifests differ")
    summary = dict(fixture=fixture, ticks_per_us=ticks_per_us,
                   timing_protocol="NPU Event samples under external msprof; diagnostic spans are from a separate replay",
                   business_clock="GetSystemCycle, relative to first observed score start in each replay",
                   aic_scope="paired AIC is inferred from AIV placement; no direct AIC/MMAD spans",
                   cq_scope="post-to-completion envelope; not an isolated CQ polling instruction range",
                   topk_detail="separate diagnostic replay; retained in each raw v2_timeline.json",
                   arms=[before, after],
                   v2_get_delta_per_request=[new - old for old, new in
                                             zip(before["v2_get_per_request"], after["v2_get_per_request"])])
    combined = []
    for _, events, row in collected:
        write_json(Path(row["business_trace"]), dict(traceEvents=events))
        combined.extend(events)
    write_json(root / "lifetch_business_comparison.json", dict(traceEvents=combined))
    write_json(root / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--ticks-per-us", type=float, required=True)
    args = parser.parse_args()
    try:
        summary = export(args.root.resolve(), args.ticks_per_us)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"MR55 comparison rejected: {error}\n")
    for row in summary["arms"]:
        print(f'{row["arm"]}: diagnostic={row["diagnostic_span_us"]:.3f} us; '
              f'profiled NPU Event p50={row["prototype_with_update"]:.3f} us; '
              f'V2 Get={sum(row["v2_get_per_request"])}')
        print(f'BUSINESS_TRACE={row["business_trace"]}')
    print(f'COMPARISON_TRACE={args.root.resolve() / "lifetch_business_comparison.json"}')
    print(f'SUMMARY={args.root.resolve() / "summary.json"}')


if __name__ == "__main__":
    main()
