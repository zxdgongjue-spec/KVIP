#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize KVIP source and device handoffs offline using the standard library."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path


BETWEEN = "Between recorded kernel bodies"
STAGES = {20: "Hot", 21: "Threshold", 22: "Cold", 23: "Terminal"}
BOUNDARIES = (
    ("previous_business_end", "previous work end"),
    ("previous_body_end", "previous body end"),
    ("following_body_begin", "next body start"),
    ("following_business_begin", "next work start"),
)
MARK_PARTS = {
    "Previous kernel end to END mark": "end_to_END",
    "Between device marks": "END_to_BEGIN",
    "BEGIN mark to next kernel start": "BEGIN_to_start",
}
ACTIVITY_FIELDS = ("profile_mark_only_us", "other_task_only_us", "overlap_us", "no_timed_task_us")
STAGED_MARK_FIELDS = (
    ("end_to_END", "kernel_to_end_mark_us"),
    ("END_to_BEGIN", "between_marks_us"),
    ("BEGIN_to_start", "begin_mark_to_kernel_us"),
)


def microseconds(value):
    return f"{value:.2f}" if isinstance(value, (int, float)) and math.isfinite(value) else "n/a"


def read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        document = json.load(stream)
    if not isinstance(document, dict):
        raise ValueError("Expected a KVIP JSON object")
    return document


def lane_label(lane):
    if not isinstance(lane, int):
        return "-"
    return f"AIC{lane - 64}" if lane >= 64 else f"AIV{lane}"


def stage_label(args):
    kernel_id = args.get("kernel_id")
    stage = STAGES.get(kernel_id, str(kernel_id) if kernel_id is not None else "?")
    return f"{stage}/{args.get('kernel_entry', '?')}"


def source_events(document):
    """Keep the two named scopes and the generated gaps on the logical lanes."""
    scopes = defaultdict(lambda: defaultdict(list))
    gaps = defaultdict(list)
    entries = defaultdict(set)
    bodies = defaultdict(list)
    for event in document.get("traceEvents", []):
        if event.get("ph") != "X":
            continue
        args = event.get("args") or {}
        core = args.get("core_type")
        if core not in ("AIC", "AIV"):
            continue
        lane = (core, args.get("block", event.get("tid")))
        phase = args.get("phase_id")
        if phase in (1, 234) and args.get("kernel_id") is not None and args.get("kernel_entry"):
            entries[args["kernel_id"]].add(args["kernel_entry"])
        if phase == 1 and args.get("kernel_entry"):
            bodies[args["kernel_entry"]].append((event["ts"], event["ts"] + event["dur"], lane))
        if phase in (228, 234):
            scopes[lane][phase].append((event["ts"], event["ts"] + event["dur"], stage_label(args)))
        if (event.get("cat") == "KVIP source lane handoff" and args.get("body_segment") == BETWEEN
                and args.get("handoff")):
            gaps[args["handoff"]].append((event["dur"], event["ts"], lane))
    return scopes, gaps, entries, bodies


def scope_description(span):
    if span is None:
        return "not recorded on this lane"
    return f"{span[2]} ({microseconds(span[1] - span[0])} us)"


def print_scope_neighbours(lane, start, end, scopes, label):
    destroy = max((span for span in scopes[lane][228] if span[1] <= start + 1e-6),
                  key=lambda span: span[1], default=None)
    shape = min((span for span in scopes[lane][234] if span[0] >= end - 1e-6),
                key=lambda span: span[0], default=None)
    print(f"    {lane[0]}{lane[1]} {label} | prev destroy={scope_description(destroy)} "
          f"| next shape={scope_description(shape)}")
    if destroy is not None and shape is not None:
        print(f"      same-lane destroy.end -> shape.begin="
              f"{microseconds(shape[0] - destroy[1])} us")


def print_lane_examples(examples, scopes, minimum, sample_count):
    for core in ("AIC", "AIV"):
        candidates = [entry for entry in examples if entry[2][0] == core]
        if not candidates:
            continue
        distinct_lanes = len({row[2] for row in candidates})
        ordered = sorted(candidates, key=lambda row: row[0], reverse=True)
        qualifying = [row for row in ordered if row[0] >= minimum]
        print(f"  {core} gap bars={len(ordered)}, logical lanes={distinct_lanes}, "
              f">={minimum:g} us bars={len(qualifying)}")
        selected = set()
        for duration, start, lane in qualifying or ordered:
            if lane in selected:
                continue
            if len(selected) >= sample_count:
                break
            selected.add(lane)
            print_scope_neighbours(lane, start, start + duration, scopes, f"gap={microseconds(duration)} us")


def print_staged_source(handoff, bodies, scopes, sample_count):
    previous, following = handoff["before"], handoff["after"]
    print(f"  {previous} -> {following} | source kernel-body gap={microseconds(handoff.get('duration_us'))} us")
    if not bodies[previous] or not bodies[following]:
        return
    left = max(bodies[previous], key=lambda span: span[1])
    right = min(bodies[following], key=lambda span: span[0])
    print(f"  kernel-body anchors previous={left[2][0]}{left[2][1]} "
          f"| next={right[2][0]}{right[2][1]}")
    lanes = dict.fromkeys((left[2], right[2]))
    for core in ("AIC", "AIV"):
        selected = [lane for lane in lanes if lane[0] == core]
        for _, _, lane in sorted(bodies[previous], key=lambda span: span[1], reverse=True):
            if lane[0] == core and lane not in selected:
                selected.append(lane)
        for lane in selected[:sample_count]:
            print_scope_neighbours(lane, left[1], right[0], scopes, "scope boundaries")


def summarize_source(document, minimum, sample_count):
    metadata = document.get("metadata") or {}
    scopes, gaps, entries, bodies = source_events(document)
    handoffs = metadata.get("source_handoffs", [])
    if not handoffs:
        handoffs = [event["args"] for event in document.get("traceEvents", [])
                    if event.get("cat") in ("KVIP business handoff", "LIFetch source handoff")
                    and event.get("args")]
    staged = bool(handoffs and "before" in handoffs[0] and "after" in handoffs[0])
    print(f"Source | route={metadata.get('cold_route', 'staged' if staged else '?')} | "
          f"counter={microseconds(metadata.get('counter_mhz'))} MHz")
    if not handoffs:
        print("  No global source handoff metadata in the input.")
    for index, handoff in enumerate(handoffs, 1):
        name = handoff["name"]
        if "before" in handoff and "after" in handoff:
            print(f"\n[{index}] {name}")
            print_staged_source(handoff, bodies, scopes, sample_count)
            continue
        dependency = handoff.get("dependency", {})
        producer = dependency.get("producer_stage")
        consumer = dependency.get("consumer_stage")
        print(f"\n[{index}] {name} ({producer} -> {consumer})")
        for role, stage in (("previous", producer), ("following", consumer)):
            if entries.get(stage):
                print(f"  {role} kernel={', '.join(sorted(entries[stage]))}")
        print(f"  source business handoff={microseconds(handoff.get('duration_us'))} us")
        for segment in handoff.get("body_segments", []):
            print(f"  {segment['name']}={microseconds(segment.get('duration_us'))} us"
                  f" | without recorded coverage={microseconds(segment.get('uncovered_source_us'))} us")
        boundaries = handoff.get("boundaries") or {}
        anchors = [f"{label}={lane_label(boundaries[key].get('lane'))}/phase{boundaries[key].get('phase_id')}"
                   for key, label in BOUNDARIES if boundaries.get(key)]
        if anchors:
            print("  anchors " + " | ".join(anchors))
        observed = handoff.get("observed_scopes") or []
        if observed:
            print("  recorded work (scopes may overlap) " + " | ".join(
                f"{row['phase']}={microseconds(row.get('duration_on_any_lane_us'))} us" for row in observed))
        print_lane_examples(gaps.pop(name, []), scopes, minimum, sample_count)
    for name, lane_gaps in gaps.items():
        print(f"\n{name} | per-lane records only")
        print_lane_examples(lane_gaps, scopes, minimum, sample_count)
    if staged and all(row["duration_us"] >= 0 for row in handoffs):
        first, last = bodies[handoffs[0]["before"]], bodies[handoffs[-1]["after"]]
        if first and last:
            span = max(body[1] for body in last) - min(body[0] for body in first)
            gap_total = sum(row["duration_us"] for row in handoffs)
            if span > 0:
                print(f"\nSource body gaps total={microseconds(gap_total)} us | "
                      f"first-to-last body span={microseconds(span)} us | share={100 * gap_total / span:.1f}%")
    return metadata.get("msprof_verified_device_intervals") or []


def native_from_intervals(intervals):
    for left, right in zip(intervals, intervals[1:]):
        stream = left.get("stream")
        if stream is None or stream != right.get("stream"):
            continue
        begin = left["end_us"]
        end = max(begin, right["begin_us"])
        segments = []
        if left.get("marker_end_us") is not None and right.get("marker_begin_us") is not None:
            end_mark = min(end, max(begin, left["marker_end_us"]))
            begin_mark = min(end, max(end_mark, right["marker_begin_us"]))
            segments = [dict(name=name, duration_us=b - a) for name, a, b in zip(
                MARK_PARTS, (begin, end_mark, begin_mark), (end_mark, begin_mark, end))]
        yield dict(previous_kernel=left["kernel"], following_kernel=right["kernel"],
                   duration_us=end - begin, segments=segments, stream=stream)


def read_native_handoffs(document):
    return (document.get("kvip_inter_kernel_handoffs") or document.get("native_device_handoffs")
            or document.get("device_handoffs")
            or [event["args"] for event in document.get("traceEvents", [])
                if event.get("ph") == "X" and event.get("cat") == "KVIP device handoff"
                and "duration_us" in (event.get("args") or {})])


def summarize_native(rows):
    for row in rows:
        total = row["duration_us"]
        title = row.get("name")
        if "previous_kernel" in row and "following_kernel" in row:
            title = f"{row['previous_kernel']} -> {row['following_kernel']}"
        stream = row.get("stream", row.get("stream_id"))
        print(f"  {title or '?'} | gap={microseconds(total)} us | "
              f"stream={'verified' if stream is not None else 'not recorded'}")
        parts = [(MARK_PARTS.get(part["name"], part["name"]), part["duration_us"])
                 for part in row.get("segments", [])]
        if not parts and all(row.get(key) is not None for _, key in STAGED_MARK_FIELDS):
            parts = [(name, row[key]) for name, key in STAGED_MARK_FIELDS]
        if parts:
            print("    " + " | ".join(f"{name}={microseconds(duration)} us" for name, duration in parts))
            if total > 0:
                name, duration = max(parts, key=lambda part: part[1])
                print(f"    longest={name} ({100 * duration / total:.1f}%)")
        else:
            print("    mark boundaries not recorded")
        activity = row.get("timed_task_activity") or {}
        if activity:
            print("    device coverage " + " | ".join(
                f"{key}={microseconds(activity.get(key))}" for key in ACTIVITY_FIELDS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("business_trace", type=Path, help="business trace JSON file or its arm directory")
    parser.add_argument("--msprof", type=Path, help="optional labelled lifetch_msprof_trace.json or handoff report")
    parser.add_argument("--min-gap-us", type=float, default=60, help="highlight lane gaps at or above this duration")
    parser.add_argument("--samples-per-core", type=int, default=1, help="lane examples per core type and handoff")
    args = parser.parse_args()
    if not math.isfinite(args.min_gap_us) or args.min_gap_us < 0 or args.samples_per_core < 0:
        parser.error("gap threshold and sample count must be finite and non-negative")
    try:
        source_path = args.business_trace
        if source_path.is_dir():
            source_path /= "lifetch_business_trace.json"
        intervals = summarize_source(read_json(source_path), args.min_gap_us, args.samples_per_core)
        native_path = args.msprof
        rows = []
        if native_path:
            rows = read_native_handoffs(read_json(native_path))
            origin = "labelled device view"
            if not rows:
                print("\nNative file has no labelled handoff data.")
        elif not intervals:
            for name in ("lifetch_handoff_report.json", "lifetch_msprof_trace.json"):
                sibling = source_path.with_name(name)
                if sibling.is_file():
                    rows = read_native_handoffs(read_json(sibling))
                    if rows:
                        origin = name
                        break
        if not rows:
            rows = list(native_from_intervals(intervals))
            origin = "saved device intervals"
        if rows:
            print(f"\nNative msprof | {origin} | separate clock")
            summarize_native(rows)
        else:
            print("\nNative msprof handoffs unavailable in the supplied files.")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"Cannot summarize the input report: {error}") from None


if __name__ == "__main__":
    main()
