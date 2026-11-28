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
        if phase in (228, 234):
            scopes[lane][phase].append((event["ts"], event["ts"] + event["dur"], stage_label(args)))
        if (event.get("cat") == "KVIP source lane handoff" and args.get("body_segment") == BETWEEN
                and args.get("handoff")):
            gaps[args["handoff"]].append((event["dur"], event["ts"], lane))
    return scopes, gaps, entries


def scope_description(span):
    if span is None:
        return "not recorded on this lane"
    return f"{span[2]} ({microseconds(span[1] - span[0])} us)"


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
            end = start + duration
            destroy = max((span for span in scopes[lane][228] if span[1] <= start + 1e-6),
                          key=lambda span: span[1], default=None)
            shape = min((span for span in scopes[lane][234] if span[0] >= end - 1e-6),
                        key=lambda span: span[0], default=None)
            print(f"    {lane[0]}{lane[1]} gap={microseconds(duration)} us | "
                  f"prev destroy={scope_description(destroy)} | next shape={scope_description(shape)}")
            if destroy is not None and shape is not None:
                print(f"      same-lane destroy.end -> shape.begin="
                      f"{microseconds(shape[0] - destroy[1])} us")


def summarize_source(document, minimum, sample_count):
    metadata = document.get("metadata") or {}
    scopes, gaps, entries = source_events(document)
    handoffs = metadata.get("source_handoffs", [])
    if not handoffs:
        handoffs = [event["args"] for event in document.get("traceEvents", [])
                    if event.get("cat") == "KVIP business handoff" and event.get("args")]
    print(f"Source | route={metadata.get('cold_route', '?')} | "
          f"counter={microseconds(metadata.get('counter_mhz'))} MHz")
    if not handoffs:
        print("  No global source handoff metadata in the input.")
    for index, handoff in enumerate(handoffs, 1):
        name = handoff["name"]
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
                   duration_us=end - begin, segments=segments)


def summarize_native(rows):
    for row in rows:
        total = row["duration_us"]
        print(f"  {row['previous_kernel']} -> {row['following_kernel']} | gap={microseconds(total)} us")
        parts = [(MARK_PARTS.get(part["name"], part["name"]), part["duration_us"])
                 for part in row.get("segments", [])]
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
    parser.add_argument("business_trace", type=Path, help="lifetch_business_trace.json or baseline_stage_trace.json")
    parser.add_argument("--msprof", type=Path, help="optional labelled lifetch_msprof_trace.json or handoff report")
    parser.add_argument("--min-gap-us", type=float, default=60, help="highlight lane gaps at or above this duration")
    parser.add_argument("--samples-per-core", type=int, default=1, help="lane examples per core type and handoff")
    args = parser.parse_args()
    if not math.isfinite(args.min_gap_us) or args.min_gap_us < 0 or args.samples_per_core < 0:
        parser.error("gap threshold and sample count must be finite and non-negative")
    try:
        intervals = summarize_source(read_json(args.business_trace), args.min_gap_us, args.samples_per_core)
        native_path = args.msprof
        if native_path is None and not intervals:
            sibling = args.business_trace.with_name("lifetch_msprof_trace.json")
            native_path = sibling if sibling.exists() else None
        if native_path:
            native = read_json(native_path)
            rows = native.get("kvip_inter_kernel_handoffs") or native.get("native_device_handoffs") or []
            origin = "labelled device view"
            if not rows:
                print("\nNative file has no labelled handoff data.")
                rows = list(native_from_intervals(intervals))
                origin = "saved device intervals"
        else:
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
