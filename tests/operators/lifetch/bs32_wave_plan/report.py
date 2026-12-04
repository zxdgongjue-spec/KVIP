# SPDX-License-Identifier: Apache-2.0
"""Check matched workloads and export MR55 wave-plan traces."""

import argparse
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from mr55_business_trace import BusinessTrace


def percentile(values, p):
    values = sorted(values)
    if not values or any(not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError("A/B times must be positive device samples")
    position = p * (len(values) - 1)
    a = int(position)
    b = min(a + 1, len(values) - 1)
    return values[a] + (position - a) * (values[b] - values[a])


def load(root, arm):
    paths = list((root / arm).glob("*/cases/*/miss*/case-b32/report.json"))
    if len(paths) != 1:
        raise ValueError(f"{arm} lacks one completed BS32 report")
    path, = paths
    report = json.loads(path.read_text())
    if (report["execution"], report["correctness"], report["v2_output_reference"]) != (
            "COMPLETED", "PASS", "PASS"):
        raise ValueError(f"{arm} failed A5 verification")
    if report["wave_plan_enabled"] != (arm != "main"):
        raise ValueError(f"{arm} did not record its requested route")
    owners = report.get("post_owners")
    if (owners is not None) != (arm == "joint"):
        raise ValueError(f"{arm} did not record its requested ownership mode")
    observation = report["timing"]["prototype_with_update"]
    result = dict(score_aics=report["wave_score_aics"], row_order=report["row_order"],
                  kv_ready_p50_us=observation["p50_us"],
                  kv_ready_p95_us=percentile(observation["samples_us"], 0.95),
                  unique_get=sum(report["v2_misses"]))
    if owners is not None:
        result.update(post_owners=owners, post_aivs=report["post_aiv_count"])
    trace_file = path.with_name("v2_timeline.json")
    trace = None
    if trace_file.is_file():
        trace = json.loads(trace_file.read_text())
        rows = trace["rows"]
        if len(rows) != 32 or len(trace["raw"]) != 32 or not trace["score_producers"]:
            raise ValueError(f"{arm} lacks complete per-core diagnostic counters")
        html = path.with_name("v2_core_timeline.html")
        if not html.is_file():
            raise ValueError(f"{arm} lacks a per-core HTML trace")
        result["trace_json"] = str(trace_file)
        result["trace_html"] = str(html)
        last_wave = max(row["round"] for row in rows)
        score_end = max(row["ready_at"] for row in rows)
        backlog = [row for row in rows if row["published_at"] > score_end]
        grouped = {}
        for group in sorted({row["service"] for row in rows}):
            members = [row for row in rows if row["service"] == group]
            pending = [row for row in backlog if row["service"] == group]
            grouped[group] = dict(requests=len(members), unique_get=sum(row["misses"] for row in members),
                                  last_post_done=max(row["published_at"] for row in members),
                                  unposted_at_score_end=len(pending),
                                  not_started_at_score_end=sum(row["start_at"] > score_end for row in pending))
        if owners is not None and [row["service"] - 1 for row in rows] != owners:
            raise ValueError("Joint trace disagrees with the exported Post ownership table")
        result["trace_ticks"] = dict(last_score=score_end, last_post_done=trace["last_post"],
                                     last_cq=trace["last_post"] + trace["cq_tail"],
                                     cq_tail_after_last_post=trace["cq_tail"],
                                     cq_to_last_commit=trace["commit_tail"],
                                     score_to_last_post=trace["last_post"] - score_end,
                                     last_commit_stamp=trace["last_commit"],
                                     tail_to_commit_stamp=trace["last_commit"] - score_end,
                                     last_wave_get=sum(row["misses"] for row in rows
                                                       if row["round"] == last_wave),
                                     unposted_at_score_end=len(backlog),
                                     not_started_at_score_end=sum(row["start_at"] > score_end for row in backlog),
                                     earlier_post_done_after_score=sum(row["round"] < last_wave for row in backlog),
                                     post_groups=grouped)
    return report, result, trace


def business_trace(arm, pid, report, stamps, ticks_per_us):
    view = BusinessTrace(arm, pid, ticks_per_us)
    order = report["row_order"]
    score_end = max(row["ready_at"] for row in stamps["rows"])
    view.span("Batch", "All Score ready", score_end, score_end,
              unposted=sum(row["published_at"] > score_end for row in stamps["rows"]))
    for shard in stamps["score_producers"]:
        index = shard["request"] - 1
        aiv = shard["aiv"]
        view.span(f"AIV {aiv:02d} Score (paired AIC {aiv // 2:02d})", "Score shard",
                  shard["start_at"], shard["published_at"], request_id=order[index],
                  wave=index // report["batch_per_round"] + 1, aiv=aiv)
    origin = min(q[7] for row in stamps["raw"] for q in row)
    terminal = {}
    for index, (row, queries) in enumerate(zip(stamps["rows"], stamps["raw"])):
        group = row["service"] - 1
        first_aiv = 60 - 4 * group if report["wave_plan_enabled"] else 48 + 4 * group
        lanes = row.get("post_aivs", range(first_aiv, first_aiv + 4))
        for query, phase in enumerate(queries):
            aiv = lanes[query]
            track = f"AIV {aiv:02d} Post group {group + 1} Q{query}"
            args = dict(request_id=order[index], wave=row["round"], query=query,
                        aiv=aiv, unique_get=row["misses"])
            for name, begin, end in (
                ("Top2048", 1, 2), ("LIDU", 2, 3), ("Validate and Post", 3, 4),
            ):
                view.span(track, name, phase[begin] - origin, phase[end] - origin, **args)
            if phase[13]:
                tick = phase[13] - origin
                view.span(track, "First WQE", tick, tick, **args)
            terminal.setdefault(aiv, []).append(phase)
    for aiv, phases in sorted(terminal.items()):
        post, cq, commit = (max(phase[i] for phase in phases) - origin for i in (4, 5, 6))
        track = f"AIV {aiv:02d} terminal stamps"
        view.span(track, "Last Post timestamp to CQ done", post, cq, aiv=aiv)
        view.span(track, "CQ done to last commit timestamp", cq, commit, aiv=aiv)
    return view.events


def main(root, require_trace=False):
    decision_path = root / "joint_plan.json"
    joint = decision_path.is_file()
    arms = ["main", "staged", "joint"] if joint else ["main", "fixed", "staged"]
    if (root / "bucket").is_dir():
        arms.append("bucket")
    reports = {arm: load(root, arm) for arm in arms}
    if not joint and reports["fixed"][0]["wave_score_aics"] != [32] + [24] * 7:
        raise ValueError("Fixed control must use 32 followed by 24")
    if any(reports[arm][0]["row_order"] != list(range(32)) for arm in arms if arm != "bucket"):
        raise ValueError("Reordered requests are reserved for the separate bucket contrast")
    if joint:
        decision = json.loads(decision_path.read_text())
        report = reports["joint"][0]
        if (report["wave_score_aics"], report["post_owners"], report["post_aiv_count"]) != (
                decision["score_aics"], decision["post_owners"], 64 - 2 * decision["score_aics"][-1]):
            raise ValueError("Joint worker did not use the persisted Score and Post plan")
    if "bucket" in reports and reports["bucket"][0]["wave_score_aics"] != reports["staged"][0]["wave_score_aics"]:
        raise ValueError("Bucket must use the staged arm's Score plan")
    fields = ("batch", "history", "resident", "miss_percent", "batch_per_round",
              "fixture_sha256", "v2_score_keys_sha256", "topk_set_sha256",
              "v2_get_token_sha256", "v2_misses")
    comparisons = ([("main", "staged"), ("main", "joint"), ("staged", "joint")] if joint
                   else [("main", "fixed"), ("fixed", "staged"), ("main", "staged")])
    if "bucket" in reports:
        comparisons.append(("staged", "bucket"))
    comparisons_results = {}
    for before, after in comparisons:
        left, reference, _ = reports[before]
        right, candidate, _ = reports[after]
        mismatch = [field for field in fields if left[field] != right[field]]
        comparison = dict(workload_match=not mismatch, mismatches=mismatch)
        if not mismatch:
            for metric in ("kv_ready_p50_us", "kv_ready_p95_us"):
                comparison[f"{metric}_after_over_before"] = candidate[metric] / reference[metric]
        comparisons_results[f"{before}_vs_{after}"] = comparison
    summary = dict(arms={arm: value for arm, (_, value, _) in reports.items()},
                   comparisons=comparisons_results)
    traces = [arm for arm in arms if reports[arm][2] is not None]
    if traces or require_trace:
        if traces != arms:
            raise ValueError("Per-core traces must be collected on every arm")
        ticks = float(os.environ.get("KVIP_A5_TRACE_TICKS_PER_US", "1000"))
        if not math.isfinite(ticks) or ticks <= 0:
            raise ValueError("Expected a positive trace clock rate")
        events = []
        for pid, arm in enumerate(arms, 1):
            report, _, stamps = reports[arm]
            events.extend(business_trace(arm, pid, report, stamps, ticks))
        trace_path = root / "v2_business_trace.json"
        trace_path.write_text(json.dumps({"traceEvents": events, "displayTimeUnit": "us"},
                                         separators=(",", ":")) + "\n")
        summary.update(business_trace=str(trace_path), ticks_per_us=ticks)
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if all(arm["workload_match"] for arm in comparisons_results.values()) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--require-trace", action="store_true")
    args = parser.parse_args()
    raise SystemExit(main(args.root, args.require_trace))
