# SPDX-License-Identifier: Apache-2.0
"""Validate traffic and collect the paired W1 Q/K experiments."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys


def replay_traffic(rotating):
    rows = rotating.rows.cpu().numpy()
    per_request = []
    for row in rows[:rotating.batch]:
        windows = list(map(int, row[16:16 + rotating.rounds]))
        prefetch, final = int(row[9]), int(row[247])
        if sum(windows) != prefetch:
            raise ValueError("LIFetch per-window and per-request prefetch counters differ")
        per_request.append(dict(windows=windows, prefetch=prefetch, final=final))
    return per_request


def trace_landmarks(case):
    trace = json.loads((case / "lifetch_business_trace.json").read_text())
    kernel = "v9_li_large_threshold_cold"
    phases, all_events = defaultdict(list), []
    for event in trace["traceEvents"]:
        if event.get("ph") != "X" or event["pid"] not in (1, 2):
            continue
        args = event["args"]
        if args["kernel_entry"] != kernel:
            continue
        all_events.append(event)
        if event["pid"] == 1:
            phases[args["block"], args.get("window", 0), args["phase_id"]].append(event)
    origin = min(event["ts"] for event in all_events)
    relative = lambda val: round(val - origin, 3)
    first = lambda events: min(event["ts"] for event in events)
    last = lambda events: max(event["ts"] + event["dur"] for event in events)
    rows = []
    for row in range(32):
        wait = phases[row, 0, 250]
        key = phases[row, 1, 181]
        query = phases[row, 1, 182]
        cube = phases[row, 1, 184]
        if not (wait and key and query and cube):
            raise ValueError(f"Missing BS32 W1 trace landmarks for request {row} in {case}")
        rows.append(dict(request=row, threshold_wait_end_us=relative(last(wait)),
                         first_key_issue_us=relative(first(key)), first_query_issue_us=relative(first(query)),
                         first_mmad_issue_us=relative(first(cube)),
                         prewait_qk_issue=max(first(key), first(query)) <= first(wait)))
    return dict(requests=rows, prewait_qk_issue_rows=sum(row["prewait_qk_issue"] for row in rows),
                li23_source_envelope_us=relative(last(all_events)))


def checked(case):
    receipt = json.loads((case / "worker-result.json").read_text())
    report = json.loads((case / "miss10/case-b32/report.json").read_text())
    config = json.loads((case / "config.json").read_text())
    if receipt["exit_code"] != 0 or report["correctness"] != "PASS" or report["execution"] != "COMPLETED":
        raise ValueError(f"BS32 replay did not pass in {case}")
    timing = report["timing"]["prototype_with_update"]
    if timing["w1_l1_ab_arm"] != config["w1_l1_ab_arm"]:
        raise ValueError(f"BS32 replay arm mismatch in {case}")
    traffic = timing["traffic"]
    if timing["timing_protocol"] == "event_only":
        calls = [call for replay in traffic for call in replay]
        if len(calls) != timing["graph_calls"] * timing["measured_graphs"]:
            raise ValueError(f"Incomplete timing-arm traffic in {case}")
    else:
        calls = traffic
        if len(calls) != 1:
            raise ValueError(f"Incomplete trace-arm traffic in {case}")
    if not calls or any(len(call) != 32 for call in calls):
        raise ValueError(f"Incomplete BS32 request counts in {case}")
    if any(call != calls[0] for call in calls):
        raise ValueError(f"Traffic changed across replays in {case}")
    trace = trace_landmarks(case) if config["external_msprof"] else None
    return dict(arm=timing["w1_l1_ab_arm"], history=config["history"], resident=config["resident"],
                profile=config["external_msprof"], trace=trace, request_traffic=calls[0],
                prefetch=sum(row["prefetch"] for row in calls[0]),
                final=sum(row["final"] for row in calls[0]), timing=timing.get("samples_us"),
                p50_us=timing.get("p50_us"))


def main(argv):
    command, *arguments = argv
    if command == "check":
        print(json.dumps(checked(Path(arguments[0]))))
        return
    if command != "compare" or len(arguments) not in (3, 5):
        raise ValueError("Usage: w1_l1_ab.py check CASE | compare OUTPUT CASE...")
    output, *cases = map(Path, arguments)
    rows = [checked(case) for case in cases]
    expected = ["baseline", "prefill"] if len(rows) == 2 else ["baseline", "prefill", "prefill", "baseline"]
    if [row["arm"] for row in rows] != expected:
        raise ValueError("Unexpected W1 A/B execution order")
    traffic_match = all(row["request_traffic"] == rows[0]["request_traffic"] for row in rows)
    matched = all((row["history"], row["resident"], row["profile"]) ==
                  (rows[0]["history"], rows[0]["resident"], rows[0]["profile"]) for row in rows)
    if not matched:
        raise ValueError("A/B geometry or profiling mode differs")
    ratios, trace_delta = [], None
    if rows[0]["profile"]:
        baseline, prefill = [row["trace"] for row in rows]
        deltas = [old["first_mmad_issue_us"] - new["first_mmad_issue_us"]
                  for old, new in zip(baseline["requests"], prefill["requests"])]
        trace_delta = dict(first_mmad_advance_median_us=round(median(deltas), 3),
                           prewait_qk_issue_rows=[baseline["prewait_qk_issue_rows"],
                                                  prefill["prewait_qk_issue_rows"]])
    elif traffic_match:
        ratios = [rows[1]["p50_us"] / rows[0]["p50_us"], rows[2]["p50_us"] / rows[3]["p50_us"]]
    result = dict(traffic_match=traffic_match, prefill_over_baseline_p50_ratios=ratios,
                  trace_delta=trace_delta, cases=[str(case) for case in cases], arms=rows)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"SUMMARY={output} traffic_match={traffic_match} prefill_over_baseline={ratios}")
    if not traffic_match:
        raise ValueError("A/B request or window Get counts differ. Latency ratio withheld.")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (KeyError, OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
