# SPDX-License-Identifier: Apache-2.0
"""Check matched BS32 A/B traffic and align Cold windows on the same request."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys


NO_TILE = (1 << 20) - 1


def replay_traffic(rotating):
    shape = rotating.runtime_shape
    per_request = []
    for row in rotating.rows.cpu().numpy()[:shape.batch]:
        windows = list(map(int, row[16:16 + shape.rounds]))
        prefetch, final = int(row[9]), int(row[247])
        if sum(windows) != prefetch:
            raise ValueError("Per-window WQE and per-request prefetch counters differ")
        per_request.append(dict(windows=windows, prefetch=prefetch, final=final))
    return per_request


def tiled(events, tile):
    return [
        event for event in events
        if (event["args"]["detail"] & NO_TILE) == tile
    ]


def first(events):
    return min((round(event["ts"], 3) for event in events), default=None)


def last(events):
    return max((round(event["ts"] + event["dur"], 3) for event in events), default=None)


def longest(events):
    return max((round(event["dur"], 3) for event in events), default=None)


def trace_rows(trace):
    phases = defaultdict(list)
    for event in trace["traceEvents"]:
        if event.get("ph") != "X" or event["pid"] not in (1, 2):
            continue
        args = event["args"]
        if args["kernel_entry"] != "v9_li_large_threshold_cold":
            continue
        block = args["block"]
        row, lane = (block, -1) if event["pid"] == 1 else divmod(block, 2)
        phases[row, lane, args.get("window", 0), args["phase_id"]].append(event)

    for row in range(32):
        for window in (1, 2, 3):
            cube = lambda phase: phases[row, -1, window, phase]
            before = lambda lane, phase: phases[row, lane, window - 1, phase]
            vector = lambda lane, phase: phases[row, lane, window, phase]
            scan = [event for event in cube(21) if event["name"] == "AIC QK matmul scan"]
            credit = cube(180)
            sampled = sorted({
                event["args"]["detail"] & NO_TILE for event in credit
                if (event["args"]["detail"] & NO_TILE) != NO_TILE
            })
            if not scan or not sampled:
                raise ValueError(f"Missing Cold Score or credit samples for request {row}, W{window}")
            first_tile = sampled[0]
            reuse_tile = first_tile + 2
            third = tiled(credit, reuse_tile)
            yield dict(
                request=row,
                window=window,
                first_tile=first_tile,
                third_tile_sampled=bool(third),
                aic_scan_start_us=first(scan),
                aic_scan_end_us=last(scan),
                first_mmad_issue_us=first(tiled(cube(184), first_tile)),
                third_tile_credit_scope_start_us=first(third),
                third_tile_credit_scope_end_us=last(third),
                third_tile_fixp_issue_us=first(tiled(cube(185), reuse_tile)),
                third_tile_fixp_wait_scope_us=longest(tiled(cube(186), reuse_tile)),
                current_credit_drain_scope_us=longest(tiled(credit, NO_TILE)),
                lane0_first_query_mte2_scope_us=longest(tiled(vector(0, 188), first_tile)),
                lane1_first_query_mte2_scope_us=longest(tiled(vector(1, 188), first_tile)),
                lane0_first_vf_us=first(tiled(vector(0, 191), first_tile)),
                lane1_first_vf_us=first(tiled(vector(1, 191), first_tile)),
                lane0_predecessor_scope_us=longest(vector(0, 151)),
                lane1_predecessor_scope_us=longest(vector(1, 151)),
                previous_lane0_rank_publish_us=last(before(0, 202)),
                previous_lane1_rank_publish_us=last(before(1, 202)),
                previous_peer_wait_scope_us=longest(before(0, 252)),
                previous_post_begin_us=first(before(0, 150)),
                previous_post_end_us=last(before(0, 150)),
                previous_select_scope_us=longest(before(0, 152)),
                previous_wqe_build_scope_us=longest(before(0, 204)),
                previous_sq_write_scope_us=longest(before(0, 205)),
                previous_doorbell_end_us=last(before(0, 223)),
                threshold_wait_end_us=last(phases[row, -1, 0, 250]) if window == 1 else None,
            )


def checked(case):
    receipt = json.loads((case / "worker-result.json").read_text())
    report = json.loads((case / "miss10/case-b32/report.json").read_text())
    config = json.loads((case / "config.json").read_text())
    if receipt["exit_code"] != 0 or report["correctness"] != "PASS" or report["execution"] != "COMPLETED":
        raise ValueError(f"BS32 replay did not pass in {case}")
    timing = report["timing"]["prototype_with_update"]
    if timing["credit_ab_arm"] != config["credit_ab_arm"]:
        raise ValueError(f"BS32 replay arm mismatch in {case}")
    traffic = timing["traffic"]
    if timing["timing_protocol"] == "event_only":
        calls = [call for replay in traffic for call in replay]
        expected_calls = timing["graph_calls"] * timing["measured_graphs"]
    elif timing["timing_protocol"] == "external_msprof":
        calls, expected_calls = traffic, 1
    else:
        raise ValueError(f"Unexpected timing protocol in {case}")
    if len(calls) != expected_calls or any(len(call) != 32 for call in calls):
        raise ValueError(f"Incomplete BS32 request counts in {case}")
    if any(call != calls[0] for call in calls):
        raise ValueError(f"Traffic changed across replays in {case}")

    trace_path = case / "lifetch_business_trace.json"
    landmarks = None
    if config.get("business_trace_output"):
        trace = json.loads(trace_path.read_text())
        rows = list(trace_rows(trace))
        if not all(row["third_tile_sampled"] for row in rows):
            raise ValueError(f"Missing first bank reuse samples in {trace_path}")
        csv_path = case / "bs32_cross_window.csv"
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        landmarks = str(csv_path)
    return dict(
        arm=timing["credit_ab_arm"],
        fixture=[config[key] for key in (
            "device", "history", "resident", "queries", "miss_percent", "index_heads",
            "intermediate_fetches", "prefetch_tokens", "prefetch_rank_start", "seed",
        )],
        protocol=timing["timing_protocol"],
        request_traffic=calls[0],
        prefetch=sum(row["prefetch"] for row in calls[0]),
        final=sum(row["final"] for row in calls[0]),
        samples_us=timing.get("samples_us"),
        p50_us=timing.get("p50_us"),
        landmarks=landmarks,
        timelines=str(case / "timelines.txt") if config["external_msprof"] else None,
        op_summary=sorted(str(path) for path in (case / "msprof").rglob("op_summary_*.csv")),
    )


def compare(output, cases):
    rows = [checked(case) for case in cases]
    expected = ["native", "early", "early", "native"] if len(rows) == 4 else ["native", "early"]
    if [row["arm"] for row in rows] != expected:
        raise ValueError("Unexpected BS32 A/B order")
    if any((row["fixture"], row["protocol"]) != (rows[0]["fixture"], rows[0]["protocol"]) for row in rows):
        raise ValueError("Fixture or protocol differs between arms")
    traffic_match = all(row["request_traffic"] == rows[0]["request_traffic"] for row in rows)
    ratios = []
    if traffic_match and rows[0]["protocol"] == "event_only":
        ratios = [rows[1]["p50_us"] / rows[0]["p50_us"], rows[2]["p50_us"] / rows[3]["p50_us"]]
    result = dict(traffic_match=traffic_match, early_over_native_p50_ratios=ratios,
                  cases=[str(case) for case in cases], arms=rows)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"SUMMARY={output} traffic_match={traffic_match} early_over_native={ratios}")
    if not traffic_match:
        raise ValueError("Per-request per-window WQE or final Get counts differ. Timing ratio withheld.")


def main(argv):
    if len(argv) == 2 and argv[0] == "check":
        print(json.dumps(checked(Path(argv[1]))))
    elif len(argv) in (4, 6) and argv[0] == "compare":
        output, *cases = map(Path, argv[1:])
        compare(output, cases)
    else:
        raise ValueError("Usage: credit_ab.py check CASE | compare OUTPUT CASE...")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (KeyError, OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
