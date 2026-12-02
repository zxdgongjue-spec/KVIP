# SPDX-License-Identifier: Apache-2.0
"""Check BS32 A/B traffic, align windows and report the native size sweep."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys

if __package__:
    from .credit_pmu import read_graph_pmu
else:
    from credit_pmu import read_graph_pmu


NO_TILE = (1 << 20) - 1
FIXTURE_KEYS = (
    "device", "history", "resident", "queries", "miss_percent", "index_heads",
    "intermediate_fetches", "prefetch_tokens", "prefetch_rank_start", "seed",
)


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


def trace_rows(trace, *, rotate_w2=False):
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
        owners = []
        for window in range(4):
            lanes = [lane for lane in range(2) if phases[row, lane, window, 150]]
            expected = int(rotate_w2 and window == 2)
            if lanes != [expected]:
                raise ValueError(f"Request {row}, W{window}: Post lanes {lanes}, expected [{expected}]")
            owners.append(expected)
        for window in (1, 2, 3):
            cube = lambda phase: phases[row, -1, window, phase]
            before = lambda lane, phase: phases[row, lane, window - 1, phase]
            vector = lambda lane, phase: phases[row, lane, window, phase]
            poster = owners[window - 1]
            previous_post = lambda phase: before(poster, phase)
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
            vf0, vf1 = (first(tiled(vector(lane, 191), first_tile)) for lane in range(2))
            scan_begin = first(scan)
            both_vf = vf0 is not None and vf1 is not None
            yield dict(
                request=row,
                window=window,
                post_lane=owners[window],
                previous_post_lane=poster,
                first_tile=first_tile,
                third_tile_sampled=bool(third),
                aic_scan_start_us=scan_begin,
                aic_scan_end_us=last(scan),
                first_mmad_issue_us=first(tiled(cube(184), first_tile)),
                third_tile_credit_scope_start_us=first(third),
                third_tile_credit_scope_end_us=last(third),
                third_tile_fixp_issue_us=first(tiled(cube(185), reuse_tile)),
                third_tile_fixp_wait_scope_us=longest(tiled(cube(186), reuse_tile)),
                current_credit_drain_scope_us=longest(tiled(credit, NO_TILE)),
                lane0_first_query_mte2_scope_us=longest(tiled(vector(0, 188), first_tile)),
                lane1_first_query_mte2_scope_us=longest(tiled(vector(1, 188), first_tile)),
                lane0_first_vf_us=vf0,
                lane1_first_vf_us=vf1,
                lane0_minus_lane1_first_vf_us=round(vf0 - vf1, 3) if both_vf else None,
                later_first_vf_from_scan_start_us=round(max(vf0, vf1) - scan_begin, 3) if both_vf else None,
                lane0_predecessor_scope_us=longest(vector(0, 151)),
                lane1_predecessor_scope_us=longest(vector(1, 151)),
                previous_lane0_rank_publish_us=last(before(0, 202)),
                previous_lane1_rank_publish_us=last(before(1, 202)),
                previous_peer_wait_scope_us=longest(previous_post(252)),
                previous_post_begin_us=first(previous_post(150)),
                previous_post_end_us=last(previous_post(150)),
                previous_select_scope_us=longest(previous_post(152)),
                previous_wqe_build_scope_us=longest(previous_post(204)),
                previous_sq_write_scope_us=longest(previous_post(205)),
                previous_doorbell_end_us=last(previous_post(223)),
                threshold_wait_end_us=last(phases[row, -1, 0, 250]) if window == 1 else None,
            )


def w3_handoff(rows):
    window = [row for row in rows if row["window"] == 3]
    keys = ("lane0_minus_lane1_first_vf_us", "later_first_vf_from_scan_start_us")
    summary = {}
    for key in keys:
        values = [row[key] for row in window if row[key] is not None]
        summary[key] = dict(samples=len(values), median=median(values) if values else None)
    return dict(w2_post_lanes=dict(Counter(row["previous_post_lane"] for row in window)), **summary)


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
    requested_windows = config["intermediate_fetches"]
    if any(len(row["windows"]) != requested_windows for row in calls[0]):
        raise ValueError(f"Effective window count differs from request in {case}")

    trace_path = case / "lifetch_business_trace.json"
    landmarks = None
    handoff = None
    if config.get("business_trace_output"):
        trace = json.loads(trace_path.read_text())
        rows = list(trace_rows(trace, rotate_w2=timing["credit_ab_arm"] == "rotate_w2"))
        if not all(row["third_tile_sampled"] for row in rows):
            raise ValueError(f"Missing first bank reuse samples in {trace_path}")
        handoff = w3_handoff(rows)
        if handoff["later_first_vf_from_scan_start_us"]["samples"] != 32:
            raise ValueError(f"Missing W3 first VF samples in {trace_path}")
        csv_path = case / "bs32_cross_window.csv"
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        landmarks = str(csv_path)
    profiled = config["external_msprof"]
    return dict(
        arm=timing["credit_ab_arm"],
        fixture=[config[key] for key in FIXTURE_KEYS],
        windows=requested_windows,
        prefetch_per_window=[sum(values) for values in zip(*(row["windows"] for row in calls[0]))],
        protocol=timing["timing_protocol"],
        request_traffic=calls[0],
        prefetch=sum(row["prefetch"] for row in calls[0]),
        final=sum(row["final"] for row in calls[0]),
        samples_us=timing.get("samples_us"),
        p50_us=timing.get("p50_us"),
        landmarks=landmarks,
        w3_handoff=handoff,
        timelines=str(case / "timelines.txt") if profiled else None,
        op_summary=sorted(str(path) for path in (case / "msprof").rglob("op_summary_*.csv")),
        graph_pmu=read_graph_pmu(case) if profiled else None,
    )


def compare(output, cases):
    rows = [checked(case) for case in cases]
    candidate = rows[1]["arm"]
    expected = ["native", candidate, candidate, "native"] if len(rows) == 4 else ["native", candidate]
    if candidate not in ("early", "rotate_w2") or [row["arm"] for row in rows] != expected:
        raise ValueError("Unexpected BS32 A/B order")
    if any((row["fixture"], row["protocol"]) != (rows[0]["fixture"], rows[0]["protocol"]) for row in rows):
        raise ValueError("Fixture or protocol differs between arms")
    traffic_match = all(row["request_traffic"] == rows[0]["request_traffic"] for row in rows)
    ratios = []
    if traffic_match and rows[0]["protocol"] == "event_only":
        ratios = [rows[1]["p50_us"] / rows[0]["p50_us"], rows[2]["p50_us"] / rows[3]["p50_us"]]
    result = dict(traffic_match=traffic_match, cases=[str(case) for case in cases], arms=rows)
    result[f"{candidate}_over_native_p50_ratios"] = ratios
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"SUMMARY={output} traffic_match={traffic_match} {candidate}_over_native={ratios}")
    for row in rows:
        if row["w3_handoff"]:
            print(f"{row['arm']} W3 handoff {json.dumps(row['w3_handoff'])}")
    if not traffic_match:
        raise ValueError("Per-request per-window WQE or final Get counts differ. Timing ratio withheld.")


def compare_windows(output, cases):
    rows = [checked(case) for case in cases]
    if [row["windows"] for row in rows] != [3, 4, 8] or any(row["arm"] != "native" for row in rows):
        raise ValueError("Window sweep requires native W3, W4, W8 in order")
    position = FIXTURE_KEYS.index("intermediate_fetches")
    fixture = rows[0]["fixture"]
    if any(row["fixture"][:position] != fixture[:position]
           or row["fixture"][position + 1:] != fixture[position + 1:]
           or row["protocol"] != rows[0]["protocol"] for row in rows[1:]):
        raise ValueError("Window sweep fixture or protocol drifted")
    result = dict(cases=[str(case) for case in cases], arms=rows)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"SUMMARY={output}")
    for row in rows:
        w = row["windows"]
        pmu = row["graph_pmu"] or {}
        li23 = pmu.get("kernels", {}).get("li23", {})
        print(f"W{w} p50_us={row['p50_us']} li23_us={li23.get('duration_us')} "
              f"aic_mac_ratio={li23.get('aic_mac_ratio')} "
              f"nominal_wall_mac_pct={li23.get('nominal_wall_mac_pct')} "
              f"prefetch={row['prefetch_per_window']} final_get={row['final']} "
              f"pmu_status={pmu.get('status', 'not_requested')}")


def main(argv):
    if len(argv) == 2 and argv[0] == "check":
        print(json.dumps(checked(Path(argv[1]))))
    elif len(argv) in (4, 6) and argv[0] == "compare":
        output, *cases = map(Path, argv[1:])
        compare(output, cases)
    elif len(argv) == 5 and argv[0] == "compare-windows":
        output, *cases = map(Path, argv[1:])
        compare_windows(output, cases)
    else:
        raise ValueError("Usage: credit_ab.py check CASE | {compare|compare-windows} OUTPUT CASE...")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (KeyError, OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
