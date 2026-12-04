# SPDX-License-Identifier: Apache-2.0
"""Check matched workloads and export MR55 wave-plan traces."""

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from mr55_business_trace import BusinessTrace

KV_BYTES_PER_GET = 656


def percentile(values, p):
    values = sorted(values)
    if not values or any(not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError("A/B times must be positive device samples")
    position = p * (len(values) - 1)
    a = int(position)
    b = min(a + 1, len(values) - 1)
    return values[a] + (position - a) * (values[b] - values[a])


def load(root, arm, expect_owners):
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
    if (owners is not None) != expect_owners:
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
        order = report["row_order"]
        if ([row["request"] for row in rows] != list(range(1, 33)) or
                [row["misses"] for row in rows] != [report["v2_misses"][row] for row in order]):
            raise ValueError(f"{arm} diagnostic Get counts disagree with the measured per-request workload")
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


def transport_diagnostics(stamps, total_get, ticks_per_us):
    """Rebuild payload and the device-observed Jetty drain envelope from V2 stamps."""
    rows = stamps["rows"]
    origin = min(q[7] for row in stamps["raw"] for q in row)
    score_end = max(row["ready_at"] for row in rows)
    scopes = {"post_group": {}, "score_wave": {}}
    payload_events = []
    for row, queries in zip(rows, stamps["raw"]):
        get = row["misses"]
        if not isinstance(get, int) or get < 0:
            raise ValueError("Invalid trace Get count")
        payload = get * KV_BYTES_PER_GET
        q0 = queries[0]
        # Q0 submits to the group's Jetty and observes its CQ drain. There is
        # a whole-batch Posted barrier before that drain; the stamp is an
        # observation of completion and can be later than the wire completion.
        start = q0[13] - origin if get else None
        done = q0[5] - origin if get else None
        posted = row["published_at"]
        if get and (not q0[13] or not 0 <= start <= posted <= done or done == start):
            raise ValueError(f"Invalid WQE/CQ span for request {row['request']}")
        if get:
            payload_events.append((posted, row["service"], payload))
        for scope, key in (("post_group", row["service"]), ("score_wave", row["round"])):
            group = scopes[scope].setdefault(key, dict(requests=0, unique_get=0, kv_bytes=0,
                get_bytes_without_doorbell_at_score_end=0, first_wqe_tick=None,
                last_post_tick=0, cq_observed_tick=None))
            group["requests"] += 1
            group["unique_get"] += get
            group["kv_bytes"] += payload
            group["last_post_tick"] = max(group["last_post_tick"], posted)
            if get:
                before = group["first_wqe_tick"]
                group["first_wqe_tick"] = start if before is None else min(before, start)
                if start > score_end:
                    group["get_bytes_without_doorbell_at_score_end"] += payload
                if scope == "post_group":
                    group["cq_observed_tick"] = max(group["cq_observed_tick"] or 0, done)

    groups = scopes["post_group"].values()
    total_bytes = sum(g["kv_bytes"] for g in groups)
    if sum(g["unique_get"] for g in groups) != total_get:
        raise ValueError("Trace Get counts disagree with the measured workload")
    active = [g for g in groups if g["kv_bytes"]]
    batch = dict(unique_get=total_get, kv_bytes=total_bytes,
                 first_wqe_tick=min((g["first_wqe_tick"] for g in active), default=None),
                 cq_observed_tick=max((g["cq_observed_tick"] for g in active), default=None))
    for metric in [batch, *groups]:
        start, done = metric["first_wqe_tick"], metric["cq_observed_tick"]
        duration = (done - start) / ticks_per_us if start is not None else None
        metric["wqe_to_observed_cq_us"] = duration
        metric["effective_payload_gb_per_s"] = metric["kv_bytes"] / (duration * 1000) if duration else None
    return dict(batch=batch, **scopes), sorted(payload_events)


def business_trace(arm, pid, report, stamps, ticks_per_us, transport, payload_events):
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
    batch = transport["batch"]
    traffic = [("Batch KV payload", batch)]
    traffic.extend((f"Post G{group} KV payload", metric) for group, metric in transport["post_group"].items())
    for track, metric in traffic:
        if metric["kv_bytes"]:
            rate = metric["effective_payload_gb_per_s"]
            label = f"{metric['kv_bytes']:,} B · {rate:.2f} GB/s effective"
            view.span(track, label, metric["first_wqe_tick"], metric["cq_observed_tick"], **metric)
    for wave, metric in transport["score_wave"].items():
        if metric["kv_bytes"]:
            track = "Score wave KV payload"
            # Several waves may submit simultaneously. Use distinct tracks to
            # keep overlapping request ranges visible in Perfetto.
            view.span(f"{track} W{wave}", f"W{wave} · {metric['kv_bytes']:,} B",
                      metric["first_wqe_tick"], metric["last_post_tick"], **metric)
    cumulative = {}
    for tick, group, payload in payload_events:
        cumulative[group] = cumulative.get(group, 0) + payload
        view.events.append(dict(ph="C", name=f"Post G{group} payload submitted (bytes)",
                                pid=pid, tid=0, ts=tick / ticks_per_us,
                                args=dict(bytes=cumulative[group])))
    return view.events


def export_ub_ports(path, destination):
    """Keep msprof port samples on their own capture clock."""
    rx, tx = "UBRxPortBandWidth(MB/s)", "UBTxPortBandWidth(MB/s)"
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"Device_id", "PortId", "TimeStamp", rx, tx}
        if reader.fieldnames is None or not required <= set(reader.fieldnames):
            raise ValueError("Expected a CANN ub_*.csv file")
        samples = []
        for row in reader:
            time = float(row["TimeStamp"])
            values = {name: float(row[field]) for name, field in (("RX (MB/s)", rx), ("TX (MB/s)", tx))
                      if row[field] not in ("", "N/A")}
            if not math.isfinite(time) or any(not math.isfinite(v) or v < 0 for v in values.values()):
                raise ValueError("Invalid UB bandwidth sample")
            if values:
                samples.append((time, row["Device_id"], row["PortId"], values))
    if not samples:
        raise ValueError("No UB port samples in the requested CSV")
    samples.sort(key=lambda item: item[0])
    origin = samples[0][0]
    events = [dict(ph="M", name="process_name", pid=1, tid=0,
                   args=dict(name="msprof UB hardware bandwidth (capture clock)"))]
    for stamp, device, port, values in samples:
        events.append(dict(ph="C", pid=1, tid=0, name=f"Device {device} UB port {port}",
                           ts=stamp - origin, args=values))
    trace_path = destination / "ub_port_trace.json"
    trace_path.write_text(json.dumps(dict(traceEvents=events, displayTimeUnit="us")) + "\n")
    return str(trace_path)


def main(root, require_trace=False, output_dir=None, ub_csv=None):
    destination = output_dir or root
    decision_path = root / "joint_plan.json"
    grouped_path = root / "post_group_ab_plans.json"
    planned = {}
    if grouped_path.is_file():
        planned = json.loads(grouped_path.read_text())
        if set(planned) != {"g5_w4", "g7_w8"} or decision_path.exists():
            raise ValueError("Expected the two pinned Post group plans")
        arms = ["main", "g5_w4", "g7_w8"]
    elif decision_path.is_file():
        planned = {"joint": json.loads(decision_path.read_text())}
        arms = ["main", "staged", "joint"]
    else:
        arms = ["main", "fixed", "staged"]
    if (root / "bucket").is_dir():
        arms.append("bucket")
    reports = {arm: load(root, arm, arm in planned) for arm in arms}
    if (reports["main"][0]["wave_score_aics"] != [32] + [24] * 7 or
            ("fixed" in reports and reports["fixed"][0]["wave_score_aics"] != [32] + [24] * 7)):
        raise ValueError("Fixed control must use 32 followed by 24")
    if any(reports[arm][0]["row_order"] != list(range(32)) for arm in arms if arm != "bucket"):
        raise ValueError("Reordered requests are reserved for the separate bucket contrast")
    for arm, decision in planned.items():
        report = reports[arm][0]
        if (report["wave_score_aics"], report["post_owners"], report["post_aiv_count"]) != (
                decision["score_aics"], decision["post_owners"], 64 - 2 * decision["score_aics"][-1]):
            raise ValueError(f"{arm} worker did not use the persisted Score and Post plan")
    if "bucket" in reports and reports["bucket"][0]["wave_score_aics"] != reports["staged"][0]["wave_score_aics"]:
        raise ValueError("Bucket must use the staged arm's Score plan")
    fields = ("batch", "history", "resident", "miss_percent", "batch_per_round",
              "fixture_sha256", "v2_score_keys_sha256", "topk_set_sha256",
              "v2_get_token_sha256", "v2_misses")
    primary, other = arms[1:3]
    comparisons = [("main", primary), (primary, other), ("main", other)]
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
    destination.mkdir(parents=True, exist_ok=True)
    traces = [arm for arm in arms if reports[arm][2] is not None]
    if traces or require_trace:
        if traces != arms:
            raise ValueError("Per-core traces must be collected on every arm")
        ticks = float(os.environ.get("KVIP_A5_TRACE_TICKS_PER_US", "1000"))
        if not math.isfinite(ticks) or ticks <= 0:
            raise ValueError("Expected a positive trace clock rate")
        events = []
        csv_rows = []
        for pid, arm in enumerate(arms, 1):
            report, result, stamps = reports[arm]
            transport, payload_events = transport_diagnostics(stamps, result["unique_get"], ticks)
            result["transport"] = transport
            events.extend(business_trace(arm, pid, report, stamps, ticks, transport, payload_events))
            for scope in ("post_group", "score_wave"):
                for key, metric in transport[scope].items():
                    csv_rows.append(dict(arm=arm, scope=scope, id=key, **metric))
        trace_path = destination / "v2_business_trace.json"
        trace_path.write_text(json.dumps({"traceEvents": events, "displayTimeUnit": "us"},
                                         separators=(",", ":")) + "\n")
        transport_path = destination / "transport_payload.csv"
        fields = list(dict.fromkeys(field for row in csv_rows for field in row))
        with transport_path.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(csv_rows)
        summary.update(business_trace=str(trace_path), transport_payload=str(transport_path), ticks_per_us=ticks)
    if ub_csv is not None:
        summary["ub_port_trace"] = export_ub_ports(ub_csv, destination)
    (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if all(arm["workload_match"] for arm in comparisons_results.values()) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--require-trace", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--ub-csv", type=Path, help="Optional CANN port-bandwidth CSV on a separate clock")
    args = parser.parse_args()
    raise SystemExit(main(args.root, args.require_trace, args.output_dir, args.ub_csv))
