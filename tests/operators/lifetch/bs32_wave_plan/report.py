# SPDX-License-Identifier: Apache-2.0
"""Check matched workloads and export MR55 wave-plan traces."""

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from mr55_business_trace import BusinessTrace, write_json
from msprof_blocks import export_hardware

KV_BYTES_PER_GET = 656
TRACE_WORD_MASK = 0xffff
TERMINAL_ARMS = {"global_posted", "independent_cq", "late_heavy", "heavy_first",
                 "packet_1024", "packet_2048", "heavy_balanced", "heavy_combined"}
POST_TAIL_ARMS = {"heavy_first", "heavy_balanced", "heavy_combined"}
STANDARD_ARMS = {"main", "standard_p4", "standard_w8"}
STOCK_ARMS = {"main", "standard_p4"}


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
    if report["wave_plan_enabled"] != (arm not in STOCK_ARMS):
        raise ValueError(f"{arm} did not record its requested route")
    owners = report.get("post_owners")
    if (owners is not None) != expect_owners:
        raise ValueError(f"{arm} did not record its requested ownership mode")
    observation = report["timing"]["prototype_with_update"]
    result = dict(score_aics=report["wave_score_aics"], row_order=report["row_order"],
                  batch_per_round=report["batch_per_round"], post_aivs=report["post_aiv_count"],
                  miss_percent=report["miss_percent"],
                  kv_ready_p50_us=observation["p50_us"],
                  kv_ready_p95_us=percentile(observation["samples_us"], 0.95),
                  unique_get=sum(report["v2_misses"]))
    if "terminal_mode" in report:
        result["terminal_mode"] = report["terminal_mode"]
    if owners is not None:
        result["post_owners"] = owners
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


def aiv_lanes(row, wave_plan_enabled):
    group = row["service"] - 1
    first_aiv = 60 - 4 * group if wave_plan_enabled else 48 + 4 * group
    return row.get("post_aivs", range(first_aiv, first_aiv + 4))


def sender_fields(queries, row_get, terminal_mode):
    if not terminal_mode:
        return [(row_get, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)]
    return [tuple((q[14] >> shift) & TRACE_WORD_MASK for shift in (16, 32, 48))
            for q in queries]


def post_phases(phase):
    if phase[11] and not 0 < phase[10] <= phase[11]:
        raise ValueError("Credit wait must follow WQE preparation")
    for name, begin, end in (("WQE preparation envelope", 9, 10), ("Wait in-flight CQ credit", 11, 12)):
        start, stop = phase[begin], phase[end]
        if start or stop:
            if not 0 < phase[3] <= start <= stop <= phase[4]:
                raise ValueError(f"Invalid {name} stamps: {start} → {stop}")
            yield name, start, stop


def post_phase_summary(stamps, ticks):
    durations = {"WQE preparation envelope": [], "Wait in-flight CQ credit": []}
    latest = None
    latest_sender = None
    for row, phases in zip(stamps["rows"], stamps["raw"]):
        for query, phase in enumerate(phases):
            measured = {name: (end - begin) / ticks for name, begin, end in post_phases(phase)}
            for name, duration in measured.items():
                durations[name].append(duration)
            item = dict(request=row["request"], wave=row["round"], post_group=row["service"],
                        query=query, post_done_tick=phase[4], duration_us=measured)
            if latest is None or phase[4] > latest["post_done_tick"]:
                latest = item
            if phase[13] and (latest_sender is None or phase[4] > latest_sender["post_done_tick"]):
                latest_sender = item
    return dict(last_post_lane=latest, last_sender_post=latest_sender, phases={
        name: dict(count=len(values), p50_us=median(values) if values else None,
                   max_us=max(values) if values else None) for name, values in durations.items()})


def payload_metric():
    return dict(requests=0, unique_get=0, kv_bytes=0,
                get_bytes_without_doorbell_at_score_end=0, first_wqe_tick=None,
                last_post_tick=0, last_payload_post_tick=None, cq_observed_tick=None)


def extend_payload(metric, get, start, posted, done, score_end):
    metric["unique_get"] += get
    metric["kv_bytes"] += get * KV_BYTES_PER_GET
    metric["last_post_tick"] = max(metric["last_post_tick"], posted)
    if get:
        previous = metric["first_wqe_tick"]
        metric["first_wqe_tick"] = start if previous is None else min(previous, start)
        previous = metric["last_payload_post_tick"]
        metric["last_payload_post_tick"] = posted if previous is None else max(previous, posted)
        if start > score_end:
            metric["get_bytes_without_doorbell_at_score_end"] += get * KV_BYTES_PER_GET
        if done is not None:
            metric["cq_observed_tick"] = max(metric["cq_observed_tick"] or 0, done)


def transport_diagnostics(stamps, total_get, ticks_per_us, terminal_mode=0, wave_plan_enabled=False,
                          terminal_trial=False):
    """Rebuild payload and the device-observed Jetty drain envelope from V2 stamps."""
    rows = stamps["rows"]
    origin = min(q[7] for row in stamps["raw"] for q in row)
    score_end = max(row["ready_at"] for row in rows)
    final_wave = max(row["round"] for row in rows)
    scopes = {"post_group": {}, "score_wave": {}, "post_lane": {}}
    if terminal_trial:
        scopes["final_wave_lane"] = {}
    payload_events = []
    for row, queries in zip(rows, stamps["raw"]):
        get = row["misses"]
        if not isinstance(get, int) or get < 0 or len(queries) != 4:
            raise ValueError("Invalid trace Get count")
        group_id, wave_id = row["service"], row["round"]
        group = scopes["post_group"].setdefault(group_id, payload_metric())
        wave = scopes["score_wave"].setdefault(wave_id, payload_metric())
        for scope in (group, wave):
            scope["requests"] += 1
            scope["last_post_tick"] = max(scope["last_post_tick"], row["published_at"])

        # Legacy traces have Q0 as the sole sender. Terminal trials may use
        # multiple Jettys on W8 and observe a CQ before another group Posts.
        senders = sender_fields(queries, get, terminal_mode)
        if sum(count for count, _, _ in senders) != get:
            raise ValueError(f"Sender WQE counts disagree with request {row['request']} Get count")
        for aiv, phase, (count, max_packet, packets) in zip(aiv_lanes(row, wave_plan_enabled), queries, senders):
            if not count:
                continue
            start, posted, done = (phase[i] - origin for i in (13, 4, 5))
            if not phase[13] or not 0 <= start <= posted <= done or done == start:
                raise ValueError(f"Invalid WQE/CQ span for request {row['request']} AIV {aiv}")
            payload_events.append((posted, group_id, count * KV_BYTES_PER_GET))
            extend_payload(group, count, start, posted, done, score_end)
            extend_payload(wave, count, start, posted,
                           done if terminal_trial and wave_id == final_wave else None, score_end)
            lane = scopes["post_lane"].setdefault(aiv, dict(post_group=group_id, **payload_metric()))
            lane["requests"] += 1
            extend_payload(lane, count, start, posted, done, score_end)
            if terminal_trial and wave_id == final_wave:
                tail_lane = scopes["final_wave_lane"].setdefault(aiv, dict(post_group=group_id, **payload_metric()))
                tail_lane["requests"] += 1
                extend_payload(tail_lane, count, start, posted, done, score_end)
            cap = terminal_mode >> 16
            if terminal_trial and cap and wave_id == final_wave:
                if (not 0 < max_packet <= min(cap, count) or not packets
                        or max_packet & (max_packet - 1)
                        or not packets <= count <= packets * max_packet):
                    raise ValueError(f"Invalid WQE packet metadata for request {row['request']} AIV {aiv}")
                for metric in (group, wave, lane, tail_lane):
                    metric["packet_count"] = metric.get("packet_count", 0) + packets
                    metric["max_packet_wqes"] = max(metric.get("max_packet_wqes", 0), max_packet)

    groups = scopes["post_group"].values()
    total_bytes = sum(g["kv_bytes"] for g in groups)
    if sum(g["unique_get"] for g in groups) != total_get:
        raise ValueError("Trace Get counts disagree with the measured workload")
    active = [g for g in groups if g["kv_bytes"]]
    batch = dict(unique_get=total_get, kv_bytes=total_bytes,
                 first_wqe_tick=min((g["first_wqe_tick"] for g in active), default=None),
                 cq_observed_tick=max((g["cq_observed_tick"] for g in active), default=None))
    if active:
        batch["last_payload_post_tick"] = max(g["last_payload_post_tick"] for g in active)
    for metric in [batch, *(metric for scope in scopes.values() for metric in scope.values())]:
        start, done = metric["first_wqe_tick"], metric["cq_observed_tick"]
        duration = (done - start) / ticks_per_us if done is not None else None
        metric["wqe_to_observed_cq_us"] = duration
        metric["effective_payload_gb_per_s"] = metric["kv_bytes"] / (duration * 1000) if duration else None
        metric["payload_post_to_observed_cq_us"] = (
            (done - metric["last_payload_post_tick"]) / ticks_per_us if done is not None else None)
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
        view.span(f"AIV {aiv:02d}", "Score shard",
                  shard["start_at"], shard["published_at"], request_id=order[index],
                  wave=index // report["batch_per_round"] + 1, aiv=aiv, paired_aic_inferred=aiv // 2)
    origin = min(q[7] for row in stamps["raw"] for q in row)
    terminal = {}
    topk_activity = Counter()
    for index, (row, queries) in enumerate(zip(stamps["rows"], stamps["raw"])):
        lanes = aiv_lanes(row, report["wave_plan_enabled"])
        senders = sender_fields(queries, row["misses"], report.get("terminal_mode", 0))
        for query, (aiv, phase, sender) in enumerate(zip(lanes, queries, senders)):
            track = f"AIV {aiv:02d}"
            args = dict(request_id=order[index], wave=row["round"], query=query,
                        aiv=aiv, post_group=row["service"], unique_get=row["misses"],
                        queue_us=row["queue"] / ticks_per_us, dispatch_us=row["dispatch"] / ticks_per_us)
            for name, begin, end in (
                ("Top2048", 1, 2), ("LIDU", 2, 3), ("Validate and Post", 3, 4),
            ):
                view.span(track, name, phase[begin] - origin, phase[end] - origin, **args)
            if stamps.get("terminal_post_phase_stamps"):
                for name, start, stop in post_phases(phase):
                    view.span(track, name, start - origin, stop - origin, **args)
            topk_activity[phase[1] - origin] += 1
            topk_activity[phase[2] - origin] -= 1
            if phase[13]:
                tick = phase[13] - origin
                count, max_packet, packets = sender
                view.span(track, "First WQE", tick, tick, sender_get=count,
                          max_packet_wqes=max_packet, packet_count=packets, **args)
            terminal.setdefault(aiv, []).append(phase)
    for aiv, phases in sorted(terminal.items()):
        post, cq, commit = (max(phase[i] for phase in phases) - origin for i in (4, 5, 6))
        track = f"AIV {aiv:02d}"
        view.span(track, "Last Post timestamp to CQ done", post, cq, aiv=aiv,
                  scope="completion observation envelope")
        view.span(track, "CQ done to last commit timestamp", cq, commit, aiv=aiv)
    active = 0
    for tick, change in sorted(topk_activity.items()):
        if change:
            active += change
            view.events.append(dict(ph="C", name="Top2048 active AIVs", pid=pid, tid=0,
                                    ts=tick / ticks_per_us, args=dict(cores=active)))
    batch = transport["batch"]
    traffic = [("Batch KV payload", batch)]
    traffic.extend((f"Post G{group} KV payload", metric) for group, metric in transport["post_group"].items())
    traffic.extend((f"AIV {lane:02d} KV payload", metric) for lane, metric in transport["post_lane"].items())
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


def load_terminal_manifest(path):
    manifest = json.loads(path.read_text())
    plans = manifest["arms"]
    comparisons = manifest["comparisons"]
    if (not isinstance(plans, dict) or len(plans) < 2 or set(plans) - (TERMINAL_ARMS | STANDARD_ARMS)
            or not isinstance(comparisons, list) or not comparisons):
        raise ValueError("Invalid terminal A/B arm manifest")
    for pair in comparisons:
        if (not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]
                or any(arm not in plans for arm in pair)):
            raise ValueError("Invalid terminal A/B comparison")
    if set(arm for pair in comparisons for arm in pair) != set(plans):
        raise ValueError("Each terminal arm must belong to an explicit comparison")
    if STANDARD_ARMS & plans.keys():
        from standard_trial_plan import manifest as standard_manifest

        expected = standard_manifest(plans.get("main", {}).get("fixture_miss_percent"))
        if plans != expected["arms"] or comparisons != expected["comparisons"]:
            raise ValueError("Expected documented P8/16, stock P4/16 and seven-group W8 with the same uniform miss rate")
    if {"heavy_balanced", "heavy_combined"} & plans.keys():
        if (plans.keys() != POST_TAIL_ARMS
                or comparisons != [["heavy_first", "heavy_balanced"], ["heavy_balanced", "heavy_combined"]]):
            raise ValueError("Expected the isolated W8 Post tail comparisons")
        baseline, balanced, combined = (plans[name] for name in
                                        ("heavy_first", "heavy_balanced", "heavy_combined"))
        if (baseline["terminal_mode"] != 1 or balanced != {**baseline, "post_owners": balanced["post_owners"]}
                or combined != {**balanced, "terminal_mode": 3}):
            raise ValueError("Post tail comparisons must isolate owner mapping and then descriptor preload")
    return plans, [tuple(pair) for pair in comparisons]


def check_terminal_trial(arm, report, decision):
    if (report["batch"], report["history"], report["resident"], report["batch_per_round"]) != (
            32, 131072, 16384, decision.get("batch_per_round", 4)):
        raise ValueError(f"{arm} did not use the BS32 H128K terminal fixture")
    row_misses = decision["row_misses"]
    miss_percent = decision.get("fixture_miss_percent", 10 if row_misses is None else
                                sum(row_misses) / len(row_misses))
    if row_misses is None:
        row_misses = [miss_percent] * 32
    if (report["row_order"] != decision["row_order"] or report["miss_percent"] != miss_percent
            or report["row_miss_percent"] != row_misses
            or report.get("terminal_mode", 0) != decision["terminal_mode"]):
        raise ValueError(f"{arm} worker did not use the prescribed terminal fixture/mode")


def hardware_profiles(root, destination, reports, require_msprof, ticks, selected_arm=None):
    manifest = root / "msprof_arms.txt"
    if not manifest.is_file():
        if require_msprof:
            raise ValueError("Missing msprof arm manifest. Capture with run_a5.sh --msprof.")
        return {}
    selected = manifest.read_text().split()
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Invalid msprof arm manifest")
    if selected_arm is not None:
        if selected_arm not in selected:
            raise ValueError(f"{selected_arm} was not requested for msprof")
        selected = [selected_arm]
    if set(selected) - reports.keys():
        raise ValueError("MSProf manifest refers to an unknown arm")
    results = {}
    for arm in selected:
        try:
            failed = root / arm / "msprof_capture_error.txt"
            if failed.is_file():
                raise ValueError(failed.read_text().strip())
            paths = list((root / arm / "msprof_capture").glob("miss*/case-b32/report.json"))
            if len(paths) != 1 or not paths[0].with_name("v2_timeline.json").is_file():
                raise ValueError("No unique completed diagnostic report under msprof_capture")
            profile_path, = paths
            timeline = profile_path.with_name("v2_timeline.json")
            profiled = json.loads(profile_path.read_text())
            fields = ("execution", "correctness", "v2_output_reference", "batch", "history", "resident",
                      "batch_per_round", "wave_score_aics", "post_aiv_count", "row_order", "miss_percent",
                      "fixture_sha256",
                      "v2_score_keys_sha256", "topk_set_sha256", "v2_get_token_sha256", "v2_misses")
            reference = reports[arm][0]
            mismatch = [key for key in fields if key not in profiled or profiled[key] != reference.get(key)]
            mismatch.extend(key for key in ("post_owners", "terminal_mode", "row_miss_percent")
                            if profiled.get(key) != reference.get(key))
            if mismatch:
                raise ValueError(f"Profiled replay differs from timing fixture: {', '.join(mismatch)}")
            stamps = json.loads(timeline.read_text())
            transport, payload = transport_diagnostics(
                stamps, sum(profiled["v2_misses"]), ticks, profiled.get("terminal_mode", 0),
                profiled["wave_plan_enabled"], terminal_trial=arm in TERMINAL_ARMS or arm in STANDARD_ARMS)
            events = business_trace(arm, 1, profiled, stamps, ticks, transport, payload)
            arm_output = destination / arm
            arm_output.mkdir(parents=True, exist_ok=True)
            profiled_business = arm_output / "v2_profiled_business_trace.json"
            profiled_business.write_text(json.dumps(dict(traceEvents=events, displayTimeUnit="us",
                metadata=dict(time_zero="first business Score stamp in the marked replay")),
                separators=(",", ":")) + "\n")
            result = export_hardware(root / arm / "msprof", arm_output, timeline)
            result["profiled_business_trace"] = str(profiled_business)
            if not result["coverage_complete"]:
                print(f"{arm}: hardware core coverage {result['observed_cores']}, "
                      f"expected {result['expected_cores']}", file=sys.stderr)
            results[arm] = result
        except (KeyError, OSError, ValueError) as error:
            results[arm] = dict(error=str(error))
            print(f"{arm}: {error}", file=sys.stderr)
    return results


def check_plan(arm, report, decision):
    if (report["wave_score_aics"], report["post_owners"], report["post_aiv_count"]) != (
            decision["score_aics"], decision["post_owners"], 64 - 2 * decision["score_aics"][-1]):
        raise ValueError(f"{arm} worker did not use the persisted Score and Post plan")


def trace_clock():
    ticks = float(os.environ.get("KVIP_A5_TRACE_TICKS_PER_US", "1000"))
    if not math.isfinite(ticks) or ticks <= 0:
        raise ValueError("Expected a positive trace clock rate")
    return ticks


def export_msprof_arm(root, destination, arm):
    plans, _ = load_terminal_manifest(root / "terminal_ab_plans.json")
    if arm not in plans:
        raise ValueError(f"{arm} is missing from the paired trial manifest")
    decision = plans[arm]
    report = load(root, arm, decision["post_owners"] is not None)
    check_plan(arm, report[0], decision)
    check_terminal_trial(arm, report[0], decision)
    result = hardware_profiles(root, destination, {arm: report}, True, trace_clock(), arm)[arm]
    status = destination / arm / "msprof_export.json"
    status.parent.mkdir(parents=True, exist_ok=True)
    write_json(status, result)
    if "hardware_trace" in result:
        print(f"HARDWARE_TRACE arm={arm} cores={result['observed_cores']} path={result['hardware_trace']}")
    return 0 if result.get("coverage_complete") else 1


def main(root, require_trace=False, output_dir=None, ub_csv=None, require_msprof=False, business_only=False):
    if business_only and require_msprof:
        raise ValueError("Choose business-only reporting or require msprof coverage")
    destination = output_dir or root
    decision_path = root / "joint_plan.json"
    grouped_path = root / "post_group_ab_plans.json"
    terminal_path = root / "terminal_ab_plans.json"
    terminal_trial = terminal_path.is_file()
    planned = {}
    if terminal_trial:
        if grouped_path.exists() or decision_path.exists() or (root / "bucket").exists():
            raise ValueError("Terminal A/B manifest conflicts with another experiment")
        planned, comparisons = load_terminal_manifest(terminal_path)
        arms = list(planned)
    elif grouped_path.is_file():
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
    standard_trial = terminal_trial and planned.keys() == STANDARD_ARMS
    reports = {arm: load(root, arm, planned.get(arm, {}).get("post_owners") is not None) for arm in arms}
    if not terminal_trial:
        if (reports["main"][0]["wave_score_aics"] != [32] + [24] * 7 or
                ("fixed" in reports and reports["fixed"][0]["wave_score_aics"] != [32] + [24] * 7)):
            raise ValueError("Fixed control must use 32 followed by 24")
        if any(reports[arm][0]["row_order"] != list(range(32)) for arm in arms if arm != "bucket"):
            raise ValueError("Reordered requests are reserved for the separate bucket contrast")
        primary, other = arms[1:3]
        comparisons = [("main", primary), (primary, other), ("main", other)]
        if "bucket" in reports:
            comparisons.append(("staged", "bucket"))
    for arm, decision in planned.items():
        report = reports[arm][0]
        check_plan(arm, report, decision)
        if terminal_trial:
            check_terminal_trial(arm, report, decision)
    if "bucket" in reports and reports["bucket"][0]["wave_score_aics"] != reports["staged"][0]["wave_score_aics"]:
        raise ValueError("Bucket must use the staged arm's Score plan")
    fields = ("batch", "history", "resident", "miss_percent", "batch_per_round",
              "fixture_sha256", "v2_score_keys_sha256", "topk_set_sha256",
              "v2_get_token_sha256", "v2_misses")
    if terminal_trial:
        fields += ("row_miss_percent",)
    if standard_trial:
        # P8 vs P4 is the intended control variable. Each arm was already
        # checked against its pinned wave width above.
        fields = tuple(field for field in fields if field != "batch_per_round")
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
    if planned.keys() == POST_TAIL_ARMS:
        summary["post_tail_model"] = json.loads(terminal_path.read_text()).get("model")
    destination.mkdir(parents=True, exist_ok=True)
    ticks = trace_clock()
    traces = [arm for arm in arms if reports[arm][2] is not None]
    if traces or require_trace:
        if traces != arms:
            raise ValueError("Per-core traces must be collected on every arm")
        events = []
        csv_rows = []
        for pid, arm in enumerate(arms, 1):
            report, result, stamps = reports[arm]
            transport, payload_events = transport_diagnostics(
                stamps, result["unique_get"], ticks, report.get("terminal_mode", 0),
                report["wave_plan_enabled"], terminal_trial=terminal_trial)
            result["transport"] = transport
            if terminal_trial:
                waves = transport["score_wave"]
                result["final_wave_transport"] = waves[max(waves)]
                groups = transport["post_group"].values()
                last_post = result["trace_ticks"]["last_post_done"]
                result["trace_ticks"]["groups_with_cq_before_batch_last_post"] = sum(
                    g["cq_observed_tick"] is not None and g["cq_observed_tick"] < last_post for g in groups)
            if stamps.get("terminal_post_phase_stamps"):
                result["post_phase_diagnostics"] = post_phase_summary(stamps, ticks)
            events.extend(business_trace(arm, pid, report, stamps, ticks, transport, payload_events))
            for scope in ("post_group", "score_wave", "post_lane", "final_wave_lane"):
                if scope not in transport:
                    continue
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
    hardware = {} if business_only else hardware_profiles(root, destination, reports, require_msprof, ticks)
    if hardware:
        summary["hardware_profiles"] = hardware
    write_json(destination / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    success = all(arm["workload_match"] for arm in comparisons_results.values())
    hardware_ok = all("error" not in result and (result["coverage_complete"] or not require_msprof)
                      for result in hardware.values())
    return 0 if success and hardware_ok else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--require-trace", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--ub-csv", type=Path, help="Optional CANN port-bandwidth CSV on a separate clock")
    parser.add_argument("--require-msprof", action="store_true")
    parser.add_argument("--business-only", action="store_true")
    parser.add_argument("--export-msprof-arm")
    args = parser.parse_args()
    if args.export_msprof_arm:
        raise SystemExit(export_msprof_arm(args.root, args.output_dir or args.root, args.export_msprof_arm))
    raise SystemExit(main(args.root, args.require_trace, args.output_dir, args.ub_csv,
                          args.require_msprof, args.business_only))
