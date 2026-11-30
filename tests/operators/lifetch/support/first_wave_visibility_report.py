# SPDX-License-Identifier: Apache-2.0
"""Relate observed W4 prefetch CQ readiness to private first GETs in one staged G7 BS32 graph."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
from statistics import mean, median
from tempfile import NamedTemporaryFile

from large_batch_placement import field, placement
from large_matrix_staged_report import compare_visibility_reference


SCHEMA = "w4_private_post_poll_success_attempt128_4x8_v1"
FORMAT = "large_q4_first_wave_visibility_v1"
POINTS = ("before_post", "before_poll", "after_128_failed", "after_success")
SLICE = (0, 1, 3, 2)
STATUS = ("unsampled", "not_visible", "visible", "retired", "no_fourth_window", "unknown")
READY = {"visible", "retired"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def add_snapshots(call, plane, stamps, extra, seen, mhz):
    """Validate native u64 evidence before converting ticks to the staged call's time axis."""
    require(len(plane) == len(call["rows"]), "Missing visibility rows")
    origin = call["origin_tick"]
    for row in call["rows"]:
        r = row["row"]
        require(len(plane[r]) == 4, f"Missing visibility lanes in R{r}")
        anchors = {tuple(x[5:8]) for x in extra[r]}
        require(len(anchors) == 1, f"R{r}: private lanes disagree on immutable W4 CQ anchor")
        initial_cursor, initial_count, binding = anchors.pop()
        require(binding in (1,4,5) and initial_cursor >= 0
                and initial_count == sum(n > 0 for n in row["windows"])
                and (binding == 5 or (binding == 1) == bool(row["windows"][3])),
                f"R{r}: invalid immutable W4 CQ anchor")
        row["w4_anchor"] = dict(cursor=initial_cursor, count=initial_count, binding=binding)
        for q, lane in enumerate(row["queries"]):
            raw = plane[r][q]
            label = f"R{r} Q{q+1}"
            require(len(raw) == 32, f"{label}: wrong visibility plane layout")
            if not lane["batches"]:
                require(not any(raw), f"{label}: empty Q has visibility clocks")
                lane["w4_snapshots"] = []
                continue
            x = extra[r][q]
            bounds = ((stamps[r][q][0], x[8]), (x[9], x[10]), (x[10], seen[r][q][0]),
                      (seen[r][q][0], stamps[r][q][10]))
            samples = []
            known_ready = False
            for i, point, (lo, hi) in zip(SLICE, POINTS, bounds, strict=True):
                record = raw[i*8:i*8+8]
                if point == "after_128_failed" and not any(record):
                    samples.append(dict(point=point, status="not_sampled"))
                    continue
                begin, end, status, pending, cursor, seq, word, depth = record
                require(lo <= begin <= end <= hi and 1 <= status <= 5,
                        f"{label} {point}: missing, unordered or unknown snapshot ABI")
                if status in (1, 2, 3):
                    require(binding == 1 and 0 <= initial_cursor and 0 < initial_count <= 4,
                            f"{label} {point}: missing initial W4 CQ anchor")
                if status in (1, 2):
                    require(cursor == initial_cursor and pending == initial_count,
                            f"{label} {point}: cursor or count differs from initial W4 CQ anchor")
                    require(row["windows"][3] > 0 and 0 < pending <= 4 and depth > pending
                            and cursor >= 0 and seq == cursor+pending-1 and 0 <= word <= 0xffffffff,
                            f"{label} {point}: invalid CQ cursor or active window")
                    visible = ((word >> 2) & 1) != ((seq // depth) & 1)
                    require(visible == (status == 2) and not (visible and word >> 16),
                            f"{label} {point}: CQ owner or status differs from device classification")
                if status == 3:
                    require(row["windows"][3] > 0 and pending == 0 and cursor == initial_cursor+initial_count,
                            f"{label} {point}: invalid retirement")
                if status == 4:
                    require(row["windows"][3] == 0 and binding == 4, f"{label} {point}: fourth window sent tokens")
                require(not (known_ready and status == 1), f"{label} {point}: fourth-window readiness reversed")
                state = STATUS[status]
                known_ready = known_ready or state in READY
                samples.append(dict(point=point, status=state, begin_us=round((begin-origin)/mhz, 4),
                                    end_us=round((end-origin)/mhz, 4), pending=pending,
                                    cursor=cursor, sequence=seq, cqe_word=word, depth=depth))
            lane["w4_snapshots"] = samples
    call["first_wave_visibility_schema"] = SCHEMA


def summarize_call(call):
    require(call.get("first_wave_visibility_schema") == SCHEMA, "Mixed or missing per-call visibility schema")
    rows = call["rows"]
    require(len(rows) == 32 and sorted(r["row"] for r in rows) == list(range(32)), "Incomplete BS32 rows")
    samples = []
    lanes = []
    counts = {p: Counter() for p in POINTS}
    row_states = {p: {} for p in POINTS}
    for row in rows:
        require([q["query"] for q in row["queries"]] == [1, 2, 3, 4], "Incomplete Q coverage")
        for q in row["queries"]:
            obs = q.get("w4_snapshots")
            require(isinstance(obs, list), "Missing visibility evidence on a private Q")
            if not q["batches"]:
                require(not obs, "Empty Q carries visibility evidence")
                continue
            require(len(obs) == 4 and tuple(s["point"] for s in obs) == POINTS,
                    "Mixed or partial snapshot record")
            b = q["batches"][0]
            bounds = ((q["entry_us"], b["post_begin_us"]), (b["post_end_us"], b["first_poll_us"]),
                      (b["first_poll_us"], b["cq_seen_us"]), (b["cq_seen_us"], q["exit_us"]))
            for s, (lo, hi) in zip(obs, bounds, strict=True):
                state, point = s["status"], s["point"]
                if point == "after_128_failed" and state == "not_sampled":
                    require(set(s) == {"point", "status"}, "Unexpected payload in unsampled threshold")
                    counts[point][state] += 1
                    continue
                require(state in STATUS[1:] and lo <= s["begin_us"] <= s["end_us"] <= hi,
                        "Invalid recorded snapshot or released schema")
                counts[point][state] += 1
                row_states[point].setdefault(row["row"], set()).add(state)
                samples.append((row["row"], s))
            lanes.append((row, q))
    require(lanes, "No private first GETs to diagnose")
    first_seen = min(q["batches"][0]["cq_seen_us"] for _, q in lanes)
    last_first_poll = max(q["batches"][0]["first_poll_us"] for _, q in lanes)
    ties = call["last_finishing"]["ties"]
    require(ties, "Missing last-exit identity")
    latest_exit = max(q["exit_us"] for r in rows for q in r["queries"])
    require(all(0 <= r < 32 and 1 <= q <= 4 and
                next(row for row in rows if row["row"] == r)["queries"][q-1]["exit_us"] == latest_exit
                for r, q in ties), "Last-exit row/Q inconsistent with saved clocks")
    team_ids = sorted({r["team"] for r in rows if r["row"] in {t[0] for t in ties}})
    critical = []
    for team in team_ids:
        group = [(r, q) for r, q in lanes if r["team"] == team]
        if not group:
            critical.append(dict(team=team, private_cq=False))
            continue
        closing = max(q["batches"][-1]["cq_seen_us"] for _, q in group)
        for r, q in group:
            if q["batches"][-1]["cq_seen_us"] != closing:
                continue
            b = q["batches"][0]
            obs = q["w4_snapshots"]
            private_seen = b["cq_seen_us"]
            # A positive or already-retired observation ending before success is a conservative
            # upper bound for W4 readiness. A post-success peek cannot date that transition.
            ready_ends = [s["end_us"] for rr, s in samples if rr == r["row"] and s["status"] in READY
                          and s["end_us"] <= private_seen]
            upper = min(ready_ends) if ready_ends else None
            remaining = None if upper is None else private_seen-max(upper, b["first_poll_us"])
            critical.append(dict(team=team, row=r["row"], role=r["role"], query=q["query"], private_cq=True,
                                 w4_status=[s["status"] for s in obs], first_poll_us=b["first_poll_us"],
                                 first_seen_us=private_seen, post_to_first_poll_us=b["first_poll_us"]-b["post_end_us"],
                                 first_poll_to_seen_us=private_seen-b["first_poll_us"],
                                 w4_ready_by_us=upper, time_after_own_w4_ready_and_first_poll_us=remaining,
                                 own_w4_still_missing_after_first_private_success=obs[-1]["status"] == "not_visible"))
    active = {r["row"] for r in rows if r["windows"][3]>0}
    ready = {r for r,s in samples if r in active and s["status"] in READY and s["end_us"] <= first_seen}
    pending = {r for r,s in samples if r in active and s["status"]=="not_visible" and s["begin_us"] >= first_seen}
    require(ready.isdisjoint(pending), "Inconsistent row readiness at first private success")
    return dict(last_finishing=call["last_finishing"], closing_private_streams=critical,
                nonempty_private_queries=len(lanes), sampled_rows=len({r["row"] for r,_ in lanes}),
                statuses_per_Q={p:dict(counts[p]) for p in POINTS},
                unique_rows_observing_each_status={p:{s:sum(s in v for v in by.values()) for s in STATUS[1:]}
                                                   for p,by in row_states.items()},
                first_global_private_seen_us=first_seen, latest_first_poll_us=last_first_poll,
                first_seen_minus_last_first_poll_us=first_seen-last_first_poll,
                w4_rows_at_first_private_seen=dict(active=len(active), ready=sorted(ready),
                    still_pending=sorted(pending), unresolved=sorted(active-ready-pending)))


def report(out):
    cell = out / "g7/bs32/block1/fused"
    require((cell/"placement_verified").is_file(), f"Missing placement receipt at {cell}")
    d = json.loads((cell/"staged_clocks.json").read_bytes())
    site, card = field(out,"site"), int(field(out,"physical_npu"))
    identity = d["identity"]
    require(site in ("B16","B20","B24") and 0 <= card < 8 and d.get("format")==FORMAT and d.get("correctness")=="PASS"
            and d.get("first_wave_visibility_schema")==SCHEMA
            and d.get("tail_profile")=="fine_order_with_first_wave_visibility"
            and d.get("diagnostic_protocol")=="one_diagnostic_graph_ten_independent_states"
            and (identity["group"],identity["batch"],identity["calls"],identity["physical_npu"],identity["host"],
                 identity["native"]) == (7,32,10,card,field(out,"host"),field(out,"native"))
            and (len(d["calls"]),d["checked_rows"],d["checked_queries"])==(10,320,1280)
            and math.isfinite(d["clock_mhz"]) and d["clock_mhz"]>0, "Unexpected visibility graph identity/schema")
    calls = [summarize_call(c) for c in d["calls"]]
    windows = [c["first_seen_minus_last_first_poll_us"] for c in calls]
    visibility_gap = dict(mean_us=mean(windows), p50_us=median(windows), min_us=min(windows),
                          max_us=max(windows), positive_calls=sum(t>0 for t in windows))
    # Keep each native sample with its CQ cursor, owner word and original observation times.
    result = dict(format="large_q4_first_wave_visibility_bundle_v1", site=site, physical_npu=card,
                  placement=placement(cell/"thp.json"), staged=d, visibility_by_call=calls,
                  first_seen_minus_last_first_poll=visibility_gap)
    prior = compare_visibility_reference(out, d)
    result["prior_same_card"] = prior
    dest = out.parent.parent / f"{site}-NPU{card}-G7-BS32-first-wave-visibility.json.gz"
    blob = json.dumps(result, allow_nan=False, separators=(",",":")).encode()
    with NamedTemporaryFile(dir=dest.parent,delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_bytes(gzip.compress(blob,mtime=0))
        if gzip.decompress(tmp.read_bytes()) != blob:
            raise OSError(f"Cannot verify compressed report: {tmp}")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"G7 BS32 CHECK TopK_score/KV/ordered_Index/private_CQ=PASS calls=10/10 checked_rows=320 "
          f"sampled_private_Q={sum(c['nonempty_private_queries'] for c in calls)}")
    print(f"G7 BS32 global_first_success_minus_latest_first_poll_mean/P50/min_us="
          f"{mean(windows):.2f}/{median(windows):.2f}/{min(windows):.2f} "
          f"all_private_Q_polled_before_any_success={visibility_gap['positive_calls']}/10")
    if prior["available"]:
        print(f"prior_staged_same_card counts_and_route={prior['counts_and_route']}/10 "
              f"ordered_GET_same_ordinal/rematched={prior['same_ordinal']}/{prior['rematched']} of 10 "
              f"previous_first_success_minus_latest_first_poll_mean_us={mean(prior['previous_first_wave_gap_us']):.2f}")
    for i,c in enumerate(calls,1):
        coverage = c["w4_rows_at_first_private_seen"]
        print(f"call={i} first_private_seen_us={c['first_global_private_seen_us']:.2f} "
              f"global_first_seen_minus_latest_first_poll_us={c['first_seen_minus_last_first_poll_us']:.2f} "
              f"W4_active_rows_ready/pending/unresolved={len(coverage['ready'])}/"
              f"{len(coverage['still_pending'])}/{len(coverage['unresolved'])}")
        for s in c['closing_private_streams']:
            if s["private_cq"]:
                residual=s['time_after_own_w4_ready_and_first_poll_us']
                print(f"call={i} team={s['team']} closing_row/Q={s['row']}/{s['query']} "
                      f"W4_before_Post/before_poll/after_128_failed/after_seen={'/'.join(s['w4_status'])} "
                      f"poll_to_seen_us={s['first_poll_to_seen_us']:.2f} "
                      f"verified_after_W4_ready_us={'unknown' if residual is None else format(residual,'.2f')}")
    print(f"RETURN_FILE={dest} bytes={dest.stat().st_size}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    report(cli.parse_args().root.resolve())
