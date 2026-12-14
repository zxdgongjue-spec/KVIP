# SPDX-License-Identifier: Apache-2.0
"""Choose a FIFO split per synthetic case and confirm on two fresh processes."""
import json
import re
import uuid

from b16_ccu_probe import ALL_HYBRID, HYBRID_ORDERS, TAIL_ORDERS, UNIFIED_ORDERS, check_post_headers
from b16_hybrid_audit import ccu_counts, delivery_ranges, wave_suffix
from b16_official import AIV, cases, load_case, pair, tail_policy
from b16_pipeline import save_csv
from reporting import atomic_json


def screen_plan(unified=False, tail=False):
    arms = (AIV, *(TAIL_ORDERS if tail else UNIFIED_ORDERS if unified else HYBRID_ORDERS))
    lines = []
    for index, case in enumerate(cases()):
        shift = index % len(arms)
        lines.append(f"{case} {' '.join(arms[shift:] + arms[:shift])}\n")
    return "".join(lines)


def _confirmation_plan(selected):
    lines = []
    unified = any(v in UNIFIED_ORDERS for v in selected.values())
    tail = any(v in TAIL_ORDERS for v in selected.values())
    for line in screen_plan(unified, tail).splitlines():
        case, *keys = line.split()
        winner = selected[case]
        if winner not in keys or winner == AIV:
            raise ValueError(f"{case}: invalid split selection")
        # Reverse their order from the screening pass.
        arms = [key for key in reversed(keys) if key in (AIV, winner)]
        lines.append(f"{case} {' '.join(arms)}\n")
    return "".join(lines)


def _schedule(folder):
    observed = (folder / "hybrid-ccu").read_text()
    return screen_plan(observed == screen_plan(True), observed == screen_plan(tail=True))


def _check_plan(folder, plan):
    if (folder / "hybrid-ccu").read_text() != plan:
        raise ValueError(f"Unexpected hybrid case order in {folder}")
    return {case: keys for case, *keys in (line.split() for line in plan.splitlines())}


def _sample_line(case, key, phase, uid):
    return f"HYBRID_TRIAL phase={phase} case={case} arm={key} id={uid}"


def trial(folder, case, key):
    phase = "confirm" if folder.name == "confirm" else "screen"
    plan = _schedule(folder.parent if phase == "confirm" else folder)
    if phase == "confirm":
        plan = _confirmation_plan(json.loads((folder.parent / "selection.json").read_text())["selected"])
    if key not in _check_plan(folder, plan)[case]:
        raise ValueError(f"{case}: {key} is not a scheduled hybrid arm")
    uid = uuid.uuid4().hex
    print(_sample_line(case, key, phase, uid), flush=True)
    return dict(phase=phase, id=uid)


def read_hybrid_transport(log):
    text = log.read_text(errors="replace")
    matched = re.findall(r"^HYBRID_AIV ready=1 workers=4 jettys=([0-9,]+) tpns=([0-9,]+)$", text, re.M)
    missions = re.findall(r"^\[KVAF_CCU\] READY .*?\btpns=\[([0-9,]+)\]", text, re.M)
    if len(matched) != 1 or len(missions) != 1:
        raise ValueError(f"{log}: missing hybrid transport bindings")
    jettys, aiv, ccu = (list(map(int, items.split(","))) for items in (*matched[0], missions[0]))
    # Multiple connections may use the same CTP path. The four independent
    # AIV queues must stay outside the seven fixed CCU Jettys.
    if (len(jettys) != 4 or len(set(jettys)) != 4 or any(1024 <= jetty < 1031 for jetty in jettys)
            or len(aiv) != 4 or len(ccu) != 7):
        raise ValueError(f"{log}: unexpected hybrid transport geometry")
    return dict(aiv_jettys=jettys, aiv_tpns=aiv, ccu_tpns=ccu, shared_tpns=len(set(aiv) & set(ccu)))


def check_split(proof, key, iterations, *, case=None):
    counts, tickets = proof["counts"], proof["ticket_counts"]
    if (not isinstance(tickets, list) or any(type(n) is not int for n in tickets)
            or sorted(tickets) != sorted(counts)):
        raise ValueError(f"{key}: invalid FIFO ticket counts")
    width = tail_policy(*cases()[case]) if key in TAIL_ORDERS else ALL_HYBRID[key]
    if type(proof.get("hybrid_tickets")) is not int or proof["hybrid_tickets"] != width:
        raise ValueError(f"{key}: wrong hybrid ticket split")
    selected = ccu_counts(tickets, width)
    clean, retained = proof["post_headers"], proof["retained_headers"]
    check_post_headers(clean, None, selected, False, 7, 0x731)
    check_post_headers(retained, clean, [0] * len(counts), False, 7, 0x731)

    # Ticket order can change each replay. Reconcile the final observed
    # headers with whole-window counters without extrapolating the split.
    aiv, ccu = proof["aiv_posted"], proof["ccu_posted"]
    total = sum(counts)
    # In any other replay the CCU can own any subset of exactly these
    # many rows. Bound the total by the smallest/largest possible subsets.
    n = len(counts) // 4 * width
    ordered = sorted(counts)
    if width >= 4:
        n = len(counts) // 4
        ordered = [wave_suffix(width, v) for v in ordered]
        if ccu % 64:
            raise ValueError("CCU issued an incomplete wave")
    minimum = sum(selected) + sum(ordered[:n]) * (iterations - 1)
    maximum = sum(selected) + sum(ordered[-n:]) * (iterations - 1)
    if (type(aiv) is not int or type(ccu) is not int or min(aiv, ccu) <= 0
            or aiv + ccu != total * iterations or not minimum <= ccu <= maximum):
        raise ValueError(f"{key}: measured AIV and CCU request totals disagree")


def _trial_ids(path, records, phase, seen):
    for key, record in records.items():
        mark = record["trial"]
        uid = mark["id"]
        log = (path / f"{key}.log").read_text(errors="replace")
        if (mark["phase"] != phase or not re.fullmatch("[0-9a-f]{32}", uid) or uid in seen
                or _sample_line(path.name, key, phase, uid) not in log.splitlines()):
            raise ValueError(f"{path.name}/{key}: missing or reused hybrid trial")
        seen.add(uid)


def _row(path, key, records):
    row, _ = pair(path, key, records)
    # The candidate uses both engines. Preserve the official baseline
    # metrics and label the entire candidate graph as hybrid.
    row = {name.replace("ccu_", "hybrid_"): value for name, value in row.items()}
    proof = records[key]["evidence"]
    ccu, aiv = proof["ccu_posted"], proof["aiv_posted"]
    if key in TAIL_ORDERS:
        row.update(ccu_policy="dual" if proof["hybrid_tickets"] == 4 else "lead", waves=ccu // 64,
                   root_worker_waits=records[key]["transport"]["root_worker_waits"])
    elif key in UNIFIED_ORDERS:
        row.update(ccu_policy=key.rsplit("-", 1)[-1], waves=ccu // 64)
    else:
        row["ccu_tickets_per_four"] = HYBRID_ORDERS[key]
    row.update(arm=key, aiv_posted=aiv, ccu_posted=ccu, ccu_request_pct=100 * ccu / (aiv + ccu))
    return row


def _rank(row):
    worst = max(row["hybrid_mean_us"] / row["aiv_mean_us"], row["hybrid_p50_us"] / row["aiv_p50_us"])
    if row["arm"] in TAIL_ORDERS:
        return worst, row["hybrid_mean_us"], row["hybrid_p50_us"]
    if row["arm"] in UNIFIED_ORDERS:
        return row["hybrid_p50_us"] / row["aiv_p50_us"], row["hybrid_mean_us"], row["ccu_request_pct"]
    return worst, row["hybrid_mean_us"], row["hybrid_p50_us"], row["ccu_tickets_per_four"]


def _screen(folder):
    rows, selected, inputs, ids = [], {}, {}, set()
    identity = None
    plan = _schedule(folder)
    unified = plan == screen_plan(True)
    tail = plan == screen_plan(tail=True)
    policies = TAIL_ORDERS if tail else UNIFIED_ORDERS if unified else HYBRID_ORDERS
    for case, keys in _check_plan(folder, plan).items():
        path = folder / case
        records = load_case(path, hybrid_keys=keys)
        _trial_ids(path, records, "screen", ids)
        candidates = [_row(path, key, records) for key in policies]
        winner = min(candidates, key=_rank)
        selected[case] = winner["arm"]
        for row in candidates:
            row.update(selected=row is winner, worst_latency_ratio=max(row["hybrid_mean_us"]/row["aiv_mean_us"],
                                                                        row["hybrid_p50_us"]/row["aiv_p50_us"]))
        rows.extend(candidates)
        base = records[AIV]
        inputs[case] = base["evidence"]
        common = dict(platform=base["platform"], settings=base["settings"], baseline=base["operator"],
                      candidate=records[winner["arm"]]["operator"])
        if ((identity is not None and common != identity)
                or any(records[key]["operator"] != common["candidate"] for key in policies)):
            raise ValueError(f"{case}: platform, settings or library changed in screening")
        identity = common
    selection = dict(rule="minimum worst mean/P50 latency ratio to same-case AIV, ties by mean, P50, ticket count",
                     selected=selected, screening=rows, screen_ids=sorted(ids), identity=identity)
    if unified:
        selection["rule"] = "minimum P50 ratio to AIV, ties by mean then CCU request percentage"
    if tail:
        selection["rule"] = "minimum worst mean/P50 ratio to same-case AIV, ties by mean, P50 then flat"
    return selection, inputs


def select(folder):
    selection, _ = _screen(folder)
    confirm = folder / "confirm"
    confirm.mkdir()
    atomic_json(folder / "selection.json", selection)
    save_csv(folder / "screening.csv", selection["screening"])
    (confirm / "hybrid-ccu").write_text(_confirmation_plan(selection["selected"]))
    for row in selection["screening"]:
        print(f"HYBRID_SCREEN case={row['case']} arm={row['arm']} ccu_pct={row['ccu_request_pct']:.2f} "
              f"mean/P50_us={row['hybrid_mean_us']:.2f}/{row['hybrid_p50_us']:.2f} "
              f"worst_ratio={row['worst_latency_ratio']:.5f} selected={int(row['selected'])}")


def _following(case, evidence, row):
    follow = evidence.get("following")
    fields = ("policy", "ticket_counts", "clock", "unit", "origin_cycle", "total_groups")
    if not follow or any(follow[k] != evidence[k] for k in fields):
        raise ValueError(f"{case}: missing or mismatched following delivery replay")
    ranges = delivery_ranges(evidence["ticket_counts"], evidence["policy"])
    for plane, index in ((evidence, 0), (follow, 2)):
        if len(plane["groups"]) != len(ranges):
            raise ValueError(f"{case}: missing delivery ranges")
        for i, group in enumerate(plane["groups"]):
            if (group["group"] != i or group["aiv_range"] != ranges[i][index]
                    or group["ccu_range"] != ranges[i][1]):
                raise ValueError(f"{case}: wrong sampled FIFO ranges")
    # These two bounds share a clock and may overlap. Never sum them.
    for field in ("covered_groups", "overlap_groups", "untrusted_groups", "overlap_lower_bound_ticks"):
        row["following_" + field] = follow[field]
    print(f"HYBRID_FOLLOWING case={case} observed_groups={follow['covered_groups']}/{follow['total_groups']} "
          f"overlap_groups={follow['overlap_groups']} untrusted_groups={follow['untrusted_groups']} "
          f"overlap_lower_bound_ticks={follow['overlap_lower_bound_ticks']} scope=next_direct_ticket")


def compare_hybrid(folder):
    selection, inputs = _screen(folder)
    if selection != json.loads((folder / "selection.json").read_text()):
        raise ValueError("Screening records changed after hybrid selection")
    identity = selection["identity"]
    confirm = folder / "confirm"
    rows, seen = [], set(selection["screen_ids"])
    profiles = []
    for case, keys in _check_plan(confirm, _confirmation_plan(selection["selected"])).items():
        path = confirm / case
        key = selection["selected"][case]
        records = load_case(path, hybrid_keys=keys)
        _trial_ids(path, records, "confirm", seen)
        row = _row(path, key, records)
        base = records[AIV]
        if (base["platform"] != identity["platform"] or base["settings"] != identity["settings"]
                or base["operator"] != identity["baseline"] or records[key]["operator"] != identity["candidate"]
                or base["evidence"] != inputs[case]):
            raise ValueError(f"{case}: hybrid confirmation does not match screening inputs or binaries")
        if key in UNIFIED_ORDERS or key in TAIL_ORDERS:
            if not all("confirm_trace" in records[arm] for arm in (AIV, key)) or "delivery_probe" not in records[key]:
                raise ValueError(f"{case}: missing independent diagnostics")
            report = records[key]["confirm_trace"]
            evidence = records[key]["delivery_probe"]
            if (evidence["policy"] != records[key]["evidence"]["hybrid_tickets"] or evidence["total_groups"] != row["batch"]//4
                    or sorted(evidence["ticket_counts"]) != sorted(base["evidence"]["counts"])):
                raise ValueError(f"{case}: delivery observation does not match the run")
            row.update(delivery_groups=evidence["total_groups"], covered_groups=evidence["covered_groups"],
                       overlap_groups=evidence["overlap_groups"], untrusted_groups=evidence["untrusted_groups"],
                       overlap_lower_bound_ticks=evidence["overlap_lower_bound_ticks"],
                       worker_last_bound_tick=max(report["worker_finish_bound_ticks"]),
                       aiv_receipt_tick=report["aiv_completion_bound_tick"], join_tick=report["ccu_join_bound_tick"])
            print(f"HYBRID_DELIVERY case={case} arm={key} observed_groups={row['covered_groups']}/{row['delivery_groups']} "
                  f"overlap_groups={row['overlap_groups']} untrusted_groups={row['untrusted_groups']} "
                  f"overlap_lower_bound_ticks={row['overlap_lower_bound_ticks']} scope=sampled_HBM_visibility")
            print(f"HYBRID_BOUNDS case={case} arm={key} aiv_receipt_tick={row['aiv_receipt_tick']} "
                  f"worker_last_bound_tick={row['worker_last_bound_tick']} join_tick={row['join_tick']} "
                  "scope=separate_profile")
            if key in TAIL_ORDERS:
                _following(case, evidence, row)
                flat, fanin = [item for item in selection["screening"] if item["case"] == case]
                row.update(fanin_minus_flat_mean_us=fanin["hybrid_mean_us"] - flat["hybrid_mean_us"],
                           fanin_minus_flat_p50_us=fanin["hybrid_p50_us"] - flat["hybrid_p50_us"])
                print(f"HYBRID_JOIN case={case} policy={row['ccu_policy']} root_waits={row['root_worker_waits']} "
                      f"screen_fanin_minus_flat_mean/P50_us={row['fanin_minus_flat_mean_us']:+.2f}/"
                      f"{row['fanin_minus_flat_p50_us']:+.2f}")
        rows.append(row)
        for arm in (AIV, key):
            if "confirm_trace" in records[arm]:
                profiles.append((case, arm, records[arm]["confirm_trace"]))
    if profiles:
        from b16_pipeline_trace import write_hybrid_trace
        if len(profiles) != len(rows) * 2:
            raise ValueError("Incomplete hybrid confirmation traces")
        write_hybrid_trace(folder, profiles)
    summary = dict(cases=len(rows), mean_wins=sum(r["hybrid_minus_aiv_mean_us"] < 0 for r in rows),
                   p50_wins=sum(r["hybrid_minus_aiv_p50_us"] < 0 for r in rows),
                   mean_and_p50_wins=sum(r["mean_and_p50_win"] for r in rows), correctness="PASS")
    save_csv(folder / "screening.csv", selection["screening"])
    save_csv(folder / "results.csv", rows)
    atomic_json(folder / "compare.json", dict(summary=summary, rows=rows, selection=selection, phase="confirm"))
    for r in rows:
        print(f"HYBRID_CONFIRM case={r['case']} arm={r['arm']} ccu_pct={r['ccu_request_pct']:.2f} "
              f"aiv_mean/P50_us={r['aiv_mean_us']:.2f}/{r['aiv_p50_us']:.2f} "
              f"hybrid_mean/P50_us={r['hybrid_mean_us']:.2f}/{r['hybrid_p50_us']:.2f} "
              f"delta_mean/P50_us={r['hybrid_minus_aiv_mean_us']:+.2f}/{r['hybrid_minus_aiv_p50_us']:+.2f} "
              f"aiv/hybrid_GBps={r['aiv_graph_GBps']:.3f}/{r['hybrid_graph_GBps']:.3f} "
              f"both_win={int(r['mean_and_p50_win'])}")
    print("HYBRID_COMPARE phase=confirm " + " ".join(f"{key}={v}" for key, v in summary.items()))
    return summary
