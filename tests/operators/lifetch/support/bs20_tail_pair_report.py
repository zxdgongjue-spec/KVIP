# SPDX-License-Identifier: Apache-2.0
"""Pair the BS20 one-call CQ clocks and keep graph performance on the original ten-call event."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from export_large_rank_evidence import observation
from four_rank_followup import serial_reference
from large_batch_placement import field, same_card
from reporting import atomic_json


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def prefix_times(query, mhz):
    result = []
    previous = 0
    for b in query["batches"]:
        result.append({
            "tokens": b["prefix_end"] - previous,
            "post_us": (b["post_end"] - b["post_begin"]) / mhz,
            "before_poll_us": (b["drain_begin"] - b["post_end"]) / mhz,
            "CQ_drain_us": (b["drain_end"] - b["drain_begin"]) / mhz,
            "post_end_to_CQ_us": (b["drain_end"] - b["post_end"]) / mhz,
        })
        if "cq_observed" in b:
            seen = b["cq_observed"]
            require(b["drain_begin"] <= seen <= b["drain_end"], "Private CQ observation outside drain")
            result[-1].update(post_end_to_seen_us=(seen-b["post_end"])/mhz,
                              poll_to_seen_us=(seen-b["drain_begin"])/mhz,
                              seen_to_drain_end_us=(b["drain_end"]-seen)/mhz)
        previous = b["prefix_end"]
    return result


def handoffs(probe):
    clock = probe["decoded"]
    by_row = defaultdict(list)
    for q in clock["qs"]:
        by_row[q["row"]].append(q)
    require(len(by_row) == 20 and all(len(qs) == 4 for qs in by_row.values()), "Incomplete terminal rows")
    result = []
    for team in clock["team_assignments"]:
        row, predecessor = team["row"], team["predecessor"]
        if predecessor is None:
            continue
        latest = max(q["until_exit_us"] for q in by_row[predecessor])
        entry = min(q["start_us"] for q in by_row[row])
        require(entry >= latest, "Team entered successor before retiring its predecessor")
        slow = [q for q in by_row[predecessor] if q["until_exit_us"] == latest]
        result.append({
            **team, "predecessor_last_exit_us": latest, "successor_first_entry_us": entry,
            "handoff_us": entry - latest, "successor_last_exit_us": max(q["until_exit_us"] for q in by_row[row]),
            "last_exit_queries": [dict(query=q["query"], phases_us=q["phases_us"],
                                      private_batches=prefix_times(q, probe["clock_mhz"])) for q in slow],
        })
    require(len(result) == 4, "BS20 requires four observed successor edges")
    return sorted(result, key=lambda e: e["successor_first_entry_us"])


def window_waits(probe):
    clock = probe["decoded"]
    result = {}
    for row in clock["prefetch_by_row"]:
        events = row["windows"]
        if events is None:
            continue
        previous = row["drain_begin"]
        for event in events:
            seen = event["observed_cq"]
            require(seen >= previous, "Out-of-order prefetch receipt")
            result[row["row"], event["window"]] = {
                "tokens": event["tokens"],
                "CQ_observe_step_us": (seen - previous) / probe["clock_mhz"],
                "post_end_to_observed_us": ((seen - event["last_post"]) / probe["clock_mhz"]
                                            if event["last_post"] else None),
                "whole_row_prefetch_join_us": row["prefetch_join_us"],
            }
            previous = seen
    return result


def load(path, arm):
    data = json.loads(path.read_bytes())
    source = Path(data["input_archive"])
    base = source.parents[4]
    ident = data["identity"]
    group = ident["group"]
    rec = json.loads(source.read_bytes())
    require(data["correctness"] == "PASS" and data["diagnostic_calls"] == 1 and data["measured_calls"] == 0
            and data["bs20_arm"] == rec["bs20_arm"] == arm and rec["bs20_guarded"]
            and rec["identity"] == ident and ident["batch"] == 20 and group in (4, 7)
            and ident["physical_npu"] in (0, 7), f"Wrong BS20 diagnostic or archive: {path}")
    hashes = data["window_journal_sha256"]
    require(hashes["actual"] == hashes["archived"] == rec["bs20_window_sha256"]
            and data["direct_guard"]["ordered_prefetch_match"], "Four-window GET journal mismatch")
    times, key = observation(base, source.parents[1], group, 20, "fused")
    return data, base, times, key


def paired_prefixes(left, right):
    probes = [d["tail"] for d in (left, right)]
    clocks = [p["decoded"] for p in probes]
    entries = [{(q["row"], q["query"]): q for q in c["qs"]} for c in clocks]
    teams = [{e["row"]: e for e in c["team_assignments"]} for c in clocks]
    shared = sorted(k for k in entries[0] if all(t[k[0]]["predecessor"] is None for t in teams))
    totals = defaultdict(int)
    buckets = defaultdict(list)
    for r, q in shared:
        a, b = (side[r, q] for side in entries)
        if not (a["own"] or b["own"]):
            continue
        totals["nonempty_union"] += 1
        fingerprints = [d["final_q_fingerprints"][r][q-1] for d in (left, right)]
        require([fp["count"] for fp in fingerprints] == [a["own"], b["own"]], "Final GET count differs from clocks")
        if fingerprints[0]["ordered_source_slot_sha256"] != fingerprints[1]["ordered_source_slot_sha256"]:
            continue
        if [p["prefix_end"] for p in a["batches"]] != [p["prefix_end"] for p in b["batches"]]:
            continue
        totals["identical_lists_and_prefixes"] += 1
        durations = [prefix_times(v, p["clock_mhz"]) for v, p in zip((a, b), probes)]
        for i, pair in enumerate(zip(*durations, strict=True)):
            buckets[len(a["batches"]), i+1].append(pair)
    batches = []
    for (count, index), pairs in sorted(buckets.items()):
        metrics = {}
        metrics_to_report = ["post_us", "before_poll_us", "CQ_drain_us", "post_end_to_CQ_us"]
        if all("poll_to_seen_us" in side for pair in pairs for side in pair):
            metrics_to_report += ["post_end_to_seen_us", "poll_to_seen_us", "seen_to_drain_end_us"]
        for name in metrics_to_report:
            a, b = zip(*((p[name], q[name]) for p, q in pairs))
            metrics[name] = dict(fixed=median(a), rolling=median(b),
                                 paired_delta=median(y-x for x, y in zip(a, b)))
        batches.append(dict(batches_per_Q=count, batch=index, matched_Q=len(pairs), metrics=metrics))
    return dict(coverage=dict(totals), per_batch_across_Q_P50=batches)


def report(fixed_path, rolling_path):
    left, right = (load(p, a) for p, a in ((fixed_path, "fixed"), (rolling_path, "rolling")))
    fixed, rolling = left[0], right[0]
    group = fixed["identity"]["group"]
    require(same_card(left[1], right[1]) and left[3] == right[3] and fixed["identity"] == rolling["identity"]
            and fixed["controller_commit"] == rolling["controller_commit"]
            and fixed["window_journal_sha256"]["actual"] == rolling["window_journal_sha256"]["actual"], "Board, input, four windows or probe differs")
    result = dict(group=group, physical_npu=fixed["identity"]["physical_npu"],
                  archived_graph_and_stages_mean_us=dict(fixed=left[2], rolling=right[2]))
    tag = f"G{group} BS20"
    for data, arm in ((fixed, "fixed"), (rolling, "rolling")):
        tail = data["tail"]
        c = tail["decoded"]
        routes = handoffs(tail)
        result[arm] = dict(handoffs=routes, last_row=c["last_row"], last_query=c["last_q"])
        for edge in routes:
            if group == 4:
                for v in edge["last_exit_queries"]:
                    phases = v["phases_us"]
                    print(f"{tag} PREDECESSOR {arm} R{edge['predecessor']}/Q{v['query']} "
                          f"Index_us={phases['Index_join']:.2f} private_join_us={phases['final_join']:.2f} "
                          f"prefetch_join_us={phases['Q2_prefetch_join']:.2f}")
            qs = ",".join("Q" + str(v["query"]) for v in edge["last_exit_queries"])
            print(f"{tag} HANDOFF {arm} T{edge['team']} R{edge['predecessor']}->{edge['row']} "
                  f"last_exit={qs} retired_us={edge['predecessor_last_exit_us']:.2f} "
                  f"handoff_us={edge['handoff_us']:.2f} entered_us={edge['successor_first_entry_us']:.2f}")
        print(f"{tag} LAST_EXIT {arm} R{c['last_row']} Q{c['last_q']} terminal_span_us={c['terminal_span_us']:.2f}")
    result["private_CQ"] = paired_prefixes(fixed, rolling)
    cov = result["private_CQ"]["coverage"]
    print(f"{tag} PRIVATE_MATCH identical_first_wave_lists_and_prefixes="
          f"{cov.get('identical_lists_and_prefixes', 0)}/{cov.get('nonempty_union', 0)} nonempty_Q")
    for b in result["private_CQ"]["per_batch_across_Q_P50"]:
        part = b["metrics"]
        values = " ".join(f"{label}={part[m]['paired_delta']:+.2f}"
                          for m, label in (("post_us", "Post"), ("before_poll_us", "post_end_to_poll"),
                                           ("CQ_drain_us", "CQ_drain"), ("post_end_to_CQ_us", "post_end_to_CQ")))
        print(f"{tag} BATCH {b['batch']}/{b['batches_per_Q']} identical_first_wave_Q={b['matched_Q']} "
              f"rolling_minus_fixed_paired_P50_us {values}")
    wins = [window_waits(d["tail"]) for d in (fixed, rolling)]
    pairs = []
    for key in sorted(wins[0].keys() & wins[1].keys()):
        r, w = key
        a, b = (side[key] for side in wins)
        require(a["tokens"] == b["tokens"], f"R{r} window {w} GET count changed")
        pairs.append(dict(row=r, window=w, fixed=a, rolling=b))
    result["prefetch_by_window_and_row"] = pairs
    for d, arm in ((fixed, "fixed"), (rolling, "rolling")):
        rows = d["tail"]["decoded"]["prefetch_by_row"]
        result[arm]["prefetch_mapping_by_row"] = {row["row"]: row["window_mapping"] for row in rows}
        print(f"{tag} PREFETCH_MAPPING {arm} rows_with_window_ID="
              f"{sum(row['windows'] is not None for row in rows)}/20")
    # W3 is the fourth window (hot/ABC window W0, then cold W1, W2, W3).
    last = [p for p in pairs if p["window"] == 3]
    for metric in ("CQ_observe_step_us", "post_end_to_observed_us", "whole_row_prefetch_join_us"):
        rows = [p for p in last if p["fixed"][metric] is not None and p["rolling"][metric] is not None]
        if rows:
            delta = median(p["rolling"][metric] - p["fixed"][metric] for p in rows)
            print(f"{tag} LAST_WINDOW {metric} paired_rows={len(rows)} rolling_minus_fixed_P50_us={delta:+.2f}")
    result["natural_performance"] = natural_graphs(left, right, group)
    return result


def natural_graphs(left, right, group):
    """Find natural arms explicitly paired with these two guarded archives by the original runner."""
    roots = {"fixed": left[1], "rolling": right[1]}
    for path in sorted(left[1].parent.glob("bs20-score-helpers.*/comparison.json")):
        data = json.loads(path.read_bytes())
        matched = {r["arm"]: Path(r["root"]) for r in data.get("guarded", []) if r["group"] == group}
        if matched != roots:
            continue
        natural = {r["arm"]: Path(r["root"]) for r in data["natural"] if r["group"] == group}
        require(natural.keys() == roots.keys(), f"Missing natural arms in {path}")
        records = {}
        for arm, base in natural.items():
            block = base / f"g{group}/bs20/block1"
            rec = json.loads((block / "fused/packed_result.json").read_bytes())
            times, key = observation(base, block, group, 20, "fused")
            require(same_card(base, roots[arm]) and key == left[3] and not rec["bs20_guarded"]
                    and rec["bs20_arm"] == arm and all(field(base, k) == field(roots[arm], k)
                    for k in ("kvaf", "kvaf_tree", "native")), f"Natural arm differs from the matched archive: {base}")
            records[arm] = dict(archive=str(base), mean_us=times)
        serial = serial_reference(left[1], left[3], group, 20)
        print(f"G{group} BS20 NATURAL_ARCHIVE graph_mean_us fixed={records['fixed']['mean_us']['graph']:.2f} "
              f"rolling={records['rolling']['mean_us']['graph']:.2f}")
        if serial:
            candidate = records["rolling"]["mean_us"]["graph"]
            graph = serial["graph"]
            records["rolling_vs_strong_serial"] = dict(gain_pct=100*(1-candidate/graph),
                gap_to_15_us=candidate-.85*graph, gap_to_20_us=candidate-.80*graph)
            print(f"G{group} BS20 SAME_CARD_SERIAL graph_mean_us={graph:.2f} "
                  f"rolling_gain_pct={100*(1-candidate/graph):+.2f} "
                  f"gap_to_15/20_us={candidate-.85*graph:+.2f}/{candidate-.80*graph:+.2f}")
        else:
            print(f"G{group} BS20 SAME_CARD_SERIAL unavailable_for_this_input_and_placement")
        return dict(comparison=str(path), arms=records, serial=serial)
    print(f"G{group} BS20 NATURAL_ARCHIVE unavailable_for_this_guarded_pair")
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("rolling", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    atomic_json(args.output, report(args.fixed, args.rolling))
