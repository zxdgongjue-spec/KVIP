# SPDX-License-Identifier: Apache-2.0
"""Match the two diagnostic graphs by state ordinal and exact private GET work."""
import argparse
import json
from pathlib import Path
from statistics import median

from bs20_tail_graph import CALLS, ORIGIN, WARMUPS
from bs20_tail_pair_report import handoffs, paired_prefixes, prefix_times, require
from export_large_rank_evidence import observation
from large_batch_placement import same_card
from reporting import atomic_json


STEPS = ("post_begin", "post_end", "drain_begin", "drain_end")


def load(path, arm):
    probe = json.loads(path.read_bytes())
    source = Path(probe["input_archive"])
    base = source.parents[4]
    archive = json.loads(source.read_bytes())
    identity = probe["identity"]
    require(
        probe["correctness"] == "PASS" and probe["diagnostics_origin"] == ORIGIN
        and probe["captured_workload_graphs"] == probe["diagnostic_graph_submissions"] == 1
        and probe["warmup_graph_submissions"] == WARMUPS
        and probe["measured_calls"] == 0 and probe["diagnostic_calls"] == CALLS
        and probe["bs20_arm"] == archive["bs20_arm"] == arm and archive["bs20_guarded"]
        and probe["cold_build_fingerprint"] == archive["cold_build_fingerprint"]
        and identity == archive["identity"] and identity["batch"] == 20
        and identity["group"] in (4, 7) and identity["physical_npu"] in (0, 7)
        and len(probe["calls"]) == len(archive["bs20_measured"]) == CALLS,
        f"Wrong ten-state probe or archive: {path}",
    )
    for ordinal, (call, saved) in enumerate(zip(probe["calls"], archive["bs20_measured"], strict=True)):
        actual, expected = call["direct_guard"], saved["ordered"]
        require(
            call["ordinal"] == ordinal and call["phase"] == saved["phase"]
            and actual["ordered_prefetch_match"] and expected["ordered_prefetch_match"]
            and actual["actual_window_sha256"] == expected["actual_window_sha256"] == archive["bs20_window_sha256"]
            and actual["actual_final_sources_sha256"] == expected["actual_final_sources_sha256"],
            f"Ordinal {ordinal}: phase or ordered GET differs in {path}",
        )
    means, key = observation(base, source.parents[1], identity["group"], 20, "fused")
    return probe, base, means, key, archive


def first_events(probe, query):
    if not query["batches"]:
        return None
    clock = probe["decoded"]
    batch = query["batches"][0]
    return {name + "_us": (batch[name] - clock["origin"]) / probe["clock_mhz"] for name in STEPS}


def query_detail(probe, query):
    origin = probe["decoded"]["origin"]
    mhz = probe["clock_mhz"]
    stamp = probe["separate_terminal_query_stamps"][query["row"]][query["query"]-1]
    batches = []
    for index, (raw, spans) in enumerate(zip(query["batches"], prefix_times(query, mhz), strict=True), 1):
        clock_steps = [*STEPS, "cq_observed"] if "cq_observed" in raw else STEPS
        batches.append(dict(batch=index, **spans, **{key + "_us": (raw[key]-origin)/mhz for key in clock_steps}))
    return dict(query=query["query"], tokens=query["own"], entry_us=query["start_us"], exit_us=query["until_exit_us"],
                list_ready_us=(stamp[11]-origin)/mhz, wqe_ready_us=(stamp[14]-origin)/mhz if batches else None,
                phases_us=query["phases_us"], first_batch=first_events(probe, query), batches=batches)


def row_final_window(probe, row):
    clock, mhz = probe["decoded"], probe["clock_mhz"]
    receipt = clock["prefetch_by_row"][row]
    event = probe["separate_window_event_u64"][3][row]
    tokens, first, last = event[10:13]
    origin = clock["origin"]
    post_valid = tokens > 0 and 0 < first <= last <= origin
    result = dict(tokens=tokens, first_post_us=(first-origin)/mhz if post_valid else None,
                  last_post_us=(last-origin)/mhz if post_valid else None,
                  poll_begin_us=(receipt["drain_begin"]-origin)/mhz,
                  poll_end_us=(receipt["drain_end"]-origin)/mhz,
                  window_mapping=receipt["window_mapping"], cq_observed_us=None,
                  last_post_to_observed_us=None, cq_observe_step_us=None)
    previous = receipt["drain_begin"]
    for window in receipt["windows"] or []:
        seen = window["observed_cq"]
        if window["window"] == 3:
            require(window["tokens"] == tokens, f"R{row}: last-window token count changed")
            result.update(cq_observed_us=(seen-origin)/mhz, cq_observe_step_us=(seen-previous)/mhz,
                          last_post_to_observed_us=(seen-last)/mhz if post_valid else None)
        previous = seen
    return result


def per_row(probe, row):
    clock = probe["decoded"]
    q2 = clock["prefetch_by_row"][row]
    origin, mhz = clock["origin"], probe["clock_mhz"]
    observed = q2["last_nonempty_window"]
    team = clock["team_assignments"][row]
    return dict(row=row, team=team["team"], predecessor=team["predecessor"],
                private_queries=[query_detail(probe, q) for q in clock["qs"] if q["row"] == row],
                final_window=row_final_window(probe, row),
                q2_prefetch_join_us=q2["prefetch_join_us"], q2_prefetch_drain_end_us=(q2["drain_end"]-origin)/mhz,
                q2_last_window=None if observed is None else observed["window"],
                q2_last_observed_us=None if observed is None else (observed["observed_cq"]-origin)/mhz)


def clock_summary(call):
    probe = call["tail"]
    clock = probe["decoded"]
    origin, mhz = clock["origin"], probe["clock_mhz"]
    posts = [(w[12], w[10]) for w in probe["separate_window_event_u64"][3] if w[10]]
    known = [(end, count) for end, count in posts if 0 < end <= origin]
    if len(known) == len(posts) and known:
        last_post = (max(t for t, _ in known)-origin)/mhz
        peak = max(sum(n for t,n in known if end - 4*mhz <= t <= end) for end,_ in known)
    else:
        last_post = peak = None
    # Exact integer clock ties can put more than one row or Q at the last recorded exit.
    stamps = probe["separate_terminal_query_stamps"]
    exit_tick = max(q[10] for row in stamps for q in row)
    ties = [(r, i+1) for r, row in enumerate(stamps) for i, q in enumerate(row) if q[10] == exit_tick]
    require((clock["last_row"], clock["last_q"]) == ties[0], "Critical row or Q differs from raw clocks")
    critical = per_row(probe, clock["last_row"])
    predecessor = critical["predecessor"]
    return dict(
        W3_tokens=sum(n for _,n in posts), W3_last_post_us=last_post, W3_peak_tokens_in_4us=peak,
        terminal_exit_us=clock["terminal_span_us"],
        critical_row=critical, critical_query=clock["last_q"],
        tied_last_exits=ties, other_tied_rows=[per_row(probe,r) for r in sorted(
            {r for r,_ in ties if r != critical["row"]})],
        critical_predecessor=None if predecessor is None else per_row(probe, predecessor),
        R4=per_row(probe, 4), handoffs=handoffs(probe),
    )


def matched_first(fixed, rolling):
    probes = [c["tail"] for c in (fixed, rolling)]
    clocks = [p["decoded"] for p in probes]
    qs = [{(q["row"], q["query"]): q for q in c["qs"]} for c in clocks]
    heads = [{t["row"] for t in c["team_assignments"] if t["predecessor"] is None} for c in clocks]
    matched = []
    for r, q in sorted(qs[0].keys() & qs[1].keys()):
        key = (r, q)
        if r not in heads[0] or r not in heads[1]:
            continue
        a, b = (s[key] for s in qs)
        fp = [call["final_q_fingerprints"][r][q-1] for call in (fixed, rolling)]
        if not a["batches"] or fp[0] != fp[1] or [p["prefix_end"] for p in a["batches"]] != [
            p["prefix_end"] for p in b["batches"]
        ]:
            continue
        metrics = {}
        seen_in_both = all("cq_observed" in query["batches"][0] for query in (a, b))
        for name, probe, query in zip(("fixed", "rolling"), probes, (a, b), strict=True):
            e = first_events(probe, query)
            metrics[name] = {
                **e, "poll_to_CQ_us": e["drain_end_us"] - e["drain_begin_us"],
                "post_to_CQ_us": e["drain_end_us"] - e["post_end_us"],
            }
            if seen_in_both:
                first_batch = query["batches"][0]
                metrics[name]["poll_to_seen_us"] = (first_batch["cq_observed"] - first_batch["drain_begin"]) / probe["clock_mhz"]
                metrics[name]["post_to_seen_us"] = (first_batch["cq_observed"] - first_batch["post_end"]) / probe["clock_mhz"]
        matched.append(dict(row=r, query=q, batches=len(a["batches"]), **metrics))
    summary = {}
    for count in sorted({v["batches"] for v in matched}):
        bucket = [v for v in matched if v["batches"] == count]
        metrics = {}
        for name in bucket[0]["fixed"]:
            a, b = ([v[arm][name] for v in bucket] for arm in ("fixed", "rolling"))
            metrics[name] = dict(fixed_P50=median(a), rolling_P50=median(b),
                                 rolling_minus_fixed_paired_P50=median(y-x for x,y in zip(a,b,strict=True)))
        summary[str(count)] = dict(matched_Q=len(bucket), metrics=metrics)
    return summary


def print_critical(group, ordinal, arm, summary):
    def fmt(value):
        return "-" if value is None else f"{value:.2f}"

    for row in [summary["critical_row"], *summary["other_tied_rows"]]:
        for query in row["private_queries"]:
            if (row["row"], query["query"]) not in summary["tied_last_exits"]:
                continue
            phases, window = query["phases_us"], row["final_window"]
            spans = ",".join(f"{b['batch']}={b['post_us']:.2f}/{b['before_poll_us']:.2f}/"
                             f"{fmt(b.get('poll_to_seen_us'))}/{fmt(b.get('seen_to_drain_end_us'))}"
                             for b in query["batches"]) or "-"
            print(f"G{group} BS20 CALL={ordinal+1} {arm} LAST=R{row['row']}/Q{query['query']} "
                  f"predecessor={row['predecessor']} entry/exit_us={query['entry_us']:.2f}/{query['exit_us']:.2f} "
                  f"TopK/dedup_slots_routes/output/WQE/Index_us={phases['topk']:.2f}/"
                  f"{phases['dedup_slots_routes']:.2f}/{phases['output_publish']:.2f}/{phases['WQE']:.2f}/"
                  f"{phases['Index_join']:.2f} "
                  f"row_W3_tokens={window['tokens']} W3_lastPost_to_observed_us={fmt(window['last_post_to_observed_us'])} "
                  f"W3_CQ_observe_step_us={fmt(window['cq_observe_step_us'])} "
                  f"batches_Post/before_poll/poll_to_CQE/CQE_to_drain_end_us={spans}")


def saved_stage(sample):
    return {key: sample[key] for key in ("LI", "tail", "span")}


def report(fixed_path, rolling_path):
    fixed, rolling = (load(p,a) for p,a in ((fixed_path, "fixed"), (rolling_path, "rolling")))
    ld, lr, lm, lk, la = fixed
    rd, rr, rm, rk, ra = rolling
    require(same_card(lr, rr) and lk == rk and ld["identity"] == rd["identity"]
            and ld["controller_commit"] == rd["controller_commit"]
            and la["bs20_window_sha256"] == ra["bs20_window_sha256"],
            "Different board, input, probe or four-window journal")

    group = ld["identity"]["group"]
    calls = []
    for ordinal, (a, b) in enumerate(zip(ld["calls"], rd["calls"], strict=True)):
        require(a["phase"] == b["phase"]
                and a["direct_guard"]["actual_final_sources_sha256"] == b["direct_guard"]["actual_final_sources_sha256"],
                f"Ordinal {ordinal}: fixed and rolling differ in phase or final source")
        lclock, rclock = (clock_summary(c) for c in (a,b))
        mean = matched_first(a,b)
        paired = paired_prefixes(a,b)
        archived = dict(fixed=saved_stage(la["samples"][ordinal]), rolling=saved_stage(ra["samples"][ordinal]))
        dt = rclock["terminal_exit_us"] - lclock["terminal_exit_us"]
        calls.append(dict(
            ordinal=ordinal, phase=a["phase"], fixed=lclock, rolling=rclock,
            archived_profile_stage_us=archived, diagnostic_tail_rolling_minus_fixed_us=dt,
            matched_first_batch=mean, matched_all_batches=paired,
            archived_destination_match=dict(fixed=a["archived_final_destination_match"],
                                            rolling=b["archived_final_destination_match"]),
        ))
        p = mean.get("4") or mean.get("1")
        seen = None if p is None else p["metrics"].get("poll_to_seen_us")
        first = "-" if seen is None else f"{seen['rolling_minus_fixed_paired_P50']:+.2f}"
        w3 = "/".join("-" if x["W3_last_post_us"] is None else f"{x['W3_last_post_us']:.2f}" for x in (lclock,rclock))
        print(f"G{group} BS20 ORDINAL={ordinal} W3_last_Post_relative_to_tail_us={w3} "
              f"matched_first_poll_to_seen_CQE_delta_P50_us={first} diagnostic_tail_delta_us={dt:+.2f} "
              f"archived_tail_delta_us={archived['rolling']['tail']-archived['fixed']['tail']:+.2f} "
              f"critical=R{lclock['critical_row']['row']}Q{lclock['critical_query']}"
              f"/R{rclock['critical_row']['row']}Q{rclock['critical_query']}")
        print_critical(group, ordinal, "fixed", lclock)
        print_critical(group, ordinal, "rolling", rclock)
    return dict(time_origin="first recorded terminal row entry in this diagnostic state",
                final_CQ_end="cq_observed is the first software read of a valid CQE; drain_end includes the queue commit",
                W3_CQ="Q2 observes CQE in submission order; poll_begin/end cover all four windows",
                span_accounting="batch before_poll overlaps other work including Index; sibling Qs run concurrently",
                group=group, batch=20, physical_npu=ld["identity"]["physical_npu"],
                archived_graph_and_stages_mean_us=dict(fixed=lm, rolling=rm),
                archived_per_ordinal_comparison="other_run_same_inputs_and_duty_phase",
                diagnostics_origin=ORIGIN, calls=calls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("rolling", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    atomic_json(args.output, report(args.fixed, args.rolling))
