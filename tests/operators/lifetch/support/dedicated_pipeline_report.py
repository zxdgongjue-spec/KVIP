# SPDX-License-Identifier: Apache-2.0
"""Private GET bandwidth inside a separate device-clock replay of ten independent calls."""
from math import isclose, isfinite
from dedicated_post_report import CLOCKS, DIGEST, display, require


PIPELINE_FIELDS = ("nonempty_Q", "long_Q", "depth_two_Q", "second_before_first_CQ_Q",
                   "peak_batches_in_flight", "Q_fallback_depth_one")
GRAPHS = ("natural", "fixed", "clock")


def pipeline_receipts(data, cell):
    graphs = data.get("private_pipeline_calls")
    require(isinstance(graphs, dict) and set(graphs) == set(GRAPHS), f"Missing private pipeline graphs at {cell}")
    for graph in GRAPHS:
        calls = graphs[graph]
        require(isinstance(calls, list) and len(calls) == 10, f"Missing ten pipeline calls at {cell}")
        for i, v in enumerate(calls, 1):
            require(isinstance(v, dict) and all(type(v.get(k)) is int and v[k] >= 0 for k in PIPELINE_FIELDS),
                    f"Missing pipeline observations at {cell}/{graph} call {i}")
            nonempty, long_q, depth, triggered, peak, fallback = (v[k] for k in PIPELINE_FIELDS)
            require(triggered == depth <= long_q <= nonempty <= 128 and depth + fallback == long_q and
                    peak == (2 if triggered else (1 if nonempty else 0)),
                    f"Inconsistent pipeline depth at {cell}/{graph} call {i}")
    return graphs


def pipeline_report(tag, rows):
    report = {}
    for graph in GRAPHS:
        by_block = {b:r["pipeline_calls"][graph] for b,r in rows.items()}
        calls = [c for block in by_block.values() for c in block]
        totals = {k:(max(c[k] for c in calls) if k == "peak_batches_in_flight" else sum(c[k] for c in calls))
                  for k in PIPELINE_FIELDS}
        report[graph] = dict(totals, calls=len(calls), samples_by_block=by_block)
        print(f"{tag} P8 {graph} second_Post_before_first_CQ_Q={totals['second_before_first_CQ_Q']}"
              f" eligible_depth_two_Q={totals['depth_two_Q']} long_Q={totals['long_Q']}"
              f" depth_one_fallback_Q={totals['Q_fallback_depth_one']} peak_batches={totals['peak_batches_in_flight']}")
    return report


def clock_bandwidth(row):
    samples = row["diagnostic_calls"]
    traffic = row["workload"][1]
    token_bytes = row["identity"][0]["token_bytes"]
    verified_counts = row["clock_counts"] == 10
    require(len(samples) == len(traffic) == 10 and type(token_bytes) is int and token_bytes > 0,
            "Missing ten independent private GET samples or KV token size")
    if not all("final_tokens" in s for s in samples) and not verified_counts:
        return None
    total, span, first, drain, active = 0, 0., 0., 0., 0
    for i, (s, t) in enumerate(zip(samples, traffic, strict=True), 1):
        tokens = s.get("final_tokens", t["final"])
        require(type(tokens) is int and tokens >= 0 and (not verified_counts or tokens == t["final"]),
                f"Incorrect private-clock GET count for call {i}")
        if tokens == 0:
            require(all(s[k] is None for k in CLOCKS), f"Unexpected clocks on an empty private GET call {i}")
            continue
        a, b, entry_first, entry_last = (s[k] for k in CLOCKS)
        require(all(isinstance(v, (int, float)) and isfinite(v) and v >= 0 for v in (a, b, entry_first, entry_last))
                and 0 <= a <= b and b > 0 and entry_first <= entry_last
                and isclose(b-a, entry_last-entry_first, abs_tol=0.001),
                f"Invalid private Post/first/last CQ intervals on call {i}")
        total += token_bytes * tokens
        span += b
        first += a
        drain += b-a
        active += 1
    return dict(payload_bytes=total, summed_first_post_to_last_cq_us=span, summed_first_post_to_first_cq_us=first,
                summed_first_cq_to_last_cq_us=drain, nonempty_calls=active, calls=len(samples),
                diagnostic_count_matched_calls=row["clock_counts"], diagnostic_order_matched_calls=row["clock_exact"],
                payload_source="clock_receipts" if all("final_tokens" in s for s in samples) else "verified_row_counts")


def pool(samples):
    if not samples or any(v is None for v in samples):
        return None
    get = sum(s["payload_bytes"] for s in samples)
    active = sum(s["nonempty_calls"] for s in samples)
    span = sum(s["summed_first_post_to_last_cq_us"] for s in samples)
    return dict(payload_bytes=get, calls=sum(s["calls"] for s in samples), nonempty_calls=active,
                GBps=get/(1000*span) if active else None,
                first_post_to_first_cq_mean_us=sum(s["summed_first_post_to_first_cq_us"] for s in samples)/active if active else None,
                first_cq_to_last_cq_mean_us=sum(s["summed_first_cq_to_last_cq_us"] for s in samples)/active if active else None,
                first_post_to_last_cq_mean_us=span/active if active else None,
                diagnostic_count_matched_calls=sum(s["diagnostic_count_matched_calls"] for s in samples),
                diagnostic_order_matched_calls=sum(s["diagnostic_order_matched_calls"] for s in samples))


def bandwidth_report(tag, rows, previous):
    before = {b: p["previous_diagnostic_bandwidth"] for b, p in previous.items()}
    now = {b: clock_bandwidth(r) for b, r in rows.items()}
    result = {}
    for label, blocks in [*((str(b), [b]) for b in rows), ("pooled", list(rows))]:
        cells = {}
        for which, data in (("previous", before), ("candidate", now)):
            values = pool([data.get(b) for b in blocks])
            cells[which] = values
            if values is None:
                print(f"{tag} P8 {which} block={label} private_GET_diagnostic=UNAVAILABLE")
                continue
            print(f"{tag} P8 {which} block={label} private_GET_diagnostic_GBps="
                  + display([values["GBps"]])
                  + " first_Post_to_first_CQ/first_CQ_to_last_CQ/first_Post_to_last_CQ_us="
                  + display(values[k] for k in ("first_post_to_first_cq_mean_us","first_cq_to_last_cq_mean_us",
                                                "first_post_to_last_cq_mean_us"))
                  + f" nonempty_calls={values['nonempty_calls']}/{values['calls']}"
                  + f" rows_matched={values['diagnostic_count_matched_calls']}/{values['calls']}"
                  + f" ordered_work_matched={values['diagnostic_order_matched_calls']}/{values['calls']}")
        a, b = cells["previous"], cells["candidate"]
        if a and b and a["GBps"] is not None and b["GBps"] is not None:
            cells["new_minus_previous_GBps"] = b["GBps"] - a["GBps"]
            cells["first_CQ_to_last_CQ_saved_us"] = a["first_cq_to_last_cq_mean_us"] - b["first_cq_to_last_cq_mean_us"]
        if all(n in previous for n in blocks):
            saved = sum(previous[n]["saved_us"]["graph"] for n in blocks)/len(blocks)
            cells["natural_event_graph_saved_us"] = saved
            print(f"{tag} P8 block={label} previous_minus_candidate_natural_graph_us={saved:+.2f}"
                  + " private_GET_diagnostic_gain_GBps/first_CQ_to_last_CQ_saved_us="
                  + display((cells.get("new_minus_previous_GBps"), cells.get("first_CQ_to_last_CQ_saved_us")), signed=True))
        result[label] = cells
    return result


def read_isolated(data, needed):
    observed = data.get("isolated_private_get")
    if not needed:
        require(observed is None, "Unexpected isolated GET observations outside the first nonempty block")
        return None
    require(isinstance(observed, dict) and all(k in observed for k in ("depth1", "depth2", "fused_fixed")),
            "Missing P8 pure GET and same-frozen-work reference")
    require(all(observed[k].get("correctness") == "PASS" and observed[k].get("graph_submissions") == 1
                for k in ("depth1", "depth2")), "Unverified P8 pure GET ten-call replay")
    sources = {k: observed[k]["calls"] for k in ("depth1", "depth2", "fused_fixed")}
    require(all(len(calls) == 10 for calls in sources.values()), "Incomplete P8 isolated ten-call workload")
    for i, records in enumerate(zip(*sources.values(), strict=True)):
        ordinal, payload = records[0]["ordinal"], records[0]["bytes"]
        require(ordinal == sources["depth1"][0]["ordinal"] + i and sources["depth1"][0]["ordinal"] in (0,1)
                and type(payload) is int and payload >= 0
                and all(r["bytes"] == payload and r["ordinal"] == ordinal for r in records),
                "P8 pure GET and frozen fusion call identities or byte counts differ")
        h = records[0].get("live_address_queue_plan_sha256")
        require(isinstance(h, str) and DIGEST.fullmatch(h) and records[1].get("live_address_queue_plan_sha256") == h,
                "P8 pure GET depth arms changed the live address or queue plan")
        for r in records:
            first, last = r["first_post_to_first_cq_us"], r["first_post_to_last_cq_us"]
            require((payload == 0 and first is None and last is None) or
                    (payload > 0 and all(type(v) in (float,int) and isfinite(v) for v in (first,last))
                     and 0 <= first <= last and last > 0), "Invalid P8 isolated GET CQ interval")
    return observed


def isolated_report(tag, observed):
    if observed is None:
        print(f"{tag} P8 frozen_private_GET_GBps=NA no_final_GET")
        return None
    result = {}
    for k in ("fused_fixed", "depth1", "depth2"):
        samples = observed[k]["calls"]
        active = [c for c in samples if c["bytes"] > 0]
        total_bytes = sum(c["bytes"] for c in active)
        lasts = sum(c["first_post_to_last_cq_us"] for c in active)
        firsts = sum(c["first_post_to_first_cq_us"] for c in active)
        require(active, f"No private GET in isolated group {tag}")
        metrics = dict(bytes=total_bytes, GBps=total_bytes/(1000*lasts),
                       first_post_to_first_cq_mean_us=firsts/len(active),
                       first_cq_to_last_cq_mean_us=(lasts-firsts)/len(active),
                       first_post_to_last_cq_mean_us=lasts/len(active))
        result[k] = dict(metrics, calls=samples)
        print(f"{tag} P8 fixed_GET block=1 arm={k} payload_GBps={metrics['GBps']:.2f} "
              + "first_Post_to_first_CQ/first_CQ_to_last_CQ/first_Post_to_last_CQ_us=" +
              display(metrics[key] for key in ("first_post_to_first_cq_mean_us", "first_cq_to_last_cq_mean_us",
                                               "first_post_to_last_cq_mean_us")))
    return result
