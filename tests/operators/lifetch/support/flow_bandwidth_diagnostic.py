# SPDX-License-Identifier: Apache-2.0
"""Effective GET throughput across concurrent queues in an independent ten-call clock graph."""
from statistics import mean


def population(transfers, expected_tokens):
    total = sum(x[0] for x in transfers)
    if total > expected_tokens:
        raise ValueError("Clock graph counted too many GET payload tokens")
    if total != expected_tokens or not total:
        return dict(tokens=expected_tokens, observed_tokens=total, span_us=None)
    if any(not start <= end <= seen for _, start, end, seen in transfers):
        raise ValueError("CQ observation must follow its own Post")
    first_post = min(x[1] for x in transfers)
    first_seen = min(x[3] for x in transfers)
    last_seen = max(x[3] for x in transfers)
    return dict(tokens=total, observed_tokens=total,
                span_us=last_seen-first_post, first_post_to_first_seen_us=first_seen-first_post,
                first_seen_to_last_seen_us=last_seen-first_seen,
                span_from_post_end_us=last_seen-min(x[2] for x in transfers))


def call_metrics(call):
    rows = call["rows"]
    pf = [(w["tokens"], w["first_post_us"], w["last_post_us"], w["cq_seen_us"])
          for row in rows for w in row["prefetch"]["window_transfers"]]
    final = [(b["tokens"], b["post_begin_us"], b["post_end_us"], b["cq_seen_us"])
             for row in rows for q in row["queries"] for b in q["batches"]]
    last = call["last_finishing"]
    team_by_row = {row["row"]: row["team"] for row in rows}
    last_teams = sorted({team_by_row[row] for row, _ in last["ties"]})
    teams = []
    for team in last_teams:
        qs = [q for row in rows if row["team"] == team for q in row["queries"]]
        intervals = [q["index_us"] for q in qs if q["index_us"] is not None]
        receipts = [b["cq_seen_us"] for q in qs for b in q["batches"]]
        end = max((span[1] for span in intervals), default=None)
        teams.append(dict(team=team, timed_index_lanes=len(intervals),
                          index_span_us=end-min(span[0] for span in intervals) if intervals else None,
                          earliest_private_CQ_minus_index_end_us=min(receipts)-end if receipts and intervals else None,
                          latest_private_CQ_minus_index_end_us=max(receipts)-end if receipts and intervals else None,
                          exit_minus_index_end_us=last["exit_us"]-end if intervals else None))
    return dict(prefetch=population(pf, sum(sum(r["windows"]) for r in rows)),
                final=population(final, sum(q["final_tokens"] for row in rows for q in row["queries"])),
                last_teams=teams)


def bandwidth(calls, key, token_bytes):
    runs = [c[key] for c in calls]
    tokens = sum(r["tokens"] for r in runs)
    measured = sum(r["observed_tokens"] for r in runs)
    spans = [r["span_us"] for r in runs if r["tokens"]]
    gbps = None
    if tokens and tokens == measured and all(v is not None and v > 0 for v in spans):
        gbps = tokens*token_bytes/(1000*sum(spans))
    # Average the two pieces over the same calls as the full span; zero-payload calls contribute zero.
    def mean_interval(name):
        if gbps is None:
            return None
        return sum(row[name] for row in runs if row["tokens"]) / len(calls)

    return dict(tokens_per_call=tokens/len(calls), covered_tokens=measured, total_tokens=tokens,
                post_to_cq_mean_us=mean_interval("span_us"), payload_GBps=gbps,
                first_post_to_first_seen_mean_us=mean_interval("first_post_to_first_seen_us"),
                first_seen_to_last_seen_mean_us=mean_interval("first_seen_to_last_seen_us"))


def collect(ex, proofs, oracle, torch, states, inputs, timed):
    from staged_clock_worker import measure

    clocks = {}
    measure(ex, clocks, oracle, torch, states, inputs, timed, all_window_posts=True)
    calls = [call_metrics(c) for c in clocks["calls"]]
    token_bytes = int(states[0].token_bytes)
    if len(calls) != 10 or token_bytes <= 0:
        raise ValueError("Incomplete independent diagnostic graph")
    same_counts = 0
    for clock, actual in zip(clocks["calls"], proofs["traffic"], strict=True):
        pre = [r["windows"] for r in clock["rows"]]
        final = [[q["final_tokens"] for q in row["queries"]] for row in clock["rows"]]
        same_counts += (pre == actual["row_window_prefetch"] and final == actual["row_query_final"])
    summary = {key: bandwidth(calls, key, token_bytes) for key in ("prefetch","final")}
    proof = dict(protocol=clocks["diagnostic_protocol"], clock_tail_sha256=clocks["clock_tail_binary_sha256"],
                 token_bytes=token_bytes, same_timed_row_counts_of_10=same_counts, calls=calls, **summary)
    # Each tied team is retained in calls. Only the unambiguous final teams enter these summary values.
    for key in ("index_span_us","earliest_private_CQ_minus_index_end_us","latest_private_CQ_minus_index_end_us"):
        values = [c["last_teams"][0][key] for c in calls if len(c["last_teams"]) == 1
                  and c["last_teams"][0][key] is not None]
        proof[key] = dict(calls=len(values), mean=mean(values) if values else None)
    proofs["flow_bandwidth_diagnostic"] = proof
