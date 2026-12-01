# SPDX-License-Identifier: Apache-2.0
"""Validate per-issuer token-credit counters for three independently replayed graphs."""
from dedicated_post_report import require


GRAPHS = ("natural", "fixed", "clock")
COUNTERS = ("owner", "posted_tokens", "retired_tokens", "peak_tokens", "max_batch_tokens",
            "oversize_alone", "blocked_Qs")


def read_private_credit(data, natural_traffic, cell):
    recorded = data.get("private_credit_by_owner")
    require(isinstance(recorded, dict) and set(recorded) == set(GRAPHS), f"Missing credit graph records at {cell}")
    for graph in GRAPHS:
        calls = recorded[graph]
        require(isinstance(calls, list) and len(calls) == 10, f"Missing {graph} credit calls at {cell}")
        traffic = None
        if graph == "natural" or (graph == "clock" and data.get("dedicated_clock_match_calls") == 10):
            traffic = natural_traffic
        elif graph == "fixed" and data.get("fixed_performance"):
            traffic = data["fixed_performance"]["traffic"]
        for i, owners in enumerate(calls):
            require(isinstance(owners, list) and len(owners) == 8 and
                    all(isinstance(o, dict) and all(type(o.get(k)) is int and o[k] >= 0 for k in COUNTERS)
                        for o in owners) and {o["owner"] for o in owners} == set(range(8)),
                    f"Incomplete P8 credit records at {cell} {graph} call {i+1}")
            for o in owners:
                posted, peak, chunk = o["posted_tokens"], o["peak_tokens"], o["max_batch_tokens"]
                require(posted == o["retired_tokens"] and chunk <= peak <= min(posted, max(128, chunk))
                        and (bool(posted) == bool(chunk)) and (bool(o["oversize_alone"]) == (chunk > 128))
                        and o["oversize_alone"] * 129 <= posted and o["blocked_Qs"] <= (16 if posted else 0),
                        f"Invalid private token credit accounting at {cell} {graph} call {i+1} owner {o['owner']}")
            if traffic is not None:
                require(sum(o["posted_tokens"] for o in owners) == traffic[i]["final"],
                        f"Wrong credited final payload at {cell} {graph} call {i+1}")
    return recorded


def credit_report(tag, rows):
    summary = {}
    for graph in GRAPHS:
        by_block = {b: r["private_credit"][graph] for b, r in rows.items()}
        calls = [c for block in by_block.values() for c in block]
        owners = [o for c in calls for o in c]
        triggered = sum(any(o["blocked_Qs"] for o in c) for c in calls)
        delayed = sum(o["blocked_Qs"] for o in owners)
        peak = max(o["peak_tokens"] for o in owners)
        max_batch = max(o["max_batch_tokens"] for o in owners)
        oversize = sum(o["oversize_alone"] for o in owners)
        posted = sum(o["posted_tokens"] for o in owners)
        summary[graph] = dict(cap_per_owner_tokens=128, blocked_calls=triggered, calls=len(calls),
                              blocked_Q_occurrences=delayed, max_owner_peak_tokens=peak,
                              max_batch_tokens=max_batch, oversize_alone_batches=oversize,
                              posted_tokens=posted, records_by_block=by_block)
        print(f"{tag} P8 {graph} cap_blocked_calls={triggered}/{len(calls)} blocked_Qs_over_calls={delayed}"
              f" peak_owner_tokens={peak} max_batch_tokens={max_batch} oversize_alone_batches={oversize}"
              f" final_tokens_per_call={posted/len(calls):.1f}")
    return summary
