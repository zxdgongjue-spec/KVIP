# SPDX-License-Identifier: Apache-2.0
"""Select using validated full-graph measurements, then verify the frozen choice."""
import json

from b16_cause_report import _checked_timing
from b16_ccu_probe import (STREAM_CCU_ARMS, STREAM_CCU_PREFILLED, Probe,
                           compare_audit, compare_outputs, validate_record)

AIV = "historical-aiv"


def relative_cost(timing, baseline):
    mean = timing["mean_us"]
    p50 = timing["p50_us"]
    # The larger ratio must be below one for both targets to hold.
    return dict(mean_us=mean, p50_us=p50,
                mean_delta_us=mean - baseline["mean_us"], p50_delta_us=p50 - baseline["p50_us"],
                worst_ratio=max(mean / baseline["mean_us"], p50 / baseline["p50_us"]),
                beat_aiv=mean < baseline["mean_us"] and p50 < baseline["p50_us"])


def rank(timings):
    rows = []
    for key in STREAM_CCU_PREFILLED:
        p = Probe(key)
        policy = "stream" if p.post_stream else "rolling" if p.rolling_cke else "wave"
        rows.append(dict(arm=key, policy=policy, stripe=p.stripe_block or 64,
                         credit=p.post_credit if p.rolling_cke else 64, ahead=p.post_ahead,
                         **relative_cost(timings[key], timings[AIV])))
    return sorted(rows, key=lambda row: (row["worst_ratio"], row["mean_us"], row["p50_us"], row["arm"]))


def tune(report, records, folder):
    ranking = rank(report["timing"])
    selected = ranking[0]
    key = selected["arm"]
    result = dict(ranking=ranking, selected=key, confirmation=None)
    if not folder.exists():
        return result
    # Recompute the winner from the first sweep. A partial confirmation or
    # different winner may never be silently promoted to a successful repeat.
    if (folder / "selected").read_text().strip() != key:
        raise ValueError("CCU confirmation differs from the screened selection")
    fresh = {}
    for name in (key, AIV):
        item = json.loads((folder / f"{name}.json").read_text())
        old = records[name]
        if (item["audit_key"] != name or item["operator_source"] != old["operator_source"]
                or item["graph_order"] != old["graph_order"] or item["ccu_ready"] != old["ccu_ready"]):
            raise ValueError(f"{name}: confirmation changed operator, launch order or CCU parameters")
        validate_record(item, old)
        compare_outputs(old, item)
        fresh[name] = item
    # The repeated CCU reads the original prefilled ledger. Run the entire
    # suite's validation again with it, including all eleven header sets.
    from b16_targeted_report import targeted_report
    repeated = {**records, key: fresh[key]}
    checked = compare_audit(list(repeated.values()), STREAM_CCU_ARMS)
    targeted_report(checked, repeated, stream_ccu=True)
    # The last AIV's private prefill list can have new physical slots. Only
    # compare full graph results against it, using its own fresh timing.
    compare_audit([fresh[AIV], records["historical-ccu"], fresh[key]], (AIV, "historical-ccu", key))
    baseline = _checked_timing(fresh[AIV]["timing"])
    outcome = relative_cost(_checked_timing(fresh[key]["timing"]), baseline)
    result["confirmation"] = dict(arm=key, aiv_mean_us=baseline["mean_us"], aiv_p50_us=baseline["p50_us"],
                                  beat_aiv_both_rounds=selected["beat_aiv"] and outcome["beat_aiv"], **outcome)
    return result


def print_tuning(result):
    for i, row in enumerate(result["ranking"], 1):
        print(f"STREAM_CCU_RANK rank={i} arm={row['arm']} stripe={row['stripe']} policy={row['policy']} "
              f"credit={row['credit']} ahead={row['ahead']} mean_us={row['mean_us']:.2f} "
              f"p50_us={row['p50_us']:.2f} delta_mean_us={row['mean_delta_us']:+.2f} "
              f"delta_p50_us={row['p50_delta_us']:+.2f} worst_ratio={row['worst_ratio']:.5f}")
    print(f"STREAM_CCU_BEST arm={result['selected']} scope=screen metric=max_mean_p50_ratio")
    repeat = result["confirmation"]
    if repeat:
        print(f"STREAM_CCU_CONFIRM arm={repeat['arm']} order=ccu,aiv "
              f"aiv_mean/P50_us={repeat['aiv_mean_us']:.2f}/{repeat['aiv_p50_us']:.2f} "
              f"ccu_mean/P50_us={repeat['mean_us']:.2f}/{repeat['p50_us']:.2f} "
              f"delta_mean_us={repeat['mean_delta_us']:+.2f} delta_p50_us={repeat['p50_delta_us']:+.2f} "
              f"beat_aiv_both_rounds={'YES' if repeat['beat_aiv_both_rounds'] else 'NO'} correctness=PASS")
