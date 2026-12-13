# SPDX-License-Identifier: Apache-2.0
"""Select using validated full-graph measurements, then verify the frozen choice."""
import json
from statistics import median

from b16_cause_report import _checked_timing
from b16_ccu_probe import (BANK_CCU_ARMS, FAST_CCU_ARMS, STREAM_CCU_ARMS, STRIPE_CCU_ARMS, Probe,
                           compare_audit, compare_outputs, validate_record)

AIV = "historical-aiv"


def phase_medians(record, *, fast=False):
    """Subtract endpoints within each replay. Never mix diagnostic and clean times."""
    first, window, done, post = [], [], [], []
    aiv = record["audit_key"] == AIV
    for sample in record["diagnostic_samples"]:
        node = sample["get_nodes"][0]
        start = node["get_start_tick" if aiv else "resolver_stage1_end_tick"]
        end = sample["all_get_done_bound_tick"]
        first.append(start)
        window.append(end - start)
        done.append(end)
        post.append(sample["rounds"][-1]["last_post_tick"])
    result = dict(first=median(first), window=median(window), done=median(done), post=median(post))
    if fast and not aiv and record["ccu_ready"]["post_prefetch"]:
        result["ub_packed_queries_per_replay"] = [
            sum(sum(map(sum, node["post_ub_packed_q"])) for node in sample["get_nodes"])
            for sample in record["diagnostic_samples"]]
    return result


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
    arms = next((suite for suite in (STREAM_CCU_ARMS, STRIPE_CCU_ARMS, BANK_CCU_ARMS, FAST_CCU_ARMS)
                 if timings.keys() == set(suite)), None)
    if arms is None:
        raise ValueError("Incomplete CCU tuning suite")
    candidates = arms[1:] if arms == FAST_CCU_ARMS else arms[3:]
    for key in candidates:
        p = Probe(key)
        policy = "stream" if p.post_stream else "rolling" if p.rolling_cke else "wave"
        rows.append(dict(arm=key, policy=policy, stripe=(p.stripe_block & 15) or 64,
                         credit=p.post_credit if p.rolling_cke else 64, ahead=p.post_ahead,
                         **relative_cost(timings[key], timings[AIV])))
        if arms in (STRIPE_CCU_ARMS, BANK_CCU_ARMS, FAST_CCU_ARMS):
            rows[-1].update(ragged=int(bool(p.stripe_block & 16)), fused_publish=int(bool(p.stripe_block & 32)),
                            direct_join=int(p.direct_join))
        if arms == FAST_CCU_ARMS:
            rows[-1].update(post_prefetch=int(p.post_prefetch))
        if arms in (BANK_CCU_ARMS, FAST_CCU_ARMS):
            rows[-1].update(post_alignment=p.post_alignment, early_post=int(bool(p.stripe_block & 0x100)))
    return sorted(rows, key=lambda row: (row["worst_ratio"], row["mean_us"], row["p50_us"], row["arm"]))


def tune(report, records, folder):
    ranking = rank(report["timing"])
    selected = ranking[0]
    key = selected["arm"]
    result = dict(ranking=ranking, selected=key, confirmation=None)
    bank, stripe = "bank_get" in report, "stripe_get" in report
    arms = BANK_CCU_ARMS if bank else STRIPE_CCU_ARMS if stripe else STREAM_CCU_ARMS
    fast = "beats_aiv" in report
    if fast:
        arms = FAST_CCU_ARMS
    if stripe or bank or fast:
        screened = arms if fast else (AIV, *arms[3:])
        result["phases"] = {"screen": {arm: phase_medians(records[arm], fast=fast) for arm in screened}}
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
    # Fast runs have no shared prefill. Revalidate the fresh AIV and CCU
    # together, including the profiled graph and all clean/retained headers.
    repeated = {**records, **fresh} if fast else {**records, key: fresh[key]}
    checked = compare_audit(list(repeated.values()), arms)
    targeted_report(checked, repeated, stream_ccu=not (stripe or bank or fast), stripe_ccu=stripe,
                    bank_ccu=bank, fast_ccu=fast)
    # The last AIV's private prefill list can have new physical slots. Only
    # compare full graph results against it, using its own fresh timing.
    if not fast:
        compare_audit([fresh[AIV], records["historical-ccu"], fresh[key]], (AIV, "historical-ccu", key))
    if stripe or bank:
        from b16_targeted_report import _aiv_budget_report, _mix_geometry, _round_stamps, _trace_samples
        baseline = Probe("aiv").enable_stream_suite()
        _trace_samples(AIV, fresh[AIV], records[AIV]["checked"][0]["counts"], baseline)
        _mix_geometry(fresh[AIV], baseline)
        _round_stamps(fresh[AIV])
        _aiv_budget_report(fresh[AIV])
    if stripe or bank or fast:
        result["phases"]["confirm"] = {arm: phase_medians(fresh[arm], fast=fast) for arm in (AIV, key)}
    baseline = _checked_timing(fresh[AIV]["timing"])
    outcome = relative_cost(_checked_timing(fresh[key]["timing"]), baseline)
    result["confirmation"] = dict(arm=key, aiv_mean_us=baseline["mean_us"], aiv_p50_us=baseline["p50_us"],
                                  beat_aiv_both_rounds=selected["beat_aiv"] and outcome["beat_aiv"], **outcome)
    if fast:
        result["confirmation"].update(aiv_first_us=baseline["samples_us"][0],
                                      ccu_first_us=fresh[key]["timing"]["samples_us"][0])
    return result


def print_tuning(result):
    for phase, arms in result.get("phases", {}).items():
        for name, stamps in arms.items():
            kind = "submit" if name == AIV else "header"
            extra = ""
            if "ub_packed_queries_per_replay" in stamps:
                extra += " ub_packed_queries_per_replay=" + ",".join(map(str, stamps["ub_packed_queries_per_replay"]))
                extra += " queries_per_replay=80"
            print(f"STRIPE_CCU_PHASE round={phase} arm={name} unit=device_ticks stat=median "
                  f"origin=first_score_start first_{kind}={stamps['first']} "
                  f"first_to_done={stamps['window']} done_bound={stamps['done']} last_post={stamps['post']}{extra}")
    for i, row in enumerate(result["ranking"], 1):
        flags = "".join(f" {k}={row[k]}" for k in
                        ("ragged", "fused_publish", "direct_join", "post_alignment", "early_post", "post_prefetch") if k in row)
        print(f"STREAM_CCU_RANK rank={i} arm={row['arm']} stripe={row['stripe']} policy={row['policy']} "
              f"credit={row['credit']} ahead={row['ahead']} mean_us={row['mean_us']:.2f} "
              f"p50_us={row['p50_us']:.2f} delta_mean_us={row['mean_delta_us']:+.2f} "
              f"delta_p50_us={row['p50_delta_us']:+.2f} worst_ratio={row['worst_ratio']:.5f}{flags}")
    print(f"STREAM_CCU_BEST arm={result['selected']} scope=screen metric=max_mean_p50_ratio")
    repeat = result["confirmation"]
    if repeat:
        extra = (f"aiv_first_us={repeat['aiv_first_us']:.2f} ccu_first_us={repeat['ccu_first_us']:.2f} primary_samples=10 "
                 if "aiv_first_us" in repeat else "")
        print(f"STREAM_CCU_CONFIRM arm={repeat['arm']} order=ccu,aiv "
              f"aiv_mean/P50_us={repeat['aiv_mean_us']:.2f}/{repeat['aiv_p50_us']:.2f} "
              f"ccu_mean/P50_us={repeat['mean_us']:.2f}/{repeat['p50_us']:.2f} "
              f"delta_mean_us={repeat['mean_delta_us']:+.2f} delta_p50_us={repeat['p50_delta_us']:+.2f} "
              f"{extra}beat_aiv_both_rounds={'YES' if repeat['beat_aiv_both_rounds'] else 'NO'} correctness=PASS")
