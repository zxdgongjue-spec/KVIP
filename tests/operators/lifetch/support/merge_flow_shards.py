# SPDX-License-Identifier: Apache-2.0
"""Summarize exported experiments without combining measurements from different cards."""
import argparse
import gzip
import json
from math import isclose, isfinite
from pathlib import Path, PurePosixPath
from statistics import mean

from cq_credit_arms import credit_arms, final_shape
from credit_grid_rank import archived, policy
from flow_shard_plan import BATCHES, GROUPS, SHARDS


def require(ok, message):
    if not ok:
        raise ValueError(message)


def index_cells(bundle, data, arms):
    rules = credit_arms(full=True, expanded=True)
    cells = {}
    for row in data:
        key = row["batch"], row["group"]
        require(key not in cells and key[0] in BATCHES and key[1] in GROUPS, f"Duplicate or foreign cell {key}")
        require((row["site"], row["card"], row["scorer"], row["mode"], row["study"]) ==
                (bundle["site"], bundle["card"], "current", "natural", "cq-credit-flow"), f"Foreign cell {key}")
        actual = set(row["aggregate"])
        require(actual and actual <= arms and len(row["blocks"]) == 2, f"Unexpected arms or blocks at {key}")
        for block in row["blocks"]:
            require(set(block["arms"]) == actual, f"Incomplete reversed blocks at {key}")
        for arm in actual:
            rule = policy(row, arm)
            require(rule[:3] == (*rules[arm], final_shape(arm)) and
                    all(b["arms"][arm].get("terminal_final_shape", "original") == rule[2] for b in row["blocks"]),
                    f"Wrong flow rule at {key}/{arm}")
            times = [b["arms"][arm]["profiled_graph"] for b in row["blocks"]]
            require(all(isfinite(t) and t > 0 for t in times) and
                    isclose(mean(times), row["aggregate"][arm]["profiled_graph"], rel_tol=1e-9),
                    f"Inconsistent graph duration for {key}/{arm}")
        cells[key] = row
    return cells


def gains(cells, bs, arm, references):
    values = []
    for g in GROUPS:
        row = cells[bs, g]
        for i, b in enumerate(row["blocks"]):
            baseline, candidate = references[g][i], b["arms"][arm]["profiled_graph"]
            values.append(dict(group=g, block=i+1, gain_pct=100*(baseline-candidate)/baseline,
                               saved_us=baseline-candidate))
    return dict(worst=min(values, key=lambda v: v["gain_pct"]), mean_gain_pct=mean(v["gain_pct"] for v in values))


def confirmed(bundle, cells, bs, arms, choice):
    winner = choice.get("confirmed_winner")
    status = choice["status"]
    if not winner:
        require(status not in ("CONFIRMED_15", "CONFIRMED_20"), "Missing confirmed rule")
        return None
    arm = winner["arm"]
    require(winner["scorer"] == "current" and arm in arms and status in ("CONFIRMED_15", "CONFIRMED_20"),
            f"Foreign or unchecked confirmation at BS{bs}")
    key = f"BS{bs}:{arm}"
    root = bundle["confirm_roots"][key]
    attempts = [a for a in choice["confirmation_attempts"] if a["arm"] == arm]
    search_path = PurePosixPath(bundle["search_root"])
    expected = search_path.with_name(search_path.name.replace("-search-", f"-confirm-{arm}-", 1))
    require(len(attempts) == 1 and attempts[0]["status"] == status and attempts[0]["root"] == root and
            PurePosixPath(root) == expected and expected != search_path,
            f"Independent confirmation root missing or reused at {key}")
    fresh = index_cells(bundle, bundle["confirmation_cells"][key], arms)
    require(set(fresh) == {(bs, g) for g in GROUPS}, f"Incomplete fresh five-trace confirmation at {key}")
    references = {}
    common_policy = None
    for g in GROUPS:
        search, verify = cells[bs, g], fresh[bs, g]
        ref = archived(search)
        require(ref is not None and archived(verify) == ref, f"Missing or changed same-card serial at {key}/G{g}")
        candidate = policy(search, arm)
        require(policy(verify, arm) == candidate and (common_policy is None or common_policy == candidate),
                f"Changed policy or binary at {key}/G{g}")
        common_policy = candidate
        references[g] = ref["graph_us"]
    first = gains(cells, bs, arm, references)["worst"]
    check = gains(fresh, bs, arm, references)["worst"]
    actual = min(first["gain_pct"], check["gain_pct"])
    tier = 20 if actual >= 20-1e-9 else 15 if actual >= 15-1e-9 else 0
    require(status == f"CONFIRMED_{tier}", f"Published confirmation contradicts raw blocks at {key}")
    return dict(arm=arm, tier=tier, search_worst=first, fresh_worst=check, fresh_root=root)


def summarize_one(bundle):
    require(bundle["format"] == "kvip-flow-shard-v1" and bundle["scope"] == "large-q4-cq-credit-flow" and
            bundle["revision"] and bundle["boot"] and PurePosixPath(bundle["search_root"]).is_absolute(),
            "Invalid export format or run identity")
    shard = bundle["shard"]
    require(shard in SHARDS and isinstance(bundle["card"], int) and 0 <= bundle["card"] <= 7 and
            bundle["site"] and type(bundle["complete"]) is bool, "Invalid shard, location or completion state")
    ident = f"{bundle['site']}-NPU{bundle['card']}-{bundle['revision']}-{bundle['boot']}"
    require(PurePosixPath(bundle["search_root"]).name == f"large-q4-cq-credit-flow-{shard}-search-{ident}" and
            bundle["site"] in ("B12", "B16", "B20", "B24") and
            tuple(bundle["groups"]) == tuple(GROUPS) and tuple(bundle["batches"]) == tuple(BATCHES), "Foreign search scope")
    arms = {"off", *SHARDS[shard]}
    require(len(bundle["assigned"]) == len(arms) and set(bundle["assigned"]) == arms,
            f"Assignment mismatch for {shard}")
    cells = index_cells(bundle, bundle["cells"], arms)
    require(all("off" in c["aggregate"] for c in cells.values()), f"Missing local off control on {shard}")
    checked = sum(len(set(c["aggregate"]) - {"off"}) for c in cells.values())
    require(bundle["checked_candidate_cells"] == checked and
            bundle["planned_candidate_cells"] == len(SHARDS[shard])*len(GROUPS)*len(BATCHES),
            "Stale search coverage")
    require(set(bundle["per_batch"]) <= {str(n) for n in BATCHES}, "Foreign ranking batch")
    decisions = {}
    for bs in BATCHES:
        rules, missing = {}, {}
        for arm in sorted(arms):
            absent = [g for g in GROUPS if arm not in cells.get((bs, g), {}).get("aggregate", {})]
            if absent:
                missing[arm] = absent
                continue
            require(len({policy(cells[bs, g], arm) for g in GROUPS}) == 1,
                    f"Five traces use different rules at BS{bs}/{arm}")
            if arm != "off":
                off = {g: [b["arms"]["off"]["profiled_graph"] for b in cells[bs, g]["blocks"]] for g in GROUPS}
                rules[arm] = gains(cells, bs, arm, off)
        choice = bundle["per_batch"].get(str(bs))
        verify = None
        if choice:
            require(choice["batch"] == bs and choice["arm"] in arms and choice["scorer"] == "current",
                    f"Foreign choice at BS{bs}")
            verify = confirmed(bundle, cells, bs, arms, choice)
        if bundle["complete"]:
            require(not missing and choice and choice["status"] != "AWAITING_CONFIRMATION",
                    f"Incomplete batch labeled complete on {shard} BS{bs}")
        best = max(rules, key=lambda a: (rules[a]["worst"]["gain_pct"], rules[a]["mean_gain_pct"], a), default=None)
        decisions[bs] = dict(best_vs_off=best, rules_vs_off=rules, missing=missing,
                             status=choice["status"] if choice else "NO_RANK_YET", confirmed=verify)
    return dict(shard=shard, site=bundle["site"], card=bundle["card"], complete=bundle["complete"], batches=decisions)


def merge(bundles):
    require(1 <= len(bundles) <= len(SHARDS), "Expected one to four exports")
    require(len({s["revision"] for s in bundles}) == 1, "Mixed controller revisions")
    require(len({s["shard"] for s in bundles}) == len(bundles), "Duplicate shard")
    require(len({s["site"].upper() for s in bundles}) == len(bundles), "Repeated machine")
    owned = set()
    rows = []
    for data in bundles:
        row = summarize_one(data)
        spec = set(data["assigned"]) - {"off"}
        require(owned.isdisjoint(spec), "Candidate assignments overlap")
        owned.update(spec)
        rows.append(row)
    missing = sorted(set(SHARDS)-{s["shard"] for s in rows})
    return dict(revision=bundles[0]["revision"], missing_shards=missing,
                complete=not missing and all(s["complete"] for s in rows), shards=sorted(rows, key=lambda r: r["shard"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", nargs="+", type=Path)
    parser.add_argument("--json", type=Path, help="save per-rule coverage and per-card comparisons")
    args = parser.parse_args()
    data = []
    for name in args.exports:
        with gzip.open(name, "rt", encoding="utf-8") as stream:
            data.append(json.load(stream))
    result = merge(data)
    print("unit=profiled_graph gain=minimum_reduction_across_five_traces_and_two_blocks")
    print(f"revision={result['revision']} complete={result['complete']} missing_shards={result['missing_shards']}")
    for bs in BATCHES:
        for shard in result["shards"]:
            row = shard["batches"][bs]
            arm = row["best_vs_off"]
            best, proof = "UNAVAILABLE", row["confirmed"]
            if arm:
                worst = row["rules_vs_off"][arm]["worst"]
                best = f"{arm} {worst['gain_pct']:+.2f}% G{worst['group']}/block{worst['block']}"
            receipt = (f"{proof['arm']} {proof['tier']}% fresh_min={proof['fresh_worst']['gain_pct']:+.2f}%"
                       if proof else "UNVERIFIED")
            print(f"BS{bs} {shard['site']} NPU{shard['card']} {shard['shard']} worst_gain_vs_off={best} "
                  f"same_card_serial_confirmed={receipt} status={row['status']} incomplete_rules={len(row['missing'])}")
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
