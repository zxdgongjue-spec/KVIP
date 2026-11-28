# SPDX-License-Identifier: Apache-2.0
"""Compare BS20 cold-window schedules or cold-score helpers on one physical card."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean, median
from tempfile import mkdtemp

from support.bs20_roster import FOCUS, IDLE, ROLLING_SYMBOL, SCORE_ARMS, SCORE_GROUPS, TABLE, duties
from support.four_rank_launch import DEFAULT_WORK, run_four_ranks
from support.large_batch_placement import field, placement, same_card
from support.packed_hbm import CARDS, admit, allowed_cards
from support.reporting import atomic_json


HERE = Path(__file__).resolve().parent
ARMS = ("fixed", "team", "global")


def row_groups(table):
    return [[win.index(r) for r in range(20)] for win in table]


def plan(phase, arms=ARMS):
    for arm in arms:
        table = duties(arm, phase)
        busy = [sum(win[g] != IDLE for win in table) for g in range(32)]
        print(f"{arm}: duties/group histogram={ {n: busy.count(n) for n in sorted(set(busy))} } "
              f"R0 cold groups={[win.index(0) for win in table]} (Post on even AIV)")


def run_arm(env, arm, base=None, *, guarded=False):
    child = dict(env, BS20_ROSTER_ARM=arm)
    if base:
        child["BS20_ROSTER_PLACEMENT_ROOT"] = str(base)
        if guarded:
            child["BS20_ROSTER_FIXED_ROOT"] = str(base)
    return run_four_ranks(child, f"{'guarded' if guarded else 'natural'}/{arm}")


def load_arm(root, group, arm, phase, guarded, *, prefetch_only=False):
    cell = root/f"g{group}/bs20/block1/fused"
    rec = json.loads((cell/"packed_result.json").read_bytes())
    checks = rec["bs20_measured"]
    if (not (cell/"placement_verified").is_file() or rec["correctness"] != "PASS" or rec["bs20_arm"] != arm
            or rec["bs20_guarded"] != guarded or rec["calls"] != 10 or len(checks) != 10
            or rec["diagnostic_ranks"]["ranks"] != [1024, 1568, 1792, 2048]
            or rec["diagnostic_cold_build_fingerprint"] == rec["cold_build_fingerprint"]):
        raise ValueError(f"Incomplete or wrong experiment in {cell}")
    proof_key = "ordered_prefetch_match" if prefetch_only else "ordered_match"
    if prefetch_only and not rec["bs20_direct_control"][proof_key]:
        raise ValueError(f"Independent diagnostic changed the frozen prefetch in {cell}")
    for i, check in enumerate(checks):
        s = (phase+i) % 32
        if (s != check["phase"] or check["owners"] != [list(range(20)), *row_groups(duties(arm, s))]
                or (guarded and not check["ordered"][proof_key])):
            raise ValueError(f"Wrong device schedule or work in {cell}, graph state {i}")
    return rec, placement(cell/"thp.json")


def compare(control, rec):
    matches = []
    for i, (a, b) in enumerate(zip(control["bs20_measured"], rec["bs20_measured"], strict=True)):
        counts = all(control["traffic"][i][k] == rec["traffic"][i][k]
                     for k in ("row_window_prefetch", "row_query_final"))
        matches.append(counts and a["work"] == b["work"])
    ordered_trace = all(control[k] == rec[k] for k in ("bs20_window_sha256", "bs20_tail_sha256"))
    eligible = len(matches) == 10 and all(matches) and ordered_trace
    clocks = rec["bs20_clocks"]
    delays = [r["score_ready_to_useful_post_us"] for r in clocks if r["score_ready_to_useful_post_us"] is not None]
    next_starts = [t for r in clocks if r["window"] > 1 for t in r["score_begin_minus_prior_commit_us"]]
    loads = rec["bs20_window_us_by_group"]
    return dict(graph_mean_us=rec["graph_mean_us"], li23_mean_us=rec["mean_us"]["LI23"],
                paired_measured_work_calls=sum(matches), diagnostic_ordered_match=ordered_trace,
                fixed_work_graph_saved_us=control["graph_mean_us"]-rec["graph_mean_us"] if eligible else None,
                diagnostic=dict(ready_to_useful_post_p50_us=median(delays) if delays else None,
                                next_score_start_minus_prior_commit_p50_us=median(next_starts),
                                slowest_group_rank_to_commit_sum_us=max(loads),
                                primary_mean_us=sum(loads[:20])/20, helper_mean_us=sum(loads[20:])/12))


def scorer_work_counts(control, treatment, guarded):
    counts = dict(windows=0, tail=0, both=0, ambiguous_tail=0)
    for a, b, ta, tb in zip(control["bs20_measured"], treatment["bs20_measured"],
                            control["traffic"], treatment["traffic"], strict=True):
        windows = ta["row_window_prefetch"] == tb["row_window_prefetch"] and a["work"]["windows"] == b["work"]["windows"]
        if guarded:
            # The device journal names the issuing Q for each ordered GET.
            qa, qb = (call["ordered"]["actual_final_sha256"] for call in (a, b))
        else:
            # A retired slot can belong to a token selected by several Qs. Treat
            # ambiguous reconstruction as unknown even when both digests are null.
            qa, qb = (call["work"]["tail_by_q"] for call in (a, b))
        counts["ambiguous_tail"] += int(qa is None or qb is None)
        tail = (qa is not None and qa == qb and ta["row_query_final"] == tb["row_query_final"]
                and a["work"]["tail"] == b["work"]["tail"])
        counts["windows"] += int(windows)
        counts["tail"] += int(tail)
        counts["both"] += int(windows and tail)
    return counts


def report(roots, phase, guarded):
    rows = []
    score_helpers = "rolling" in roots
    arms = SCORE_ARMS if score_helpers else ARMS
    groups = SCORE_GROUPS if score_helpers else FOCUS
    guard_options = {"prefetch_only": True} if score_helpers and guarded else {}
    for g in groups:
        fixed, target = load_arm(roots["fixed"], g, "fixed", phase, guarded, **guard_options)
        team = None
        for arm in arms:
            root = roots[arm]
            rec, actual = load_arm(root, g, arm, phase, guarded, **guard_options)
            if (not same_card(root, roots["fixed"]) or rec["identity"] != fixed["identity"] or target != actual
                    or any(field(root, k) != field(roots["fixed"], k) for k in ("kvaf_tree", "kvaf", "native"))):
                raise ValueError("Cross-card, source, SDK, input or placement mismatch")
            if score_helpers:
                symbol = ROLLING_SYMBOL if arm == "rolling" else "v9_li_large_four_ranks"
                if rec["measured_cold_symbol"] != symbol or rec["diagnostic_cold_symbol"] != symbol + "_trace":
                    raise ValueError(f"Unexpected score kernel in {root}")
                if arm == "rolling" and rec["cold_build_fingerprint"] == fixed["cold_build_fingerprint"]:
                    raise ValueError("Fixed and rolling scorer used the same timing image")
            if arm == "team":
                team = rec
                if team["cold_build_fingerprint"] == fixed["cold_build_fingerprint"]:
                    raise ValueError("Baseline and rotation used the same cold image")
            if arm == "global" and rec["cold_build_fingerprint"] != team["cold_build_fingerprint"]:
                raise ValueError("Team and global must differ only in the duty table")
            row = dict(group=g, arm=arm, root=str(root), **compare(fixed, rec))
            if score_helpers:
                work = scorer_work_counts(fixed, rec, guarded)
                row["ordered_work_matches"] = work
                row["paired_measured_work_calls"] = work["both"]
                if work["both"] != 10:
                    row["fixed_work_graph_saved_us"] = None
                print(f"G{g} {arm} ordered GET calls windows={work['windows']}/10 tail={work['tail']}/10 "
                      f"both={work['both']}/10 ambiguous_tail={work['ambiguous_tail']}/10")
                if guarded:
                    checks = [call["ordered"] for call in rec["bs20_measured"]]
                    row["tail_matches_natural_reference"] = {
                        part: sum(check["ordered_tail_" + part + "_match"] for check in checks)
                        for part in ("source", "destination")
                    }
                    print(f"G{g} {arm} tail vs archived reference "
                          + " ".join(f"{k}={v}/10" for k, v in row["tail_matches_natural_reference"].items()))
            delta = row["fixed_work_graph_saved_us"]
            status = f"{delta:+.2f}" if delta is not None else "N/A (ordered work differs)"
            print(f"G{g} {arm:6} graph={row['graph_mean_us']:.2f} us/call "
                  f"LI23={row['li23_mean_us']:.2f} us paired={row['paired_measured_work_calls']}/10 "
                  f"vs_fixed_saved_us={status}")
            d = row["diagnostic"]
            useful = d["ready_to_useful_post_p50_us"]
            print(f"  diagnostic us: group max={d['slowest_group_rank_to_commit_sum_us']:.2f} "
                  f"primary/helper means={d['primary_mean_us']:.2f}/{d['helper_mean_us']:.2f} "
                  f"ready->useful Post P50={'N/A' if useful is None else format(useful, '.2f')} "
                  f"next score start - prior commit P50={d['next_score_start_minus_prior_commit_p50_us']:+.2f}")
            if score_helpers:
                stages = ("LI", "LI1", "LI23", "tail")
                row["mode"] = "guarded" if guarded else "natural"
                protocol = rec.get("graph_protocol")
                if protocol is not None:
                    row["graph_protocol"] = protocol
                    print(f"G{g} {arm} {row['mode']} GRAPH_PROTOCOL "
                          f"captures={protocol['captured_graphs']} calls_in_graph={protocol['calls_per_graph']} "
                          f"warmup_submissions={protocol['warmup_graph_submissions']} "
                          f"timed_submissions={protocol['official_graph_submissions']} "
                          f"event_pairs={protocol['device_event_pairs']} profiled_calls={protocol['profiled_calls']}")
                row["mean_us"] = {key: rec["mean_us"][key] for key in stages}
                row["p50_us"] = {key: rec["p50_us"][key] for key in stages}
                traced = rec["bs20_clocks"]
                for key in ("primary_prefix_score_us", "after_primary_prefix_to_ready_us"):
                    d[key + "_p50_by_cold_window"] = [
                        median(v for event in traced if event["window"] == w for v in event[key]) for w in range(1, 4)]
                print(f"  {row['mode']} " + " ".join(
                    f"{s}_mean/P50_us={row['mean_us'][s]:.2f}/{row['p50_us'][s]:.2f}" for s in stages))
                print("  separate diagnostic P50 per cold window (us): " + " ".join(
                    f"{k}=" + "/".join(f"{t:.2f}" for t in d[k + "_p50_by_cold_window"])
                    for k in ("primary_prefix_score_us", "after_primary_prefix_to_ready_us")))
                if arm == "rolling":
                    if guarded:
                        if work["windows"] != 10 or fixed["bs20_window_sha256"] != rec["bs20_window_sha256"]:
                            raise ValueError(f"Guarded arms disagree on their ordered prefetch work for G{g}")
                        li_stages = ("LI", "LI1", "LI23")
                        row["fixed_prefetch_saved_mean_us"] = {s: fixed["mean_us"][s] - rec["mean_us"][s] for s in li_stages}
                        row["fixed_prefetch_saved_p50_us"] = {s: fixed["p50_us"][s] - rec["p50_us"][s] for s in li_stages}
                        print("  fixed ordered prefetch, saved mean/P50 us: " + " ".join(
                            f"{s}={row['fixed_prefetch_saved_mean_us'][s]:+.2f}/{row['fixed_prefetch_saved_p50_us'][s]:+.2f}"
                            for s in li_stages))
                    else:
                        savings = dict(graph=fixed["graph_mean_us"] - rec["graph_mean_us"],
                                       **{s: fixed["mean_us"][s] - rec["mean_us"][s] for s in stages})
                        row["observed_fixed_minus_rolling_mean_us"] = savings
                        print("  natural observed fixed-minus-rolling mean us: " + " ".join(
                            f"{s}={t:+.2f}" for s, t in savings.items()))
            if arm == "global":
                # Team and global can match one another even if neither matched fixed.
                paired = compare(team, rec)
                versus = {k: paired[k] for k in ("paired_measured_work_calls", "diagnostic_ordered_match",
                                                  "fixed_work_graph_saved_us")}
                loads = team["bs20_window_us_by_group"]
                same = paired["diagnostic_ordered_match"]
                team_gap = abs(sum(loads[:20])/20 - sum(loads[20:])/12)
                versus["peak_group_saved_us"] = max(loads) - d["slowest_group_rank_to_commit_sum_us"] if same else None
                versus["primary_helper_gap_reduction_us"] = team_gap - abs(d["primary_mean_us"]-d["helper_mean_us"]) if same else None
                row["vs_team"] = versus
                print("  global vs team (positive = improvement): " + " ".join(
                    f"{k}={'N/A' if v is None else format(v, '+.2f')}" for k, v in versus.items() if k.endswith("_us")))
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-helpers", action="store_true",
                        help="compare fixed vs epoch-dependent scoring helpers on all five traces; fixed Post owners")
    parser.add_argument("--phase", type=int, choices=range(32), default=0, metavar="0..31")
    parser.add_argument("--donor-phase", type=int, choices=range(4), default=0,
                        help="shift the four extra BS20 donor rows, using the same inputs in both arms")
    parser.add_argument("--plan", action="store_true", help="print the CPU schedule without accessing any device")
    parser.add_argument("--guarded", action="store_true", help="also run checked ordered-GET controls; not natural timing")
    parser.add_argument("--resume-guard", type=Path, metavar="COMPARISON_JSON",
                        help="reuse completed same-card natural scoring runs and measure only the two guarded arms")
    parser.add_argument("--cards", choices=CARDS, nargs="+", help="permitted physical cards in preference order")
    parser.add_argument("--wait-seconds", type=int, default=300, help="bounded wait for free HBM (default 300)")
    args = parser.parse_args()
    if args.resume_guard and not (args.score_helpers and args.guarded):
        parser.error("--resume-guard requires --score-helpers --guarded")
    if args.donor_phase and not args.score_helpers:
        parser.error("--donor-phase requires --score-helpers")
    arms = SCORE_ARMS if args.score_helpers else ARMS
    groups = SCORE_GROUPS if args.score_helpers else FOCUS
    plan(args.phase, arms)
    if args.score_helpers:
        print(f"BS20 score helpers: groups={groups} donor_phase={args.donor_phase}; fixed Post owners, ranks and limits")
    if args.plan:
        return
    conflicts = ("BS20_ROSTER_FIXED_ROOT", "BS20_ROSTER_PLACEMENT_ROOT", "BS20_RESUMED_NATIVE", "PEER_PACKED_RESUME",
                 "PEER_FOUR_RANK_AUDIT", "PEER_FOUR_RANK_FOLLOWUP", "PEER_RANK_DIAG_SOURCE", "PEER_BS32_LI")
    if any(os.environ.get(k) for k in conflicts):
        parser.error("Unset external archive, followup, rotation and resume overrides for a fresh paired experiment")
    card = admit(allowed_cards(args.cards, os.environ), 20, args.wait_seconds)
    print(f"SELECTED_PHYSICAL_NPU={card} (pinned for every arm)", flush=True)
    env = dict(os.environ, PEER_TIMED_SOURCE=str(HERE.parents[2]), PEER_PHYSICAL_NPU=card,
               ASCEND_RT_VISIBLE_DEVICES=card, PEER_PACKED_HBM_WAIT=str(args.wait_seconds),
               FIXED_Q4_BATCHES="20", FIXED_Q4_GROUPS=" ".join(map(str, groups)),
               BS20_SCORE_HELPERS="1" if args.score_helpers else "0",
               BS20_SCORE_DONOR_PHASE=str(args.donor_phase),
               BS20_ROSTER_PHASE=str(args.phase), PEER_FOUR_WINDOW_CARRY="0", PEER_LOCAL_WINDOW_CLOCKS="0")
    base = None
    if args.resume_guard:
        from support.bs20_guard_resume import recover_natural
        data, base = recover_natural(args.resume_guard, card, args.phase, HERE.parents[2], load_arm,
                                     donor_phase=args.donor_phase)
        env["BS20_RESUMED_NATIVE"] = field(base, "native")
        data["natural_archive"] = str(args.resume_guard.resolve())
        print(f"NATURAL_REUSED={data['natural_archive']}", flush=True)
    else:
        data = {"physical_npu": int(card), "phase_base": args.phase}
        if args.score_helpers:
            data.update(groups=list(groups), post_owners="fixed", measured_arms=list(arms), donor_phase=args.donor_phase)
        else:
            data["schedule"] = json.loads(TABLE.read_bytes())
    area = Path(env.get("PEER_G2_WORK", DEFAULT_WORK)).resolve()/"peer-baseline"
    area.mkdir(exist_ok=True, parents=True)
    out = Path(mkdtemp(prefix="bs20-score-helpers." if args.score_helpers else "bs20-cold-roster.", dir=area))
    print(f"COMPARISON_ROOT={out}", flush=True)
    result_path = out / "comparison.json"
    if args.resume_guard:
        atomic_json(result_path, data)
    modes = [True] if args.resume_guard else [False, True] if args.guarded else [False]
    for guarded in modes:
        if guarded:
            print(f"GUARDED_CHECK natural_results={result_path}", flush=True)
        roots = {}
        for arm in arms:
            roots[arm] = run_arm(env, arm, base, guarded=guarded)
            if base is None:
                base = roots[arm]
        label = "guarded" if guarded else "natural"
        data[label] = report(roots, args.phase, guarded)
        if args.score_helpers:
            key = "fixed_prefetch_saved_mean_us" if guarded else "observed_fixed_minus_rolling_mean_us"
            rows = [r[key] for r in data[label] if r["arm"] == "rolling"]
            totals = {k: mean(row[k] for row in rows) for k in rows[0]}
            label_key = "guarded_five_group_equal_weight_fixed_prefetch_saved_mean_us" if guarded else (
                "natural_five_group_equal_weight_fixed_minus_rolling_mean_us")
            data[label_key] = totals
            print(f"FIVE_GROUP_EQUAL_WEIGHT {label} saved mean us: " + " ".join(
                f"{stage}={delta:+.2f}" for stage, delta in totals.items()))
        atomic_json(result_path, data)
        print(f"COMPARISON_{label.upper()}={result_path}", flush=True)
    print(f"COMPARISON={out/'comparison.json'}")


if __name__ == "__main__":
    main()
