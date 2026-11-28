# SPDX-License-Identifier: Apache-2.0
"""Same-card G2/G7 BS20 replay. --plan is offline; --guarded adds three controlled arms."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from tempfile import mkdtemp

from support.bs20_roster import FOCUS, IDLE, TABLE, duties
from support.large_batch_placement import field, placement, same_card
from support.packed_hbm import admit, allowed_cards


HERE = Path(__file__).resolve().parent
ARMS = ("fixed", "team", "global")
DEFAULT_WORK = "/home/c00982601/CacheOS/ubmem-validation/recent-index-threshold"


def row_groups(table):
    return [[win.index(r) for r in range(20)] for win in table]


def plan(phase):
    for arm in ARMS:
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
    print(f"\nBEGIN {'guarded' if guarded else 'natural'}/{arm}", flush=True)
    roots = []
    with subprocess.Popen(["bash", str(HERE/"large_batch_npu4.sh"), "--four-ranks-candidate-only"],
                          env=child, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            if line.startswith("RESULT_ROOT="):
                roots.append(Path(line.removeprefix("RESULT_ROOT=").strip()))
        if proc.wait():
            raise SystemExit(f"{arm} failed (exit {proc.returncode}); see the worker log above")
    if len(roots) != 1 or not (roots[0]/"packed_summary.json").is_file():
        raise ValueError(f"Incomplete replay for {arm}: {roots}")
    return roots[0]


def load_arm(root, group, arm, phase, guarded):
    cell = root/f"g{group}/bs20/block1/fused"
    rec = json.loads((cell/"packed_result.json").read_bytes())
    checks = rec["bs20_measured"]
    if (not (cell/"placement_verified").is_file() or rec["correctness"] != "PASS" or rec["bs20_arm"] != arm
            or rec["bs20_guarded"] != guarded or rec["calls"] != 10 or len(checks) != 10
            or rec["diagnostic_ranks"]["ranks"] != [1024, 1568, 1792, 2048]
            or rec["diagnostic_cold_build_fingerprint"] == rec["cold_build_fingerprint"]):
        raise ValueError(f"Incomplete or wrong experiment in {cell}")
    for i, check in enumerate(checks):
        s = (phase+i) % 32
        if (s != check["phase"] or check["owners"] != [list(range(20)), *row_groups(duties(arm, s))]
                or (guarded and not check["ordered"]["ordered_match"])):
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


def report(roots, phase, guarded):
    rows = []
    for g in FOCUS:
        fixed, target = load_arm(roots["fixed"], g, "fixed", phase, guarded)
        team = None
        for arm in ARMS:
            root = roots[arm]
            rec, actual = load_arm(root, g, arm, phase, guarded)
            if (not same_card(root, roots["fixed"]) or rec["identity"] != fixed["identity"] or target != actual
                    or any(field(root, k) != field(roots["fixed"], k) for k in ("kvaf_tree", "kvaf", "native"))):
                raise ValueError("Cross-card, source, SDK, input or placement mismatch")
            if arm == "team":
                team = rec
                if team["cold_build_fingerprint"] == fixed["cold_build_fingerprint"]:
                    raise ValueError("Baseline and rotation used the same cold image")
            if arm == "global" and rec["cold_build_fingerprint"] != team["cold_build_fingerprint"]:
                raise ValueError("Team and global must differ only in the duty table")
            row = dict(group=g, arm=arm, root=str(root), **compare(fixed, rec))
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
    parser.add_argument("--phase", type=int, choices=range(32), default=0, metavar="0..31")
    parser.add_argument("--plan", action="store_true", help="print the CPU schedule without accessing any device")
    parser.add_argument("--guarded", action="store_true", help="also run checked ordered-GET controls; not natural timing")
    parser.add_argument("--cards", choices=("4", "3"), nargs="+", help="permitted physical cards in preference order")
    parser.add_argument("--wait-seconds", type=int, default=300, help="bounded wait for free HBM (default 300)")
    args = parser.parse_args()
    plan(args.phase)
    if args.plan:
        return
    conflicts = ("BS20_ROSTER_FIXED_ROOT", "BS20_ROSTER_PLACEMENT_ROOT", "PEER_PACKED_RESUME",
                 "PEER_FOUR_RANK_AUDIT", "PEER_FOUR_RANK_FOLLOWUP", "PEER_RANK_DIAG_SOURCE", "PEER_BS32_LI")
    if any(os.environ.get(k) for k in conflicts):
        parser.error("Unset external archive, followup, rotation and resume overrides for a fresh paired experiment")
    card = admit(allowed_cards(args.cards, os.environ), 20, args.wait_seconds)
    print(f"SELECTED_PHYSICAL_NPU={card} (pinned for every arm)", flush=True)
    env = dict(os.environ, PEER_TIMED_SOURCE=str(HERE.parents[2]), PEER_PHYSICAL_NPU=card,
               ASCEND_RT_VISIBLE_DEVICES=card, PEER_PACKED_HBM_WAIT=str(args.wait_seconds),
               FIXED_Q4_BATCHES="20", FIXED_Q4_GROUPS="2 7",
               BS20_ROSTER_PHASE=str(args.phase), PEER_FOUR_WINDOW_CARRY="0", PEER_LOCAL_WINDOW_CLOCKS="0")
    area = Path(env.get("PEER_G2_WORK", DEFAULT_WORK)).resolve()/"peer-baseline"
    area.mkdir(exist_ok=True, parents=True)
    out = Path(mkdtemp(prefix="bs20-cold-roster.", dir=area))
    print(f"COMPARISON_ROOT={out}", flush=True)
    data = {"physical_npu": int(card), "phase_base": args.phase, "schedule": json.loads(TABLE.read_bytes())}
    base = None
    for guarded in ([False, True] if args.guarded else [False]):
        roots = {}
        for arm in ARMS:
            roots[arm] = run_arm(env, arm, base, guarded=guarded)
            if base is None:
                base = roots[arm]
        data["guarded" if guarded else "natural"] = report(roots, args.phase, guarded)
        (out/"comparison.json").write_text(json.dumps(data, indent=2)+"\n")
    print(f"COMPARISON={out/'comparison.json'}")


if __name__ == "__main__":
    main()
