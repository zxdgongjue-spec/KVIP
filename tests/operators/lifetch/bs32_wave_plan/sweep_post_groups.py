# SPDX-License-Identifier: Apache-2.0
"""Replay a 4–8 Post-group sweep with the BS32 joint planner."""

import argparse
from itertools import combinations_with_replacement
import json
from pathlib import Path

from joint_plan import BATCH, FIXED, STAGED, WAVE, WAVES, WIDTHS
from joint_plan import assign, load, modulo_owners, post_groups, score_timing, summary


def projected_score(widths, fit):
    joint = fit.get("observed_joint", {})
    if list(widths) == joint.get("score_aics"):
        return list(joint["score_start"]), list(joint["score_ready"])
    starts, ready = score_timing(widths, fit)
    measured = fit.get("last_wave_ready_offsets_by_aics", {}).get(str(widths[-1]))
    if widths not in (FIXED, STAGED) and measured is not None:
        if len(measured) != WAVE or any(type(tick) is not int or tick < 0 for tick in measured):
            raise ValueError("Expected four nonnegative readiness offsets per last-wave Score width")
        ready[-WAVE:] = [starts[-1] + delay for delay in measured]
    return starts, ready


def candidate(widths, fit, owners=None):
    score = projected_score(widths, fit)
    if owners is None:
        owners = assign(widths, fit, score)
    groups = post_groups(widths[-1])
    return dict(
        summary(widths, owners, fit, score),
        post_owners=list(owners),
        row_order=list(range(BATCH)),
        final_groups=groups,
        group_open_wave=[
            next(i for i, width in enumerate(widths, 1) if group < post_groups(width))
            for group in range(groups)
        ],
        final_group_wave=widths.index(widths[-1]) + 1,
        last_wave_get=sum(fit["unique_get"][-WAVE:]),
        post_get_per_group=[
            sum(count for owner, count in zip(owners, fit["unique_get"]) if owner == group)
            for group in range(groups)
        ],
    )


def ordering(item):
    return item["last_status"], item["unposted_at_score_done"], item["score_aics"]


def sweep(fit):
    by_group = {group: [] for group in range(4, 9)}
    examined = 0
    for tail in combinations_with_replacement(WIDTHS, WAVES - 1):
        examined += 1
        group = post_groups(tail[0])
        if group in by_group:
            widths = (32,) + tuple(reversed(tail))
            by_group[group].append(candidate(widths, fit))
    scenarios = {
        "any": range(2, 9),
        "w4_to_w6": range(4, 7),
        "w7_to_w8": range(7, 9),
    }
    best = {
        str(group): {
            name: min((c for c in candidates if c["final_group_wave"] in waves), key=ordering)
            for name, waves in scenarios.items()
        }
        for group, candidates in by_group.items()
    }
    controls = {
        "main": candidate(FIXED, fit, modulo_owners(FIXED)),
        "staged": candidate(STAGED, fit, modulo_owners(STAGED)),
    }
    if "observed_joint" in fit:
        joint = fit["observed_joint"]
        controls["joint"] = candidate(tuple(joint["score_aics"]), fit, joint["post_owners"])
    return {
        "evidence": fit["evidence"],
        "enumerated_widths": examined,
        "last_wave_ready_offsets_by_aics": fit.get("last_wave_ready_offsets_by_aics", {}),
        "semantics": (
            "These are trace-calibrated model predictions. The optional readiness offsets "
            "anchor only the last Score wave. Other widths below 24 AIC and shared wire "
            "rates are extrapolated unless supplied as calibrated overrides. Requests stay in "
            "the original row order and all entries preserve the same unique Get demand."
        ),
        "control": controls,
        "best_by_final_group": best,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path,
                        default=Path(__file__).with_name("joint_calibration.json"))
    parser.add_argument("--plan-dir", type=Path,
                        help="Write each winner as a KVIP_WAVE_JOINT_PLAN JSON file")
    args = parser.parse_args()
    result = sweep(load(args.calibration))
    if args.plan_dir is not None:
        args.plan_dir.mkdir(parents=True, exist_ok=True)
        for group, cases in result["best_by_final_group"].items():
            for name, plan in cases.items():
                path = args.plan_dir / f"g{group}-{name}.json"
                path.write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
