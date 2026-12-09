# SPDX-License-Identifier: Apache-2.0
"""Pinned BS32 synthetic triplets for the native P4 and wave-plan comparison."""

import argparse
import json

IDENTITY = list(range(32))
P4_WIDTHS = [32] + [24] * 7
W8_WIDTHS = [32, 28, 28, 24, 24, 24, 24, 18]
W8_OWNERS = [
    0, 1, 1, 0, 2, 3, 1, 0, 3, 2, 1, 0, 3, 2, 1, 0,
    2, 3, 1, 0, 4, 5, 6, 2, 3, 1, 0, 4, 2, 3, 5, 6,
]
C20_OWNERS = [
    0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1,
    2, 3, 0, 1, 4, 5, 2, 3, 0, 1, 4, 5, 0, 1, 2, 3,
]
LOW_MISS_ARMS = ("prior_stock", "prior_control", "prior_c20")
HIGH_MISS_ARMS = ("prior_stock", "prior_control", "prior_width")
STAGGER_ARMS = ("prior_stock", "prior_p4_burst", "prior_p4_limited")
NATIVE_PRIOR_ARMS = frozenset(STAGGER_ARMS)
CASES = {
    **{f"uniform-miss{n}": ("uniform10", n, LOW_MISS_ARMS) for n in (0, 3, 5)},
    **{f"uniform-high-miss{n}": ("uniform10", n, HIGH_MISS_ARMS) for n in (15, 20)},
    **{f"late{heavy}-miss{miss}": (f"late{heavy}", miss, STAGGER_ARMS)
       for heavy in (4, 8) for miss in (3, 5, 10, 15, 20)},
}
DEFAULT = ("late8-miss10", "late4-miss20", "uniform-high-miss15", "uniform-high-miss20")


def make_plan(case):
    fixture, miss, names = CASES[case]
    misses = [miss] * 32
    if names == STAGGER_ARMS:
        heavy = int(fixture[-1])
        light = max(0, miss - 10)
        high = light + 32 * (miss - light) // heavy
        misses = [light] * (32 - heavy) + [high] * heavy
    assert sum(misses) == 32 * miss
    stock = dict(score_aics=P4_WIDTHS, post_owners=None, row_order=IDENTITY,
                 row_misses=misses, fixture_miss_percent=miss, terminal_mode=0)
    w8 = dict(stock, score_aics=W8_WIDTHS, post_owners=W8_OWNERS)
    if names == LOW_MISS_ARMS:
        variants = w8, dict(w8, score_aics=W8_WIDTHS[:-1] + [20], post_owners=C20_OWNERS)
    elif names == HIGH_MISS_ARMS:
        variants = w8, dict(w8, score_aics=[32, 24, 24, *W8_WIDTHS[3:]])
    else:
        peak = max(misses)
        heavy = [i for i, value in enumerate(misses) if value == peak]
        light = [i for i in IDENTITY if misses[i] < peak]
        slots = sorted(4 * (i // 2) + (i // 2 + 2 * (i % 2)) % 4 for i in range(len(heavy)))
        placed = dict(zip(slots, heavy))
        rest = iter(light)
        limited = [placed[i] if i in placed else next(rest) for i in IDENTITY]
        assert sorted(limited) == IDENTITY
        variants = dict(stock, row_order=heavy + light), dict(stock, row_order=limited)
    return dict(
        arms=dict(zip(names, (stock, *variants))),
        comparisons=[[names[0], names[1]], [names[0], names[2]], [names[1], names[2]]],
        model=dict(case=case, fixture=fixture, prior_source="synthetic fixture class"),
    )


def validate_manifest(manifest):
    if manifest != make_plan(manifest["model"]["case"]):
        raise ValueError("The report manifest must match the pinned three-arm plan")


def arm_records(plan, reverse):
    records = list(plan["arms"].items())
    if reverse:
        records.reverse()
    for arm, spec in records:
        owners = spec["post_owners"]
        score = spec["score_aics"]
        fields = (
            arm, spec["fixture_miss_percent"], 64 - 2 * score[-1],
            ",".join(map(str, score)) if owners is not None else "",
            ",".join(map(str, owners)) if owners is not None else "",
            ",".join(map(str, spec["row_order"])), ",".join(map(str, spec["row_misses"])),
        )
        print("|".join(map(str, fields)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--list", choices=("default", "all"))
    parser.add_argument("--arms", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.list:
        print("\n".join(DEFAULT if args.list == "default" else CASES))
    elif args.case:
        plan = make_plan(args.case)
        if args.arms:
            arm_records(plan, args.reverse)
        else:
            print(json.dumps(plan, indent=2))
    else:
        parser.error("Specify --case or --list")
