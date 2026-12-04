# SPDX-License-Identifier: Apache-2.0
"""Plan a fixed-wave owner-only A/B using the previous A5 heavy-first trace."""

import json
from pathlib import Path

from joint_plan import assign, group_open_ticks, load, post_groups, summary
from terminal_trial_plan import manifest as terminal_manifest


# A5-20, MR56 498a46c, mr55-wave-plan.i1k9tK, seed 43. Canonical Get
# counts match across late_heavy and heavy_first in the prior replay.
CANONICAL_GET = (
    132, 135, 135, 132, 132, 132, 130, 133, 133, 134, 131, 133, 134, 132, 134, 132,
    132, 136, 134, 133, 130, 132, 132, 132, 135, 131, 134, 131, 2258, 2252, 2265, 2264,
)
SCORE_START = (0, 32312, 68079, 104039, 143606, 186096, 228634, 268045)
# These readiness stamps are in heavy_first execution order.
SCORE_READY = (
    35657, 35937, 35972, 35887, 71633, 72038, 73122, 73657,
    110660, 107982, 108656, 110046, 153700, 150699, 151268, 153661,
    193036, 193803, 194139, 195047, 236101, 233994, 233772, 236132,
    278966, 275703, 276449, 279286, 332659, 333477, 329251, 334309,
)
PATH_CAPS = (25, 32, 48, 80)
BEAM_WIDTH = 2
MAX_STEPS = 5


def choose_owners(widths, baseline, score, fit, path_caps=PATH_CAPS):
    """Search one-row owner moves while simulating group FIFO and two CQ credits."""
    groups = post_groups(widths[-1])
    fits = [dict(fit, path_get_per_ktick=rate) for rate in path_caps]

    def forecast(owners):
        return [summary(widths, owners, scenario, score) for scenario in fits]

    control = forecast(baseline)
    forecasts = {baseline: control}

    def rank(owners):
        if owners not in forecasts:
            forecasts[owners] = forecast(owners)
        predicted = forecasts[owners]
        cq_delta = [after["last_cq"] - before["last_cq"] for before, after in zip(control, predicted)]
        post_delta = [after["last_post"] - before["last_post"] for before, after in zip(control, predicted)]
        edits = sum(a != b for a, b in zip(baseline, owners))
        return max(cq_delta), sum(cq_delta), max(post_delta), sum(post_delta), edits, owners

    seeds = {baseline, *(assign(widths, scenario, score) for scenario in fits)}
    beam = sorted((owners for owners in seeds if len(set(owners)) == groups), key=rank)[:BEAM_WIDTH]
    for _ in range(MAX_STEPS):
        for owners in beam:
            for row, previous in enumerate(owners):
                # Keep every physical Post group in use.
                if owners.count(previous) == 1:
                    continue
                for group in range(groups):
                    if group != previous:
                        rank(owners[:row] + (group,) + owners[row + 1:])
        next_beam = sorted(forecasts, key=rank)[:BEAM_WIDTH]
        if next_beam == beam:
            break
        beam = next_beam

    best = beam[0]
    worst_delta, total_delta, *_ = rank(best)
    if worst_delta > 0 or total_delta >= 0:
        best = baseline
    comparisons = []
    for cap, before, after in zip(path_caps, control, forecasts[best]):
        comparisons.append(dict(
            shared_path_get_per_us=cap,
            baseline={key: before[key] for key in ("last_post", "last_cq", "unposted_at_score_done")},
            candidate={key: after[key] for key in ("last_post", "last_cq", "unposted_at_score_done")},
            last_cq_saved_ticks=before["last_cq"] - after["last_cq"],
        ))
    return best, comparisons, len(forecasts)


def manifest():
    control = terminal_manifest()["arms"]["heavy_first"]
    widths = tuple(control["score_aics"])
    owners = tuple(control["post_owners"])
    order = control["row_order"]
    fit = load(Path(__file__).with_name("joint_calibration.json"))
    fit["unique_get"] = [CANONICAL_GET[request] for request in order]
    score = (SCORE_START, SCORE_READY)
    candidate, comparisons, searched = choose_owners(widths, owners, score, fit)
    opens = group_open_ticks(widths, SCORE_START)
    moves = [
        dict(wave_slot=row, request_id=order[row], before_group=before, after_group=after,
             before_open_ticks=opens[before], after_open_ticks=opens[after])
        for row, (before, after) in enumerate(zip(owners, candidate)) if before != after
    ]
    return dict(
        arms=dict(
            heavy_first=control,
            heavy_balanced=dict(control, post_owners=list(candidate)),
            heavy_combined=dict(control, post_owners=list(candidate), terminal_mode=3),
        ),
        comparisons=[["heavy_first", "heavy_balanced"], ["heavy_balanced", "heavy_combined"]],
        model=dict(
            evidence="A5-20 MR56 498a46c, mr55-wave-plan.i1k9tK, heavy_first diagnostic, seed 43",
            scope="prior-trace owner sensitivity only; descriptor preloading is not modeled",
            shared_path_scope="assumed caps; not hardware bandwidth measurements",
            decision="owner_search" if moves else "fallback_to_pinned_owners",
            evaluated_owner_maps=searched,
            score_start_ticks=SCORE_START,
            score_ready_ticks=SCORE_READY,
            canonical_unique_get=CANONICAL_GET,
            total_unique_get=sum(CANONICAL_GET),
            group_open_ticks=opens,
            moves=moves,
            scenarios=comparisons,
        ),
    )


if __name__ == "__main__":
    print(json.dumps(manifest(), indent=2))
