# SPDX-License-Identifier: Apache-2.0
"""Replay measured BS32 waves and choose a call-time Score/Post plan."""
import argparse
import heapq
import json
import math
from collections import deque
from itertools import combinations_with_replacement, count
from pathlib import Path


BATCH, WAVE, WAVES = 32, 4, 8
FIXED = (32, 24, 24, 24, 24, 24, 24, 24)
STAGED = (32, 28, 28, 24, 24, 24, 24, 24)
WIDTHS = (16, 18, 20, 22, 24, 26, 28)


def post_groups(cubes):
    return (32 - cubes) // 2


def modulo_owners(widths):
    return tuple(row % WAVE % post_groups(widths[min(row // WAVE + 1, WAVES - 1)])
                 for row in range(BATCH))


def group_open_ticks(widths, starts):
    return [next(starts[wave] for wave in range(1, WAVES) if group < post_groups(widths[wave]))
            for group in range(post_groups(widths[-1]))]


def transfer_rate(fit, active):
    path = fit.get("path_get_per_ktick_by_active", {}).get(str(active), fit["path_get_per_ktick"])
    return min(fit["jetty_get_per_ktick"], path / active) / 1000


def post_cost(fit, row):
    return fit["post_fixed_ticks"] + fit["post_ticks_per_get"] * fit["unique_get"][row]


def score_timing(widths, fit):
    if widths in (FIXED, STAGED):
        observed = fit["main" if widths == FIXED else "staged"]
        return list(observed["score_start"]), list(observed["score_ready"])

    baseline = fit["main"]
    baseline_starts = baseline["score_start"]
    staged = fit["staged"]
    staged_starts = staged["score_start"]

    def periods(starts):
        return [b - a for a, b in zip(starts, starts[1:])]

    def durations(trace, wave):
        start = wave * WAVE
        return max(trace["score_ready"][start:start + WAVE]) - trace["score_start"][wave]

    base_periods, staged_periods = map(periods, (baseline_starts, staged_starts))
    advance_gain = 1 - sum(staged_periods[1:3]) / sum(base_periods[1:3])
    span_gain = 1 - sum(durations(staged, w) for w in (1, 2)) / sum(
        durations(baseline, w) for w in (1, 2))
    starts, ready = [0], []
    for wave, cubes in enumerate(widths):
        # Above 24 cubes use the measured 24/28 slope. Below 24 extend
        # the local slope with inverse-width scaling (no A5 curve there).
        fraction = (cubes - 24) / 4 if cubes >= 24 else -6 * (24 / cubes - 1)
        if not wave:
            fraction = 0
        custom = fit.get("score_scale_by_aics", {}).get(str(cubes), {})
        span_scale = custom.get("span", 1 - span_gain * fraction)
        period_scale = custom.get("period", 1 - advance_gain * fraction)
        for row in range(wave * WAVE, (wave + 1) * WAVE):
            span = baseline["score_ready"][row] - baseline_starts[wave]
            ready.append(round(starts[wave] + span * span_scale))
        if wave + 1 < WAVES:
            # Baseline already pays for its first Score to Post transition.
            penalty = fit["handoff_ticks"] if wave and widths[wave + 1] < cubes else 0
            starts.append(round(starts[wave] + base_periods[wave] * period_scale + penalty))
    return starts, ready


def simulate(widths, owners, fit, score):
    """Model row-ordered Post, its Jetty FIFO, two CQ credits and shared wire capacity."""
    starts, ready = score
    groups = post_groups(widths[-1])
    rows = [deque() for _ in range(groups)]
    wire = [deque() for _ in rows]
    credit = [0] * groups
    busy = [None] * groups
    prepared = [False] * groups
    opened = 0
    posted, cq = [None] * len(owners), [None] * len(owners)
    events, ids = [], count()

    def schedule(tick, event, item):
        heapq.heappush(events, (tick, next(ids), event, item))

    for row, owner in enumerate(owners):
        rows[owner].append(row)
        schedule(ready[row], "ready", None)
    for wave in range(1, WAVES):
        if widths[wave] < widths[wave - 1]:
            schedule(starts[wave], "open", post_groups(widths[wave]))

    now, remaining = 0, len(owners)
    while remaining:
        active = [group for group, queue in enumerate(wire) if queue]
        rate = transfer_rate(fit, len(active)) if active else 0
        wire_end = min((now + wire[g][0][1] / rate for g in active), default=math.inf)
        event_end = events[0][0] if events else math.inf
        tick = min(wire_end, event_end)
        if not math.isfinite(tick):
            raise RuntimeError("A Post request has no reachable completion")
        for g in active:
            front = wire[g][0]
            front[1] -= rate * (tick - now)
            if front[1] <= 1e-8:
                row, _ = wire[g].popleft()
                schedule(tick + fit["cq_fixed_ticks"], "cq", (g, row))
        now = tick
        while events and events[0][0] <= now:
            _, _, event, item = heapq.heappop(events)
            if event == "open":
                opened = item
            elif event == "prepare":
                prepared[item] = True
            elif event == "cq":
                group, row = item
                credit[group] -= 1
                cq[row] = tick
                remaining -= 1

        for g in range(opened):
            if prepared[g]:
                row = busy[g]
                misses = fit["unique_get"][row]
                if not misses:
                    posted[row] = cq[row] = tick
                    remaining -= 1
                    prepared[g], busy[g] = False, None
                elif credit[g] < 2:
                    wire[g].append([row, float(misses)])
                    credit[g] += 1
                    posted[row] = tick
                    prepared[g], busy[g] = False, None
            if busy[g] is None and rows[g] and ready[rows[g][0]] <= now:
                row = rows[g].popleft()
                busy[g] = row
                schedule(now + post_cost(fit, row), "prepare", g)

    return posted, cq


def summary(widths, owners, fit, score=None):
    score = score or score_timing(widths, fit)
    posted, cq = simulate(widths, owners, fit, score)
    score_end = max(score[1])
    final_post = max(posted)
    # Terminal drains are entered after the last Posted across all groups.
    final_cq = max(final_post, max(cq))
    final_status = final_cq + fit["status_ticks"]
    return {
        "score_aics": list(widths),
        "post_aivs": 64 - 2 * widths[-1],
        "post_rows_per_group": [owners.count(group) for group in range(post_groups(widths[-1]))],
        "total_get": sum(fit["unique_get"]),
        "last_score": round(score_end),
        "last_post": round(final_post),
        "last_cq": round(final_cq),
        "last_status": round(final_status),
        "post_after_score": round(final_post - score_end),
        "cq_tail": round(final_cq - final_post),
        "unposted_at_score_done": sum(stamp > score_end for stamp in posted),
        "older_unposted_at_score_done": sum(stamp > score_end for stamp in posted[:-WAVE]),
        "get_inflight_at_score_done": sum(post <= score_end < done for post, done in zip(posted, cq)),
    }


def assign(widths, fit, score):
    starts, ready = score
    opens = group_open_ticks(widths, starts)
    post_free, wire_free = list(opens), list(opens)
    cq_credit = [deque(maxlen=2) for _ in opens]
    owners = []
    for row, misses in enumerate(fit["unique_get"]):
        options = []
        for g, opens_at in enumerate(opens):
            post = max(ready[row], post_free[g]) + post_cost(fit, row)
            if misses and len(cq_credit[g]) == 2:
                post = max(post, cq_credit[g][0])
            wire_start = max(post, wire_free[g])
            # Project the link share of groups that already carry posted
            # work on this interval. Replay recomputes the rate at events.
            active = 1 + sum(other != g and open_tick <= wire_start < wire_free[other]
                             for other, open_tick in enumerate(opens))
            dma = wire_start + misses / transfer_rate(fit, active) if misses else post
            cq = dma + fit["cq_fixed_ticks"] if misses else post
            options.append((cq, post, opens_at, g, dma))
        cq, post, _, g, dma = min(options)
        owners.append(g)
        post_free[g] = post
        if misses:
            wire_free[g] = dma
            cq_credit[g].append(cq)
    return tuple(owners)


def choose(fit, experimental_late=False):
    plans = [(32,) + tuple(reversed(p))
             for p in combinations_with_replacement(WIDTHS, WAVES - 1)]
    candidates = []
    for widths in plans:
        score = score_timing(widths, fit)
        owners = assign(widths, fit, score)
        metrics = summary(widths, owners, fit, score)
        candidates.append((metrics["last_status"], metrics["unposted_at_score_done"], widths, owners, metrics))

    baseline_owners = modulo_owners(FIXED)
    main = summary(FIXED, baseline_owners, fit)
    staged = summary(STAGED, modulo_owners(STAGED), fit)
    calibrated = {24, 26, 28} | {int(width) for width in fit.get("score_scale_by_aics", {})}
    best = min(item for item in candidates if set(item[2][1:]) <= calibrated)
    best_late = min(item for item in candidates if item[2][-1] < 24)
    guard = fit["selection_guard_ticks"]
    savings = main["last_status"] - best[0]
    if experimental_late:
        _, _, widths, owners, joint = best_late
        decision = "exploratory_late_release"
    elif savings > guard:
        _, _, widths, owners, joint = best
        decision = "select"
    else:
        widths, owners, joint = FIXED, baseline_owners, main
        decision = "fallback"
    observed = {key: {field: value for field, value in fit[key].items() if not field.startswith("score_")}
                for key in ("main", "staged")}
    errors = {key: replay["last_status"] - observed[key]["last_status"]
              for key, replay in (("main", main), ("staged", staged))}
    return {
        "score_aics": list(widths),
        "post_aivs": 64 - 2 * widths[-1],
        "post_owners": list(owners),
        "row_order": list(range(BATCH)),
        "comparisons": {"main": main, "staged": staged, "joint": joint},
        "selection": {
            "decision": decision, "enumerated_plans": len(plans),
            "minimum_gain_ticks": guard, "best_measured_ticks_saved": savings,
            "calibrated_score_widths": sorted(calibrated),
            "uses_extrapolated_score_widths": sorted(set(widths[1:]) - calibrated),
            "selected_ticks_saved": main["last_status"] - joint["last_status"],
            "best_measured_range": best[4],
            "best_extrapolated": dict(best_late[4], post_owners=list(best_late[3])),
        },
        "observed_a5": observed,
        "model_last_status_error_ticks": errors,
        "evidence": fit["evidence"],
        "model": {
            "score": "fixed and staged replay the observed wave starts/readiness; other plans interpolate 26 from 24/28, reuse the observed 28 slope beyond W2/W3, and extrapolate 16/18/20/22 with inverse width",
            "post": "ascending original row ID per group; each group becomes available at the first Score wave after release",
            "transport": "two credits per group, FIFO wire work and estimated shared bandwidth caps; caps are fitted from final-CQ intervals and are not measured transport bandwidth",
            "policy": "default uses interpolated/measured widths; late-release trial explicitly searches below 24",
        },
    }


def load(path):
    fit = json.loads(path.read_text())
    if len(fit["unique_get"]) != BATCH or any(type(n) is not int or not 0 <= n <= 8192 for n in fit["unique_get"]):
        raise ValueError("Expected 32 unique Get estimates in 0..8192")
    for arm in ("main", "staged"):
        reference = fit[arm]
        starts, ready = reference["score_start"], reference["score_ready"]
        if (len(starts) != WAVES or starts[0] != 0 or any(type(t) is not int for t in starts)
                or any(a >= b for a, b in zip(starts, starts[1:]))):
            raise ValueError(f"{arm}: expected eight increasing Score starts from zero")
        if (len(ready) != BATCH
                or any(type(t) is not int or t < starts[row // WAVE] for row, t in enumerate(ready))):
            raise ValueError(f"{arm}: Score readiness must follow its wave start")
    rates = ("jetty_get_per_ktick", "path_get_per_ktick", "post_fixed_ticks")
    times = ("post_ticks_per_get", "cq_fixed_ticks", "status_ticks", "handoff_ticks", "selection_guard_ticks")
    if any(not math.isfinite(fit[k]) or fit[k] <= 0 for k in rates):
        raise ValueError("Replay requires positive rates and fixed Post cost")
    if any(not math.isfinite(fit[k]) or fit[k] < 0 for k in times):
        raise ValueError("Replay delays must be nonnegative")
    for width, scales in fit.get("score_scale_by_aics", {}).items():
        if width not in {str(c) for c in WIDTHS} or set(scales) != {"span", "period"} or any(
                not math.isfinite(scale) or scale <= 0 for scale in scales.values()):
            raise ValueError("Score width overrides need positive span and period ratios")
    for active, rate in fit.get("path_get_per_ktick_by_active", {}).items():
        if active not in {str(g) for g in range(1, 9)} or not math.isfinite(rate) or rate <= 0:
            raise ValueError("Path caps need positive rates for 1 to 8 active groups")
    return fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path,
                        default=Path(__file__).with_name("joint_calibration.json"))
    parser.add_argument("--experimental-late", action="store_true",
                        help="Choose the best modeled plan that releases below 24 Score AICs")
    args = parser.parse_args()
    print(json.dumps(choose(load(args.calibration), args.experimental_late), indent=2))


if __name__ == "__main__":
    main()
