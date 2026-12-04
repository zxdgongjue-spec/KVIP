"""Choose an immutable BS32/P4 plan from measured curves and request priors."""

import argparse
import csv
import heapq
import json
import math
from collections import deque
from itertools import combinations_with_replacement, count
from pathlib import Path


FIXED = (32,) + (24,) * 7


def simulate(requests, order, plan, curves):
    """Round releases, deterministic owner, two credits and a shared fluid link."""
    queues = [deque() for _ in range(4)]
    ready = [deque() for _ in queues]
    inflight = [0] * 4
    open_at = 0
    busy = [None] * 4
    staged = [False] * 4
    events, event_id = [], count()

    def push(time, kind, value):
        heapq.heappush(events, (time, next(event_id), kind, value))

    release, previous = 0.0, 32
    for wave, cubes in enumerate(plan):
        groups = (32 - cubes) // 2
        if cubes < previous:
            release += curves["handoff_us"]
            push(release, "open", groups)
        previous = cubes
        positions = order[4 * wave:4 * (wave + 1)]
        tiles = sum(requests[row][0] for row in positions)
        release += curves["score_us"][str(cubes)] * tiles / 4096
        owners = (32 - plan[min(wave + 1, 7)]) // 2
        push(release, "ready", [(i % owners, row) for i, row in enumerate(positions)])

    now, completed = 0.0, set()
    while len(completed) != 32:
        active = [group for group, queue in enumerate(queues) if queue]
        rate = min(curves["jetty_tokens_per_us"], curves["path_tokens_per_us"] / len(active)) if active else 0
        wire_end = min((now + queues[g][0][1] / rate for g in active), default=math.inf)
        event_end = events[0][0] if events else math.inf
        then = min(wire_end, event_end)
        assert math.isfinite(then), "Unfinished request without a legal owner"
        for g in active:
            item = queues[g][0]
            item[1] -= rate * (then - now)
            if item[1] <= 1e-8:
                row, _ = queues[g].popleft()
                push(then + curves["cq_us"], "cq", (g, row))
        now = then

        while events and events[0][0] <= now:
            _, _, kind, item = heapq.heappop(events)
            if kind == "open":
                open_at = item
            elif kind == "ready":
                for g, row in item:
                    ready[g].append(row)
            elif kind == "stage":
                staged[item] = True
            else:
                g, row = item
                assert row not in completed
                completed.add(row)
                inflight[g] -= 1
        for g in range(open_at):
            if staged[g]:
                row = busy[g]
                misses = requests[row][1]
                if misses == 0 or inflight[g] < 2:
                    if misses:
                        queues[g].append([row, float(misses)])
                        inflight[g] += 1
                    else:
                        assert row not in completed
                        completed.add(row)
                    staged[g], busy[g] = False, None
            if busy[g] is None and ready[g]:
                row = ready[g].popleft()
                busy[g] = row
                tiles, misses = requests[row]
                work = curves["post_base_us"] + curves["post_per_tile_us"] * tiles
                push(now + work + curves["post_per_get_us"] * misses, "stage", g)
    assert completed == set(range(32)) and not any(inflight)
    return now


def choose(requests, curves, permit_reorder):
    identity = list(range(32))
    orders = [identity]
    if permit_reorder:
        by_cost = sorted(identity, key=lambda row: (
            requests[row][1], requests[row][0], -row), reverse=True)
        spread = [[] for _ in range(7)]
        for index, row in enumerate(by_cost[:28]):
            spread[index % 7].append(row)
        orders += [by_cost, sum(spread, []) + by_cost[28:]]
    plans = [(32,) + tuple(reversed(plan))
             for plan in combinations_with_replacement((24, 26, 28), 7)]
    baseline = simulate(requests, identity, FIXED, curves)
    choices = [(simulate(requests, order, plan, curves), order, plan)
               for order in orders for plan in plans]
    time, order, plan = min(choices, key=lambda choice: choice[0])
    if baseline - time <= curves["selection_guard_us"]:
        time, order, plan = baseline, identity, FIXED
    return dict(baseline_predicted_us=baseline, candidate_predicted_us=time,
                score_aics=list(plan), row_order=order)


def load_requests(path):
    with path.open(newline="") as stream:
        items = list(csv.DictReader(stream))
    rows = {int(item["request"]): (int(item["history_tiles"]), int(item["unique_get_upper"]))
            for item in items}
    if len(items) != 32 or set(rows) != set(range(32)) or any(
            tiles != 1024 or not 0 <= misses <= 8192 for tiles, misses in rows.values()):
        raise ValueError("Expected IDs 0..31, H128K tiles=1024 and unique Get upper estimates 0..8192")
    return [rows[i] for i in range(32)]


def load_curves(path):
    curves = json.loads(path.read_text())
    values = [curves["score_us"][str(c)] for c in (32, 28, 26, 24)]
    values.extend(curves[key] for key in ("path_tokens_per_us", "jetty_tokens_per_us"))
    delays = [curves[key] for key in ("post_base_us", "post_per_tile_us", "post_per_get_us",
                                     "cq_us", "handoff_us", "selection_guard_us")]
    if any(not math.isfinite(x) or x <= 0 for x in values) or any(
            not math.isfinite(x) or x < 0 for x in delays):
        raise ValueError("Invalid curve rates, durations or selection guard")
    if curves.get("source") not in ("measured", "synthetic"):
        raise ValueError("Record whether the curve parameters are measured or synthetic")
    return curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", type=Path, required=True)
    parser.add_argument("--priors", type=Path, required=True)
    parser.add_argument("--permit-reorder", action="store_true")
    args = parser.parse_args()
    curves = load_curves(args.curves)
    result = choose(load_requests(args.priors), curves, args.permit_reorder)
    result["curve_source"] = curves["source"]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
