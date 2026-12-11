#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Convert one Prefetch-OFF v2_timeline.json replay into PostGroup oracle CSV.

The converter uses executed post_group_rows (legacy fallback: fixed RR) for
per-Q dispatch residuals from the actual previous row assigned to that Group.
It deliberately rejects per-Q ScoreReady skew because this oracle version
models one row-level ScoreReady shared by the four Q lanes.
"""

import argparse
import csv
import json
import statistics
from pathlib import Path


def load_trace(path: Path, groups: int, batch_per_round: int):
    data = json.loads(path.read_text())
    raw = data.get("raw")
    rows_meta = data.get("rows")
    if not isinstance(raw, list) or not raw:
        raise ValueError("v2_timeline.json has no non-empty raw PostTrace array")
    if not isinstance(rows_meta, list) or len(rows_meta) != len(raw):
        raise ValueError("rows metadata count does not match raw PostTrace rows")
    if len(raw) > 32:
        raise ValueError("PostGroup oracle supports at most 32 rows")
    if groups <= 0 or batch_per_round <= 0 or groups > batch_per_round:
        raise ValueError("require 0 < groups <= batch_per_round")

    for row_id, q_lanes in enumerate(raw):
        if not isinstance(q_lanes, list) or len(q_lanes) != 4:
            raise ValueError(f"raw row {row_id} must contain exactly four Q lanes")
        for q, trace in enumerate(q_lanes):
            if not isinstance(trace, list) or len(trace) < 7:
                raise ValueError(f"raw row {row_id} Q{q} has fewer than 7 PostTrace fields")

    group_rows = [[] for _ in range(groups)]
    executed = data.get("post_group_rows")
    if executed is not None:
        if len(executed) != groups or sorted(g["group"] for g in executed) != list(range(1, groups + 1)):
            raise ValueError("invalid executed group IDs")
        for entry in executed:
            group_rows[entry["group"] - 1] = [r - 1 for r in entry["requests"]]
        if sorted(r for ids in group_rows for r in ids) != list(range(len(raw))):
            raise ValueError("executed PostGroup map must cover each request exactly once")
    else:
        if data.get("post_group_policy_applied", "rr") != "rr":
            raise ValueError("non-RR trace is missing executed post_group_rows")
        for row_id in range(len(raw)):
            group_rows[(row_id % batch_per_round) % groups].append(row_id)
    for group, ids in enumerate(group_rows):
        rounds = [row // batch_per_round for row in ids]
        if rounds != sorted(rounds):
            raise ValueError("executed PostGroup map crosses round boundaries")
        for row_id in ids:
            service = rows_meta[row_id].get("service")
            if service is not None and int(service) != group + 1:
                raise ValueError(f"row {row_id} service={service} disagrees with group {group + 1}")

    if any(not ids for ids in group_rows):
        raise ValueError("at least one PostGroup is empty; choose fewer groups")

    # The current oracle uses one row-level ScoreReady. Verify that the four
    # Post AIV traces agree before collapsing them to max_q(ready_q).
    for row_id, q_lanes in enumerate(raw):
        ready = [int(q[0]) for q in q_lanes]
        if max(ready) != min(ready):
            raise ValueError(
                f"row {row_id} has per-Q ScoreReady skew {max(ready) - min(ready)}; "
                "this CSV schema requires a shared row-level ScoreReady"
            )

    origin_candidates = [
        int(q[7]) for q_lanes in raw for q in q_lanes
        if len(q) > 7 and int(q[7]) > 0
    ]
    if not origin_candidates:
        raise ValueError("raw PostTrace has no valid scoreBegin timestamp")
    origin = min(origin_candidates)

    dispatch = [[0] * 4 for _ in raw]
    commit = [0] * len(raw)
    cq_drain_by_group = []

    for group, row_ids in enumerate(group_rows):
        previous_post = [origin] * 4
        for row_id in row_ids:
            q_lanes = raw[row_id]
            for q in range(4):
                ready = int(q_lanes[q][0])
                start = int(q_lanes[q][1])
                available = max(previous_post[q], ready)
                residual = start - available
                if residual < 0:
                    raise ValueError(
                        f"row {row_id} Q{q}: start precedes max(previous_post, ready)"
                    )
                dispatch[row_id][q] = residual
                previous_post[q] = int(q_lanes[q][4])

        last_row = row_ids[-1]
        last_lanes = raw[last_row]
        cq_done = max(int(q[5]) for q in last_lanes)
        last_post = max(int(q[4]) for q in last_lanes)
        drain = cq_done - last_post
        if drain < 0:
            raise ValueError(f"Group {group}: CQ done precedes final PostDone")
        cq_drain_by_group.append(drain)

        previous_commit = max(int(q[5]) for q in raw[row_ids[0]])
        for row_id in row_ids:
            commit_done = max(int(q[6]) for q in raw[row_id])
            duration = commit_done - previous_commit
            if duration < 0:
                raise ValueError(
                    f"Group {group} row {row_id}: Mapping Commit timestamp regressed"
                )
            commit[row_id] = duration
            previous_commit = commit_done

    output_rows = []
    for row_id, q_lanes in enumerate(raw):
        score_ready = max(int(q[0]) for q in q_lanes) - origin
        topk = [int(q[2]) - int(q[1]) for q in q_lanes]
        lidu = [int(q[3]) - int(q[2]) for q in q_lanes]
        max_lidu_done = max(int(q[3]) for q in q_lanes)
        wqe = [int(q[4]) - max_lidu_done for q in q_lanes]
        if any(value < 0 for value in topk + lidu + wqe):
            raise ValueError(f"row {row_id}: negative TopK/LIDU/WQE duration")
        output_rows.append(
            [row_id, score_ready]
            + dispatch[row_id]
            + topk
            + lidu
            + wqe
            + [commit[row_id]]
        )

    return output_rows, group_rows, cq_drain_by_group


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--groups", type=int, default=4)
    parser.add_argument("--batch-per-round", type=int, default=8)
    args = parser.parse_args()

    rows, group_rows, cq_drains = load_trace(
        args.input_json, args.groups, args.batch_per_round
    )
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["row", "score_ready"]
            + [f"dispatch_q{q}" for q in range(4)]
            + [f"topk_q{q}" for q in range(4)]
            + [f"lidu_q{q}" for q in range(4)]
            + [f"wqe_q{q}" for q in range(4)]
            + ["commit"]
        )
        writer.writerows(rows)

    print(f"TRACE_ROWS={len(rows)}")
    print(f"GROUPS={args.groups}")
    print(f"BATCH_PER_ROUND={args.batch_per_round}")
    print(f"CSV={args.output_csv}")
    print("BASELINE_GROUP_ROWS=" + repr([[row + 1 for row in ids] for ids in group_rows]))
    print("CQ_DRAIN_TICKS_BY_GROUP=" + repr(cq_drains))
    print(
        "CQ_DRAIN_TICKS_MIN_MEDIAN_MAX="
        + repr((min(cq_drains), int(statistics.median(cq_drains)), max(cq_drains)))
    )
    print("NOTE: score_ready is relative to min(scoreBegin); pass CQ_DRAIN_TICKS=0 for Post-only comparison.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
