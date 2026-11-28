# SPDX-License-Identifier: Apache-2.0
"""Compare marked early-Q1 replays. All times use device counter ticks."""

import argparse
import json
from pathlib import Path


def trace_metrics(batch, epoch, service_lanes, events, score):
    groups = batch * 8
    next_epoch = epoch + 1
    scores = []
    for group in range(groups):
        begin, credit_end, scan_end = score[group][next_epoch][:3]
        if not 0 < begin <= credit_end <= scan_end:
            raise ValueError(f"Missing next-window Score sample for group {group} W{next_epoch}")
        scores.append(dict(group=group, first_credit_begin=begin, first_credit_end=credit_end,
                           scan_end=scan_end, first_credit_ticks=credit_end - begin))

    services = []
    for window in (epoch, next_epoch):
        for lane in range(batch):
            row = events[window * service_lanes + lane]
            core = row[2] & 0xFFFFFFFF
            first, last = row[11:13]
            if (row[2] >> 32 != window or (row[3] & 0xFFFFFFFF) != 1
                    or not 0 < row[4] <= row[13] <= row[14] <= row[0] <= row[1]
                    or bool(first) != bool(row[10]) or bool(last) != bool(first)
                    or (first and not row[0] <= first <= last <= row[1])):
                raise ValueError(f"Missing or invalid Service receipt W{window} lane {lane}")
            services.append(dict(
                epoch=window, lane=lane, service_core=core, entry_tick=row[4],
                predecessor_ticks=row[13] - row[4], topk_join_ticks=row[14] - row[13],
                wqe_post_ticks=row[7], posted=row[10], first_doorbell_tick=first or None,
                last_doorbell_tick=last or None, service_end_tick=row[1],
            ))

    # Anchor to an observed timestamp in both arms. This is not the true kernel entry.
    starts = [row[4] for row in events if row[4] > 0]
    starts += [sample[1][0] for sample in score[:groups] if sample[1][0] > 0]
    anchor = min(starts)
    ranks = [epoch * (service_lanes // 2) + lane // 2 for lane in range(batch)]
    owners = sorted({2 * (rank % batch) + rank // batch for rank in ranks})
    return dict(batch=batch, target_epoch=epoch, next_score_epoch=next_epoch, anchor_tick=anchor,
                original_score_owner_groups=owners, service=services, next_score=scores)


def summarize(metrics):
    anchor, epoch = metrics["anchor_tick"], metrics["target_epoch"]
    service = [row for row in metrics["service"] if row["epoch"] == epoch]
    posted = [row for row in service if row["posted"]]
    owners = [metrics["next_score"][i] for i in metrics["original_score_owner_groups"]]
    return dict(
        max_topk_join_ticks=max(row["topk_join_ticks"] for row in service),
        max_pred_wait_ticks=max(row["predecessor_ticks"] for row in service),
        max_wqe_post_ticks=max(row["wqe_post_ticks"] for row in service),
        first_doorbell_from_anchor_ticks=min((row["first_doorbell_tick"] - anchor for row in posted), default=None),
        last_doorbell_from_anchor_ticks=max((row["last_doorbell_tick"] - anchor for row in posted), default=None),
        total_posted=sum(row["posted"] for row in service),
        max_original_owner_first_credit_ticks=max(row["first_credit_ticks"] for row in owners),
        last_next_score_from_anchor_ticks=max(row["scan_end"] for row in metrics["next_score"]) - anchor,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_root", type=Path)
    args = parser.parse_args()
    results = []
    for batch in (1, 2):
        root = args.trace_root / f"bs{batch}"
        baseline = json.loads((root / "q1/checked/early_q1_trace.json").read_text())
        candidate = json.loads((root / "early_q1/checked/early_q1_trace.json").read_text())
        if baseline["batch"] != batch or candidate["batch"] != batch or baseline["target_epoch"] != candidate["target_epoch"]:
            raise ValueError("Early-Q1 trace arms must measure the same window and batch")
        before, after = summarize(baseline), summarize(candidate)
        delta = {key: after[key] - value if value is not None and after[key] is not None else None
                 for key, value in before.items()}
        results.append(dict(batch=batch, epoch=baseline["target_epoch"], baseline=before, early_q1=after,
                            delta_early_minus_baseline=delta))
        print(f"BS{batch} W{baseline['target_epoch']} marked replay (ticks, except total_posted)")
        for key in before:
            print(f"  {key}: {before[key]} -> {after[key]} (delta {delta[key]})")
    out = args.trace_root / "early_q1_trace_comparison.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"EARLY_Q1_TRACE_COMPARISON={out}")


if __name__ == "__main__":
    main()
