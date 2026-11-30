# SPDX-License-Identifier: Apache-2.0
"""Compare prefix inspection against immediately retiring the observed ready prefetch CQEs."""
import argparse
import math
from statistics import median
from pathlib import Path

from last_window_gate_report import compare_arms, report_pair, require
from ready_prefix import decode


def coverage(records, arm):
    require(len(records) == 10 and all(len(call) == 32 for call in records), "Incomplete prefix receipts")
    ready_counts = [0] * 4
    retired_counts = [0] * 4
    per_call = []
    for call in records:
        ready_rows = ready = early = pending = remaining = tokens = 0
        for record in call:
            row = decode(record["raw"], arm == "on")
            require(row == record, "Changed decoded prefix receipt")
            ready_rows += bool(row["ready_windows"])
            ready += len(row["ready_windows"])
            early += len(row["retired_windows"])
            for w in row["ready_windows"]:
                ready_counts[w-1] += 1
            for w in row["retired_windows"]:
                retired_counts[w-1] += 1
            tokens += row["retired_tokens"]
            pending += row["raw"][6]
            remaining += row["remaining_for_tail"]
        per_call.append(dict(ready_rows=ready_rows, ready_cqes=ready, early_retired_cqes=early,
                             pending_before=pending, pending_for_tail=remaining, early_retired_tokens=tokens))
    return dict(valid=True, per_call=per_call, ready_cqes_by_window=ready_counts, early_retired_cqes_by_window=retired_counts)


def intervention(arms):
    return {"no_prefetch_CQEs_retired_early_in_block"} if not any(arms["on"]["early_retired_cqes_by_window"]) else set()


def private_first_coverage(arm):
    records = arm.get("private_first")
    require(isinstance(records, list) and len(records) == 10, "Missing ten private first-receipt samples")
    counts = []
    waits = []
    earliest = []
    after_last_post = []
    critical = []
    for rec in records:
        n = rec["q_count"]
        elapsed = rec["post_to_first_cq_us"]
        first = rec["earliest_private_success_from_first_post_us"]
        gap = rec["last_post_to_first_success_us"]
        crit = rec.get("critical_team_last_private_stream_first_wait_us")
        require(isinstance(n, int) and 0 < n <= 128 and isinstance(elapsed, list) and len(elapsed) == n,
                "Missing first private wait on a nonempty Q")
        require(all(math.isfinite(x) and x >= 0 for x in elapsed)
                and math.isfinite(first) and math.isfinite(gap) and first >= 0 and gap <= first + .002,
                "Invalid private first-receipt timestamps")
        counts.append(n)
        waits.extend(elapsed)
        earliest.append(first)
        after_last_post.append(gap)
        if crit is not None:
            require(math.isfinite(crit) and crit >= 0, "Invalid last-team first private wait")
            critical.append(crit)
    return dict(nonempty_Q_by_call=counts, Q_post_to_first_CQ_p50_us=median(waits),
                earliest_success_from_first_post_p50_us=median(earliest),
                first_success_from_last_post_p50_us=median(after_last_post),
                last_team_Q_first_wait_p50_us=median(critical) if critical else None,
                last_team_calls=len(critical))


def verify_final_receipts(arm, info):
    finals = arm["prefetch_final_receipts"]
    require(len(finals) == 10 and all(len(call) == 32 for call in finals),
            "Missing final prefetch core status")
    for n, (finals_one_call, gates) in enumerate(zip(finals, arm["gate_records"], strict=True)):
        tail_total = 0
        for r, (receipt, gate) in enumerate(zip(finals_one_call, gates, strict=True)):
            raw = gate["raw"]
            processed, completed, cursor_end, error, magic = receipt
            tail_retired = cursor_end - raw[5]
            require(magic == 0x4b5641464247444f and error == 0 and processed == sum(raw[16:20])
                    and completed == raw[6] and cursor_end == raw[4] + completed
                    and tail_retired == raw[7] and tail_retired + raw[9] == completed,
                    f"Prefetch CQ retirement mismatch at call {n}, row {r}: {receipt}")
            tail_total += tail_retired
        info["per_call"][n]["tail_retired_from_measured_cursor_delta"] = tail_total


def compare(data):
    paired = compare_arms(data, coverage=coverage, check_intervention=intervention)
    for measured, summary in zip(data["gate_blocks"], paired["blocks"], strict=True):
        for name in measured["order"]:
            verify_final_receipts(measured[name], summary["gate"][name])
        private = {arm: private_first_coverage(measured[arm]) for arm in measured["order"]}
        require(private["on"]["nonempty_Q_by_call"] == private["off"]["nonempty_Q_by_call"],
                "The two arms have different nonempty private Q counts")
        summary["private_first"] = private
    return paired


def print_coverage(block_id, block):
    for arm in block["order"]:
        info = block["gate"][arm]
        calls = info["per_call"]
        total = sum(c["pending_before"] for c in calls)
        early = sum(c["early_retired_cqes"] for c in calls)
        tail_retired = sum(c["tail_retired_from_measured_cursor_delta"] for c in calls)
        ready = sum(c["ready_rows"] for c in calls)
        tokens = sum(c["early_retired_tokens"] for c in calls)
        matched = block["captured_same_ordinal"][arm]["all_fields"]
        timing = block["private_first"][arm]
        critical = timing["last_team_Q_first_wait_p50_us"]
        print(f"G7 BS32 block={block_id} {arm} matched_calls={matched}/10 ready_rows={ready}/320 "
              f"ready_CQEs_W1_W2_W3_W4={info['ready_cqes_by_window']} "
              f"early_retired_CQEs_W1_W2_W3_W4={info['early_retired_cqes_by_window']} early_retired_tokens={tokens} "
              f"early_retired/tail_retired/total_CQEs={early}/{tail_retired}/{total}")
        print(f"G7 BS32 block={block_id} {arm} private_Q_count={sum(timing['nonempty_Q_by_call'])} "
              f"Q_Post_to_first_CQ_pooled_P50_us={timing['Q_post_to_first_CQ_p50_us']:.2f} "
              f"first_success_from_first/last_Post_10call_P50_us={timing['earliest_success_from_first_post_p50_us']:.2f}/"
              f"{timing['first_success_from_last_post_p50_us']:.2f} last_team_first_wait_P50_us="
              f"{format(critical,'.2f') if critical is not None else 'NA'} last_team_calls={timing['last_team_calls']}/10")


def report(out):
    return report_pair(out, name="ready_prefix", expected_format="large_q4_ready_prefix_v1",
                       control="inspect_ready_prefetch_CQ_prefix_once",
                       treatment="inspect_and_retire_ready_prefetch_CQ_prefix_once",
                       compare=compare, print_coverage=print_coverage)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    report(cli.parse_args().root.resolve())
