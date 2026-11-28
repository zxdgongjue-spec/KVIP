# SPDX-License-Identifier: Apache-2.0
"""Attribute BS20 score-helper tails using only completed graph and diagnostic archives."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np

from b24_tail_archive import query_spans
from bs20_roster import ROLLING_SYMBOL, SCORE_ARMS, SCORE_GROUPS
from four_rank_controlled import list_digest
from four_rank_tail_clocks import expected_final_prefixes
from large_batch_placement import field, placement, same_card


BATCH = 20
CALLS = 10
SECTIONS = ("natural", "guarded")


def require(condition, why):
    if not condition:
        raise ValueError(why)


def cells(document, mode):
    rows = document[mode]
    mapped = {(row["group"], row["arm"]): row for row in rows}
    expected = {(g, arm) for g in SCORE_GROUPS for arm in SCORE_ARMS}
    require(len(rows) == len(expected) and mapped.keys() == expected
            and all(row["mode"] == mode for row in rows), f"Incomplete {mode} report")
    return mapped


def load(row, mode, card):
    group, arm = row["group"], row["arm"]
    root = Path(row["root"]).resolve(strict=True)
    cell = root / f"g{group}/bs{BATCH}/block1/fused"
    record = json.loads((cell/"packed_result.json").read_bytes())
    identity = record["identity"]
    symbol = ROLLING_SYMBOL if arm == "rolling" else "v9_li_large_four_ranks"
    require(
        record["correctness"] == "PASS" and record["selection_oracle"] == "captured_logical_scores"
        and record["bs20_arm"] == arm and record["bs20_guarded"] == (mode == "guarded")
        and record["measured_cold_symbol"] == symbol and record["diagnostic_cold_symbol"] == symbol + "_trace"
        and record["diagnostic_cold_build_fingerprint"] != record["cold_build_fingerprint"]
        and record["full_KV_Index_checked_calls"] == record["calls"] == CALLS
        and record["checked_queries"] == 4 * BATCH * CALLS
        and record["graph_mean_us"] == row["graph_mean_us"]
        and record["mean_us"]["LI23"] == row["li23_mean_us"]
        and identity["protocol"] == "ten_independent_states_one_graph_one_event_v1"
        and (identity["group"], identity["batch"], identity["physical_npu"]) == (group, BATCH, card)
        and field(root, "native") == identity["native"] and field(root, "bs20_roster_arm") == arm
        and field(root, "physical_npu") == str(card) and field(root, "host") == identity["host"]
        and (cell/"placement_verified").is_file() and (root/"packed_summary.json").is_file(),
        f"Unverified shape, placement, image or results in {cell}",
    )
    journal = cell/"bs20-journal.npz"
    with journal.open("rb") as fh:
        require(hashlib.file_digest(fh, "sha256").hexdigest() == record["bs20_journal_sha256"],
                f"Wrong diagnostic GET journal {journal}")
    with np.load(journal, allow_pickle=False) as entries:
        jobs = {k: entries[k] for k in entries.files}
    require(set(jobs) == {f"r{r}_{kind}{i}" for r in range(BATCH) for kind in ("w", "q") for i in range(4)}
            and all(v.dtype == np.dtype("<i4") and v.ndim == 2 and v.shape[1] == 5 for v in jobs.values()),
            f"Wrong diagnostic GET geometry in {journal}")
    require(all(list_digest(jobs, kind) == record[f"bs20_{stage}_sha256"]
                for stage, kind in (("window", "w"), ("tail", "q"))), f"Wrong stage hash in {journal}")
    return root, placement(cell/"thp.json"), record, jobs


def timed_traffic(record):
    rows = record["traffic"]
    require(len(rows) == CALLS, "Expected ten measured traffic records")
    for sample in rows:
        for name in ("row_window_prefetch", "row_query_final"):
            matrix = sample[name]
            require(len(matrix) == BATCH and all(len(row) == 4 and min(row) >= 0 for row in matrix),
                    f"Invalid {name} geometry")
        require(sum(map(sum, sample["row_query_final"])) == sample["final"]
                and sum(map(sum, sample["row_window_prefetch"])) == sample["prefetch"],
                "Per-row GET counts disagree with measured totals")
    final = [sample["row_query_final"] for sample in rows]
    batches = [[[len(expected_final_prefixes(q, sum(row))) for q in row] for row in sample] for sample in final]
    return {
        "prefetch_per_window_mean": [mean(w) for w in zip(*(s["posted_per_window"] for s in rows))],
        "final_tokens_mean": mean(r["final"] for r in rows),
        "final_nonempty_Q_mean": mean(sum(q > 0 for r in sample for q in r) for sample in final),
        "inferred_private_CQEs_mean": mean(sum(map(sum, sample)) for sample in batches),
        "inferred_multi_batch_Q_mean": mean(sum(q > 1 for r in sample for q in r) for sample in batches),
    }


def window_issue(record, jobs):
    li = record["separate_LI_diagnostic"]
    mhz = li["clock_mhz"]
    timings, events = li["per_query_cycle_stamps"], record["separate_window_event_u64"]
    require(math.isfinite(mhz) and mhz > 0 and len(events) == 4 and len(timings) == BATCH,
            "Invalid separate LI clocks")
    end = max(t[3] for row in timings for t in row)
    result = []
    for w, rows in enumerate(events):
        require(len(rows) == BATCH, "Missing rows in window diagnostic")
        issue = []
        for r, event in enumerate(rows):
            require(len(event) == 16 and event[3] == 1 and event[2] == (w << 32) + r
                    and event[10] == len(jobs[f"r{r}_w{w}"]), "Invalid diagnostic window completion or GET count")
            if event[10]:
                require(0 < event[0] <= event[11] <= event[1] <= end, "Invalid window doorbell clocks")
                issue.append(((end-event[11]) / mhz, event[10]))
        tokens = sum(n for _, n in issue)
        result.append({
            "tokens": tokens,
            "last_Post_lead_to_LI3_end_us": min((t for t, _ in issue), default=None),
            "tokens_Posted_in_last_20us_of_LI3": sum(n for t, n in issue if t <= 20),
            "token_weighted_Post_lead_to_LI3_end_us": sum(t*n for t, n in issue)/tokens if tokens else None,
        })
    return result


def terminal_path(record, jobs):
    stamps = record.get("separate_terminal_query_stamps")
    if stamps is None:
        return None
    li = record["separate_LI_diagnostic"]
    mhz = li["clock_mhz"]
    require(len(stamps) == BATCH and all(len(row) == 4 for row in stamps), "Invalid terminal Q clock shape")
    queries = [(r, q, t, {k: v/mhz for k, v in query_spans(t, q).items()})
               for r, row in enumerate(stamps) for q, t in enumerate(row)]
    require(all(t[20] == len(jobs[f"r{r}_q{q}"]) for r, q, t, _ in queries),
            "Terminal timestamps and the independent GET journal differ")
    origin = min(t[0] for _, _, t, _ in queries)

    def owner_clock(owner, end_index):
        r, q, t, phases = owner
        return {
            "row": r, "query": q+1, "final_tokens": t[20],
            "from_first_Q_entry_us": (t[end_index]-origin)/mhz, "phases_us": phases,
        }
    active_final = [o for o in queries if o[2][20]]
    active_prefetch = [o for o in queries if o[1] == 1 and any(len(jobs[f"r{o[0]}_w{w}"]) for w in range(4))]
    last_li3 = max(q[3] for row in li["per_query_cycle_stamps"] for q in row)
    last_window = max((e[11] for w in record["separate_window_event_u64"] for e in w if e[10]), default=None)
    first_final = min((o[2][15] for o in active_final), default=None)
    require(0 < last_li3 <= origin, "Terminal and LI diagnostic clock domains/order differ")
    markers = record.get("separate_staged_final_markers")
    staged = None
    if markers is not None:
        require(len(markers) == BATCH and all(len(row) == 4 and
                all(isinstance(mark, int) and 1 <= mark <= 2050 for mark in row) for row in markers),
                "Invalid staged final-miss markers")
        staged = {
            "staged_Q": sum(mark >= 2 for row in markers for mark in row),
            "staged_Q_with_zero_candidates": sum(mark == 2 for row in markers for mark in row),
            "staged_candidates_before_cross_Q_dedup": sum(mark-2 for row in markers for mark in row if mark >= 2),
            "staged_Q_by_row": [sum(mark >= 2 for mark in row) for row in markers],
            "topk_P50_us_by_staging": {
                mode: median(samples) if (samples := [p["topk"] for r, q, _, p in queries
                                     if (markers[r][q] >= 2) == did_stage]) else None
                for mode, did_stage in (("staged", True), ("unstaged", False))
            },
        }
    return {
        "LI3_end_to_first_tail_entry_us": (origin-last_li3)/mhz,
        "last_window_Post_to_first_private_Post_us": ((first_final-last_window)/mhz
                                                     if first_final is not None and last_window is not None else None),
        "staged_final": staged,
        "critical_owners": {
            "last_Q": owner_clock(max(queries, key=lambda o: o[2][10]), 10),
            "latest_prefetch_drain": (owner_clock(max(active_prefetch, key=lambda o: o[2][17]), 17)
                                      if active_prefetch else None),
            "latest_private_join": (owner_clock(max(active_final, key=lambda o: o[2][24]), 24)
                                    if active_final else None),
        },
    }


def journal_diff(old, new, kind):
    left, right = (list(d[k] for k in sorted(d) if k.split("_")[1][0] == kind) for d in (old, new))
    pairs = list(zip(left, right, strict=True))
    src_equal = lambda a, b: np.array_equal(a[:, :4], b[:, :4])
    def members(a, b):
        return sorted(map(tuple, a[:, :4].tolist())) == sorted(map(tuple, b[:, :4].tolist()))
    active = [(a, b) for a, b in pairs if len(a) or len(b)]
    return {
        "nonempty_segments": len(active),
        "same_source_members": sum(members(a, b) for a, b in active),
        "same_ordered_source": sum(src_equal(a, b) for a, b in active),
        "same_ordered_source_and_destination": sum(np.array_equal(a, b) for a, b in active),
    }


def timing(record):
    m = record["mean_us"]
    return dict(graph=record["graph_mean_us"], LI=m["LI"], tail=m["tail"],
                outside_LI_and_tail=record["graph_mean_us"]-m["LI"]-m["tail"])


def report(natural_path, guarded_path):
    natural, guarded = (json.loads(path.read_bytes()) for path in (natural_path, guarded_path))
    card = natural["physical_npu"]
    require(card == guarded["physical_npu"] and natural["phase_base"] == guarded["phase_base"]
            and all(d["groups"] == list(SCORE_GROUPS) and d["measured_arms"] == list(SCORE_ARMS)
                    and d["post_owners"] == "fixed" for d in (natural, guarded)),
            "Archive cards, phases or experiment scopes differ")
    if "natural" in guarded:
        require(cells(guarded, "natural") == cells(natural, "natural"),
                "Guarded report references different natural evidence")
    reports = dict(zip(SECTIONS, (cells(natural, "natural"), cells(guarded, "guarded")), strict=True))
    output = {"physical_npu": card, "cells": []}
    print(f"BS{BATCH} physical_NPU={card} archive_only calls_per_arm={CALLS}")
    for g in SCORE_GROUPS:
        loaded = {(mode, arm): load(reports[mode][g, arm], mode, card)
                  for mode in SECTIONS for arm in SCORE_ARMS}
        reference, loc, record, _ = loaded["natural", "fixed"]
        identity = {k: v for k, v in record["identity"].items() if k != "native"}
        for root, position, observed, _ in loaded.values():
            require(same_card(reference, root) and position == loc
                    and all(field(reference, k) and field(reference, k) == field(root, k) for k in ("kvaf", "kvaf_tree"))
                    and {k: v for k, v in observed["identity"].items() if k != "native"} == identity,
                    f"G{g} archives differ in input/device/placement/SDK")
        for mode in SECTIONS:
            a, b = (loaded[mode, arm] for arm in SCORE_ARMS)
            ra, rb = a[2], b[2]
            require(ra["identity"] == rb["identity"] and ra["cold_build_fingerprint"] != rb["cold_build_fingerprint"],
                    f"G{g} {mode} archives differ in native identity or share the same experimental image")
            measured = reports[mode][g, "rolling"]["ordered_work_matches"]
            if mode == "guarded":
                require(measured["windows"] == CALLS and ra["bs20_window_sha256"] == rb["bs20_window_sha256"]
                        and all(rec["bs20_direct_control"]["ordered_prefetch_match"]
                                and len(rec["bs20_measured"]) == CALLS
                                and all(x["ordered"]["ordered_prefetch_match"] for x in rec["bs20_measured"])
                                for rec in (ra, rb)), f"G{g} guarded ordered prefetch receipt missing")
            before, after = timing(ra), timing(rb)
            delta = {k: after[k]-before[k] for k in before}
            arm_info = {arm: dict(timing_us=timing(x[2]), tail_P50_us=x[2]["p50_us"]["tail"],
                                  traffic=timed_traffic(x[2]), diagnostic_windows=window_issue(x[2], x[3]),
                                  diagnostic_terminal=terminal_path(x[2], x[3]))
                        for arm, x in zip(SCORE_ARMS, (a, b), strict=True)}
            journals = dict(prefetch=journal_diff(a[3], b[3], "w"), tail=journal_diff(a[3], b[3], "q"))
            entry = dict(group=g, mode=mode, native=ra["identity"]["native"],
                         rolling_minus_fixed_mean_us=delta, measured_ordered_matches=measured,
                         diagnostic_GET_journal=journals, arms=arm_info)
            output["cells"].append(entry)
            print(f"G{g} {mode} rolling-minus-fixed_us "
                  + " ".join(f"{k}={v:+.2f}" for k, v in delta.items())
                  + f" ordered_windows/tail/both={measured['windows']}/{measured['tail']}/{measured['both']} of {CALLS}")
            if g in (4, 7):
                j = journals["tail"]
                print(f"  diagnostic final GET nonempty_Q={j['nonempty_segments']} same_members/order/source_and_slot="
                      f"{j['same_source_members']}/{j['same_ordered_source']}/{j['same_ordered_source_and_destination']}")
                for arm, info in arm_info.items():
                    t, w = info["traffic"], info["diagnostic_windows"][-1]
                    print(f"  {arm} final_tokens_mean={t['final_tokens_mean']:.1f} "
                          f"inferred_private_CQEs_mean={t['inferred_private_CQEs_mean']:.1f} "
                          f"last_window_Posted_last_20us={w['tokens_Posted_in_last_20us_of_LI3']}/{w['tokens']}")
                    if info["diagnostic_terminal"] is None:
                        print(f"  {arm} terminal_stages/private_join/prefetch_drain=UNAVAILABLE missing archived CQ clocks")
                    else:
                        diagnostic = info["diagnostic_terminal"]
                        for label in ("LI3_end_to_first_tail_entry_us", "last_window_Post_to_first_private_Post_us"):
                            value = diagnostic[label]
                            print(f"  {arm} {label}=" + (f"{value:.2f}" if value is not None else "NA"))
                        staged = diagnostic["staged_final"]
                        if staged is not None:
                            print(f"  {arm} staged_Q={staged['staged_Q']}/{4*BATCH} "
                                  f"zero_candidate_Q={staged['staged_Q_with_zero_candidates']}")
                        for label, item in diagnostic["critical_owners"].items():
                            if item:
                                print(f"  {arm} {label}=R{item['row']}/Q{item['query']} elapsed_us="
                                      f"{item['from_first_Q_entry_us']:.2f} "
                                      + " ".join(f"{k}_us={v:.2f}" for k, v in item["phases_us"].items()))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("natural", type=Path, help="COMPARISON_NATURAL JSON (or combined comparison)")
    parser.add_argument("guarded", type=Path, nargs="?", help="COMPARISON_GUARDED JSON")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = report(args.natural, args.guarded or args.natural)
    if args.output:
        with args.output.open("x") as dst:
            json.dump(result, dst, indent=2)
            dst.write("\n")
        print(f"TAIL_REPORT={args.output}")
