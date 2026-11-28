# SPDX-License-Identifier: Apache-2.0
"""Recover each of ten calls from archived per-Q sources and committed per-call Index receipts."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np

from four_rank_controlled import list_digest


def recover(reference, call):
    proof = call["direct_guard"]
    if (not proof["ordered_prefetch_match"] or not proof["ordered_tail_source_match"]
            or list_digest(reference, "w") != proof["actual_window_sha256"]
            or list_digest(reference, "q", slice(None, 4)) != proof["actual_final_sources_sha256"]):
        raise ValueError("The original journal does not have this call's four window lists and final sources")
    journal = {k: v for k, v in reference.items() if "_w" in k}
    max_sq = max_cq = 0
    for r, ledger in enumerate(call["tail"]["final_index_assignments_by_row"]):
        hot_slots = dict(zip(ledger["tokens"], ledger["hot_slots"], strict=True))
        if len(hot_slots) != len(ledger["tokens"]) or len(set(hot_slots.values())) != len(hot_slots):
            raise ValueError(f"R{r} final Index slot or token has multiple writers")
        windows = [journal[f"r{r}_w{w}"] for w in range(4)]
        window_slots = np.concatenate([x[:, 4] for x in windows])
        if len(set(window_slots)) != len(window_slots) or not set(window_slots).isdisjoint(hot_slots.values()):
            raise ValueError(f"R{r} prefetch and final GET alias a destination")
        max_sq = max(max_sq, len(window_slots))
        max_cq = max(max_cq, sum(bool(len(x)) for x in windows))
        for q in range(4):
            name = f"r{r}_q{q}"
            records = reference[name].copy()
            for i, physical in enumerate(records[:, 0]):
                records[i, 4] = hot_slots.pop(int(physical))
            fingerprint = call["final_q_fingerprints"][r][q]
            if (len(records) != fingerprint["count"]
                    or hashlib.sha256(records.tobytes()).hexdigest() != fingerprint["ordered_source_slot_sha256"]):
                raise ValueError(f"Final GET list for {name} differs from its archived per-Q digest")
            journal[name] = records
        if hot_slots:
            raise ValueError(f"R{r} unused Index changes")
    if (len(journal) != 160 or list_digest(journal, "q") != proof["actual_final_sha256"]
            or list_digest(journal, "q", 4) != proof["actual_final_destinations_sha256"]):
        raise ValueError("Unmatched complete ten-call journal")
    return journal, max_sq, max_cq


def timing_plan(call, journal):
    tail = call["tail"]
    row_windows = tail["decoded"]["prefetch_by_row"]
    queries = tail["decoded"]["qs"]
    real_events = []
    per_row = {}
    for row in row_windows:
        r = row["row"]
        if r in per_row or not 0 <= r < 20:
            raise ValueError("Repeated or invalid prefetch row")
        ws = []
        for w in row["windows"]:
            epoch, tokens, start, end = (w[k] for k in ("window", "tokens", "first_post", "last_post"))
            if not start or not end or not 0 < start <= end or not 0 <= epoch < 4 or not tokens:
                raise ValueError("Missing nonempty prefetch doorbell clock")
            if tokens != len(journal[f"r{r}_w{epoch}"]):
                raise ValueError("Prefetch descriptor count differs from actual doorbell")
            ws.append((epoch, tokens, start, end))
            real_events.append((epoch, start, end))
        if [w[0] for w in ws] != [w for w in range(4) if len(journal[f"r{r}_w{w}"])]:
            raise ValueError("Missing a real prefetch doorbell")
        if len(ws) != row["pending_before_drain"] or any(a[3] > b[2] for a,b in zip(ws, ws[1:])):
            raise ValueError("Prefetch queue was reclaimed, missing, or out of order")
        per_row[r] = ws
    final = {}
    for query in queries:
        r, q = query["row"], query["query"] - 1
        if not (0 <= r < 20 and 0 <= q < 4) or (r, q) in final:
            raise ValueError("Repeated or invalid final query")
        ends = [b["prefix_end"] for b in query["batches"]]
        n = len(journal[f"r{r}_q{q}"])
        if ends != sorted(set(ends)) or any(end < 1 for end in ends) or (ends[-1] if ends else 0) != n:
            raise ValueError("Final queue cuts differ from the journal")
        final[r, q] = (query["batches"][0]["post_begin"] if ends else None, ends)
    if len(per_row) != 20 or len(final) != 80:
        raise ValueError("Incomplete request or queue coverage")
    first = min(t for t, ends in final.values() if ends)
    if max(t for _, _, t in real_events) > first:
        raise ValueError("Separate pure-preload and final launches would miss real overlapping doorbells")
    hz = tail["clock_mhz"]
    if not np.isfinite(hz) or hz <= 0:
        raise ValueError("Missing calibrated clock")
    latest_w3 = max(e for epoch,s,e in real_events if epoch == 3)
    return dict(earliest_final_cycle=first, origin_cycle=min(s for _,s,_ in real_events), clock_mhz=hz,
                latest_w3_to_first_final_us=(first-latest_w3)/hz, prefetch=per_row, final=final)

def reference_for(bundle, identity, arm, group, call):
    choices = []
    with tarfile.open(bundle) as archive:
        for path in archive.getnames():
            if not path.endswith(f"/g{group}/bs20/block1/fused/packed_result.json"):
                continue
            record = json.load(archive.extractfile(path))
            source = path.rsplit("/", 1)[0] + "/bs20-journal.npz"
            if (record["correctness"] != "PASS" or record["identity"] != identity or
                    record["bs20_arm"] != arm or record["bs20_window_sha256"] != call["direct_guard"]["actual_window_sha256"]):
                continue
            data = archive.extractfile(source).read()
            if hashlib.sha256(data).hexdigest() != record["bs20_journal_sha256"]:
                raise ValueError("Original journal SHA256 mismatch")
            with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
                values = dict(arrays)
            if list_digest(values, "q", slice(None, 4)) == call["direct_guard"]["actual_final_sources_sha256"]:
                choices.append(values)
    if not choices:
        raise ValueError("Missing same-arm, same-host, same-card, same-source reference journal")
    return choices[0]


def report(clock_archive, journal_archive, group):
    results = []
    with tarfile.open(clock_archive) as bundle:
        for arm in ("fixed", "rolling"):
            clock = json.load(bundle.extractfile(f"g{group}/{arm}/tail-diagnostic.json"))
            calls = clock["calls"]
            if clock["correctness"] != "PASS" or [c["ordinal"] for c in calls] != list(range(10)):
                raise ValueError("Expected a complete checked ten-call graph")
            ref = reference_for(journal_archive, clock["identity"], arm, group, calls[0])
            checked, max_sq, max_cq = [], 0, 0
            for call in calls:
                recovered, sq, cq = recover(ref, call)
                max_sq, max_cq = max(max_sq, sq), max(max_cq, cq)
                traffic = call["traffic"]
                totals = [sum(len(recovered[f"r{r}_w{w}"]) for r in range(20)) for w in range(4)]
                if totals != traffic["posted_per_window"] or traffic["final"] != sum(
                        len(v) for k, v in recovered.items() if "_q" in k):
                    raise ValueError("Full GET counts differ from device receipt")
                schedule = timing_plan(call, recovered)
                checked.append(dict(ordinal=call["ordinal"], window_tokens=totals, final_tokens=traffic["final"],
                                    last_w3_to_first_final_us=schedule["latest_w3_to_first_final_us"]))
            results.append(dict(group=group, arm=arm, physical_npu=clock["identity"]["physical_npu"],
                                checked=checked, peak_row_prefetch_wqes=max_sq, peak_row_prefetch_cqes=max_cq,
                                source="checked per-call 5-tuples", destinations="per-row unique including windows and final"))
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--clock-archive", required=True, type=Path)
    cli.add_argument("--journal-archive", required=True, type=Path)
    cli.add_argument("--group", type=int, default=7)
    args = cli.parse_args()
    print(json.dumps(report(args.clock_archive, args.journal_archive, args.group), indent=2))
