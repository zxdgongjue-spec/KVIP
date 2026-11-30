# SPDX-License-Identifier: Apache-2.0
"""Bundle three independent staged-clock graphs and any compatible natural tail-pair archive."""
import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import gzip
import io
import json
import math
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

from large_batch_placement import field, placement, same_card
from tail_pair_archive_check import completed_archives, report as read_natural_pair


BATCHES = (20, 24, 32)


def prior_pair(out):
    site = field(out, "site")
    card = int(field(out, "physical_npu"))
    candidates = completed_archives(out.parent.parent, site, card)
    boot, host = field(out, "boot_id"), field(out, "host")
    eligible = [r for r in candidates if same_card(r, out) or
                (host and boot and field(r, "host") == host and field(r, "boot_id") == boot)]
    # completed_archives has already checked site, physical card, and measured revision.
    if not eligible:
        return None
    # Prefer the current boot when archives from several boots share this card.
    return max(eligible, key=lambda r: (field(r, "boot_id") == field(out, "boot_id"), r.stat().st_mtime_ns))


def staged_reference(out, batch, study="staged-clocks"):
    site, card = field(out, "site"), field(out, "physical_npu")
    candidates = sorted(out.parent.glob(f"large-q4-{study}-{site}-NPU{card}-*"),
                        key=lambda path: path.stat().st_mtime_ns, reverse=True)
    for root in candidates:
        cell = root / f"g7/bs{batch}/block1/fused"
        # The container's machine-id can change on the same running host.
        boot = field(out, "boot_id")
        same_boot = bool(boot and field(root, "boot_id") == boot and field(root, "host") == field(out, "host"))
        if (root != out and field(root, "site") == site and field(root, "physical_npu") == card
                and (same_card(root, out) or same_boot)
                and (cell / "placement_verified").is_file() and (cell / "staged_clocks.json").is_file()):
            return root
    return None


def compare_visibility_reference(out, current_data):
    """Find the same card's earlier unmodified diagnostic and compare the actual work."""
    root = staged_reference(out, 32)
    if root is None:
        return dict(available=False, reason="missing_same_card_staged_graph")
    old, old_placement = read_cell(root, 32)
    new_placement = placement(out / "g7/bs32/block1/fused/thp.json")
    keys = ("group", "batch", "donor_rows", "sequence_sha256", "host", "physical_npu",
            "hardware", "cann", "kvaf_get_kernel_sha256", "token_bytes", "calls", "protocol")
    changed = [k for k in keys if old["identity"][k] != current_data["identity"][k]]
    if changed or old_placement != new_placement:
        return dict(available=False, reason="different_input_runtime_or_placement", fields=changed,
                    old_placement=old_placement, new_placement=new_placement, root=str(root))

    def ordered_work(call):
        return tuple(call["work"][key]["ordered_GET"] for key in ("windows", "tail_by_q"))

    def counts_and_route(call):
        return {r["row"]: (r["team"], r["role"], r["windows"],
                           [q["final_tokens"] for q in r["queries"]]) for r in call["rows"]}

    def first_wave_gap(call):
        batches = [q["batches"][0] for r in call["rows"] for q in r["queries"] if q["batches"]]
        return min(b["cq_seen_us"] for b in batches) - max(b["first_poll_us"] for b in batches)

    a, b = old["calls"], current_data["calls"]
    before, now = list(map(ordered_work, a)), list(map(ordered_work, b))
    return dict(available=True, root=str(root),
                counts_and_route=sum(counts_and_route(x) == counts_and_route(y) for x, y in zip(a, b, strict=True)),
                same_ordinal=sum(x == y for x, y in zip(before, now, strict=True)),
                rematched=sum((Counter(before) & Counter(now)).values()),
                same_LI_fingerprint=old["li_build_fingerprint"] == current_data["li_build_fingerprint"],
                same_LI_binary=old["li_binary_sha256"] == current_data["li_binary_sha256"],
                previous_first_wave_gap_us=list(map(first_wave_gap, a)),
                current_first_wave_gap_us=list(map(first_wave_gap, b)))


def read_cell(out, batch):
    cell = out / f"g7/bs{batch}/block1/fused"
    if not (cell / "placement_verified").is_file():
        raise ValueError(f"Missing placement receipt: {cell}")
    data = json.loads((cell / "staged_clocks.json").read_bytes())
    i = data["identity"]
    if (data["format"] != "large_q4_staged_clocks_v1" or data["correctness"] != "PASS"
            or data["diagnostic_protocol"] != "one_diagnostic_graph_ten_independent_states"
            or (len(data["calls"]), data["checked_rows"], data["checked_queries"]) != (10, batch*10, batch*40)
            or (i["group"], i["batch"], i["native"], i["calls"], i["physical_npu"], i["host"]) !=
               (7, batch, field(out, "native"), 10, int(field(out, "physical_npu")), field(out, "host"))
            or not math.isfinite(data["clock_mhz"]) or data["clock_mhz"] <= 0):
        raise ValueError(f"Unexpected diagnostic identity, protocol or validation: {cell}")
    return data, placement(cell / "thp.json")


def private_queue_profile(rows):
    """Software-observed interval begins after Post returns and ends at the first positive CQ read."""
    changes = defaultdict(lambda: [0, 0])
    profiles = defaultdict(list)
    for row in rows:
        for query in row["queries"]:
            for ordinal, b in enumerate(query["batches"], 1):
                post, poll, seen = b["post_end_us"], b["first_poll_us"], b["cq_seen_us"]
                if not b["post_begin_us"] <= post <= poll <= seen:
                    raise ValueError("Unordered Post and CQ observations")
                changes[post][0] += b["tokens"]
                changes[post][1] += 1
                changes[seen][0] -= b["tokens"]
                changes[seen][1] -= 1
                profiles[ordinal].append(dict(row=row["row"], query=query["query"], tokens=b["tokens"],
                    post_duration_us=post-b["post_begin_us"], before_first_poll_us=poll-post,
                    first_poll_to_seen_us=seen-poll, post_to_seen_us=seen-post))
    tokens = outstanding = peak_tokens = peak_batches = 0
    for _, (nt, nb) in sorted(changes.items()):
        tokens += nt
        outstanding += nb
        peak_tokens = max(tokens, peak_tokens)
        peak_batches = max(outstanding, peak_batches)
    if (tokens, outstanding) != (0, 0):
        raise ValueError("Private GET accounting did not retire")
    by_batch = {}
    for n, entries in profiles.items():
        longest = max(entries, key=lambda v:v["post_to_seen_us"])
        by_batch[n] = dict(nonempty=len(entries), total_tokens=sum(e["tokens"] for e in entries),
                           longest_post_to_seen=longest)
    return dict(peak_unretired_tokens=peak_tokens, peak_unretired_batches=peak_batches,
                batches_by_ordinal=by_batch)


def team_metrics(call, team=None):
    winner = call["last_finishing"]
    if team is None:
        team = winner["team"]
    rows = [r for r in call["rows"] if r["team"] == team]
    # The last Q may simply be the sibling that releases a team-wide barrier.
    # Preserve every tied lane and summarize all four lanes of every row on its team.
    batches = [b for r in rows for q in r["queries"] for b in q["batches"]]
    last = [b for r in rows for q in r["queries"] for b in q["batches"][-1:]]
    cq_end = max((b["cq_seen_us"] for b in last), default=None)
    drains = [p["end_us"]-p["begin_us"] for r in rows if (p := r["prefetch"])["begin_us"] is not None]
    return dict(last_finishing=winner, team=team, team_rows=[r["row"] for r in rows],
                final_tokens=sum(b["tokens"] for b in batches),
                max_prefetch_drain_us=max(drains, default=None), sampled_prefetch_rows=len(drains),
                private_GETs_on_last_team=private_queue_profile(rows),
                last_terminal_CQ_seen_us=cq_end,
                after_last_terminal_CQ_us=None if cq_end is None else winner["exit_us"]-cq_end,
                first_private_post_to_seen_max_us=max(
                    (q["batches"][0]["cq_seen_us"]-q["batches"][0]["post_end_us"]
                     for r in rows for q in r["queries"] if q["batches"]), default=None))


def compare_work(data, case):
    identity = data["identity"]
    keys = ("group", "batch", "physical_npu", "host", "sequence_sha256", "donor_rows", "kvaf_get_kernel_sha256")
    if any(identity[k] != case["identity"][k] for k in keys):
        return {"available": False, "reason": "different_input_card_or_KVAF"}
    live = [(c["work"]["windows"]["ordered_GET"], c["work"]["tail_by_q"]["ordered_GET"]) for c in data["calls"]]
    comparisons = []
    for n, block in enumerate(case["blocks"], 1):
        natural = block["fine_order"]
        archived = [(w["windows"], w["tail_by_q"]) for w in natural["committed_work"]]
        comparisons.append(dict(block=n, same_ordinal=sum(x == y for x, y in zip(live, archived, strict=True)),
                                rematched=sum((Counter(live) & Counter(archived)).values()),
                                same_LI_fingerprint=natural["li_build_fingerprint"] == data["li_build_fingerprint"],
                                same_LI_binary=natural["li_binary_sha256"] == data["li_binary_sha256"],
                                same_ordinary_tail_binary=natural["tail_binary_sha256"] == data["ordinary_tail_binary_sha256"]))
    return {"available": True, "matches_of_10": comparisons}


def write_bundle(out, *, destination_dir=None):
    site = field(out, "site")
    card = int(field(out, "physical_npu"))
    prior = prior_pair(out)
    history = None
    if prior:
        with redirect_stdout(io.StringIO()):
            history = read_natural_pair(prior)
    result = dict(format="large_q4_staged_clocks_bundle_v1", site=site, physical_npu=card,
                  archived_tail_pair=history, cases={})
    base_place = None
    for batch in BATCHES:
        data, actual_place = read_cell(out, batch)
        if base_place is None:
            base_place = actual_place
        if base_place != actual_place:
            raise ValueError(f"G7 BS{batch} placement {actual_place} differs from BS20 {base_place}")
        details = [team_metrics(c) for c in data["calls"]]
        case = history["cases"].get(batch) if history else None
        match = compare_work(data, case) if case else {"available": False, "reason": "no_local_pair_for_batch"}
        tied_teams = []
        for c in data["calls"]:
            row_team = {r["row"]: r["team"] for r in c["rows"]}
            ids = sorted({row_team[r] for r, _ in c["last_finishing"]["ties"]})
            tied_teams.append([team_metrics(c, t) for t in ids if t != c["last_finishing"]["team"]])
        result["cases"][batch] = dict(staged=data, critical_team=details, other_tied_teams=tied_teams,
                                     placement=actual_place, prior_work=match,
                                     all_private_GETs=[private_queue_profile(c["rows"]) for c in data["calls"]])
        spans = [c["terminal_span_us"] for c in data["calls"]]
        rows = "/".join(str(d["last_finishing"]["row"]) for d in details)
        print(f"G7 BS{batch} CHECK TopK_score/KV/ordered_Index/private_CQ=PASS calls=10/10 "
              f"diagnostic_tail_span_mean_us={mean(spans):.2f} last_row_per_call={rows}")
        if match["available"]:
            print(f"G7 BS{batch} fixed_pair_ordered_GET_matches_by_block "
                  + " ".join(f"block{row['block']}={row['same_ordinal']}/10 rematched={row['rematched']}/10"
                             for row in match["matches_of_10"]))
    destination_dir = out if destination_dir is None else Path(destination_dir)
    dest = destination_dir / f"{site}-NPU{card}-G7-staged-clocks.json.gz"
    blob = json.dumps(result, separators=(",", ":"), allow_nan=False).encode()
    with NamedTemporaryFile(dir=destination_dir, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        tmp_path.write_bytes(gzip.compress(blob, mtime=0))
        if gzip.decompress(tmp_path.read_bytes()) != blob:
            raise OSError(f"Archive round-trip verification failed: {tmp_path}")
        tmp_path.replace(dest)
    finally:
        tmp_path.unlink(missing_ok=True)
    print(f"RETURN_FILE={dest} bytes={dest.stat().st_size}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("placement", "report"))
    p.add_argument("root", type=Path)
    p.add_argument("--prefer-visibility", action="store_true")
    p.add_argument("--batch", type=int, choices=BATCHES, default=20)
    args = p.parse_args()
    root = args.root.resolve()
    if args.command == "report":
        write_bundle(root)
    else:
        # A finished staged run on the selected card is the closest placement reference.
        archived = staged_reference(root, args.batch, "first-wave-visibility") if args.prefer_visibility else None
        archived = archived or staged_reference(root, args.batch)
        if archived:
            receipt = archived / f"g7/bs{args.batch}/block1/fused/thp.json"
            placement(receipt)
            print(receipt)
        else:
            prior = prior_pair(root)
            if prior:
                receipt = prior / f"fine_order/g7/bs{args.batch}/block1/fused/thp.json"
                if receipt.is_file():
                    placement(receipt)
                    print(receipt)
