# SPDX-License-Identifier: Apache-2.0
"""Read completed ten-call blocks of the original combined matrix, including a run in progress."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import tempfile

REVISION = "9d264585259d9fa35ed1cd9aac406bdcafa8773f"
GROUPS = (7, 2, 10, 4, 17)
BATCHES = (20, 24, 28, 32)
STAGES = ("LI1", "LI23", "tail", "inter_kernel_gap")
ROLES = ("single", "pair_first", "pair_second")


def field(path):
    return path.read_text().strip() if path.is_file() else ""


def require(valid, message):
    if not valid:
        raise ValueError(message)


def locate(work, site, card, machine, boot):
    prefix = f"large-q4-matrix-{site}-NPU{card}-{REVISION}-"
    for root in sorted((work / "peer-baseline").glob(prefix + "*")):
        saved_boot = field(root / "boot_id.txt")
        saved_machine = field(root / "machine_id.txt")
        if not saved_boot or not ((boot and saved_boot == boot) or
                                   (machine and saved_machine and saved_machine == machine)):
            continue
        require(root.name == prefix + saved_boot and field(root / "native.txt") == REVISION
                and field(root / "physical_npu.txt") == str(card)
                and field(root / "site.txt") in ("", site), f"Archive metadata mismatch in {root}")
        yield root


def read_block(path, group, batch, number, card, host):
    row = json.loads(path.read_bytes())
    identity, proto = row["identity"], row["graph_protocol"]
    require((identity["group"], identity["batch"], identity["physical_npu"], identity["native"],
             identity["host"]) == (group, batch, card, REVISION, host), "Mismatched input identity")
    require(row["measurement_block"] == number and row["calls"] == 10 and row["correctness"] == "PASS"
            and row["arm"] == "fused" and row["checked_queries"] == 40 * batch
            and row["private_CQ_checked_queries"] == 40 * batch and row["ordered_Index_checked_rows"] == 10 * batch
            and row["measured_cold_symbol"] == "v9_li_large_matrix"
            and row["measured_tail_symbol"] == f"v9_parallel_terminal_large_bs{batch}_fine_order"
            and row["window_ranks"] == [1024, 1568, 1792, 2048] and row["flow_gate"] is False
            and proto["captured_graphs"] == proto["device_event_pairs"] == proto["official_graph_submissions"] == 1
            and proto["profiled_calls"] == proto["calls_per_graph"] == proto["independent_states"] == 10
            and proto["profiled_official_submission"] is True
            and proto["separate_profiler_submissions"] == 0, "Unexpected method, code or completion receipts")
    samples, traffic, routes = row["samples"], row["traffic"], row["schedules"]
    require(len(samples) == len(traffic) == len(routes) == 10, "Expected ten matched calls")
    result = {key: mean(s[key] for s in samples) for key in STAGES}
    result.update({key: row["mean_us"][key] for key in ("between_calls", "event_edges")})
    require(all(math.isfinite(x) for x in result.values())
            and math.isclose(sum(result.values()), row["graph_mean_us"], abs_tol=0.01),
            "Stages and graph gaps do not account for event/10")
    result["graph"] = row["graph_mean_us"]
    result["LI"] = result["LI1"] + result["LI23"]
    result["final"] = mean(t["final"] for t in traffic)
    windows = []
    role_tokens = {name: [] for name in ROLES}
    max_team = []
    for counts, schedule in zip(traffic, routes):
        wins, finals = counts["posted_per_window"], counts["row_query_final"]
        require(len(wins) == 4 and sum(wins) == counts["prefetch"] and len(finals) == batch
                and all(len(q) == 4 and all(type(x) is int and x >= 0 for x in q) for q in finals)
                and sum(map(sum, finals)) == counts["final"], "Invalid measured GET totals")
        windows.append(wins)
        singles, pairs = schedule["singles"], schedule["pairs"]
        require(len(singles) == 32 - batch and len(pairs) == batch - 16 and all(len(p) == 2 for p in pairs)
                and sorted(singles + [r for pair in pairs for r in pair]) == list(range(batch))
                and schedule["retired_queries"] == 4 * batch, "Invalid measured team route")
        teams = [[r] for r in singles] + pairs
        max_team.append(max(sum(sum(finals[r]) for r in team) for team in teams))
        for role, rows in zip(ROLES, (singles, [p[0] for p in pairs], [p[1] for p in pairs])):
            role_tokens[role].extend(sum(finals[r]) for r in rows)
    result["windows"] = [mean(w) for w in zip(*windows)]
    result["role_tokens"] = {role: mean(v) if v else None for role, v in role_tokens.items()}
    result["max_team"] = mean(max_team)
    return result, (identity, row["li_binary_sha256"], row["tail_binary_sha256"]), row


def fmt(values):
    return "/".join("NA" if x is None else f"{x:.2f}" for x in values)


def verified_cells(root, card):
    for group in GROUPS:
        for batch in BATCHES:
            parts = []
            identity = None
            for block in (1, 2):
                cell = root / f"g{group}/bs{batch}/block{block}/fused"
                if not (cell / "placement_verified").is_file():
                    continue
                try:
                    values, key, row = read_block(cell / "packed_result.json", group, batch, block, card,
                                             field(root / "host.txt"))
                    require(identity is None or identity == key, "Input or binary changed across blocks")
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    raise ValueError(f"{cell}: {exc}") from exc
                identity = key
                parts.append((block, values, cell, row))
            if parts:
                yield group, batch, parts


def report(root, card):
    print(f"ARCHIVE={root} candidate_only=1 unit=us scope=placement_verified_blocks")
    cells = {}
    blocks = 0
    for group, batch, parts in verified_cells(root, card):
        blocks += len(parts)
        numbers, rows, _, _ = zip(*parts)
        def avg(k):
            return mean(r[k] for r in rows)
        metrics = ("graph", "LI", "LI1", "LI23", "tail")
        tag = f"G{group} BS{batch}"
        print(f"{tag} blocks={','.join(map(str, numbers))}/2 calls={10 * len(rows)} "
              f"graph/LI/LI1/LI23/tail_mean_us={fmt(map(avg, metrics))} "
              f"inter_kernel/between_calls/event_edges_per_call_us="
              f"{fmt(map(avg, ('inter_kernel_gap', 'between_calls', 'event_edges')))}")
        roles = [None if rows[0]["role_tokens"][role] is None else
                 mean(r["role_tokens"][role] for r in rows) for role in ROLES]
        print(f"{tag} window_GET_mean={fmt(mean(w) for w in zip(*(r['windows'] for r in rows)))} "
              f"final_GET_mean={avg('final'):.2f} final_GET_per_row_single/pair_first/pair_second={fmt(roles)} "
              f"busiest_team_final_GET_mean={avg('max_team'):.2f}")
        if len(rows) == 2:
            cells[group, batch] = {k: avg(k) for k in metrics}
    for group in GROUPS:
        for batch in BATCHES[1:]:
            if (group, 20) in cells and (group, batch) in cells:
                base, curr = cells[group, 20], cells[group, batch]
                print(f"G{group} BS{batch}_minus_BS20 graph/LI1/LI23/tail_mean_us="
                      f"{fmt(curr[k] - base[k] for k in ('graph', 'LI1', 'LI23', 'tail'))}")
    print(f"COVERAGE completed_blocks={blocks}/40 two_block_cases={len(cells)}/20 "
          "LI2_and_LI3_share_one_kernel=1 per_row_Post_CQ_clocks=unavailable")


def interval_gaps(directory, samples, graph_mean):
    paths = list((directory / "path/diagnose").glob("round-*/full_attribution.json"))
    if not paths:
        return None
    require(len(paths) == 1, f"Ambiguous measured profile at {directory}")
    profile = json.loads(paths[0].read_bytes())
    acct = profile["graph_accounting"]
    require(profile["graph_calls"] == 10 and math.isclose(acct["event_us"], graph_mean * 10, abs_tol=.01),
            f"Graph event differs from the paired profile at {directory}")
    li, tails = (sorted(acct["intervals_us"][k]) for k in ("li", "resolve_update"))
    require(len(li) == 20 and len(tails) == 10, f"Unexpected LI or tail count at {directory}")
    gaps = []
    for i, ((a, b), (c, d), (e, f), sample) in enumerate(zip(li[::2], li[1::2], tails, samples)):
        for stage, dt in zip(("LI1", "LI23", "tail"), (b - a, d - c, f - e)):
            require(math.isclose(sample[stage], dt, abs_tol=.01), f"Device profile mismatch at {directory}")
        gaps.append(dict(LI1_to_LI23=c-b, LI23_to_tail=e-d,
                         since_previous_tail=a-tails[i-1][1] if i else None))
    return gaps


def compact_block(directory, data, number):
    calls = []
    gaps = interval_gaps(directory, data["samples"], data["graph_mean_us"])
    for i, (sample, traffic, route) in enumerate(zip(data["samples"], data["traffic"], data["schedules"])):
        wins = traffic["row_window_prefetch"]
        require(len(wins) == data["identity"]["batch"] and all(len(w) == 4 for w in wins)
                and all(type(v) is int and v >= 0 for w in wins for v in w)
                and list(map(sum, zip(*wins))) == traffic["posted_per_window"],
                f"Per-row window counts disagree at {directory}")
        # The production decoder appends singles first (teams 0..31-BS),
        # then pairs in increasing physical team ID.
        teams = [[r] for r in route["singles"]] + route["pairs"]
        calls.append(dict(index=i, stages_us={k: sample[k] for k in (*STAGES, "span")},
                          device_gaps_us=gaps[i] if gaps is not None else None,
                          row_window_prefetch=wins, row_query_final=traffic["row_query_final"],
                          team_rows=teams))
    placement = json.loads((directory / "thp.json").read_bytes())
    measured = ("status", "page_mode", "coverage_min_pct", "ub_device", "numa_pages_overlapping_vmas")
    require(placement["status"] == "measured" and placement["page_mode"] == "thp"
            and placement["coverage_min_pct"] >= 99, f"Unverified THP placement at {directory}")
    return dict(block=number, graph_event_us=data["graph_event_us"], graph_mean_us=data["graph_mean_us"],
                between_calls_per_call_us=data["mean_us"]["between_calls"],
                event_edges_per_call_us=data["mean_us"]["event_edges"],
                placement={k: placement[k] for k in measured}, protocol=data["graph_protocol"],
                calls=calls)


def export_evidence(work, root, site, card):
    summary = json.loads((root / "large_q4_combined_summary.json").read_bytes())
    require(summary["native"] == REVISION and summary["physical_npu"] == card,
            f"Matrix summary identity mismatch at {root}")
    by_cell = {(c["group"], c["batch"]): c for c in summary["cells"]}
    require(len(by_cell) == len(summary["cells"]) == 20, f"Incomplete matrix summary at {root}")
    records = []
    for group, batch, parts in verified_cells(root, card):
        require([p[0] for p in parts] == [1, 2], f"Incomplete blocks G{group} BS{batch}")
        cell = by_cell[group, batch]
        data = parts[0][3]
        sha = data["identity"]["sequence_sha256"]
        require(len(sha) == 64 and all(v in "0123456789abcdef" for v in sha), "Missing input hash")
        if "historical_reference" in summary:
            require(summary["site"] == site and cell["sequence_sha256"] == sha, "Input or site mismatch")
            controls = cell[f"same_card_{site}_NPU{card}"]
            same_card = {arm: (None if x is None else {k: x[k] for k in ("root", "blocks", "mean_us")})
                         for arm, x in controls.items()}
            historical = {arm: x["mean_us"] for arm, x in cell["historical_B24_NPU3"].items()}
        else:
            require(site == "B24" and card == 3 and "archive" in summary,
                    "Unexpected reference archive format")
            same_card = {arm: dict(root=summary["archive"], mean_us=cell["mean_us"][label],
                                   blocks={i: b for i, b in enumerate(cell["blocks"][label], start=1)})
                         for arm, label in (("serial", "archived_serial"), ("fused", "archived_fusion"))}
            historical = {arm: c["mean_us"] for arm, c in same_card.items()}
        blocks = [compact_block(directory, row, n) for n, _, directory, row in parts]
        records.append(dict(group=group, batch=batch, input=data["identity"], window_ranks=data["window_ranks"],
                            kernel_sha256={s: data[s + "_binary_sha256"] for s in ("li", "tail")},
                            same_card_at_measurement=same_card, historical_B24_NPU3=historical, blocks=blocks))
    require(len(records) == 20, "Original measurement has fewer than 40 verified blocks")
    packet = dict(format="fixed_q4_matrix_stage_evidence_v1", archive=str(root.resolve()), site=site,
                  physical_npu=card, host=field(root/"host.txt"), boot_id=field(root/"boot_id.txt"),
                  native=REVISION, kvaf=field(root/"kvaf.txt"), kvaf_tree=field(root/"kvaf_tree.txt"),
                  time_unit="us", graph_protocol="one graph containing ten independent invocations per block",
                  per_row_Post_CQ_timestamps_available=False, cells=records)
    blob = gzip.compress(json.dumps(packet, separators=(",", ":"), allow_nan=False).encode(), compresslevel=6)
    require(len(blob) < 5_000_000, f"Evidence unexpectedly exceeds 5 MB: {len(blob)} bytes")
    dest = Path(tempfile.mkdtemp(prefix=f"matrix-evidence-{site}-npu{card}.", dir=work)).resolve()
    name = dest / f"{site}-NPU{card}-20-case-evidence.json.gz"
    name.write_bytes(blob)
    print(f"SOURCE={root} blocks=40 calls=400")
    unusual = next(r for r in records if (r["group"], r["batch"]) == (4, 28))
    for block in unusual["blocks"]:
        stages = [c["stages_us"] for c in block["calls"]]
        print(f"G4 BS28 block={block['block']} graph_mean_us={block['graph_mean_us']:.2f}", end="")
        for stage in ("LI1", "LI23", "tail"):
            values = [s[stage] for s in stages]
            print(f" {stage}_mean/P50/max_us={mean(values):.2f}/{median(values):.2f}/{max(values):.2f}", end="")
        print()
    print(f"BYTES={len(blob)} SHA256={hashlib.sha256(blob).hexdigest()}")
    print(f"RETURN_FILE={name}")
    return name


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("site", choices=("B20", "B24"))
    cli.add_argument("card", type=int, choices=range(8))
    cli.add_argument("--export", action="store_true", help="Write a compact evidence file for a completed matrix")
    cli.add_argument("--boot", help="Select an original run by its recorded boot ID")
    args = cli.parse_args()
    try:
        roots = list(locate(args.work, args.site, args.card, field(Path("/etc/machine-id")),
                            field(Path("/proc/sys/kernel/random/boot_id"))))
        if args.boot:
            roots = [r for r in roots if field(r / "boot_id.txt") == args.boot]
        if args.export:
            ready = [root for root in roots if (root / "large_q4_combined_summary.json").is_file()]
            require(ready, f"No completed original matrix archive on this machine for {args.site} NPU{args.card}")
            require(len(ready) == 1, "Multiple completed runs. Select --boot from " +
                    ", ".join(field(r / "boot_id.txt") for r in ready))
            export_evidence(args.work, ready[0], args.site, args.card)
        elif not roots:
            print(f"NO_ARCHIVE work={args.work} site={args.site} physical_NPU={args.card} revision={REVISION}")
        else:
            for root in roots:
                report(root, args.card)
    except (OSError, ValueError) as exc:
        cli.exit(1, str(exc) + "\n")
