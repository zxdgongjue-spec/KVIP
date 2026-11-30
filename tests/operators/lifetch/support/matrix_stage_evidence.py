# SPDX-License-Identifier: Apache-2.0
"""Read completed ten-call blocks of the original combined matrix, including a run in progress."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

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
    return result, (identity, row["li_binary_sha256"], row["tail_binary_sha256"])


def fmt(values):
    return "/".join("NA" if x is None else f"{x:.2f}" for x in values)


def report(root, card):
    print(f"ARCHIVE={root} candidate_only=1 unit=us scope=placement_verified_blocks")
    cells = {}
    blocks = 0
    for group in GROUPS:
        for batch in BATCHES:
            parts = []
            identity = None
            for block in (1, 2):
                cell = root / f"g{group}/bs{batch}/block{block}/fused"
                if not (cell / "placement_verified").is_file():
                    continue
                try:
                    values, key = read_block(cell / "packed_result.json", group, batch, block, card,
                                             field(root / "host.txt"))
                    require(identity is None or identity == key, "Input or binary changed across blocks")
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    raise ValueError(f"{cell}: {exc}") from exc
                identity = key
                parts.append((block, values))
            if not parts:
                continue
            blocks += len(parts)
            numbers, rows = zip(*parts)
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


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("site", choices=("B20", "B24"))
    cli.add_argument("card", type=int, choices=range(8))
    args = cli.parse_args()
    try:
        roots = list(locate(args.work, args.site, args.card, field(Path("/etc/machine-id")),
                            field(Path("/proc/sys/kernel/random/boot_id"))))
        if not roots:
            print(f"NO_ARCHIVE work={args.work} site={args.site} physical_NPU={args.card} revision={REVISION}")
        for root in roots:
            report(root, args.card)
    except (OSError, ValueError) as exc:
        cli.exit(1, str(exc) + "\n")
