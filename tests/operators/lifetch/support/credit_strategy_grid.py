# SPDX-License-Identifier: Apache-2.0
"""Run the natural fixed-LI grid in waves and confirm winners on independent graphs."""
import argparse
import fcntl
import gzip
import json
import os
from pathlib import Path
import subprocess

from cq_credit_arms import credit_arms
from credit_grid_rank import rank_grid, read_cell

GROUPS = (7, 2, 10, 4, 17)
BATCHES = (32, 28, 24, 20)
# A complete 2-by-2 separates admission, private doorbells and their interaction.
FIRST = ("off", "final", "pre12288", "both12288")
PRIORITY = (*FIRST, "both16384", "two")
ALL = tuple(dict.fromkeys((*PRIORITY, *credit_arms(full=True))))


def checked_coverage(root, site, card, g, bs, arms, clocks):
    path = root / f"g{g}-bs{bs}-cq-credit-flow.json"
    if not path.is_file():
        return False
    data = read_cell(root, site, card, g, bs, "current")
    if not set(arms) <= data["aggregate"].keys():
        return False
    if clocks and g == 7 and bs == 32 and not set(arms) <= data["clock_diagnostics"].keys():
        return False
    # A summary may have been copied back without its underlying measured graphs.
    for arm in arms:
        for block in (1, 2):
            cell = root / arm / f"g{g}/bs{bs}/block{block}/fused"
            raw = cell / "packed_result.json"
            if not (cell / "placement_verified").is_file() or not raw.is_file() or not raw.stat().st_size:
                return False
    return True


def execute(repo, rev, site, card, mode, work, boot):
    support = Path(__file__).resolve().parent
    serial = support / "b24_npu3_ten_call_reference.json"
    area = work / "peer-baseline"
    identity = f"{site}-NPU{card}-{rev}-{boot}"
    def source_root(lane):
        return area / f"large-q4-cq-credit-flow-{lane}-{identity}"

    out = area / f"large-q4-credit-grid-{identity}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"GRID_ROOT={out}", flush=True)

    def collect(groups, batches, arms, *, lane="search", clocks=False):
        root = source_root(lane)
        if all(checked_coverage(root, site, card, g, b, arms, clocks) for g in groups for b in batches):
            return
        env = {**os.environ, "PEER_G2_WORK": str(work), "PEER_CREDIT_PASS": lane,
               "PEER_MATRIX_SCORER": "current", "PEER_CREDIT_ARMS": " ".join(arms),
               "PEER_FLOW_BATCHES": " ".join(map(str, batches)), "PEER_FLOW_GROUPS": " ".join(map(str, groups)),
               "PEER_FLOW_CLOCKS": str(int(clocks)), "PEER_CREDIT_CLOCK_SCOPE": "focus"}
        for key in ("PEER_CREDIT_POOLS", "PEER_FINAL_BATCHES"):
            env.pop(key, None)
        print(f"GRID_RUN pass={lane} batches={batches} groups={groups} arms={' '.join(arms)}", flush=True)
        subprocess.run(["bash", str(support.parent / "large_q4_matrix.sh"), str(repo), rev,
                        site.lower(), str(card), "cq-credit-flow"], env=env, check=True)
        if not all(checked_coverage(root, site, card, g, b, arms, clocks) for g in groups for b in batches):
            raise ValueError(f"Missing checked {lane} evidence in {root}")

    def rank(batches, arms, directory, confirm=None):
        directory.mkdir(parents=True, exist_ok=True)
        return rank_grid({"current": source_root("search")}, confirm or {}, serial, site, card, batches,
                         directory, arms=arms, retry_failed=True)

    # Serialize search and independent confirmation on this host/card/revision.
    with (out / "grid.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"GRID_ALREADY_RUNNING={out}")
        print("GRID_PLAN 4_prefetch_settings_x_4_private_batch_settings BS=32,28,24,20 "
              "G=7,2,10,4,17 LI=current fixed_delay_us=0 strong_serial_runs=0", flush=True)
        collect((7,), (32,), FIRST, clocks=True)
        collect((2,), (28,), FIRST)
        for b in BATCHES:
            collect(GROUPS, (b,), PRIORITY)
            rank((b,), PRIORITY, out / "priority" / f"bs{b}")
        if mode == "priority":
            print(f"PRIORITY_COMPLETE={out / 'priority'}", flush=True)
            return
        for b in BATCHES:
            collect(GROUPS, (b,), ALL)
            rank((b,), ALL, out / "search" / f"bs{b}")
        confirmed = {}
        while True:
            winners = rank(BATCHES, ALL, out, confirmed)
            if not winners:
                break
            for bs, scorer, arm in winners:
                key = (bs, scorer, arm)
                if key in confirmed:
                    raise RuntimeError(f"Repeated confirmation request for {key}")
                lane = f"confirm-{arm}"
                collect(GROUPS, (bs,), tuple(dict.fromkeys(("off", arm))), lane=lane)
                confirmed[key] = source_root(lane)
        report = out / "credit-grid-rank.json"
        rows = json.loads(report.read_bytes())["batches"]
        successful = sum(row["status"] in ("CONFIRMED_15", "CONFIRMED_20") for row in rows)
        print(f"GRID_COMPLETE checked_search_cells={len(BATCHES)*len(GROUPS)*len(ALL)} "
              f"batch_sizes_confirmed_at_15pct={successful}/4", flush=True)
        # The small export includes each isolated treatment's admission, CQ and timing
        # receipts. Large journals and profiles remain on the server.
        def measured(root, g, bs):
            return json.loads((root / f"g{g}-bs{bs}-cq-credit-flow.json").read_bytes())

        evidence = out / "credit-grid-evidence.json.gz"
        evidence_tmp = evidence.with_suffix(".partial")
        with gzip.open(evidence_tmp, "wt", encoding="utf-8") as stream:
            json.dump(dict(ranking=json.loads(report.read_bytes()),
                           search=[measured(source_root("search"), g, bs) for bs in BATCHES for g in GROUPS],
                           confirmation=[measured(root, g, bs) for (bs, _, _), root in confirmed.items()
                                         for g in GROUPS]), stream, allow_nan=False, separators=(",", ":"))
        evidence_tmp.replace(evidence)
        print(f"RETURN_FILE={out / 'credit-grid-rank.md'}\nRETURN_FILE={evidence} bytes={evidence.stat().st_size}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("rev")
    parser.add_argument("site", type=str.upper, choices=("B12", "B16", "B20", "B24"))
    parser.add_argument("card", type=int, choices=range(8))
    parser.add_argument("mode", choices=("run", "priority"))
    args = parser.parse_args()
    execute(args.repo.resolve(), args.rev, args.site, args.card, args.mode,
            Path(os.environ["PEER_G2_WORK"]).resolve(), Path("/proc/sys/kernel/random/boot_id").read_text().strip())
