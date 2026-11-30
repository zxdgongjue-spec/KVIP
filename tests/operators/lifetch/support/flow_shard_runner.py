# SPDX-License-Identifier: Apache-2.0
"""Budget a single disjoint shard; save enough data to compare it locally and offline."""
import argparse
import fcntl
import gzip
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

from credit_grid_rank import rank_grid, read_cell
from credit_strategy_grid import checked_coverage
from flow_shard_plan import BATCHES, GROUPS, SHARDS, verify_partition


class TimeWindowEnded(Exception):
    pass


def run(repo, revision, site, card, shard, hours, work, boot):
    if not math.isfinite(hours) or hours <= 0:
        raise ValueError("hours must be positive")
    verify_partition()
    os.environ["PEER_EXPANDED_GRID"] = "1"
    support = Path(__file__).resolve().parent
    baseline = support / "b24_npu3_ten_call_reference.json"
    area = work / "peer-baseline"
    identity = f"{site}-NPU{card}-{revision}-{boot}"
    candidates = SHARDS[shard]
    assigned = ("off", *candidates)
    out = area / f"flow-shard-{shard}-{identity}"
    out.mkdir(parents=True, exist_ok=True)
    search = area / f"large-q4-cq-credit-flow-{shard}-search-{identity}"
    evidence = out / f"{site}-NPU{card}-{shard}-flow-shard.json.gz"
    deadline = math.ceil(time.time() + hours * 3600)
    print(f"GRID_ROOT={out}", flush=True)

    def confirm_root(arm):
        return area / f"large-q4-cq-credit-flow-{shard}-confirm-{arm}-{identity}"

    def load_cells(root, batches):
        return [read_cell(root, site, card, g, bs, "current")
                for bs in batches for g in GROUPS if (root / f"g{g}-bs{bs}-cq-credit-flow.json").is_file()]

    def checkpoint(state):
        cells = load_cells(search, BATCHES)
        per_batch, confirmations, paths, waiting = {}, {}, {}, {}
        complete_cells = sum(len(set(c["aggregate"]).intersection(candidates)) for c in cells)
        for bs in BATCHES:
            batch_cells = [cell for cell in cells if cell["batch"] == bs]
            if len(batch_cells) != len(GROUPS):
                continue
            covered = [a for a in assigned if all(a in c["aggregate"] for c in batch_cells)]
            if len(covered) < 2:
                continue
            roots = {}
            for arm in covered:
                root = confirm_root(arm)
                if root.is_dir():
                    observed = load_cells(root, (bs,))
                    if observed:
                        key = f"BS{bs}:{arm}"
                        confirmations[key], paths[key] = observed, str(root)
                    if len(observed) == len(GROUPS) and all(arm in c["aggregate"] for c in observed):
                        roots[bs, "current", arm] = root
            part = out / f"bs{bs}"
            waiting.update({b: a for b, _, a in rank_grid({"current": search}, roots, baseline, site, card,
                           (bs,), part, arms=covered, retry_failed=True)})
            per_batch[str(bs)] = json.loads((part/"credit-grid-rank.json").read_bytes())["batches"][0]
        total = len(candidates)*len(BATCHES)*len(GROUPS)
        complete = complete_cells == total and not waiting
        payload = dict(format="kvip-flow-shard-v1", scope="large-q4-cq-credit-flow", revision=revision,
                       site=site, card=card, boot=boot, shard=shard, assigned=assigned, search_root=str(search),
                       groups=GROUPS, batches=BATCHES, complete=complete, state=state,
                       checked_candidate_cells=complete_cells, planned_candidate_cells=total,
                       cells=cells, confirmation_cells=confirmations, confirm_roots=paths, per_batch=per_batch)
        with tempfile.NamedTemporaryFile(dir=out, prefix=".evidence-", delete=False) as tmp:
            path = Path(tmp.name)
        try:
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                json.dump(payload, stream, allow_nan=False, separators=(",", ":"))
            path.replace(evidence)
        finally:
            path.unlink(missing_ok=True)
        print(f"CHECKPOINT shard={shard} cells={complete_cells}/{total} state={state} "
              f"complete={int(complete)} RETURN_FILE={evidence}", flush=True)
        return waiting

    def collect(tmp, groups, batches, arms, confirm=None, clocks=False):
        root = confirm_root(confirm) if confirm else search
        if all(checked_coverage(root, site, card, g, b, arms, clocks) for b in batches for g in groups):
            return
        if time.time() >= deadline:
            raise TimeWindowEnded()
        lane = f"confirm-{confirm}" if confirm else "search"
        pause = tmp / "window-ended"
        env = dict(os.environ, PEER_G2_WORK=str(work), PEER_CREDIT_SHARD=shard, PEER_CREDIT_PASS=lane,
                   PEER_MATRIX_SCORER="current", PEER_CREDIT_ARMS=" ".join(arms),
                   PEER_FLOW_GROUPS=" ".join(map(str, groups)), PEER_FLOW_BATCHES=" ".join(map(str,batches)),
                   PEER_FLOW_CLOCKS=str(int(clocks)), PEER_CREDIT_CLOCK_SCOPE="focus",
                   PEER_SHARD_END_EPOCH=str(deadline), PEER_SHARD_PAUSE_FILE=str(pause))
        for k in ("PEER_CREDIT_POOLS", "PEER_FINAL_BATCHES"):
            env.pop(k, None)
        print(f"COLLECT shard={shard} pass={lane} G={groups} BS={batches} arms={' '.join(arms)}", flush=True)
        subprocess.run(["bash", str(support.parent/"large_q4_matrix.sh"), str(repo), revision,
                         site.lower(), str(card), "cq-credit-flow"], env=env, check=True)
        if pause.exists():
            print(pause.read_text().strip(), flush=True)
            raise TimeWindowEnded()
        if not all(checked_coverage(root, site, card, g, b, arms, clocks) for b in batches for g in groups):
            raise ValueError(f"Worker returned without checked receipts: {root}")

    with (out / "active.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"ALREADY_RUNNING={out}")
        with tempfile.TemporaryDirectory(dir=out, prefix="run-") as tmp_dir:
            tmp = Path(tmp_dir)
            try:
                print(f"CONFIG {site} NPU{card} shard={shard} hours={hours} deadline_epoch={deadline} "
                      f"arms={' '.join(assigned)} LI=current baseline_runs=0", flush=True)
                checkpoint("starting")
                # Check the heavy and zero-final corners at all four sizes first.
                pilot = ("off", candidates[0])
                collect(tmp, (7,), (32,), ("off", *candidates[:3]), clocks=True)
                checkpoint("factorial_G7_BS32")
                collect(tmp, (2,), (28,), pilot)
                checkpoint("pilot_G2_BS28")
                collect(tmp, (7,2), BATCHES, pilot)
                checkpoint("pilot")
                for arm in candidates:
                    for bs in BATCHES:
                        collect(tmp, GROUPS, (bs,), ("off", arm))
                        waiting = checkpoint("search")
                        while bs in waiting:
                            pick = waiting[bs]
                            collect(tmp, GROUPS, (bs,), tuple(dict.fromkeys(("off",pick))), confirm=pick)
                            waiting = checkpoint("confirm")
                checkpoint("finished")
            except TimeWindowEnded:
                checkpoint("time_window_ended")
                print("WINDOW_ENDED: repeat the same command for another time window", flush=True)
            except (Exception, KeyboardInterrupt):
                # Preserve the first failed validation even if the new cell cannot be exported.
                try:
                    checkpoint("interrupted")
                except (OSError, KeyError, ValueError) as error:
                    print(f"Keeping previous valid checkpoint: {error}", flush=True)
                raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("repo", type=Path)
    cli.add_argument("revision")
    cli.add_argument("site", type=str.upper, choices=("B12","B16","B20","B24"))
    cli.add_argument("card", type=int, choices=range(8))
    cli.add_argument("shard", choices=SHARDS)
    cli.add_argument("hours", type=float)
    args = cli.parse_args()
    run(args.repo.resolve(), args.revision, args.site, args.card, args.shard, args.hours,
        Path(os.environ["PEER_G2_WORK"]).resolve(), Path("/proc/sys/kernel/random/boot_id").read_text().strip())
