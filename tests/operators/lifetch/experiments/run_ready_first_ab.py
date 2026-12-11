#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Paired Prefetch-OFF RR / ready-first diagnosis using the same build and inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

LIFETCH = Path(__file__).resolve().parents[1]
ROOT = LIFETCH.parents[2]
sys.path.insert(0, str(LIFETCH / "support"))
from workloads import configuration
from reporting import atomic_json


def collect(folder, policy):
    files = list(folder.rglob("v2_timeline.json"))
    if len(files) != 1:
        raise RuntimeError(f"expected one diagnostic trace in {folder}, got {len(files)}")
    trace = json.loads(files[0].read_text())
    report = json.loads(files[0].with_name("report.json").read_text())
    if (report["execution"] != "COMPLETED" or report["correctness"] != "PASS"
            or report["post_group_policy"] != policy or trace["post_group_policy_applied"] != policy
            or report["topk_evidence"]["block_select_b1"] != "OFF"):
        raise RuntimeError(f"invalid execution, policy or B1 state in {folder}")
    timing = report["timing"]["prototype_with_update"]
    metrics = {k: timing[k] for k in ("mean_us", "p50_us", "p90_us", "p99_us")}
    metrics.update(policy=policy, last_post_ticks=trace["last_post"],
                   last_commit_ticks=trace["last_commit"], cq_tail_ticks=trace["cq_tail"],
                   promotions=trace["ready_first_promotions"], group_rows=trace["post_group_rows"])
    return metrics, (report["topk_evidence"], report["v2_misses"], report["key_lengths"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--kvaf-root", type=Path, required=True)
    parser.add_argument("--kvaf-server", required=True)
    parser.add_argument("--batch", type=int, choices=(8, 16, 24, 28, 32), default=16)
    parser.add_argument("--bpr", type=int)
    parser.add_argument("--miss", type=float, default=20)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--lengths", help="explicit comma-separated lengths, one per request")
    parser.add_argument("--abba", action="store_true", help="repeat in reverse order")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    bpr = args.bpr or args.batch
    if not 5 <= bpr <= args.batch:
        parser.error("this experiment needs at least two rows in one group (5 <= BPR <= batch)")
    # A long RR head followed by shorter candidates in the same group.
    pattern = [131072] * 4 + [32768] * 4 + [65536] * 4 + [49152] * 4
    lengths = args.lengths or ",".join(str(pattern[(i % bpr) % len(pattern)]) for i in range(args.batch))
    if len(set(map(int, lengths.split(",")))) < 2:
        parser.error("use variable lengths")
    output = Path(tempfile.mkdtemp(prefix="lifetchv2-ready-first-"))
    print(f"OUTPUT={output}", flush=True)
    env = dict(os.environ, KVIP_LIFETCHV2_BLOCK_SELECT_B1="0")
    policies = ["rr", "ready-first"]
    if args.abba:
        policies += policies[::-1]
    result = dict(batch=args.batch, bpr=bpr, post_aiv=16, seed=args.seed, miss_percent=args.miss,
                  lengths=lengths, prefetch_tokens=0, b1="OFF", arms=[])
    if not args.dry_run:
        vendors = ROOT / "csrc/operators/lidu/_custom_opp/vendors"
        libraries = list(vendors.glob("*/op_api/lib/libcust_opapi.so"))
        if len(libraries) != 1:
            raise RuntimeError(f"expected one local LIDU OPP under {vendors}")
        with libraries[0].open("rb") as f:
            result["opp_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
        print("OPP_SHA256=" + result["opp_sha256"], flush=True)
    for i, policy in enumerate(policies):
        folder = output / f"{i}-{policy}"
        argv = ["diagnose", "--operator", "lifetchv2", "--transport", "urma",
                "--input", "synthetic", "--kvaf-root", str(args.kvaf_root.resolve()),
                "--kvaf-server", args.kvaf_server, "--device", str(args.device),
                "--batches", str(args.batch), "--batch-per-round", str(bpr),
                "--post-aiv-count", "16", "--queries", "4", "--index-heads", "32",
                "--history", "131072", "--resident", "16384", "--key-lengths", lengths,
                "--miss-percent", str(args.miss), "--seed", str(args.seed),
                "--post-group-policy", policy, "--prefetch-tokens", "0", "--level", "3",
                "--warmup", "4", "--iterations", "20", "--timeout-seconds", "300",
                "--output", str(folder)]
        configuration(argv)
        print("ARM", i, *argv, flush=True)
        if args.dry_run:
            continue
        subprocess.run([sys.executable, str(LIFETCH / "test_lifetch.py"), *argv],
                       cwd=ROOT, env=env, check=True)
        metrics, evidence = collect(folder, policy)
        if not i:
            baseline = evidence
        elif evidence != baseline:
            raise RuntimeError("bridge, Score, ordered TopK, misses or lengths differ; inspect reports")
        result["arms"].append(metrics)
        atomic_json(output / "pair.json", result)
        print(json.dumps(metrics), flush=True)
    if args.dry_run:
        return
    for i, j in ([(0, 1), (3, 2)] if args.abba else [(0, 1)]):
        a, b = result["arms"][i], result["arms"][j]
        gain = 100 * (1 - b["p50_us"] / a["p50_us"])
        print(f"RR[{i}]={a['p50_us']:.2f} us ready-first[{j}]={b['p50_us']:.2f} us "
              f"P50_reduction={gain:+.2f}% diagnostic_promotions={len(b['promotions'])}")
    print(f"PAIR_PASS={output / 'pair.json'}")


if __name__ == "__main__":
    main()
