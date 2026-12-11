#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Paired B1 vs legacy NextGen. Use the already running URMA service."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

LIFETCH = Path(__file__).resolve().parents[1]
ROOT = LIFETCH.parents[2]
FLAG = "KVIP_LIFETCHV2_BLOCK_SELECT_B1"
MANIFEST = "tests/operators/lifetch/experiments/variable_length_49/dataset.csv"
SHA256 = "20f152264d52eff11d7679597d109d6d616e27a5250ae1da7f662604024b2c0d"


def cases(matrix, dataset):
    if matrix == "49var":
        data = (dataset.read_bytes() if dataset else subprocess.check_output(
            ["git", "show", f"ea74840885a8898d9e45abe5cbeeffb40066dbf3:{MANIFEST}"], cwd=ROOT))
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("49var dataset differs from ea748408")
        rows = list(csv.DictReader(io.StringIO(data.decode())))
        for group in range(1, 7):
            lengths = [int(r["length_tokens"]) for r in rows if int(r["group_id"]) == group]
            for miss in (5, 10, 20):
                yield f"G{group}", lengths, 9, miss
    else:
        for batch in ([8] if matrix == "r4" else [16, 24, 28, 32]):
            for miss in ([10] if matrix == "r4" else [5, 10, 20]):
                yield f"B{batch}", [131072, 65536, 32768, 16384] * (batch // 4), 8, miss


def command(args, lengths, bpr, miss, output):
    return [sys.executable, str(LIFETCH / "test_lifetch.py"), "diagnose", "--level", "3",
            "--operator", "lifetchv2", "--transport", "urma", "--device", str(args.device),
            "--kvaf-root", str(args.kvaf_root.resolve()), "--kvaf-server", args.kvaf_server,
            "--history", str(max(lengths)), "--resident", "16384", "--queries", "4",
            "--index-heads", "32", "--seed", "43", "--batch-per-round", str(bpr),
            "--post-aiv-count", "16", "--post-group-policy", "rr", "--prefetch-tokens", "0",
            "--batches", str(len(lengths)), "--key-lengths", ",".join(map(str, lengths)),
            "--miss-percent", str(miss), "--warmup", "4", "--iterations", "20",
            "--timeout-seconds", "900", "--output", str(output)]


def read_case(output, lengths):
    path, = output.glob("*/cases/diagnose/miss*/case-b*/report.json")
    report = json.loads(path.read_text())
    if (report["execution"] != "COMPLETED" or report["correctness"] != "PASS"
            or report["key_lengths"] != lengths or len(report["topk_evidence"]["ordered_topk_sha256"]) != 4 * len(lengths)):
        raise ValueError(f"incomplete or inconsistent case in {path}")
    trace = json.loads(path.with_name("v2_timeline.json").read_text())
    ticks = np.asarray(trace["topk_detail_ticks"])
    if ticks.shape != (len(lengths), 4, 4) or len(trace["rows"]) != len(lengths):
        raise ValueError(f"incomplete TopK trace in {path}")
    metrics = {}
    for length in sorted(set(lengths)):
        if length <= 2048:
            continue  # identity path
        select = ticks[np.asarray(lengths) == length, :, 1]
        if np.any(select <= 0):
            raise ValueError(f"missing Select timing in {path}")
        for p in (50, 90):
            metrics[f"select_{length}_p{p}_ticks"] = float(np.percentile(select, p))
    for p in (50, 90):
        metrics[f"topk_p{p}_ticks"] = float(np.percentile([r["topk"] for r in trace["rows"]], p))
    timing = report["timing"]["prototype_with_update"]
    if timing["samples"] != 20:
        raise ValueError(f"incomplete graph samples in {path}")
    for key in ("mean_us", "p50_us", "p90_us"):
        metrics[f"fused_{key}"] = timing[key]
    return report["topk_evidence"], report["v2_misses"], metrics


def compare(off, on):
    a, b = off[0], on[0]
    if (a["block_select_b1"], b["block_select_b1"]) != ("OFF", "ON"):
        raise ValueError("unexpected B1 build options")
    if a["bridge_sha256"] == b["bridge_sha256"]:
        raise ValueError("OFF and ON used identical binaries")
    if a["visible_scores_sha256"] != b["visible_scores_sha256"]:
        raise ValueError("different input scores")
    for i, (x, y) in enumerate(zip(a["ordered_topk_sha256"], b["ordered_topk_sha256"], strict=True)):
        if x != y:
            raise ValueError(f"ordered TopK mismatch at request {i // 4 + 1}, Q{i % 4 + 1}")
    if off[1] != on[1]:
        raise ValueError("different unique miss counts")
    return {key: dict(off=value, on=on[2][key], saved=value - on[2][key])
            for key, value in off[2].items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--kvaf-root", type=Path, required=True)
    parser.add_argument("--kvaf-server", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--matrix", choices=("r4", "large", "49var"), default="r4")
    parser.add_argument("--dataset", type=Path, help="original 49var CSV for shallow clones")
    args = parser.parse_args()
    jobs = list(cases(args.matrix, args.dataset))
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    for name, lengths, bpr, miss in jobs:
        for order in ("01", "10"):
            runs = {}
            case = f"{name}-miss{miss}-{order}"
            for flag in order:
                output = root / case / flag
                subprocess.run(command(args, lengths, bpr, miss, output), cwd=ROOT,
                               env={**os.environ, FLAG: flag}, check=True)
                runs[flag] = read_case(output, lengths)
            result = compare(runs["0"], runs["1"])
            (root / case / "delta.json").write_text(json.dumps(result, indent=2) + "\n")
            print(case, "ordered IDs matched, fused mean saved (us)", result["fused_mean_us"]["saved"],
                  flush=True)


if __name__ == "__main__":
    main()
