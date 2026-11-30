# SPDX-License-Identifier: Apache-2.0
"""Report the natural-graph same-card matrix LI experiment."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from large_q4_combined_report import GROUPS, checked_block
from large_batch_placement import field
from reporting import atomic_json


BATCHES = (32, 28, 24)
ARMS = ("control", "candidate")
METRICS = ("LI1", "LI23", "LI", "tail", "graph")
COUNTS = ("row_window_prefetch", "row_query_final")


def read_block(root, group, batch, block, arm):
    arm_root = root / arm
    times, version, identity = checked_block(arm_root, group, batch, block)
    path = arm_root / f"g{group}/bs{batch}/block{block}/fused/packed_result.json"
    result = json.loads(path.read_bytes())
    cold_read = root.name.startswith("large-q4-li-cold-read-")
    page_pipe = root.name.startswith("large-q4-li-page-pipe-")
    if (result["li_skip_unchanged_topk"] is not (arm == "candidate" and not (cold_read or page_pipe))
            or result.get("li_cold_key_ahead", False) is not (page_pipe or (arm == "candidate" and cold_read))
            or result.get("li_cold_page_pipe", False) is not (page_pipe and arm == "candidate")):
        raise ValueError(f"Wrong LI option in {path}")
    times.update({stage: mean(s[stage] for s in result["samples"]) for stage in ("LI1", "LI23")})
    if any(not isfinite(times[stage]) or times[stage] <= 0 for stage in METRICS):
        raise ValueError(f"Invalid stage timing in {path}")
    work, counts = result["ordered_row_work"], result["traffic"]
    if len(work) != 10 or len(counts) != 10:
        raise ValueError(f"Missing per-call work proof in {path}")
    return times, version, identity, [(w, {k: c[k] for k in COUNTS}) for w, c in zip(work, counts, strict=True)]


def compare(root, group, batch):
    blocks = []
    kernels = {}
    expected_input = None
    for block in (1, 2):
        result = {arm: read_block(root, group, batch, block, arm) for arm in ARMS}
        for arm, (_, version, identity, _) in result.items():
            if (expected_input is not None and identity != expected_input) or (arm in kernels and kernels[arm] != version):
                raise ValueError(f"Input, placement or binary differs for G{group} BS{batch} {arm} block {block}")
            expected_input = identity
            kernels[arm] = version
        control, candidate = (kernels[arm] for arm in ARMS)
        if (control["tail_binary_sha256"] != candidate["tail_binary_sha256"]
                or control["li_binary_sha256"] == candidate["li_binary_sha256"]):
            raise ValueError(f"Expected the same tail and distinct LI images for G{group} BS{batch}")
        same_counts = same_window = same_tail = 0
        for (aw, ac), (bw, bc) in zip(*(result[arm][3] for arm in ARMS), strict=True):
            same_counts += ac == bc
            same_window += aw["windows"] == bw["windows"]
            same_tail += aw["tail"] == bw["tail"]
        times = {arm: result[arm][0] for arm in ARMS}
        blocks.append({
            "block": block, "mean_us": times,
            "saved_us": {s: times["control"][s] - times["candidate"][s] for s in METRICS},
            "same_counts": same_counts, "same_ordered_windows": same_window, "same_ordered_tail_by_row": same_tail,
        })
    means = {arm: {s: mean(b["mean_us"][arm][s] for b in blocks) for s in METRICS} for arm in ARMS}
    saved = {s: mean(b["saved_us"][s] for b in blocks) for s in METRICS}
    paired = {key: sum(b[key] for b in blocks)
              for key in ("same_counts", "same_ordered_windows", "same_ordered_tail_by_row")}
    print(f"G{group} BS{batch} CHECK TopK_score/KV/ordered_Index/private_CQ=PASS calls_per_arm=20 "
          f"same_counts={paired['same_counts']}/20 "
          f"same_ordered_windows={paired['same_ordered_windows']}/20 "
          f"same_ordered_tail_by_row={paired['same_ordered_tail_by_row']}/20")
    for arm in ARMS:
        print(f"G{group} BS{batch} {arm} " + " ".join(f"{s}_mean_us={means[arm][s]:.2f}" for s in METRICS))
    print(f"G{group} BS{batch} saved_us " + " ".join(f"{s}={saved[s]:+.2f}" for s in METRICS)
          + " LI23_saved_by_block_us=" + "/".join(f"{b['saved_us']['LI23']:+.2f}" for b in blocks)
          + " graph_saved_by_block_us=" + "/".join(f"{b['saved_us']['graph']:+.2f}" for b in blocks)
          + " LI_saved_by_block_us=" + "/".join(f"{b['saved_us']['LI']:+.2f}" for b in blocks))
    return dict(group=group, batch=batch, mean_us=means, saved_us=saved,
                ordered_row_work=paired, blocks=blocks, kernels=kernels)


def consistently_faster(cell, metrics=("LI23", "graph")):
    return all(block["same_counts"] == 10
               and all(block["saved_us"][key] > 0 for key in metrics) for block in cell["blocks"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--cell", type=int, nargs=2, metavar=("GROUP", "BS"))
    parser.add_argument("--screen", action="store_true", help="Check the three pilot cells before expanding")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if field(root, "physical_npu") != "0":
        raise ValueError(f"Expected physical NPU0 at {root}")
    page_pipe = root.name.startswith("large-q4-li-page-pipe-")
    if args.screen:
        if args.cell or not (page_pipe or root.name.startswith("large-q4-li-cold-read-")):
            parser.error("the pilot is specific to the B20 cold Index K read pair")
        pairs = ((7, 32), (2, 28), (10, 24)) if page_pipe else ((7, 32), (2, 32), (10, 32))
        cells = [compare(root, group, batch) for group, batch in pairs]
        metrics = ("LI", "LI23") if page_pipe else ("LI23", "graph")
        expand = all(consistently_faster(cell, metrics) for cell in cells)
        target = root / ("li_page_pipe_pilot.json" if page_pipe else "li_cold_read_pilot.json")
        atomic_json(target, dict(expand=expand, screen_metrics=metrics, cells=cells))
        print(f"PILOT={'EXPAND' if expand else 'STOP'} LI_PAIR_REPORT={target}")
        if not expand:
            raise SystemExit(3)
        return
    if args.cell:
        group, batch = args.cell
        if group not in GROUPS or batch not in BATCHES:
            parser.error("expected a published trace and BS24/28/32")
        compare(root, group, batch)
        return
    cells = [compare(root, group, batch) for batch in BATCHES for group in GROUPS]
    cold_read = root.name.startswith("large-q4-li-cold-read-")
    target = root / ("li_page_pipe_pair.json" if page_pipe else
                     "li_cold_read_pair.json" if cold_read else "li_topk_pair.json")
    atomic_json(target, dict(site="B20", physical_npu=0, revision=field(root, "native"), cells=cells))
    if page_pipe:
        li_pass = all(consistently_faster(cell, ("LI23", "LI")) for cell in cells)
        print(f"ALL_15_PAIRED_LI={'PASS' if li_pass else 'MIXED'}")
        combined = all(consistently_faster(cell, ("LI23", "LI", "graph")) for cell in cells)
        print(f"ALL_15_PAIRED_LI_AND_GRAPH={'PASS' if combined else 'MIXED'}")
    if cold_read:
        uniform = all(consistently_faster(cell) for cell in cells)
        print(f"ALL_15_PAIRED_LI23_AND_GRAPH={'PASS' if uniform else 'MIXED'}")
    print(f"LI_PAIR_REPORT={target}")


if __name__ == "__main__":
    main()
