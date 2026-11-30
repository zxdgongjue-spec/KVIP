# SPDX-License-Identifier: Apache-2.0
"""Offline graph accounting for completed arms of a running natural W2 experiment."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean


GROUPS = (7, 2, 10, 4, 17)
FIELDS = ("graph", "LI", "tail", "inter_kernel_gap", "between_calls", "event_edges")


def read_cell(folder, group, block, arm, card, revision):
    if not (folder / "placement_verified").is_file():
        return None
    data = json.loads((folder / "packed_result.json").read_bytes())
    identity, proto = data["identity"], data["graph_protocol"]
    if ((identity["group"], identity["batch"], int(identity["physical_npu"]), identity["native"])
            != (group, 32, card, revision)
            or (data["measurement_block"], data["natural_phase_arm"], data["correctness"]) != (block, arm, "PASS")
            or data["calls"] != 10 or len(data["samples"]) != 10
            or proto["official_graph_submissions"] != 1 or proto["device_event_pairs"] != 1
            or proto["calls_per_graph"] != 10 or proto["independent_states"] != 10
            or proto["profiled_official_submission"] is not True or proto["separate_profiler_submissions"] != 0):
        raise ValueError(f"Unexpected identity, graph protocol or arm at {folder}")
    times = {key: data["mean_us"][key] for key in FIELDS}
    if (not all(math.isfinite(v) for v in times.values())
            or not math.isclose(data["graph_event_us"] / 10, times["graph"], abs_tol=.01)
            or not math.isclose(times["graph"], sum(times[k] for k in FIELDS[1:]), abs_tol=.01)
            or any(not math.isclose(times[k], mean(s[k] for s in data["samples"]), abs_tol=.01)
                   for k in ("LI", "tail", "inter_kernel_gap"))):
        raise ValueError(f"Graph event and device stage accounting differ at {folder}")
    return times


def report(root):
    site = (root / "site.txt").read_text().strip()
    card = int((root / "physical_npu.txt").read_text())
    rev = (root / "native.txt").read_text().strip()
    boot = (root / "boot_id.txt").read_text().strip()
    if root.name != f"large-q4-window-w2-natural-{site}-NPU{card}-{rev}-{boot}":
        raise ValueError(f"Not the matching natural W2 result root: {root}")
    print(f"ARCHIVE={root} unit=us_per_call fields={'/'.join(FIELDS)}")
    completed = 0
    for group in GROUPS:
        differences = []
        for block in (1, 2):
            rows = {}
            for arm in ("off", "w2"):
                row = read_cell(root / arm / f"g{group}/bs32/block{block}/fused", group, block, arm, card, rev)
                if row is not None:
                    rows[arm] = row
                    completed += 1
                    print(f"G{group} BS32 block={block} {arm} " + "/".join(f"{row[k]:.2f}" for k in FIELDS))
            if len(rows) == 2:
                diff = {k: rows["off"][k] - rows["w2"][k] for k in FIELDS}
                differences.append(diff)
                print(f"G{group} BS32 block={block} off_minus_w2 " + "/".join(f"{diff[k]:+.2f}" for k in FIELDS))
        if len(differences) == 2:
            print(f"G{group} BS32 both_blocks off_minus_w2 " +
                  "/".join(f"{mean(d[k] for d in differences):+.2f}" for k in FIELDS))
    print(f"COMPLETED_ARMS={completed}/20")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    report(cli.parse_args().root.resolve())
