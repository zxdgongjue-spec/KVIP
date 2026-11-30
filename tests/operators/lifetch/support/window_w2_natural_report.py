# SPDX-License-Identifier: Apache-2.0
"""Compare natural first-to-last ten-call graphs with only the second-window Post timing changed."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from large_matrix_tail_report import read_work
from large_q4_combined_report import (
    BLOCKS, GROUPS, STAGES, averages, checked_block, compatible_source, field,
    local_control, portable_summary, result_site, savings,
)
from reporting import atomic_json


ARMS = ("off", "w2")
REFERENCE_FILE = Path(__file__).with_name("b24_npu3_ten_call_reference.json")


def read_phase(path, arm):
    row = json.loads(path.read_bytes())
    ticks = row["natural_phase_step_ticks"]
    if row["natural_phase_arm"] != arm or type(ticks) != int:
        raise ValueError(f"Incorrect second-window timing arm at {path}")
    if arm == "off":
        if ticks != 0:
            raise ValueError(f"Original binary must have zero added delay at {path}")
    else:
        mhz = row["natural_phase_counter_mhz"]
        if not (isfinite(mhz) and mhz > 0 and ticks > 0 and abs(ticks - 2 * mhz) <= 0.51):
            raise ValueError(f"Second-window step is inconsistent with the calibrated 2 us at {path}")
    return ticks


def compare_work(left, right):
    (aw, ac), (bw, bc) = left, right
    same = {key: sum(a[key] == b[key] for a, b in zip(aw, bw)) for key in ("windows", "tail")}
    same["tail_by_q"] = sum(a["tail_by_q"] is not None and a["tail_by_q"] == b["tail_by_q"]
                            for a, b in zip(aw, bw))
    same["row_counts"] = sum(a["row_window_prefetch"] == b["row_window_prefetch"]
                             and a["row_query_final"] == b["row_query_final"] for a, b in zip(ac, bc))
    return same


def paired_cell(out, group, published, roots):
    common = None
    versions = {}
    blocks = []
    for block in BLOCKS:
        arms, ledger, volume = {}, {}, {}
        for arm in ARMS:
            base = out / arm
            path = base / f"g{group}/bs32/block{block}/fused/packed_result.json"
            arms[arm], version, common = checked_block(
                out, group, 32, block, common, published, results_root=base)
            version["step_ticks"] = read_phase(path, arm)
            if versions.setdefault(arm, version) != version:
                raise ValueError(f"G{group}: changed {arm} binary or step between blocks")
            ledger[arm] = read_work(path)
            volume[arm] = {k: mean(call[k] for call in ledger[arm][1]) for k in ("prefetch", "final")}
        if (any(versions["off"][k] != versions["w2"][k] for k in ("tail_binary_sha256", "tail_build_fingerprint"))
                or versions["off"]["li_binary_sha256"] == versions["w2"]["li_binary_sha256"]):
            raise ValueError(f"G{group}: expected a common tail and different measured LI binaries")
        blocks.append(dict(block=block, arms=arms, tokens_per_call=volume,
                           matched_calls=compare_work(ledger["off"], ledger["w2"]),
                           saved_us=savings(arms["off"], arms["w2"])["saved_us"]))
    times = {arm: averages([b["arms"][arm] for b in blocks]) for arm in ARMS}
    saved = savings(times["off"], times["w2"])
    deltas = [b["saved_us"]["graph"] for b in blocks]
    direction = ("FASTER_BOTH" if min(deltas) > 0 else
                 "SLOWER_BOTH" if max(deltas) < 0 else "ORDER_DEPENDENT_OR_TIED")
    serial = local_control(out, roots, published, "serial", common)
    same_card = None
    if serial and set(serial["blocks"]) == set(BLOCKS):
        ref = serial["mean_us"]
        same_card = dict(source=serial["root"], mean_us=ref,
                         **savings(ref, times["w2"]), reaches_15pct=times["w2"]["graph"] <= .85 * ref["graph"],
                         reaches_20pct=times["w2"]["graph"] <= .80 * ref["graph"])
    return dict(group=group, batch=32, sequence_sha256=common[0]["sequence_sha256"], versions=versions,
                blocks=blocks, mean_us=times, w2_vs_off=saved, direction=direction,
                same_card_serial=same_card, historical_B24_NPU3_serial=savings(published["mean_us"]["serial"],
                                                                              times["w2"]))


def print_cell(cell):
    tag = f"G{cell['group']} BS32 natural"
    print(f"{tag} CHECK TopK_score/KV/ordered_Index/private_CQ=PASS calls=20/20 per_arm")
    for arm in ARMS:
        times = cell["mean_us"][arm]
        print(f"{tag} {arm} graph/LI/tail_mean_us=" + "/".join(f"{times[k]:.2f}" for k in STAGES))
    savings_us = cell["w2_vs_off"]["saved_us"]
    print(f"{tag} w2_vs_off graph/LI/tail_saved_mean_us=" + "/".join(f"{savings_us[k]:+.2f}" for k in STAGES)
          + " graph_saved_by_block_us=" + "/".join(f"{b['saved_us']['graph']:+.2f}" for b in cell["blocks"])
          + f" {cell['direction']}")
    for arm in ARMS:
        volumes = [b["tokens_per_call"][arm] for b in cell["blocks"]]
        print(f"{tag} {arm} prefetch/final_tokens_per_call=" +
              "/".join(f"{mean(v[k] for v in volumes):.1f}" for k in ("prefetch", "final")))
    fields = ("windows", "tail", "tail_by_q", "row_counts")
    print(f"{tag} equal_calls_of_20 windows/tail/per_Q/row_counts=" +
          "/".join(str(sum(b["matched_calls"][k] for b in cell["blocks"])) for k in fields))
    control = cell["same_card_serial"]
    print(f"{tag} w2_vs_same_card_serial_graph_gain_pct=" +
          (f"{control['graph_gain_pct']:+.2f}" if control else "UNAVAILABLE"))
    print(f"{tag} w2_vs_historical_B24_NPU3_serial_graph_gain_pct="
          f"{cell['historical_B24_NPU3_serial']['graph_gain_pct']:+.2f}")


def report(out, group=None):
    published = portable_summary(out, REFERENCE_FILE)
    roots = [r.name for r in sorted((p for p in out.parent.iterdir() if p.is_dir() and compatible_source(out, p)),
                                   key=lambda r: (r.stat().st_mtime_ns, r.name), reverse=True)]
    if group is not None:
        cell = paired_cell(out, group, published[group, 32], roots)
        print_cell(cell)
        return
    cells = [paired_cell(out, g, published[g, 32], roots) for g in GROUPS]
    if any(c["versions"] != cells[0]["versions"] for c in cells):
        raise ValueError("Different measured BS32 binaries or phase steps across traces")
    site = result_site(out)
    card = int(field(out, "physical_npu"))
    target = out.parent.parent / f"{site}-NPU{card}-BS32-W2-natural.json"
    summary = dict(format="large_q4_w2_natural_v1", site=site, physical_npu=card,
                   result_root=str(out), native=field(out, "native"), calls_per_graph=10,
                   block_order=[["off", "w2"], ["w2", "off"]], cells=cells)
    atomic_json(target, summary)
    if json.loads(target.read_bytes())["result_root"] != str(out):
        raise ValueError(f"Cannot verify exported summary at {target}")
    print("W2_NATURAL_COMPLETE cases=5 faster_in_both_blocks=" +
          str(sum(c["direction"] == "FASTER_BOTH" for c in cells)) + "/5")
    print(f"RETURN_FILE={target} bytes={target.stat().st_size}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("group", nargs="?", choices=["all", *map(str, GROUPS)], default="all")
    args = parser.parse_args()
    report(args.out.resolve(), None if args.group == "all" else int(args.group))
