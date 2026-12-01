# SPDX-License-Identifier: Apache-2.0
"""Pair two versions of the candidate at a fixed Post width and identical ordered GETs."""
import argparse
from math import isfinite
from pathlib import Path
from statistics import mean

from dedicated_post_report import (BLOCKS, PROTOCOL, candidate, compare_work, cuts, display, events, field,
                                  load, placement, require, same_card, sha)

PREVIOUS = "a31ca070cdbbf313f1a98b78e72f0cbf99eb9841"


def compatible(root, out):
    return (same_card(root, out) and field(root, "native") == PREVIOUS and
            all(field(out, key) and field(root, key) == field(out, key)
                for key in ("site", "kvaf", "kvaf_tree")))


def find_cell(out, group, block, post, basis=None):
    plan = out / f"g{group}/frozen-plan.npz"
    if not plan.is_file():
        return None
    label, card = field(out, "site"), field(out, "physical_npu")
    digest = sha(plan)
    roots = out.parent.glob(f"large-q4-dedicated-post-{label}-NPU{card}-{PREVIOUS}-*")
    for root in sorted(roots, key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True):
        if not compatible(root, out):
            continue
        cell = root / f"p{post}/g{group}/bs32/block{block}/fused"
        if not (cell / "placement_verified").is_file():
            continue
        try:
            checked = candidate(root, group, block, post)
            if (checked["digest"] == digest and checked["event_graph"] is not None and
                    (not basis or placement(cell / "thp.json") == placement(basis))):
                return cell
        except (FileNotFoundError, ValueError, KeyError, TypeError, IndexError):
            continue
    return None


def report_fixed_delta(out, group, post, rows):
    result = {}
    for block in BLOCKS:
        cell = out / f"p{post}/g{group}/bs32/block{block}/fused"
        measured = load(cell / "packed_result.json").get("fixed_performance")
        if measured is None:
            continue
        source = Path(measured["previous_cell"])
        root = source.parents[4]
        require(root.parent == out.parent and compatible(root, out) and
                source == root / f"p{post}/g{group}/bs32/block{block}/fused", f"Incompatible fixed reference {source}")
        prior = candidate(root, group, block, post)
        now = rows[block]
        fixed = (now["fixed_work"], measured["traffic"], cuts(measured["traffic"]))
        matched = compare_work(prior["workload"], fixed)
        require(prior["identity"] == now["identity"] and prior["digest"] == now["digest"] and
                matched["all_fields"] == 10,
                f"Frozen work, placement or four-batch boundaries changed: {cell}")
        require(all(measured["graph_protocol"].get(k) == v for k, v in PROTOCOL.items()) and
                measured["tail_binary_sha256"] == now["version"]["tail_binary_sha256"],
                f"Fixed timing protocol or measured tail image differs at {cell}")
        current = {"graph": events(measured), **{k: measured["mean_us"][k] for k in ("LI", "tail")}}
        before = {"graph": prior["event_graph"], **{k: prior["times"][k] for k in ("LI", "tail")}}
        require(all(v is not None and isfinite(v) and v > 0 for d in (current, before) for v in d.values()),
                f"Invalid candidate timing at {cell}")
        same_li = measured["li_binary_sha256"] == prior["li_image"]
        result[block] = dict(previous_cell=str(source), same_guarded_li_elf=same_li,
                             previous_us=before, candidate_us=current,
                             saved_us={k: before[k] - v for k, v in current.items()})
    if result:
        delta = {k: mean(r["saved_us"][k] for r in result.values()) for k in ("graph", "LI", "tail")}
        print(f"G{group} BS32 P{post} previous_fixed_minus_new_fixed_graph/LI/tail_us="
              + display(delta.values(), signed=True)
              + f" matched_blocks={list(result)} same_ordered_work={10*len(result)}/{10*len(result)}"
              + f" guarded_LI_ELF_matches={sum(r['same_guarded_li_elf'] for r in result.values())}/{len(result)}")
    else:
        print(f"G{group} BS32 P{post} vs_previous_fixed=UNAVAILABLE no_matched_performance_pair")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("group", type=int, choices=(2, 7))
    parser.add_argument("block", type=int, choices=BLOCKS)
    parser.add_argument("post", type=int, choices=(4, 8, 16))
    parser.add_argument("basis", nargs="?", default="")
    args = parser.parse_args()
    print(find_cell(args.out, args.group, args.block, args.post, Path(args.basis) if args.basis else None) or "")
