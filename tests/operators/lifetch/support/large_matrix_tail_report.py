# SPDX-License-Identifier: Apache-2.0
"""Compare two natural terminal policies on the exact same measured LI binary."""
import argparse
import json
import re
from pathlib import Path
from statistics import mean

from large_q4_combined_report import (
    checked_block, compatible_source, field, local_control, portable_summary,
)
from reporting import atomic_json


POLICIES = ("fine_order", "dynamic")
METRICS = ("graph", "LI", "tail")
DIGEST = re.compile(r"[0-9a-f]{64}")


def read_work(path):
    data = json.loads(path.read_bytes())
    work, traffic = data["committed_work"], data["traffic"]
    if len(work) != 10 or len(traffic) != 10:
        raise ValueError(f"Missing measured GET ledgers at {path}")
    for call in work:
        if (not all(DIGEST.fullmatch(call[k]) for k in ("windows", "tail"))
                or not isinstance(call["ambiguous_rows"], list)
                or (call["tail_by_q"] is None) != bool(call["ambiguous_rows"])
                or (call["tail_by_q"] is not None and not DIGEST.fullmatch(call["tail_by_q"]))):
            raise ValueError(f"Incomplete GET ledger at {path}")
    return work, traffic


def pair_block(out, batch, number, published):
    arms = {}
    versions = {}
    ledgers = []
    common = None
    for policy in POLICIES:
        base = out / policy
        arms[policy], versions[policy], common = checked_block(
            out, 7, batch, number, common, published, policy=policy, results_root=base)
        ledgers.append(read_work(base / f"g7/bs{batch}/block{number}/fused/packed_result.json"))
    if (versions["dynamic"]["li_binary_sha256"] != versions["fine_order"]["li_binary_sha256"]
            or versions["dynamic"]["li_build_fingerprint"] != versions["fine_order"]["li_build_fingerprint"]):
        raise ValueError("The measured LI implementations differ")
    (a, ac), (b, bc) = ledgers
    equal = {key: sum(x[key] == y[key] for x, y in zip(a, b)) for key in ("windows", "tail")}
    equal["per_q"] = sum(x["tail_by_q"] is not None and x["tail_by_q"] == y["tail_by_q"]
                         for x, y in zip(a, b))
    equal["per_q_unresolved"] = sum(x["tail_by_q"] is None or y["tail_by_q"] is None for x, y in zip(a, b))
    equal["counts"] = sum(x["row_window_prefetch"] == y["row_window_prefetch"] and
                          x["row_query_final"] == y["row_query_final"] for x, y in zip(ac, bc))
    saved = {k: arms["fine_order"][k] - arms["dynamic"][k] for k in METRICS}
    return dict(arms=arms, versions=versions, identical_calls=equal, saved_us=saved), common


def report(out, batch, last):
    baseline = Path(__file__).with_name("b24_npu3_ten_call_reference.json")
    published = portable_summary(out, baseline)[7, batch]
    blocks, identities = zip(*(pair_block(out, batch, i, published) for i in range(1, last + 1)))
    if any(i != identities[0] for i in identities) or any(b["versions"] != blocks[0]["versions"] for b in blocks):
        raise ValueError("Input, placement or measured binary changed between blocks")
    latest = blocks[-1]["identical_calls"]
    print(f"G7 BS{batch} block={last} matched_calls_of_10 " +
          " ".join(f"{k}={v}" for k, v in latest.items()))
    for policy in POLICIES:
        vals = (blocks[-1]["arms"][policy][k] for k in METRICS)
        print(f"G7 BS{batch} block={last} {policy} graph/LI/tail_us=" + "/".join(f"{v:.2f}" for v in vals))
    if last < 2:
        return
    saved = {k: mean(b["saved_us"][k] for b in blocks) for k in METRICS}
    both = all(all(b["identical_calls"][k] == 10 for k in ("windows", "tail", "per_q", "counts"))
               for b in blocks)
    print(f"G7 BS{batch} dynamic_saved_graph/LI/tail_us=" + "/".join(f"{saved[k]:+.2f}" for k in METRICS) +
          " graph_saved_by_block_us=" + "/".join(f"{b['saved_us']['graph']:+.2f}" for b in blocks) +
          f" matched_ordered_GETs_and_Q_all_calls={int(both)}")
    roots = sorted((d for d in out.parent.iterdir() if d.is_dir() and compatible_source(out, d)),
                   key=lambda p: p.stat().st_mtime_ns, reverse=True)
    control = local_control(out, [r.name for r in roots], published, "serial", identities[0])
    target = {}
    if control and set(control["blocks"]) == {1, 2}:
        serial = control["mean_us"]["graph"]
        for policy in POLICIES:
            graph = mean(b["arms"][policy]["graph"] for b in blocks)
            target[policy] = dict(gain_pct=100*(1-graph/serial), gap_to_15_us=graph-.85*serial)
            print(f"G7 BS{batch} {policy} vs_same_card_serial_pct={target[policy]['gain_pct']:+.2f} "
                  f"gap_to_15_us={target[policy]['gap_to_15_us']:+.2f}")
    else:
        print(f"G7 BS{batch} vs_same_card_serial=UNAVAILABLE")
    atomic_json(out / f"g7-bs{batch}-tail-pair.json", dict(
        site=field(out, "site"), physical_npu=field(out, "physical_npu"), blocks=list(blocks),
        graph_LI_tail_saved_us=saved, matched_ordered_GETs_and_Q_all_calls=both, same_card_target=target))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("batch", type=int, choices=(20, 32))
    cli.add_argument("block", type=int, choices=(1, 2))
    args = cli.parse_args()
    report(args.out.resolve(), args.batch, args.block)
