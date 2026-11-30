# SPDX-License-Identifier: Apache-2.0
"""Compare the unified fixed-Q4 candidate to both arms of the published B24/NPU3 ten-call run."""
import argparse
import json
from math import isclose
from pathlib import Path
from statistics import mean

from export_large_rank_evidence import observation
from fixed_q4_packed_report import REFERENCE, STAGES
from large_batch_input import donor_rows
from large_batch_placement import field, same_card
from reporting import atomic_json


GROUPS = (10, 4, 17, 7, 2)
BATCHES = (20, 24, 28, 32)
BLOCKS = (1, 2)
ARCHIVE = "fixed-q4-packed.IWXS7N"
SINGLE_INPUT = "fixed-q4.ygIfRl"
PROTOCOL = dict(calls_per_graph=10, independent_states=10, captured_graphs=1, warmup_graph_submissions=4,
                official_graph_submissions=1, device_event_pairs=1, profiled_official_submission=True,
                separate_profiler_submissions=0, profiled_calls=10)


def load_summary(out, archive):
    if (archive.name != ARCHIVE or Path(field(archive, "packed_source")).name != SINGLE_INPUT
            or not same_card(archive, out) or field(archive, "physical_npu") != "3"
            or field(archive, "native") != REFERENCE
            or any(not field(out, k) or field(out, k) != field(archive, k) for k in ("kvaf", "kvaf_tree"))):
        raise ValueError(f"Expected the published B24 NPU3 archive with matching host, card and KVAF: {archive}")
    summary = json.loads((archive / "packed_summary.json").read_bytes())
    rows = {(r["group"], r["batch"]): r for r in summary["cells"]}
    published = {(g, b) for g in GROUPS for b in (1, 2, 4, 8, 16, *BATCHES)}
    if (summary["protocol"] != "ten_independent_calls_one_device_event" or summary["blocks"] != 2
            or len(summary["cells"]) != len(published) or rows.keys() != published):
        raise ValueError("Incomplete published ten-call baseline")
    return rows


def averages(runs):
    return {stage: mean(r[stage] for r in runs) for stage in STAGES}


def archived_blocks(archive, group, batch, published):
    arms = {"serial": [], "fused": []}
    expected = None
    for block in BLOCKS:
        path = archive / f"g{group}/bs{batch}/block{block}"
        for arm in arms:
            timing, identity = observation(archive, path, group, batch, arm)
            if identity[0]["donor_rows"] != donor_rows(batch) or (expected and identity != expected):
                raise ValueError(f"Baseline input, runtime or placement mismatch: {path}/{arm}")
            expected = identity
            arms[arm].append(timing)
    for arm, runs in arms.items():
        current = averages(runs)
        if any(not isclose(current[s], published["mean_us"][arm][s], rel_tol=1e-9) for s in STAGES):
            raise ValueError(f"G{group} BS{batch} {arm}: raw blocks disagree with the published summary")
    return arms, expected


def checked_block(out, group, batch, number, reference_identity):
    folder = out / f"g{group}/bs{batch}/block{number}"
    timing, identity = observation(out, folder, group, batch, "fused")
    if identity != reference_identity:
        raise ValueError(f"Mismatched candidate input, runtime or NUMA/UB placement: {folder}")
    cell = folder / "fused"
    result = json.loads((cell / "packed_result.json").read_bytes())
    receipt = result["graph_protocol"]
    if (result["measurement_block"] != number or any(receipt.get(k) != v for k, v in PROTOCOL.items())
            or result["private_CQ_checked_queries"] != 40 * batch or result["ordered_Index_checked_rows"] != 10 * batch
            or result["get_workers"] != 32 or result["donor_phase"] != 0
            or result["flow_gate"] is not False or result["tail_policy"] != "fine_order"
            or result["window_ranks"] != [1024, 1568, 1792, 2048]):
        raise ValueError(f"Incomplete combined candidate, graph or correctness receipts: {cell}")
    if not any(line.startswith("HBM_CHECK physical_NPU=3 ") and line.endswith(f" batch={batch}")
               for line in (cell / "hbm.txt").read_text().splitlines()):
        raise ValueError(f"Missing current physical NPU3 admission receipt: {cell}")
    version = {name: result[name] for name in ("li_build_fingerprint", "tail_build_fingerprint",
                                                "li_binary_sha256", "tail_binary_sha256",
                                                "measured_cold_symbol", "measured_tail_symbol")}
    if (not all(isinstance(v, str) and v for v in version.values())
            or any(len(version[k]) != 64 or any(c not in "0123456789abcdef" for c in version[k])
                   for k in ("li_binary_sha256", "tail_binary_sha256"))
            or version["measured_cold_symbol"] != "v9_li_large_matrix"
            or version["measured_tail_symbol"] != f"v9_parallel_terminal_large_bs{batch}_fine_order"):
        raise ValueError(f"Unexpected measured kernels or missing fingerprints: {cell}")
    return timing, version


def compare(out, group, batch, arms, identity):
    candidate = [checked_block(out, group, batch, b, identity) for b in BLOCKS]
    if candidate[0][1] != candidate[1][1]:
        raise ValueError(f"G{group} BS{batch}: candidate code changed across blocks")
    by_block = dict(archived_serial=arms["serial"], archived_fusion=arms["fused"], candidate=[r[0] for r in candidate])
    times = {arm: averages(runs) for arm, runs in by_block.items()}
    new = times["candidate"]["graph"]
    comparisons = {}
    for arm in ("archived_serial", "archived_fusion"):
        ref = times[arm]["graph"]
        comparisons[arm] = dict(graph_gain_pct=100 * (1 - new / ref),
                                saved_us={s: times[arm][s] - times["candidate"][s] for s in STAGES})
    serial = times["archived_serial"]["graph"]
    return dict(group=group, batch=batch, mean_us=times, blocks=by_block, kernels=candidate[0][1],
                comparisons=comparisons, reaches_15pct=new <= .85 * serial, reaches_20pct=new <= .80 * serial,
                faster_than_archived_fusion=new < times["archived_fusion"]["graph"],
                meets_both_targets=(new <= .85 * serial and new < times["archived_fusion"]["graph"]),
                both_blocks_below_archived_fusion=min(r["graph"] for r in arms["fused"]) > max(
                    r["graph"] for r in by_block["candidate"]),
                gap_to_15_us=new - .85 * serial, gap_to_20_us=new - .80 * serial)


def print_cell(row):
    tag = f"G{row['group']} BS{row['batch']}"
    print(f"{tag} CHECK TopK_score/KV/ordered_Index/private_CQ=PASS candidate_blocks=2 calls_per_block=10")
    for arm, values in row["mean_us"].items():
        print(f"{tag} {arm} graph/LI/tail_mean_us=" + "/".join(f"{values[s]:.2f}" for s in STAGES))
    for ref, delta in row["comparisons"].items():
        print(f"{tag} vs_{ref} graph/LI/tail_saved_us=" + "/".join(f"{delta['saved_us'][s]:+.2f}" for s in STAGES)
              + f" graph_gain_pct={delta['graph_gain_pct']:+.2f}")
    print(f"{tag} gap_to_15/20_us={row['gap_to_15_us']:+.2f}/{row['gap_to_20_us']:+.2f}"
          f" candidate_graph_blocks_us=" + "/".join(f"{r['graph']:.2f}" for r in row["blocks"]["candidate"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("preflight", "check-block", "cell", "summary"):
        p = modes.add_parser(name)
        p.add_argument("out", type=Path)
        p.add_argument("archive", type=Path)
        if name in ("check-block", "cell"):
            p.add_argument("group", type=int, choices=GROUPS)
            p.add_argument("batch", type=int, choices=BATCHES)
        if name == "check-block":
            p.add_argument("block", type=int, choices=BLOCKS)
    args = parser.parse_args()
    out, archive = args.out.resolve(), args.archive.resolve()
    published = load_summary(out, archive)
    groups, batches = ([args.group], [args.batch]) if hasattr(args, "group") else (GROUPS, BATCHES)
    cells, versions = [], {}
    for g in groups:
        for b in batches:
            baseline, key = archived_blocks(archive, g, b, published[g, b])
            if args.mode == "check-block":
                checked_block(out, g, b, args.block, key)
            elif args.mode != "preflight":
                row = compare(out, g, b, baseline, key)
                if versions.setdefault(b, row["kernels"]) != row["kernels"]:
                    raise ValueError(f"BS{b}: different candidate kernels across traces")
                cells.append(row)
                if args.mode == "cell":
                    print_cell(row)
    if args.mode == "preflight":
        print(f"BASELINES_VERIFIED archive={archive} BS=20,24,28,32 cases=20 blocks_per_arm=2 calls_per_block=10")
    elif args.mode == "summary":
        met = {k: sum(r[k] for r in cells) for k in ("reaches_15pct", "reaches_20pct", "faster_than_archived_fusion",
                                                        "both_blocks_below_archived_fusion", "meets_both_targets")}
        target = out / "large_q4_combined_summary.json"
        atomic_json(target, dict(archive=str(archive), physical_npu=3, native=field(out, "native"),
                                 calls_per_block=10, blocks_per_arm=2, cells=cells, counts=met))
        print("MATRIX_COMPLETE " + " ".join(f"{k}={v}/{len(cells)}" for k, v in met.items()))
        print(f"RETURN_FILE={target}")


if __name__ == "__main__":
    main()
