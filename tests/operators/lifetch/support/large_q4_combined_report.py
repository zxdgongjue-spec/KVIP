# SPDX-License-Identifier: Apache-2.0
"""Compare the unified fixed-Q4 candidate to both arms of the published B24/NPU3 ten-call run."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

from export_large_rank_evidence import observation
from fixed_q4_packed_report import REFERENCE, STAGES
from large_batch_input import donor_rows
from large_batch_placement import field, same_card
from reporting import atomic_json
from packed_hbm import CARDS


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


def checked_block(out, group, batch, number, reference_identity=None, published=None, *, policy="fine_order",
                  results_root=None):
    tail_symbols = {"fine_order": f"v9_parallel_terminal_large_bs{batch}_fine_order",
                    "dynamic": "v9_parallel_terminal_large"}
    folder = (results_root or out) / f"g{group}/bs{batch}/block{number}"
    timing, identity = observation(out, folder, group, batch, "fused")
    if reference_identity is not None and identity != reference_identity:
        raise ValueError(f"Mismatched candidate input, runtime or NUMA/UB placement: {folder}")
    if published is not None and not input_matches(identity, published):
        raise ValueError(f"Different donor rows or input hash from the B24 report: {folder}")
    cell = folder / "fused"
    result = json.loads((cell / "packed_result.json").read_bytes())
    receipt = result["graph_protocol"]
    if (result["measurement_block"] != number or any(receipt.get(k) != v for k, v in PROTOCOL.items())
            or result["private_CQ_checked_queries"] != 40 * batch or result["ordered_Index_checked_rows"] != 10 * batch
            or result["get_workers"] != 32 or result["donor_phase"] != 0
            or result["flow_gate"] is not False or result["tail_policy"] != policy
            or result["window_ranks"] != [1024, 1568, 1792, 2048]):
        raise ValueError(f"Incomplete combined candidate, graph or correctness receipts: {cell}")
    if not any(line.startswith(f"HBM_CHECK physical_NPU={identity[0]['physical_npu']} ") and line.endswith(f" batch={batch}")
               for line in (cell / "hbm.txt").read_text().splitlines()):
        raise ValueError(f"Missing HBM admission for the measured physical NPU at {cell}")
    version = {name: result[name] for name in ("li_build_fingerprint", "tail_build_fingerprint",
                                                "li_binary_sha256", "tail_binary_sha256",
                                                "measured_cold_symbol", "measured_tail_symbol")}
    if (not all(isinstance(v, str) and v for v in version.values())
            or any(len(version[k]) != 64 or any(c not in "0123456789abcdef" for c in version[k])
                   for k in ("li_binary_sha256", "tail_binary_sha256"))
            or version["measured_cold_symbol"] != "v9_li_large_matrix"
            or version["measured_tail_symbol"] != tail_symbols[policy]):
        raise ValueError(f"Unexpected measured kernels or missing fingerprints: {cell}")
    return timing, version, identity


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


def result_site(out):
    site = field(out, "site")
    if site in ("B12", "B16", "B20", "B24"):
        return site
    # The first two B20 controllers recorded their site in the result directory.
    if not site and out.name.startswith(f"large-q4-matrix-B20-NPU{field(out, 'physical_npu')}-"):
        return "B20"
    raise ValueError(f"Missing or invalid measurement site in {out}")


def portable_summary(out, archive):
    data = json.loads(archive.read_bytes())
    rows = {(row["group"], row["batch"]): row for row in data["cells"]}
    if (field(out, "physical_npu") not in CARDS or data["site"] != "B24" or data["physical_npu"] != 3
            or data["archive"] != ARCHIVE or data["native"] != REFERENCE or data["blocks"] != 2
            or data["calls_per_graph"] != 10 or data["protocol"] != "ten_independent_calls_one_device_event"
            or len(data["cells"]) != 20 or rows.keys() != {(g, b) for g in GROUPS for b in BATCHES}):
        raise ValueError(f"Expected the published 20-cell B24 NPU3 comparison and a candidate with a recorded physical card: {archive}")
    for (g, b), row in rows.items():
        sha = row.get("sequence_sha256")
        if (row["donor_rows"] != donor_rows(b) or not isinstance(sha, str) or len(sha) != 64
                or any(c not in "0123456789abcdef" for c in sha)
                or not all(isfinite(row["mean_us"][arm][k]) and row["mean_us"][arm][k] > 0
                           for arm in ("serial", "fused") for k in STAGES)):
            raise ValueError(f"Invalid B24 NPU3 reference for G{g} BS{b}")
    return rows


def input_matches(identity, published):
    key = identity[0]
    return (key["donor_rows"] == published["donor_rows"]
            and key["sequence_sha256"] == published["sequence_sha256"])


def compatible_source(out, source):
    return (field(source, "native") == REFERENCE and same_card(out, source)
            and all(field(out, k) and field(source, k) == field(out, k) for k in ("kvaf", "kvaf_tree")))


def local_control(out, roots, published, arm, candidate_identity=None):
    group, batch = published["group"], published["batch"]
    best = None
    for name in roots:
        root = out.parent / name
        if root.parent != out.parent or not compatible_source(out, root):
            continue
        matched = {}
        expected = candidate_identity
        for n in BLOCKS:
            block = root / f"g{group}/bs{batch}/block{n}"
            try:
                timing, key = observation(root, block, group, batch, arm)
            except (OSError, ValueError, TypeError, KeyError):
                continue
            if input_matches(key, published) and (expected is None or key == expected):
                expected = key
                matched[n] = timing
        # Take both blocks from one run. Multiple matching archives have stable
        # newest-first precedence, independent of their measured times.
        if matched and (best is None or len(matched) > len(best["blocks"])):
            best = dict(root=str(root), blocks=matched, mean_us=averages(matched.values()))
            if len(matched) == 2:
                break
    return best


def savings(reference, candidate):
    return dict(graph_gain_pct=100 * (1 - candidate["graph"] / reference["graph"]),
                saved_us={s: reference[s] - candidate[s] for s in STAGES})


def portable_cell(out, roots, published):
    g, b = published["group"], published["batch"]
    blocks = [checked_block(out, g, b, n, published=published) for n in BLOCKS]
    if blocks[0][1:] != blocks[1][1:]:
        raise ValueError(f"G{g} BS{b}: candidate input, runtime, placement or binary changed across blocks")
    times, kernels, identity = zip(*blocks)
    current = averages(times)
    historical = {arm: dict(mean_us=values, **savings(values, current)) for arm, values in published["mean_us"].items()}
    same_card = {}
    for arm in ("serial", "fused"):
        ref = local_control(out, roots, published, arm, identity[0])
        if ref is not None:
            ref.update(savings(ref["mean_us"], current))
        same_card[arm] = ref
    # A single archived block is reported, with its exact coverage, but cannot
    # verify the original two-block target at this physical card.
    serial, fused = same_card["serial"], same_card["fused"]
    card = identity[0][0]["physical_npu"]
    site = result_site(out)
    return dict(group=g, batch=b, site=site, physical_npu=card, candidate=current, candidate_blocks=times, candidate_kernels=kernels[0],
                input_verification="sequence_sha256",
                sequence_sha256=identity[0][0]["sequence_sha256"], historical_B24_NPU3=historical,
                **{f"same_card_{site}_NPU{card}": same_card},
                same_card_15pct=(current["graph"] <= 0.85 * serial["mean_us"]["graph"]) if serial and len(serial["blocks"]) == 2 else None,
                same_card_20pct=(current["graph"] <= 0.80 * serial["mean_us"]["graph"]) if serial and len(serial["blocks"]) == 2 else None,
                same_card_faster_than_old_fusion=(current["graph"] < fused["mean_us"]["graph"]) if fused and len(fused["blocks"]) == 2 else None)


def print_portable(row):
    tag = f"G{row['group']} BS{row['batch']}"
    print(f"{tag} CHECK TopK_score/KV/ordered_Index/private_CQ=PASS blocks=2 calls_per_graph=10 "
          f"historical_input_check={row['input_verification']}")
    device = f"{row['site']}_NPU{row['physical_npu']}"
    print(f"{tag} {device}_candidate graph/LI/tail_mean_us=" + "/".join(f"{row['candidate'][s]:.2f}" for s in STAGES))
    for site, arms in (("B24_NPU3_historical", row["historical_B24_NPU3"]), (f"{device}_same_card", row[f"same_card_{device}"])):
        for arm, control in arms.items():
            if control is None:
                print(f"{tag} vs_{site}_{arm}=UNAVAILABLE")
                continue
            coverage = f" blocks={len(control['blocks'])}/2 source={control['root']}" if "blocks" in control else ""
            print(f"{tag} vs_{site}_{arm} graph/LI/tail_saved_us=" +
                  "/".join(f"{control['saved_us'][s]:+.2f}" for s in STAGES) +
                  f" graph_gain_pct={control['graph_gain_pct']:+.2f}{coverage}")


def report_portable(args, out, archive):
    rows = portable_summary(out, archive)
    card = int(field(out, "physical_npu"))
    site = result_site(out)
    index = out / f"{site.lower()}_npu{card}_reference_roots.json"
    if args.mode == "preflight" or (args.mode == "placement" and not index.exists()):
        # Standalone diagnostics may request placement before a matrix preflight.
        sources = [d for d in out.parent.iterdir() if d.is_dir() and d != out and compatible_source(out, d)]
        sources.sort(key=lambda d: (d.stat().st_mtime_ns, d.name), reverse=True)
        roots = [d.name for d in sources]
        atomic_json(index, roots)
    else:
        roots = json.loads(index.read_bytes())
    if args.mode == "preflight":
        print(f"REFERENCE_READY historical=B24_NPU3 cases=20 same_card_reference_roots={len(roots)} baseline_runs=0")
        return
    if args.mode == "placement":
        published = rows[args.group, args.batch]
        for arm in ("serial", "fused"):
            local = local_control(out, roots, published, arm)
            if local:
                n = args.block if args.block in local["blocks"] else next(iter(local["blocks"]))
                print(Path(local["root"]) / f"g{args.group}/bs{args.batch}/block{n}/{arm}/thp.json")
                break
        return
    if args.mode == "check-block":
        checked_block(out, args.group, args.batch, args.block, published=rows[args.group,args.batch])
        return
    if args.mode == "cell":
        print_portable(portable_cell(out, roots, rows[args.group, args.batch]))
        return
    cells, versions = [], {}
    for (g, b), record in rows.items():
        cell = portable_cell(out, roots, record)
        if versions.setdefault(b, cell["candidate_kernels"]) != cell["candidate_kernels"]:
            raise ValueError(f"BS{b}: different candidate kernels across traces")
        cells.append(cell)
    counts = {}
    for metric in ("same_card_15pct", "same_card_20pct", "same_card_faster_than_old_fusion"):
        counts[metric] = dict(passed=sum(c[metric] is True for c in cells), verified=sum(c[metric] is not None for c in cells))
    historical_counts = {
        f"historical_B24_NPU3_{percent}pct": sum(
            c["candidate"]["graph"] <= factor * c["historical_B24_NPU3"]["serial"]["mean_us"]["graph"] for c in cells)
        for percent, factor in ((15, .85), (20, .80))
    }
    historical_counts["historical_B24_NPU3_faster_than_old_fusion"] = sum(
        c["candidate"]["graph"] < c["historical_B24_NPU3"]["fused"]["mean_us"]["graph"] for c in cells)
    target = out / "large_q4_combined_summary.json"
    atomic_json(target, dict(site=site, physical_npu=card, historical_reference=str(archive), native=field(out,"native"),
                             candidate_blocks=2, calls_per_graph=10, cells=cells, counts=counts, historical_counts=historical_counts))
    print("HISTORICAL_CROSS_CARD " + " ".join(f"{k}={v}/20" for k,v in historical_counts.items()))
    print("MATRIX_COMPLETE cases=20 " + " ".join(f"{k}={v['passed']}/{v['verified']}_verified" for k,v in counts.items()))
    print(f"RETURN_FILE={target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("preflight", "placement", "check-block", "cell", "summary"):
        p = modes.add_parser(name)
        p.add_argument("out", type=Path)
        p.add_argument("archive", type=Path)
        if name in ("placement", "check-block", "cell"):
            p.add_argument("group", type=int, choices=GROUPS)
            p.add_argument("batch", type=int, choices=BATCHES)
        if name in ("placement", "check-block"):
            p.add_argument("block", type=int, choices=BLOCKS)
    args = parser.parse_args()
    out, archive = args.out.resolve(), args.archive.resolve()
    if archive.is_file():
        return report_portable(args, out, archive)
    if args.mode == "placement":
        raise ValueError("The local archive placement lookup requires the published reference file")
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
