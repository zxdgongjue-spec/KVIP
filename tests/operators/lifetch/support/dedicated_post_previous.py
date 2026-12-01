# SPDX-License-Identifier: Apache-2.0
"""Pair two versions of the BS32 candidate at the same Post width and measured GET workload."""
import argparse
from math import isfinite
import os
from pathlib import Path
from statistics import mean

from dedicated_post_report import (BLOCKS, CLOCKS, DIGEST, PROTOCOL, candidate, compare_work, cuts, display,
                                   events, field, load, placement, require, same_card, sha)

PREVIOUS = "a31ca070cdbbf313f1a98b78e72f0cbf99eb9841"
NATURAL = "759c3889967abe309d160cc8356d147c9f07fddc"
ROW_CQ = "5e597e2c199dc2a017f3a0c1535d558c8ff42a48"
NATURAL_MODE = "dedicated-post-natural"
ROW_MODE = "dedicated-post-row-cq"
PROGRESS_MODE = "dedicated-post-progress"
CREDIT_MODE = "dedicated-post-credit"
PIPELINE_MODE = "dedicated-post-pipeline"
PREDECESSOR = {NATURAL_MODE: ("dedicated-post", PREVIOUS),
               ROW_MODE: (NATURAL_MODE, NATURAL),
               PROGRESS_MODE: (ROW_MODE, ROW_CQ), CREDIT_MODE: (ROW_MODE, ROW_CQ),
               PIPELINE_MODE: (ROW_MODE, ROW_CQ)}
STAGES = ("graph", "LI", "tail")


def matches_roles(record, study):
    return (record.get("row_owned_prefetch", False) is (study in (ROW_MODE, PROGRESS_MODE, CREDIT_MODE, PIPELINE_MODE)) and
            record.get("private_pipeline", False) is (study == PIPELINE_MODE) and
            record.get("private_progress", False) is (study == PROGRESS_MODE) and
            record.get("private_token_cap", 0) == (128 if study == CREDIT_MODE else 0))


def compatible(root, out, revision):
    return (same_card(root, out) and field(root, "native") == revision and
            all(field(out, key) and field(root, key) == field(out, key)
                for key in ("site", "kvaf", "kvaf_tree")))


def roots(out, study):
    label, card = field(out, "site"), field(out, "physical_npu")
    mode, rev = PREDECESSOR[study]
    matches = out.parent.glob(f"large-q4-{mode}-{label}-NPU{card}-{rev}-*")
    return [r for r in sorted(matches, key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
            if compatible(r, out, rev)]


def fixed_payload(record, row, study):
    require(all(record["graph_protocol"].get(k) == v for k, v in PROTOCOL.items()) and
            record["tail_binary_sha256"] == row["version"]["tail_binary_sha256"] and
            DIGEST.fullmatch(record["li_binary_sha256"]) and matches_roles(record, study),
            "Fixed timing protocol, dedicated role or measured tail image differs")
    times = {"graph": events(record), **{k: record["mean_us"][k] for k in ("LI", "tail")}}
    require(all(t is not None and isfinite(t) and t > 0 for t in times.values()), "Invalid fixed candidate timings")
    return times, (row["fixed_work"], record["traffic"], cuts(record["traffic"])), record["li_binary_sha256"]


def find_cell(out, group, block, post, basis=None, *, study=NATURAL_MODE, need_fixed=True):
    from dedicated_natural_report import candidate as natural_candidate

    plan = out / f"g{group}/frozen-plan.npz"
    if need_fixed and not plan.is_file():
        return None
    digest = sha(plan) if need_fixed else None
    prior_study = PREDECESSOR[study][0]
    for root in roots(out, study):
        cell = root / f"p{post}/g{group}/bs32/block{block}/fused"
        if not (cell / "placement_verified").is_file():
            continue
        try:
            if prior_study != "dedicated-post":
                checked = natural_candidate(root, group, block, post, study=prior_study)
                if need_fixed:
                    perf = load(cell / "packed_result.json").get("fixed_performance")
                    if not perf:
                        continue
                    fixed_payload(perf, checked, prior_study)
            else:
                checked = candidate(root, group, block, post)
                if checked["event_graph"] is None:
                    continue
            if ((not need_fixed or checked["digest"] == digest) and
                    (not basis or placement(cell / "thp.json") == placement(basis))):
                return cell
        except (FileNotFoundError, ValueError, KeyError, TypeError, IndexError):
            continue
    return None


def report_fixed_delta(out, group, post, rows, *, study=NATURAL_MODE):
    from dedicated_natural_report import candidate as natural_candidate

    result = {}
    prior_study, revision = PREDECESSOR[study]
    for block in BLOCKS:
        cell = out / f"p{post}/g{group}/bs32/block{block}/fused"
        measured = load(cell / "packed_result.json").get("fixed_performance")
        if measured is None:
            continue
        source = Path(measured["previous_cell"])
        root = source.parents[4]
        require(root.parent == out.parent and compatible(root, out, revision) and
                source == root / f"p{post}/g{group}/bs32/block{block}/fused", f"Incompatible fixed reference {source}")
        if prior_study != "dedicated-post":
            prior = natural_candidate(root, group, block, post, study=prior_study)
            # The top-level measurements in this archive ran ordinary LI. Only the
            # separately recorded controlled graph has the same ordered window and Q lists.
            previous_perf = load(source/"packed_result.json")["fixed_performance"]
            before, work, guarded_image = fixed_payload(previous_perf, prior, prior_study)
        else:
            prior = candidate(root, group, block, post)
            before = {"graph": prior["event_graph"], **{k: prior["times"][k] for k in ("LI", "tail")}}
            work, guarded_image = prior["workload"], prior["li_image"]
        now = rows[block]
        current, fixed, new_guard = fixed_payload(measured, now, study)
        matched = compare_work(work, fixed)
        require(prior["identity"] == now["identity"] and prior["digest"] == now["digest"] and
                matched["all_fields"] == 10, f"Frozen work, placement or four-batch boundaries changed: {cell}")
        require(all(v is not None and isfinite(v) and v > 0 for v in before.values()), f"Invalid reference at {source}")
        same_li = new_guard == guarded_image
        if prior_study != "dedicated-post":
            require(same_li and now["version"]["li_hot_binary_sha256"] == prior["version"]["li_hot_binary_sha256"],
                    f"Prior and current controlled LI images differ: {cell}")
        result[block] = dict(previous_cell=str(source), previous_revision=revision, same_guarded_li_elf=same_li,
                             previous_us=before, candidate_us=current,
                             saved_us={k: before[k] - v for k, v in current.items()})
        if study in (PROGRESS_MODE, CREDIT_MODE, PIPELINE_MODE):
            keys = ("graph", "inter_kernel_gap", "between_calls", "event_edges")
            result[block]["profiled_saved_us"] = {
                k: previous_perf["mean_us"][k] - measured["mean_us"][k] for k in keys
                if k in previous_perf["mean_us"] and k in measured["mean_us"]}
    if result:
        delta = {k: mean(r["saved_us"][k] for r in result.values()) for k in STAGES}
        print(f"G{group} BS32 P{post} previous_fixed_minus_new_fixed_graph/LI/tail_us="
              + display(delta.values(), signed=True)
              + f" matched_blocks={list(result)} same_ordered_work={10*len(result)}/{10*len(result)}"
              + f" guarded_LI_ELF_matches={sum(r['same_guarded_li_elf'] for r in result.values())}/{len(result)}")
        if study in (PROGRESS_MODE, CREDIT_MODE, PIPELINE_MODE):
            for b, r in result.items():
                profiled = r["profiled_saved_us"]
                fields = ("graph", "inter_kernel_gap", "between_calls", "event_edges")
                print(f"G{group} BS32 P{post} block={b} fixed_graph_saved_us="
                      + display([r["saved_us"]["graph"]], signed=True)
                      + " profiled_graph/gap/between_calls/edges_saved_us="
                      + display((profiled.get(k) for k in fields), signed=True))
    else:
        print(f"G{group} BS32 P{post} vs_previous_fixed=UNAVAILABLE no_matched_performance_pair")
    return result


def report_previous_natural(out, group, post, rows, study):
    from dedicated_natural_report import candidate as natural_candidate

    result = {}
    for block, now in rows.items():
        target = out / f"p{post}/g{group}/bs32/block{block}/fused"
        source = find_cell(out, group, block, post, target / "thp.json", study=study, need_fixed=False)
        if source is None:
            continue
        old = natural_candidate(source.parents[4], group, block, post, study=PREDECESSOR[study][0])
        require(old["identity"] == now["identity"] and all(old["version"][key] == now["version"][key]
                for key in ("li_build_fingerprint", "li_binary_sha256", "li_hot_binary_sha256")),
                f"Different inputs, placement, runtime or natural LI at {source}")
        before = {**old["times"], "graph": old["graph"]}
        new = {**now["times"], "graph": now["graph"]}
        matches = compare_work(old["workload"], now["workload"])
        cq = {k: old["cq"][k] - now["cq"][k] if old["cq"][k] is not None and now["cq"][k] is not None
              else None for k in CLOCKS[:2]}
        result[block] = dict(previous_cell=str(source), previous_revision=PREDECESSOR[study][1], saved_us={k: before[k] - new[k] for k in STAGES},
                             work_matches=matches, cq_diagnostic_saved_us=cq,
                             previous_clock_to_timed_ordered_calls=old["clock_exact"],
                             new_clock_to_timed_ordered_calls=now["clock_exact"])
        if study == PIPELINE_MODE:
            from dedicated_pipeline_report import clock_bandwidth
            result[block]["previous_diagnostic_bandwidth"] = clock_bandwidth(old)
        if study in (PROGRESS_MODE, CREDIT_MODE, PIPELINE_MODE) and old["clock_counts"] == now["clock_counts"] == 10:
            # Times are observed within each separate clock replay, including both
            # completions of the same call. No private CQ exists on a zero-GET call.
            for which, sample in (("previous", old), ("new", now)):
                calls = sample["prefetch_clocks"]
                lag = [v for c in calls if (v := c["last_prefetch_minus_last_private_cq_us"]) is not None]
                require(all(isfinite(v) for v in lag), f"Invalid row/private CQ clocks at {source}")
                result[block][which + "_clock_order"] = dict(
                    private_calls=len(lag), prefetch_later=sum(v > 0 for v in lag),
                    mean_prefetch_minus_private_us=mean(lag) if lag else None)
            orders = [result[block][k + "_clock_order"] for k in ("previous", "new")]
            print(f"G{group} BS32 P{post} block={block} diagnostic_only last_prefetch_minus_last_private_old/new_us="
                  + display((r["mean_prefetch_minus_private_us"] for r in orders), signed=True)
                  + " prefetch_later_old/new=" + "/".join(f"{r['prefetch_later']}_of_{r['private_calls']}" for r in orders))
    if result:
        delta = [mean(r["saved_us"][k] for r in result.values()) for k in STAGES]
        exact = sum(r["work_matches"]["all_fields"] for r in result.values())
        print(f"G{group} BS32 P{post} previous_natural_minus_new_natural_graph/LI/tail_us="
              + display(delta, signed=True) + f" matched_blocks={list(result)} ordered_work_matches={exact}/{10*len(result)}"
              + " graph_saved_by_block_us=" + display((r["saved_us"]["graph"] for r in result.values()), signed=True))
        clock_blocks = [b for b, r in result.items() if all(v is not None for v in r["cq_diagnostic_saved_us"].values())]
        clocks = [mean(result[b]["cq_diagnostic_saved_us"][k] for b in clock_blocks) if clock_blocks else None
                  for k in CLOCKS[:2]]
        print(f"G{group} BS32 P{post} previous_minus_new_first/last_private_CQ_diagnostic_us="
              + display(clocks, signed=True) + f" count_matched_blocks={clock_blocks}")
    else:
        print(f"G{group} BS32 P{post} vs_previous_natural=UNAVAILABLE no_matching_same_card_P8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("group", type=int, choices=(2, 7))
    parser.add_argument("block", type=int, choices=BLOCKS)
    parser.add_argument("post", type=int, choices=(4, 8, 16))
    parser.add_argument("basis", nargs="?", default="")
    args = parser.parse_args()
    print(find_cell(args.out, args.group, args.block, args.post, Path(args.basis) if args.basis else None,
                    study=os.environ["PEER_MATRIX_STUDY"]) or "")
