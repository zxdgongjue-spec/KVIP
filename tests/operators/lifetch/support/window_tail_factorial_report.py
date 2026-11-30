# SPDX-License-Identifier: Apache-2.0
"""Natural two-factor comparison. Pool bytes and matched kernel durations across both ten-call graphs."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median

from large_matrix_tail_report import read_work
from large_q4_combined_report import checked_block, compatible_source, field, local_control, portable_summary
from reporting import atomic_json
from window_w2_natural_report import BLOCKS, REFERENCE_FILE, compare_work


ARMS = ("off", "w2", "three", "both")


def check_images(versions, batch):
    prefetch = [versions[a]["li_binary_sha256"] for a in ARMS]
    tail = [versions[a]["tail_binary_sha256"] for a in ARMS]
    if (prefetch[0] != prefetch[2] or prefetch[1] != prefetch[3] or (prefetch[0] == prefetch[1]) != (batch == 20)
            or tail[0] != tail[1] or tail[2] != tail[3] or tail[0] == tail[2]):
        raise ValueError("The measured LI/tail fingerprints disagree with the declared factorial treatments")


def rate(payload, duration):
    return payload / (1000 * duration) if payload else None


def project_final_get(row, diag, comparable_bytes, reference):
    """Optimistic graph budget if every saved microsecond on private GET reaches graph exit."""
    payload = row["prefetch_final_bytes_per_call"][1]
    if not payload:
        saving = 0.
    else:
        final = diag["final"]
        span = final["post_to_cq_mean_us"]
        if (not comparable_bytes or diag["same_timed_row_counts_of_10"] != 10
                or final["covered_tokens"] != final["total_tokens"] or span is None
                or not 0 < span <= row["tail"]):
            return None
        saving = max(0., span - payload / 25000.)
    graph = row["profiled_graph"] - saving
    return dict(graph_us=graph, maximum_exposed_saving_us=saving, gain_pct=100 * (1 - graph / reference))


def report(out, group, batch):
    pub = portable_summary(out, REFERENCE_FILE)[group, batch]
    common = None
    blocks = []
    kernels = {}
    diagnostics = {}
    for block in BLOCKS:
        observed, versions, work = {}, {}, {}
        for arm in ARMS:
            path = out / arm / f"g{group}/bs{batch}/block{block}/fused/packed_result.json"
            times, versions[arm], common = checked_block(out, group, batch, block, common, pub, results_root=out/arm)
            data = json.loads(path.read_bytes())
            if "flow_bandwidth_diagnostic" in data:
                if block != 1 or arm not in ("off", "both"):
                    raise ValueError(f"Unexpected diagnostic arm at {path}")
                diagnostics[arm] = data["flow_bandwidth_diagnostic"]
            events = data["unprofiled_graph_us"]
            enabled = arm in ("w2", "both") and batch != 20
            if (data["natural_phase_arm"] != arm or (data["natural_phase_step_ticks"] > 0) != enabled
                    or data["terminal_long_row_batches"] != (3 if arm in ("three", "both") else 4)
                    or len(events) != 3 or any(not isfinite(t) or t <= 0 for t in events)):
                raise ValueError(f"Missing unprofiled event samples or incorrect W2 treatment at {path}")
            work[arm] = read_work(path)
            token_bytes = common[0]["token_bytes"]
            traffic = work[arm][1]
            for call in traffic:
                if (sum(sum(row) for row in call["row_window_prefetch"]) != call["prefetch"]
                        or sum(sum(row) for row in call["row_query_final"]) != call["final"]
                        or call["final_cqes"] < 0 or bool(call["final_cqes"]) != bool(call["final"])):
                    raise ValueError(f"Payload or private CQ accounting mismatch at {path}")
            observed[arm] = dict(profiled_graph=times["graph"], LI=times["LI"], tail=times["tail"],
                                 graph=median(events) / 10, unprofiled_graphs_per_call=[t / 10 for t in events],
                                 prefetch_bytes=token_bytes * sum(c["prefetch"] for c in traffic),
                                 final_bytes=token_bytes * sum(c["final"] for c in traffic),
                                 final_CQEs=sum(c["final_cqes"] for c in traffic),
                                 event_edges=data["mean_us"]["event_edges"])
        check_images(versions, batch)
        if kernels and versions != kernels:
            raise ValueError("Measured binaries changed between blocks")
        kernels = versions
        blocks.append(dict(arms=observed, ordered_work_matches_vs_off={
            arm: compare_work(work["off"], work[arm]) for arm in ARMS[1:]}))

    tag = f"G{group} BS{batch}"
    results = {}
    for arm in ARMS:
        obs = [b["arms"][arm] for b in blocks]
        row = {key: mean(r[key] for r in obs) for key in ("graph", "profiled_graph", "LI", "tail", "event_edges")}
        row["prefetch_GBps"] = rate(sum(r["prefetch_bytes"] for r in obs), 10 * sum(r["LI"] for r in obs))
        row["final_GBps"] = rate(sum(r["final_bytes"] for r in obs), 10 * sum(r["tail"] for r in obs))
        row["final_CQEs_per_call"] = sum(r["final_CQEs"] for r in obs) / 20
        row["prefetch_final_bytes_per_call"] = [sum(r[k] for r in obs)/20 for k in ("prefetch_bytes","final_bytes")]
        rates = "/".join(f"{row[k]:.2f}" if row[k] is not None else "N/A" for k in ("prefetch_GBps","final_GBps"))
        sizes = "/".join(f"{v:.1f}" for v in row["prefetch_final_bytes_per_call"])
        print(f"{tag} {arm} CHECK=PASS profiled_calls=20/20 unprofiled_graphs=6x10 "
              f"event_graph_us={row['graph']:.2f} profiled_graph/LI/tail/edge_us="
              + "/".join(f"{row[k]:.2f}" for k in ("profiled_graph","LI","tail","event_edges"))
              + f" prefetch/final_payload_B_per_call={sizes} prefetch/final_stage_GBps={rates} "
              f"private_final_CQEs_per_call={row['final_CQEs_per_call']:.1f}")
        if arm != "off":
            savings = [b["arms"]["off"]["graph"] - b["arms"][arm]["graph"] for b in blocks]
            matches = {k: sum(b["ordered_work_matches_vs_off"][arm][k] for b in blocks)
                       for k in ("windows","tail","tail_by_q","row_counts")}
            print(f"{tag} {arm} vs_off event_graph_saved_by_block_us="
                  + "/".join(f"{v:+.2f}" for v in savings)
                  + f" LI_saved_us={results['off']['LI']-row['LI']:+.2f} tail_saved_us={results['off']['tail']-row['tail']:+.2f} "
                  + "equal_natural_calls_W/tail/Q/counts_of_20=" + "/".join(str(v) for v in matches.values()))
        results[arm] = row
        if arm in diagnostics:
            diag = diagnostics[arm]
            def display(value):
                return "N/A" if value is None else f"{value:.2f}"
            print(f"{tag} {arm} separate_clock same_timed_row_counts={diag['same_timed_row_counts_of_10']}/10")
            for key in ("prefetch", "final"):
                span = diag[key]
                print(f"{tag} {arm} {key} payload_GBps={display(span['payload_GBps'])} "
                      f"first_Post_to_last_observed_CQ_mean_us={display(span['post_to_cq_mean_us'])} "
                      f"covered_tokens={span['covered_tokens']}/{span['total_tokens']}")
            for key in ("index_span_us","earliest_private_CQ_minus_index_end_us","latest_private_CQ_minus_index_end_us"):
                values = diag[key]
                print(f"{tag} {arm} last_team {key}={display(values['mean'])} calls={values['calls']}/10")
    roots = sorted((p for p in out.parent.iterdir() if p.is_dir() and compatible_source(out, p)),
                   key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    serial = local_control(out, [p.name for p in roots], pub, "serial", common)
    if serial and set(serial["blocks"]) == {1, 2}:
        ref = serial["mean_us"]["graph"]
        for arm in ARMS:
            gain = 100 * (1 - results[arm]["profiled_graph"]/ref)
            print(f"{tag} {arm} vs_same_card_archived_serial profile_to_profile_graph_gain_pct={gain:+.2f}")
    else:
        serial = None
        print(f"{tag} vs_same_card_serial=UNAVAILABLE no_new_baseline_runs")
    reference_name = "same_card_serial" if serial else "historical_B24_NPU3_serial"
    reference = serial["mean_us"]["graph"] if serial else pub["mean_us"]["serial"]["graph"]
    for arm, diag in diagnostics.items():
        sample = diag["final"]
        comparable_bytes = all(b["arms"][arm]["final_bytes"] == sample["total_tokens"] * diag["token_bytes"]
                               for b in blocks)
        budget = project_final_get(results[arm], diag, comparable_bytes, reference)
        results[arm]["projected_final_25GBps"] = dict(reference=reference_name, budget=budget)
        if budget is None:
            print(f"{tag} {arm} projected_final_25GBps=UNAVAILABLE unmatched_or_uncovered_clock")
        else:
            print(f"{tag} {arm} projected_final_25GBps full_span_saving_exposed "
                  f"graph_us={budget['graph_us']:.2f} vs_{reference_name}_gain_pct={budget['gain_pct']:+.2f}")
    target = out / f"g{group}-bs{batch}-flow-factorial.json"
    atomic_json(target, dict(site=field(out,"site"), card=int(field(out,"physical_npu")),
                             group=group, batch=batch, mode="natural", versions=kernels, blocks=blocks,
                             aggregate=results, clock_diagnostics=diagnostics, same_card_archived_serial=serial))
    print(f"RETURN_FILE={target} bytes={target.stat().st_size}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("group", type=int)
    cli.add_argument("batch", type=int)
    args = cli.parse_args()
    report(args.out.resolve(), args.group, args.batch)
