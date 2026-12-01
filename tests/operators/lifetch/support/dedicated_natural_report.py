# SPDX-License-Identifier: Apache-2.0
"""Report natural ten-call timings separately from fixed-GET correctness and CQ diagnostics."""
from functools import lru_cache
from math import isfinite
import re
from statistics import mean

from dedicated_post_report import (BLOCKS, CLOCKS, CORES, DIGEST, REFERENCE_FILE, compare_work,
                                   cuts, display, events, field, load, original, reference,
                                   require, sha)
from dedicated_post_previous import NATURAL_MODE, ROW_MODE, PROGRESS_MODE, CREDIT_MODE, PIPELINE_MODE, matches_roles
from dedicated_credit_report import read_private_credit, credit_report
from dedicated_pipeline_report import pipeline_receipts, pipeline_report, bandwidth_report, read_isolated, isolated_report
from large_matrix_tail_report import read_work
from large_q4_combined_report import checked_block, portable_summary
from reporting import atomic_json
from window_tail_factorial_report import matching_serial


ROUTE_GRAPHS = ("natural", "fixed", "clock")


def read_pair_routes(data, group, cell):
    routes = data.get("pair_finish_order_codes")
    require(isinstance(routes, dict) and set(routes) == set(ROUTE_GRAPHS),
            f"Missing measured two-row route graphs at {cell}")
    for graph in ROUTE_GRAPHS:
        calls = routes[graph]
        require(isinstance(calls, list) and len(calls) == 10,
                f"Incomplete ten-call {graph} two-row routes at {cell}")
        for i, codes in enumerate(calls, 1):
            require(isinstance(codes, list) and len(codes) == 16
                    and all(type(v) is int and v in (1, 2, 3) for v in codes),
                    f"Incomplete {graph} call {i} two-row route markers at {cell}")
            if group == 2:
                require(all(v == 3 for v in codes), f"Unexpected final GET route in G2 {graph} call {i} at {cell}")
    return routes


def summarize_pair_routes(rows):
    # Keep the three independent executions separate. Counts cover actual group
    # completions and the original per-call records retain team order.
    result = {}
    for graph in ROUTE_GRAPHS:
        by_block = {b: r["pair_routes"][graph] for b, r in rows.items()}
        histogram = [sum(codes.count(i) for calls in by_block.values() for codes in calls) for i in (1, 2, 3)]
        result[graph] = dict(first_row_first=histogram[0], second_row_first=histogram[1],
                             both_zero_get=histogram[2], codes_by_block=by_block)
    return result


def candidate(out, group, block, post, *, study=NATURAL_MODE):
    base = out / f"p{post}"
    times, version, identity = checked_block(out, group, 32, block,
        published=portable_summary(out, REFERENCE_FILE)[group, 32], results_root=base)
    cell = base / f"g{group}/bs32/block{block}/fused"
    path = cell / "packed_result.json"
    data = load(path)
    require(data.get("guarded_li") is False and data.get("dedicated_post_cores") == post
            and data.get("measured_scorer") == "current" and data.get("natural_phase_arm") == "off"
            and data.get("natural_phase_step_ticks") == 0 and data.get("prefetch_pool_tokens") == 0
            and data.get("terminal_long_row_batches") == 4 and data.get("terminal_final_shape") == "original"
            and data.get("fixed_get_checked_calls") == data.get("four_batch_boundaries_checked_calls") == 10,
            f"Missing natural workload, dedicated roles, fixed-work audit or batch receipts at {cell}")
    require(matches_roles(data, study) and (study == NATURAL_MODE or post == 8),
            f"Incorrect dedicated private or prefetch role at {cell}")
    digest = data["fixed_plan_sha256"]
    require(DIGEST.fullmatch(digest) and sha(out/f"g{group}/frozen-plan.npz") == digest,
            f"Changed diagnostic plan at {cell}")
    fixed_work = data["fixed_work"]
    require(len(fixed_work) == 10 and all(not row["ambiguous_rows"] and all(
            DIGEST.fullmatch(row[k]) for k in ("windows", "tail", "tail_by_q")) for row in fixed_work),
            f"Incomplete ordered GET evidence in the fixed diagnostic at {cell}")
    version["li_hot_binary_sha256"] = data["li_hot_binary_sha256"]
    require(DIGEST.fullmatch(version["li_hot_binary_sha256"]), f"Missing loaded hot LI digest at {cell}")
    work, traffic = read_work(path)
    require(all(row["tail_by_q"] is not None for row in work),
            f"Missing measured per-Q reservation at {cell}")
    clock_count, clock_exact = data["dedicated_clock_match_calls"], data["dedicated_clock_work_matches"]
    require(0 <= clock_exact <= clock_count <= 10 and len(data["dedicated_first_last"]) == 10,
            f"Incomplete CQ diagnostic at {cell}")
    cq = dict.fromkeys(CLOCKS)
    if clock_count == 10:
        # The archived diagnostic divides the sum over nonempty calls by all ten calls.
        samples = data["dedicated_first_last"]
        for row, call in zip(samples, traffic, strict=True):
            require(all((v is None if call["final"] == 0 else v is not None and isfinite(v) and v >= 0)
                        for v in (row[k] for k in CLOCKS)), f"Invalid CQ stamps at {cell}")
            if call["final"]:
                require(row[CLOCKS[0]] <= row[CLOCKS[1]] and row[CLOCKS[2]] <= row[CLOCKS[3]],
                        f"Last CQ precedes first at {cell}")
        if any(t["final"] for t in traffic):
            cq = {k: sum(row[k] or 0 for row in samples) / 10 for k in CLOCKS}
    event = events(data)
    require(event is not None, f"Missing ten-call event-only timing at {cell}")
    pipeline = pipeline_receipts(data, cell) if study == PIPELINE_MODE else None
    pure = read_isolated(data, block == 1 and any(v["nonempty_Q"] for v in pipeline["fixed"])) if pipeline else None
    return dict(times=times, graph=event, cq=cq, clock_counts=clock_count, clock_exact=clock_exact,
                workload=(work, traffic, cuts(traffic)), version=version, identity=identity,
                digest=digest, fixed_work=fixed_work, prefetch_clocks=data.get("row_prefetch_diagnostics"),
                diagnostic_calls=data["dedicated_first_last"],
                isolated=pure, pipeline_calls=pipeline,
                private_credit=read_private_credit(data, traffic, cell) if study == CREDIT_MODE else None,
                pair_routes=read_pair_routes(data, group, cell) if study == PROGRESS_MODE else None)


@lru_cache(maxsize=48)
def cached_images(root, fingerprint, cold_sha):
    """Locate the hot and cold artifacts next to the exact *recorded* cold shared object."""
    if not re.fullmatch(r"[0-9a-f]{20}/[0-9a-f]{64}", fingerprint):
        return None
    native, cold = fingerprint.split("/")
    card, site = field(root, "physical_npu"), field(root, "site")
    bases = [root / f"sdk-npu{card}"]
    sources = root.parent.parent / "fused-scan-sources"
    bases.extend(sources.glob(f"unified-sdk-*-matrix-{site}-npu{card}"))
    for base in bases:
        folder = base / "build-npu/lifetch" / native
        path = folder / f"four-ranks-{cold[:16]}/libtwo_cold_bridge.so"
        if path.is_file() and sha(path) == cold_sha:
            return folder / "libv9_bridge.so", path
    return None


@lru_cache(maxsize=32)
def elf_digest(path):
    return sha(path) if path.is_file() else None


@lru_cache(maxsize=32)
def payload(path, kernel):
    from bs20_gate_recheck import device_image
    images = device_image(path)
    return tuple((name, h) for name, h in images or () if name.endswith(b"." + kernel.encode()))


def cached_proof(a, b, kernel):
    if a is None or b is None or not a.is_file() or not b.is_file():
        return "UNVERIFIED"
    if elf_digest(a) == elf_digest(b):
        return "CACHED_ELF_MATCH"
    before = payload(a, kernel)
    if before and before == payload(b, kernel):
        return "DEVICE_PAYLOAD_MATCH"
    # This additional check excludes debug metadata but also excludes constants.
    # Keep text-only equality distinct from a verified full payload match.
    from four_rank_tail_image import extract
    for tags in ({0, 1}, {0}, {1}):
        try:
            before_text, after_text = (extract(p, {kernel: tags})[kernel] for p in (a, b))
        except ValueError:
            continue
        return "TEXT_ONLY_MATCH" if before_text == after_text else "DEVICE_TEXT_DIFFERENT"
    return "DEVICE_IMAGE_UNVERIFIED"


def li_proof(out, new, archived_cell):
    old = load(archived_cell / "packed_result.json")
    v = new["version"]
    base = archived_cell.parents[3]
    old_root = base.parent if base.name in ("off", "fine_order") else base
    old_fp, new_fp = old["li_build_fingerprint"], v["li_build_fingerprint"]
    old_paths = cached_images(old_root, old_fp, old["li_binary_sha256"]) or (None, None)
    paths = cached_images(out, new_fp, v["li_binary_sha256"]) or (None, None)
    cold = ("RECORDED_ELF_MATCH" if old["li_binary_sha256"] == v["li_binary_sha256"] else
            cached_proof(old_paths[1], paths[1], "two_cold_kernel"))
    # Older archives only recorded the LI1 build id. Mark evidence from a retained
    # build separately; never turn matching build ids alone into measured hashes.
    hot = "UNVERIFIED"
    if old_paths[0] is not None and elf_digest(old_paths[0]) == v["li_hot_binary_sha256"]:
        hot = "CACHED_ELF_MATCH"
    elif paths[0] is not None and elf_digest(paths[0]) == v["li_hot_binary_sha256"]:
        hot = cached_proof(old_paths[0], paths[0], "v9_kernel")
    return dict(LI1=hot, LI23=cold, LI1_build_id_equal=old_fp.split("/")[0] == new_fp.split("/")[0])


def paired(controls, candidates, key):
    blocks = [n for n in BLOCKS if n in controls and controls[n].get(key) is not None
              and candidates[n].get(key) is not None]
    old = mean(controls[n][key] for n in blocks) if blocks else None
    new = mean(candidates[n][key] for n in blocks) if blocks else None
    return dict(blocks=blocks, original_us=old, candidate_us=new,
                saved_us=old-new if blocks else None,
                by_block_us=[controls[n][key] - candidates[n][key] for n in blocks])


def row_clock_report(tag, rows):
    checked = []
    for block, data in rows.items():
        calls = data["prefetch_clocks"]
        require(calls and len(calls) == 10, f"Missing ten row-owned prefetch clock samples in block {block}")
        for c in calls:
            require(c["drained_rows"] == 32 and len(c["owners"]) == len(set(c["owners"])) == 32 and
                    all(type(i) is int and 8 <= i < 64 for i in c["owners"]) and
                    0 <= c["max_owner_drain_span_us"] <= c["last_prefetch_observed_from_entry_us"] and
                    isfinite(c["last_prefetch_observed_from_entry_us"]),
                    f"Invalid row-owned drain evidence in block {block}")
        if data["clock_counts"] == 10:
            checked.extend(calls)
    keys = ("last_prefetch_observed_from_entry_us", "max_owner_drain_span_us")
    means = {key: mean(c[key] for c in checked) if checked else None for key in keys}
    print(f"{tag} P8 diagnostic_clock_graph last_prefetch_from_entry/max_row_drain_span_mean_us=" +
          display(means.values()) + f" count_matched_calls={len(checked)}/20")
    return dict(means_us=means, count_matched_calls=len(checked),
                samples_by_block={b: d["prefetch_clocks"] for b, d in rows.items()})


def show_cell(row, group, block, post):
    print(f"G{group} BS32 P{post} block={block} natural TopK_score/KV/ordered_Index/private_CQ=PASS "
          f"fixed_GET_separate_audit=10/10 event_graph/profiled_LI/profiled_tail_us=" +
          display((row["graph"], row["times"]["LI"], row["times"]["tail"])))


def report(out, group, *, study=NATURAL_MODE):
    from dedicated_post_previous import report_fixed_delta, report_previous_natural

    paths = {b: original(out, group, b) for b in BLOCKS}
    old = {b: reference(out, cell, group, b) for b, cell in paths.items() if cell}
    controls = {b: dict(r["times"], graph=r["event_graph"]) for b, r in old.items()}
    posts = CORES if study == NATURAL_MODE else (8,)
    cells = {p: {b: candidate(out, group, b, p, study=study) for b in BLOCKS} for p in posts}
    first = cells[posts[0]][1]
    published = portable_summary(out, REFERENCE_FILE)[group, 32]
    serial = matching_serial(out, group, 32, published, first["identity"])
    tag = f"G{group} BS32"
    results = {}
    for post, rows in cells.items():
        require(all(r["identity"] == first["identity"] and r["digest"] == first["digest"]
                    and r["fixed_work"] == first["fixed_work"]
                    and all(r["version"][k] == first["version"][k] for k in
                            ("li_build_fingerprint", "li_binary_sha256", "li_hot_binary_sha256"))
                    for r in rows.values()), "Natural arms used different inputs, LI or fixed diagnostic plan")
        require(rows[1]["version"] == rows[2]["version"], "Natural candidate image changed across blocks")
        require(all(rows[b]["identity"] == o["identity"] for b,o in old.items()),
                "Original and candidate inputs, runtime or NUMA placement differ")
        versions = {b: li_proof(out, rows[b], paths[b]) for b in old}
        metrics = {b: dict(r["times"], graph=r["graph"], **r["cq"]) for b,r in rows.items()}
        match = {}
        for b,r in old.items():
            if r["workload"] is None:
                continue
            match[b] = compare_work(r["workload"], rows[b]["workload"])
            match[b]["row_counts"] = sum(
                all(a[k] == z[k] for k in ("row_window_prefetch","row_query_final"))
                for a,z in zip(r["workload"][1], rows[b]["workload"][1], strict=True))
        diffs = {k: paired(controls, metrics, k) for k in ("graph","LI","tail",*CLOCKS)}
        means = {k: mean(r[k] for r in metrics.values()) for k in ("graph", "LI", "tail")}
        print(f"{tag} P{post} natural event_graph/LI/tail_mean_us=" + display(means.values()) +
              " archive_minus_candidate_us=" + display((diffs[k]["saved_us"] for k in means), signed=True) +
              " graph_saved_by_block_us=" + display(diffs["graph"]["by_block_us"], signed=True))
        for b,ver in versions.items():
            print(f"{tag} P{post} block={b} LI1={ver['LI1']} LI23={ver['LI23']} "
                  f"LI1_build_id_equal={int(ver['LI1_build_id_equal'])}")
        keys = ("windows", "final", "by_q", "batch_ends", "row_counts", "all_fields")
        print(f"{tag} P{post} natural_vs_archive_matching_calls windows/final/by_Q/four_ends/row_counts/all=" +
              "/".join(str(sum(r[k] for r in match.values())) for k in keys) + f" out_of={10*len(match)}")
        traffic = [call for r in rows.values() for call in r["workload"][1]]
        tokens = [mean(sum(row[w] for row in c["row_window_prefetch"]) for c in traffic)
                  for w in range(4)] + [mean(c["final"] for c in traffic)]
        print(f"{tag} P{post} measured_tokens_per_call_W1/W2/W3/W4/final=" + display(tokens) +
              f" clock_to_timed_row_count_matches={sum(r['clock_counts'] for r in rows.values())}/20"
              f" clock_to_timed_ordered_matches={sum(r['clock_exact'] for r in rows.values())}/20")
        for key in CLOCKS[:2]:
            d = diffs[key]
            print(f"{tag} P{post} {key} paired_blocks={d['blocks']} archive/candidate/saved_us=" +
                  display((d["original_us"], d["candidate_us"], d["saved_us"])))
        graph_gain = None
        if serial:
            serial_delta = paired(serial["blocks"], {b:r["times"] for b,r in rows.items()}, "graph")
            graph_gain = 100 * serial_delta["saved_us"] / serial_delta["original_us"]
            print(f"{tag} P{post} vs_same_card_strong_serial profiled_graph_gain_pct={graph_gain:+.2f} "
                  f"paired_blocks={serial_delta['blocks']}")
        else:
            print(f"{tag} P{post} vs_same_card_strong_serial=UNAVAILABLE")
        results[post] = dict(means_us=means, blocks=metrics, matched_vs_archive=match, li_proof=versions,
                             measured_tokens_per_call_W1_W2_W3_W4_final=tokens,
                             paired=diffs, profiled_serial_gain_pct=graph_gain,
                             cq_diagnostic_count_matches={b:r["clock_counts"] for b,r in rows.items()},
                             cq_diagnostic_ordered_matches={b:r["clock_exact"] for b,r in rows.items()})
        results[post]["vs_previous_fixed"] = report_fixed_delta(out, group, post, rows, study=study)
        if study in (PROGRESS_MODE, CREDIT_MODE, PIPELINE_MODE):
            from dedicated_serial_target import report_targets
            results[post]["same_card_targets"] = report_targets(out, group, serial, rows, published)
        if study == CREDIT_MODE:
            results[post]["private_credit_by_owner"] = credit_report(tag, rows)
        if study == PROGRESS_MODE:
            routes = summarize_pair_routes(rows)
            results[post]["pair_finish_order"] = routes
            for graph, r in routes.items():
                print(f"{tag} P{post} {graph} row1_first/row2_first/both_zero_GET="
                      f"{r['first_row_first']}/{r['second_row_first']}/{r['both_zero_get']} teams=320")
        if study in (ROW_MODE, PROGRESS_MODE, CREDIT_MODE, PIPELINE_MODE):
            results[post]["vs_previous_natural"] = report_previous_natural(out, group, post, rows, study)
            results[post]["row_prefetch_clock_graph"] = row_clock_report(tag, rows)
        if study == PIPELINE_MODE:
            results[post]["isolated_private_get"] = isolated_report(tag, rows[1]["isolated"])
            results[post]["private_pipeline_calls"] = pipeline_report(tag, rows)
            results[post]["private_get_bandwidth"] = bandwidth_report(tag, rows, results[post]["vs_previous_natural"])
    path = out / f"g{group}-bs32-{study}.json"
    atomic_json(path, dict(site=field(out,"site"), physical_npu=int(field(out,"physical_npu")), group=group,
                           batch=32, units="us", original_paths={b:str(c) for b,c in paths.items() if c},
                           same_card_serial=serial, fixed_diagnostic_plan_sha256=first["digest"],
                           graph_method="median_of_three_event_only_ten_call_graphs_div10_per_block",
                           cq_origin="earliest nonempty private Post begin; software-observed completion",
                           candidates=results))
    print(f"RETURN_FILE={path}")
