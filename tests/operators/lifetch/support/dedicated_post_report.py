# SPDX-License-Identifier: Apache-2.0
"""Same-card archived controls and frozen-work evidence for BS32 dedicated Post/CQ."""
import argparse
import hashlib
import json
import shutil
from tempfile import NamedTemporaryFile
from math import isfinite
from pathlib import Path
from statistics import mean, median
from zipfile import BadZipFile

from export_large_rank_evidence import observation
from four_rank_tail_clocks import expected_final_prefixes
from large_batch_placement import field, placement, same_card
from large_matrix_tail_report import DIGEST, read_work
from large_q4_combined_report import PROTOCOL, checked_block, input_matches, portable_summary
from reporting import atomic_json
from window_w2_natural_report import REFERENCE_FILE

CORES = (16, 8, 4)
BLOCKS = (1, 2)
GROUPS = (7, 2)
CLOCKS = ("first_post_to_first_cq_us", "first_post_to_last_cq_us",
          "tail_entry_to_first_cq_us", "tail_entry_to_last_cq_us")
METRICS = ("graph", "LI", "tail", *CLOCKS)
INITIAL_SEED_REVISION = "72e4b1fe4f5a3137df1af6c8bd87df73ba24a49d"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cuts(traffic):
    cuts_by_call = []
    for call in traffic:
        rows = call["row_query_final"]
        windows = call["row_window_prefetch"]
        require(all(len(a) == 32 and all(len(row) == 4 and all(type(x) is int and x >= 0 for x in row)
                                         for row in a) for a in (rows, windows)), "Invalid BS32 work records")
        require(sum(map(sum, windows)) == call["prefetch"] and sum(map(sum, rows)) == call["final"],
                "Measured payload count differs from row/Q lists")
        prefixes = [[expected_final_prefixes(n, sum(row), 4, "original") for n in row] for row in rows]
        require(sum(len(q) for row in prefixes for q in row) == call["final_cqes"],
                "Private completions disagree with the original four-batch boundaries")
        if "row_query_final_cqes" in call:
            require([[len(q) for q in row] for row in prefixes] == call["row_query_final_cqes"],
                    "Private completion counts disagree on a particular row or Q")
        cuts_by_call.append(prefixes)
    return cuts_by_call


def compare_work(old, new):
    before, a, old_cuts = old
    after, b, new_cuts = new
    require(len(before) == len(a) == len(old_cuts) == len(after) == len(b) == len(new_cuts) == 10,
            "Comparisons require ten call ordinals")
    equal = dict(windows=0, final=0, by_q=0, batch_ends=0, all_fields=0)
    for x, y, t, u, old_end, new_end in zip(before, after, a, b, old_cuts, new_cuts, strict=True):
        match = dict(windows=x["windows"] == y["windows"] and t["row_window_prefetch"] == u["row_window_prefetch"],
                     final=x["tail"] == y["tail"],
                     by_q=x["tail_by_q"] is not None and x["tail_by_q"] == y["tail_by_q"],
                     batch_ends=old_end == new_end)
        for key, passed in match.items():
            equal[key] += int(passed)
        equal["all_fields"] += int(all(match.values()))
    return equal


def events(data):
    values = data.get("unprofiled_graph_us")
    if values is None:
        return None
    require(len(values) == 3 and all(isfinite(x) and x > 0 for x in values), "Bad unprofiled ten-call graph events")
    return median(values) / 10


def old_clocks(data):
    # These diagnostics use the earliest private Post BEGIN, then the first/last
    # software-observed successful private CQ across all nonempty Qs of the call.
    result = dict.fromkeys(CLOCKS)
    diag = data.get("flow_bandwidth_diagnostic")
    if not diag or diag.get("same_timed_row_counts_of_10") != 10:
        return result
    stat = diag["final"]
    if stat["total_tokens"] > 0 and stat["covered_tokens"] == stat["total_tokens"]:
        first, last = stat["first_post_to_first_seen_mean_us"], stat["post_to_cq_mean_us"]
        require(isfinite(first) and isfinite(last) and 0 <= first <= last, "Invalid archived first/last CQ")
        result.update(first_post_to_first_cq_us=first, first_post_to_last_cq_us=last)
    return result


def reference(out, cell, group, block):
    base = cell.parents[3]
    decorated = base.name in ("off", "fine_order")
    root = base.parent if decorated else base
    require((decorated or base.name.startswith("large-q4-matrix-")) and root.parent == out.parent and root != out
            and field(root, "site") == field(out, "site") and same_card(root, out)
            and all(field(out, k) and field(root, k) == field(out, k) for k in ("kvaf", "kvaf_tree")),
            f"Different site, card or SDK at {root}")
    pub = portable_summary(out, REFERENCE_FILE)[group, 32]
    times, _, identity = checked_block(root, group, 32, block, published=pub, results_root=base)
    path = cell / "packed_result.json"
    data = load(path)
    require(cell == base / f"g{group}/bs32/block{block}/fused" and
            data.get("natural_phase_arm", "off") == "off" and data.get("prefetch_pool_tokens", 0) == 0
            and data.get("natural_phase_step_ticks", 0) == 0 and data.get("terminal_long_row_batches", 4) == 4
            and data.get("terminal_final_shape", "original") == "original", f"Not the ordinary four-window arm at {cell}")
    workload = None
    if "committed_work" in data:
        work, traffic = read_work(path)
        workload = (work, traffic, cuts(traffic))
    return dict(times=dict(**times, **old_clocks(data)), event_graph=events(data), identity=identity,
                workload=workload, li_image=data["li_binary_sha256"])


def select(out):
    dest = out / "dedicated-originals.json"
    if dest.is_file():
        choices = load(dest)
    else:
        choices = {}
        for group in GROUPS:
            best, rank = {}, ()
            roots = set(out.parent.glob("large-q4-*/off")) | set(out.parent.glob("large-q4-*/fine_order"))
            roots.update(out.parent.glob("large-q4-matrix-*"))
            for base in sorted(roots):
                cells = {}
                event_count, clock_count, ledger_count = 0, 0, 0
                common = None
                for block in BLOCKS:
                    cell = base / f"g{group}/bs32/block{block}/fused"
                    if not (cell / "placement_verified").is_file():
                        continue
                    try:
                        row = reference(out, cell, group, block)
                    except (KeyError, ValueError, OSError, TypeError, IndexError):
                        continue
                    if common is not None and row["identity"] != common:
                        continue
                    common = row["identity"]
                    path = cell / "packed_result.json"
                    cells[str(block)] = {"cell": str(cell), "sha256": sha(path)}
                    event_count += int(row["event_graph"] is not None)
                    clock_count += int(row["times"][CLOCKS[0]] is not None)
                    ledger_count += int(row["workload"] is not None)
                if cells:
                    # No latency-based source selection. Prefer complete, event-measured controls with clocks.
                    pref = (len(cells), ledger_count, event_count, clock_count, base.stat().st_mtime_ns, str(base))
                    if pref > rank:
                        best, rank = cells, pref
            choices[str(group)] = best
        atomic_json(dest, choices)
    for group in GROUPS:
        for block in BLOCKS:
            cell = original(out, group, block)
            print(f"REFERENCE G{group} BS32 block={block} original={cell or 'UNAVAILABLE_no_same_card_archive'}")


def original(out, group, block):
    entry = load(out / "dedicated-originals.json")[str(group)].get(str(block))
    if entry is None:
        return None
    cell = Path(entry["cell"])
    require(sha(cell / "packed_result.json") == entry["sha256"], f"Original changed after selection: {cell}")
    return cell


def candidate(out, group, block, post):
    pair = out / f"p{post}/g{group}/bs32/block{block}"
    cell = pair / "fused"
    times, identity = observation(out, pair, group, 32, "fused")
    published = portable_summary(out, REFERENCE_FILE)[group, 32]
    require(input_matches(identity, published), f"Candidate donor rows/hash differ: {cell}")
    data = load(cell / "packed_result.json")
    require(data.get("dedicated_post_cores") == post and data.get("four_batch_boundaries_checked_calls") == 10
            and data.get("private_CQ_checked_queries") == 1280 and data.get("ordered_Index_checked_rows") == 320
            and data.get("measurement_block") == block and data.get("guarded_li") is True
            and all(data["graph_protocol"].get(k) == v for k, v in PROTOCOL.items()),
            f"Missing dedicated roles, real four-batch receipt, correctness or ten-call timing at {cell}")
    plan = out / f"g{group}/frozen-plan.npz"
    digest = data["fixed_plan_sha256"]
    require(DIGEST.fullmatch(digest) and sha(plan) == digest, f"Measured plan differs from shared plan at {cell}")
    work, traffic = read_work(cell / "packed_result.json")
    require(all(row["tail_by_q"] is not None for row in work), "Missing directly resolved private Q GET list")
    boundary = cuts(traffic)
    clocks = data["dedicated_first_last"]
    require(len(clocks) == 10, f"Missing ten-call private-CQ records at {cell}")
    for row, call in zip(clocks, traffic, strict=True):
        for key in CLOCKS:
            require((row[key] is None if call["final"] == 0 else
                     row[key] is not None and isfinite(row[key]) and row[key] >= 0),
                    f"Missing private CQ or spurious CQ on an empty call at {cell}")
        if call["final"]:
            require(all(row[a] <= row[b] for a, b in ((CLOCKS[0], CLOCKS[1]), (CLOCKS[2], CLOCKS[3]))),
                    "Last private CQ precedes the first")
    means = {key: mean(row[key] for row in clocks if row[key] is not None)
             if any(row[key] is not None for row in clocks) else None for key in CLOCKS}
    return dict(times=dict(**times, **means), event_graph=events(data), identity=identity, digest=digest,
                workload=(work, traffic, boundary), li_image=data["li_binary_sha256"])


def recover_untimed_plan(out, group, dest):
    """Recover only the completed seed of the original dedicated-Post experiment."""
    from dedicated_post_worker import load_plan

    boot, card = field(out, "boot_id"), field(out, "physical_npu")
    if not boot or not card:
        return False
    published = portable_summary(out, REFERENCE_FILE)[group, 32]
    prefix = (f"INPUT G{group} BS32 sha256={published['sequence_sha256']} "
              f"donor_rows={published['donor_rows']} pages=")
    for root in sorted(out.parent.glob(f"large-q4-dedicated-post-*-NPU{card}-{INITIAL_SEED_REVISION}-{boot}")):
        if (root == out or field(root, "native") != INITIAL_SEED_REVISION or not same_card(root, out)
                or any(not field(out, k) or field(out, k) != field(root, k)
                       for k in ("boot_id", "kvaf", "kvaf_tree"))):
            continue
        source = root / f"g{group}/frozen-plan.npz"
        log = root / f"p16/g{group}/bs32/block1/fused/worker.log"
        if not source.is_file() or not log.is_file():
            continue
        marker = f"FROZEN_PLAN_SOURCE=untimed_candidate calls=10 file={source}"
        lines = log.read_text(errors="replace").splitlines()
        inputs = [i for i, line in enumerate(lines) if line.startswith("INPUT ") and " donor_rows=" in line]
        if len(inputs) != 1 or not lines[inputs[0]].startswith(prefix) or marker not in lines[inputs[0]+1:]:
            continue
        # The old seed was published with os.replace after validating every call. Read
        # the complete copied NPZ (including ZIP CRCs) before exposing it to a retry.
        dest.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=dest.parent, suffix=".npz", delete=False) as temp:
            pending = Path(temp.name)
        try:
            shutil.copyfile(source, pending)
            load_plan(pending)
            digest = sha(pending)
            require(digest == sha(source), f"Archived plan changed during copy: {source}")
            pending.replace(dest)
        except (BadZipFile, ValueError, KeyError, EOFError, OSError) as error:
            print(f"PLAN G{group} rejected_untimed_source={source} reason={error}")
            continue
        finally:
            pending.unlink(missing_ok=True)
        print(f"PLAN G{group} source=archived_untimed_candidate calls=10 sha256={digest} path={source}")
        return True
    return False


def reuse_plan(out, group, *, study="dedicated-post"):
    """Ten independent calls require ten raw journals with reservation offsets. A hash or one diagnostic call cannot bind them."""
    dest = out / f"g{group}/frozen-plan.npz"
    if dest.is_file():
        print(f"PLAN G{group} source=current_run path={dest}")
        return
    pattern = f"large-q4-dedicated-post-{field(out,'site')}-NPU{field(out,'physical_npu')}-*"
    sources = [(r, candidate) for r in sorted(out.parent.glob(pattern), key=lambda r: r.stat().st_mtime_ns, reverse=True)]
    if study in ("dedicated-post-row-cq", "dedicated-post-progress", "dedicated-post-credit", "dedicated-post-pipeline"):
        from functools import partial
        from dedicated_natural_report import candidate as natural_candidate
        from dedicated_post_previous import PREDECESSOR, roots
        # The pinned parent has first choice; older plans can seed a candidate
        # when this card has only older jobs. Timings always require the exact parent.
        before = []
        mode = study
        while PREDECESSOR[mode][0] != "dedicated-post":
            previous = PREDECESSOR[mode][0]
            before.extend((r, partial(natural_candidate, study=previous)) for r in roots(out, mode))
            mode = previous
        sources = before + sources
    for root, reader in sources:
        if (root == out or not same_card(root,out) or not (root/f"g{group}/frozen-plan.npz").is_file()
                or any(field(root,k) != field(out,k) for k in ("site", "kvaf", "kvaf_tree"))):
            continue
        for block in BLOCKS:
            for post in CORES:
                cell = root/f"p{post}/g{group}/bs32/block{block}/fused"
                if not (cell/"placement_verified").is_file():
                    continue
                try:
                    record = reader(root, group, block, post)
                except (ValueError, KeyError, OSError, TypeError, IndexError):
                    continue
                source = root/f"g{group}/frozen-plan.npz"
                dest.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=dest.parent, suffix=".npz", delete=False) as f:
                    pending = Path(f.name)
                try:
                    shutil.copyfile(source,pending)
                    require(sha(pending) == record["digest"], f"Changed archived ten-call plan {source}")
                    pending.replace(dest)
                finally:
                    pending.unlink(missing_ok=True)
                print(f"PLAN G{group} source=archived_ten_call_candidate path={source}")
                return
    if not recover_untimed_plan(out, group, dest):
        print(f"PLAN G{group} source=prepare_once_on_candidate reason=no_compatible_raw_ten_call_plan")


def display(values, *, signed=False):
    return "/".join("NA" if x is None else (f"{x:+.2f}" if signed else f"{x:.2f}") for x in values)


def block_savings(references, measured):
    """Average only common blocks with a measurement at both ends."""
    result = {}
    for key in METRICS:
        values = [ref[key] - measured[n][key] for n, ref in references.items()
                  if ref[key] is not None and measured[n][key] is not None]
        result[key] = mean(values) if values else None
    return result


def matching_guarded_control(out, sample):
    """Older hash-only controls cannot supply the plan, but can certify an exact match."""
    from window_phase_report import compare as check_phase, phase_sample
    from ready_prefix_report import compare as check_prefix

    source_work = sample["workload"][0]
    key, cpu = sample["identity"]
    for study, name in (("window-phase", "window_phase"), ("ready-cq-prefix", "ready_prefix")):
        search = f"large-q4-{study}-{field(out,'site')}-NPU{field(out,'physical_npu')}-*"
        for root in sorted(out.parent.glob(search), key=lambda r: r.stat().st_mtime_ns, reverse=True):
            cell = root / "g7/bs32/block1/fused"
            if (not same_card(root, out) or not (cell/"placement_verified").exists()
                    or not (cell/(name+".json")).is_file()
                    or any(field(root,k) != field(out,k) for k in ("site", "kvaf", "kvaf_tree"))):
                continue
            d = load(cell/(name+".json"))
            if (d.get("correctness") != "PASS" or d.get("format") != f"large_q4_{name}_v1"
                    or placement(cell/"thp.json") != cpu or any(d["identity"].get(k) != v for k, v in key.items())
                    or len(d.get("captured_work", [])) != 10):
                continue
            if not all(all(w[k] == prior[k] for k in ("windows", "tail_by_q"))
                       for w, prior in zip(source_work, d["captured_work"], strict=True)):
                continue
            if name == "window_phase":
                summary = check_phase(d)
                olds = [b["arms"]["off"]["means_us"].copy() for b in summary["blocks"]]
                for prior, block in zip(olds, d["phase_blocks"], strict=True):
                    off = block["arms"]["off"]
                    intervals = [phase_sample(s,t,d["counter_mhz"],"off") for s,t in
                                 zip(off["phase_samples"], off["traffic"], strict=True)]
                    for when in ("first", "last"):
                        prior[f"tail_entry_to_{when}_cq_us"] = mean(
                            x[f"{when}_private_cq_from_tail_entry_us"] for x in intervals)
            else:
                summary = check_prefix(d)
                if summary["reasons"]:
                    continue
                olds = [b["means_us"]["off"] for b in summary["blocks"]]
            return dict(root=str(root), study=study, off_profiled_means_by_block=olds,
                        same_ordered_window_and_private_GET_calls=10)
    return None


def report(out, group):
    comparisons, old_by_block, measurements = {}, {}, {}
    shared = None
    for block in BLOCKS:
        cell = original(out, group, block)
        old_by_block[block] = reference(out, cell, group, block) if cell else None
        rows = {}
        for p in CORES:
            new = candidate(out, group, block, p)
            if shared is None:
                shared = new
            else:
                require(new["identity"] == shared["identity"] and new["digest"] == shared["digest"]
                        and new["li_image"] == shared["li_image"]
                        and compare_work(shared["workload"], new["workload"])["all_fields"] == 10,
                        f"G{group} BS32 frozen work, LI or runtime changed for P{p} block{block}")
            old = old_by_block[block]
            if old:
                require(new["identity"] == old["identity"], f"G{group} block{block}: archive/runtime/placement mismatch")
                if old["workload"] is not None:
                    comparisons.setdefault(p, {})[block] = compare_work(old["workload"], new["workload"])
            rows[p] = new
        measurements[block] = rows
    all_times = [new for rows in measurements.values() for new in rows.values()]
    use_event = all(r["event_graph"] is not None for r in all_times + [r for r in old_by_block.values() if r])
    def metrics(row):
        return dict(row["times"], graph=row["event_graph"] if use_event else row["times"]["graph"])
    def pool(items, key):
        present = [x[key] for x in items if x[key] is not None]
        return mean(present) if present else None
    tag = f"G{group} BS32"
    print(f"{tag} frozen_GET_and_private_boundaries=PASS 3_arms_x_2_blocks_x_10 graph_method=" +
          ("median_of_3_event_only_ten_call_graphs_div10_per_block" if use_event else "profiled_ten_call_graph_event_div10"))
    controls = {b: metrics(r) for b,r in old_by_block.items() if r}
    print(f"{tag} same_card_original_blocks={len(controls)}/2 graph/LI/tail/first_CQ/last_CQ_us=" +
          display(pool(controls.values(), k) for k in METRICS[:5]))
    result = {}
    for p in CORES:
        blocks = {b: metrics(measurements[b][p]) for b in BLOCKS}
        current = {k: pool(blocks.values(), k) for k in METRICS}
        # Only compare the same blocks, time origins and measurement protocol. Old clocks
        # are for a separate diagnostic; absence (including G2 no final GET) stays null.
        savings = block_savings(controls, blocks)
        vs_p16 = block_savings({b: metrics(measurements[b][16]) for b in BLOCKS}, blocks)
        match = comparisons.get(p, {})
        matches = sum(row["all_fields"] for row in match.values())
        block_deltas = [controls[b]["graph"] - blocks[b]["graph"] if b in controls else None for b in BLOCKS]
        print(f"{tag} P{p} actual graph/LI/tail/first_CQ/last_CQ_us=" + display(current[k] for k in METRICS[:5]) +
              " tail_entry_to_first/last_CQ_us=" + display(current[k] for k in CLOCKS[2:]))
        if p != 16:
            print(f"{tag} P{p} P16_minus_candidate_same_frozen_plan_graph/LI/tail/first_CQ/last_CQ_us=" +
                  display((vs_p16[k] for k in METRICS[:5]), signed=True))
        limitations = ["guarded_vs_natural_LI"] if controls else ["no_same_card_controls"]
        if len(match) < len(controls):
            limitations.append("missing_original_GET_fingerprints")
        if matches < 10*len(match):
            limitations.append("ordered_GET_different_or_Q_ownership_unresolved")
        print(f"{tag} P{p} same_card_archive_minus_candidate_observed_us=" +
              display((savings[k] for k in METRICS[:5]), signed=True) +
              " graph_saved_by_block_us=" + display(block_deltas, signed=True) +
              f" reference_blocks={len(controls)}/2 archived_full_work_matches={matches}/{10*len(match)}"
              " strict_tail_only_gain=UNVERIFIED reason=" + ",".join(limitations))
        result[str(p)] = dict(blocks=blocks, means_us=current, archived_work_eq_calls=match,
                              p16_minus_candidate_same_frozen_plan_us=vs_p16, limitations=limitations,
                              archive_minus_candidate_observed_us=savings, verified_tail_only_gain=None)
    guarded = matching_guarded_control(out, shared) if group == 7 else None
    if group == 7:
        print(f"{tag} archived_guarded_original=" + (guarded["root"] if guarded else "UNAVAILABLE_no_exact_GET_match"))
    if guarded:
        for p in CORES:
            deltas = {k: mean(old[k] - measurements[b][p]["times"][k]
                              for b, old in zip(BLOCKS, guarded["off_profiled_means_by_block"], strict=True))
                      for k in ("graph", "LI", "tail", *CLOCKS[2:])
                      if all(k in old for old in guarded["off_profiled_means_by_block"])}
            result[str(p)]["guarded_archive_minus_candidate_profiled_us"] = deltas
            print(f"{tag} P{p} matched_guarded_archive_minus_candidate_graph/LI/tail_us=" +
                  display((deltas[k] for k in ("graph","LI","tail")), signed=True))
    output = out / f"g{group}-bs32-dedicated-post.json"
    atomic_json(output, dict(site=field(out,"site"), physical_npu=int(field(out,"physical_npu")),
                              group=group,batch=32, graph_method="event_only" if use_event else "profiled",
                              original_paths={b: str(original(out,group,b)) for b in controls},
                              original_blocks=controls, exact_guarded_archive=guarded, frozen_plan_sha256=shared["digest"], candidates=result,
                              clock_origin="earliest private Post begin",units="us"))
    print(f"RETURN_FILE={output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    commands = {name: mode for suffix, mode in (("natural", "dedicated-post-natural"),
                ("row-cq", "dedicated-post-row-cq"), ("progress", "dedicated-post-progress"), ("credit", "dedicated-post-credit"), ("pipeline", "dedicated-post-pipeline"))
                for name in (f"check-{suffix}", f"report-{suffix}")}
    for action in ("select", "original", "reuse-plan", "check", "report", "reuse-row-plan", "reuse-progress-plan", "reuse-credit-plan", "reuse-pipeline-plan", *commands):
        cmd = actions.add_parser(action)
        cmd.add_argument("out", type=Path)
        if action != "select":
            cmd.add_argument("group", type=int, choices=GROUPS)
        if action in ("original", "check") or action.startswith("check-"):
            cmd.add_argument("block", type=int, choices=BLOCKS)
        if action == "check" or action.startswith("check-"):
            cmd.add_argument("post", type=int, choices=CORES)
    args = parser.parse_args()
    if args.action in commands and args.action.startswith("check-"):
        import dedicated_natural_report as natural
        natural.show_cell(natural.candidate(args.out, args.group, args.block, args.post,
                                            study=commands[args.action]),
                          args.group, args.block, args.post)
    elif args.action in commands:
        import dedicated_natural_report as natural
        natural.report(args.out, args.group, study=commands[args.action])
    elif args.action == "select":
        select(args.out)
    elif args.action == "original":
        print(original(args.out, args.group, args.block) or "")
    elif args.action in ("reuse-plan", "reuse-row-plan", "reuse-progress-plan", "reuse-credit-plan", "reuse-pipeline-plan"):
        reuse_plan(args.out, args.group, study={"reuse-plan": "dedicated-post",
                   "reuse-row-plan": "dedicated-post-row-cq", "reuse-progress-plan": "dedicated-post-progress",
                   "reuse-credit-plan": "dedicated-post-credit", "reuse-pipeline-plan": "dedicated-post-pipeline"}[args.action])
    elif args.action == "check":
        r = candidate(args.out, args.group, args.block, args.post)
        print(f"G{args.group} BS32 P{args.post} block={args.block} CHECK TopK_score/KV/ordered_Index/"
              "private_CQ/fixed_GET/four_batch_boundaries=PASS calls=10/10 profiled_graph/LI/tail_us=" +
              display(r["times"][k] for k in ("graph", "LI", "tail")) +
              " event_only_graph_us=" + display([r["event_graph"]]))
    else:
        report(args.out, args.group)
