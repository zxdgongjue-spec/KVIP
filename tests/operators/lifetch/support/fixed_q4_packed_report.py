# SPDX-License-Identifier: Apache-2.0
"""Compare the device event for ten serial calls with the event for ten fused calls."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

from fixed_q4_packed_archive import NATIVE, same_production
from large_batch_pair import LARGE_WINDOW_AIVS, LARGE_WINDOW_FIXED_WIDTHS
from large_batch_placement import field, placement, same_card
from reporting import atomic_json

STAGES = ('graph', 'LI', 'tail')


def verify_source(out, archive, repo):
    if field(archive, 'native') != NATIVE or not same_card(archive, out):
        raise ValueError(f'Input archive is from another operator, host or physical card: {archive}')
    for key in ('kvaf', 'kvaf_tree'):
        if not field(out, key) or field(out, key) != field(archive, key):
            raise ValueError(f'Archive and current {key} differ')
    same_production(repo, NATIVE, 'HEAD')


def packed_arm(directory, arm, group, batch, cohort, root):
    row = json.loads((directory / "packed_result.json").read_text())
    identity = row["identity"]
    if (not (directory / "placement_verified").is_file()
            or row["arm"] != arm or row["calls"] != 10 or row["correctness"] != "PASS"
            or identity["group"] != group or identity["batch"] != batch
            or identity["physical_npu"] != int(field(root, "physical_npu"))
            or identity["host"] != field(root, "host") or identity["native"] != field(root, "native")
            or row["checked_queries"] != 40 * batch or row["checked_rows"] != 10 * batch
            or (arm == "serial" and row["get_workers"] != 2)):
        raise ValueError(f"Incomplete or mismatched packed result: {directory}")
    if batch <= 16 and identity["donor_rows"] != list(range(cohort, 16, 16 // batch)):
        raise ValueError(f"Wrong source requests for {directory}")
    times = {s: row["mean_us"][s] for s in ("LI", "tail")}
    times["graph"] = row["graph_mean_us"]
    if (not all(isfinite(v) and v > 0 for v in times.values()) or
            not isclose(times["graph"] * 10, row["graph_event_us"], rel_tol=1e-8)):
        raise ValueError(f"Invalid ten-call device event or stage measurements: {directory}")
    return row, times, (identity, placement(directory / "thp.json"))


def read_pair(pair, group, batch, cohort, root):
    _, serial_times, serial_context = packed_arm(pair / "serial", "serial", group, batch, cohort, root)
    _, fused_times, fused_context = packed_arm(pair / "fused", "fused", group, batch, cohort, root)
    if serial_context != fused_context:
        raise ValueError(f"Serial and fused inputs, runtime or memory placement differ: {pair}")
    return dict(serial=serial_times, fused=fused_times)


Q1_STAGES = (*STAGES, "LI1", "LI2", "LI3")


def read_q1_pair(pair, group, batch, cohort, root, *, with_q2=False, with_reassign=False):
    widths = {"off": 0, "on": 1}
    if with_q2:
        widths["q2"] = 2
    if with_reassign:
        widths["reassign"] = 1
    return read_q1_arms(pair, group, batch, cohort, root, widths)


def read_q1_arms(pair, group, batch, cohort, root, widths, *, early_epochs=None):
    rows, contexts, bridges = {}, [], []
    for arm, width in widths.items():
        directory = pair / arm
        row, times, context = packed_arm(directory, "fused", group, batch, cohort, root)
        if (row.get("window_q1_enabled") is not (width == 1) or row["get_workers"] != 40
                or row["full_KV_Index_checked_calls"] != 10):
            raise ValueError(f"Packed fused result did not complete in its requested Q1 mode: {directory}")
        if bool(row.get("score_reassign")) != (arm == "reassign"):
            raise ValueError(f"Packed fused result did not bind the requested Cold Score policy: {directory}")
        early_epoch = (early_epochs or {}).get(arm)
        if row.get("early_window_q1_epoch") != early_epoch:
            raise ValueError(f"Packed fused result did not bind the requested early Q1 window: {directory}")
        if width == 2 and row.get("small_window_queries_per_worker") != 2:
            raise ValueError(f"Packed fused result did not bind BS16 Window Q2: {directory}")
        bridge = row.get("fused_bridge_sha256")
        if not isinstance(bridge, str) or len(bridge) != 64:
            raise ValueError(f"Missing loaded LIFetch bridge hash: {directory}")
        stages = {s: row["mean_us"][s] for s in ("LI1", "LI2", "LI3")}
        if not all(isfinite(v) and v > 0 for v in stages.values()):
            raise ValueError(f"Invalid LI kernel durations: {directory}")
        traffic = row["traffic"]
        if len(traffic) != 10 or any(call.get("window_q1_ready_flags", 0) != 4 * batch * bool(width) for call in traffic):
            raise ValueError(f"Missing or unexpected Q1 completion receipts: {directory}")
        expected_early_ready = 4 * batch * (early_epoch is not None)
        if any(call.get("early_window_q1_ready_flags", 0) != expected_early_ready for call in traffic):
            raise ValueError(f"Missing or unexpected early Q1 completion receipts: {directory}")
        if width == 2 and any(call.get("small_window_queries_per_worker") != 2 for call in traffic):
            raise ValueError(f"Missing BS16 Q2 width receipts: {directory}")
        if any(
            len(call[key + "_by_request"]) != batch or sum(call[key + "_by_request"]) != call[key]
            or any(count < 0 for count in call[key + "_by_request"])
            for call in traffic for key in ("prefetch", "final")
        ):
            raise ValueError(f"Missing packed per-request GET counts: {directory}")
        rows[arm] = dict(mean_us={**times, **stages}, traffic=traffic)
        if "baseline_incremental_cycles_by_window" in row:
            rows[arm]["baseline_incremental_cycles_by_window"] = row["baseline_incremental_cycles_by_window"]
        contexts.append(context)
        bridges.append(bridge)
    if any(ctx != contexts[0] for ctx in contexts[1:]) or any(bridge != bridges[0] for bridge in bridges[1:]):
        raise ValueError(f"Q1 and baseline used different inputs, runtime, bridge, or memory placement: {pair}")
    return dict(arms=rows, context=contexts[0], fused_bridge_sha256=bridges[0])


LARGE_WINDOW_MODES = dict(native=None, deferred_pair=2, deferred_q1=1)
LARGE_WINDOW_POLICY_MODES = dict(native=None, deferred_q1=1, deferred_q2=3, deferred_q4=4, deferred_auto=0)
LARGE_WINDOW_STAGES = (*STAGES, "LI1", "LI23", "last_window")


def read_large_q1_block(block, group, batch, cohort, root, *, modes=LARGE_WINDOW_MODES, require_widths=False):
    rows, contexts, bridges = {}, [], []
    for arm, mode in modes.items():
        directory = block / arm
        row, times, context = packed_arm(directory, "fused", group, batch, cohort, root)
        if ("large_window_queries_per_worker" not in row or row["large_window_queries_per_worker"] != mode
                or row["get_workers"] != 32 or row["full_KV_Index_checked_calls"] != 10):
            raise ValueError(f"Native large fused result did not complete in its requested window mode: {directory}")
        bridge = row.get("fused_bridge_sha256")
        if not isinstance(bridge, str) or len(bridge) != 64:
            raise ValueError(f"Missing loaded LIFetch bridge hash: {directory}")
        durations = row["mean_us"]
        stages = {s: durations[s] for s in ("LI1", "LI23")}
        final = durations.get("last_window", 0)
        if (not all(isfinite(v) and v > 0 for v in stages.values()) or not isfinite(final)
                or (mode is not None and final <= 0) or (mode is None and final != 0)):
            raise ValueError(f"Invalid native large final-window kernel durations: {directory}")
        stages["last_window"] = final
        traffic = row["traffic"]
        flags = 4 * batch if mode is not None else 0
        if len(traffic) != 10 or any(call.get("window_q1_ready_flags", 0) != flags for call in traffic):
            raise ValueError(f"Missing or unexpected deferred final-window receipts: {directory}")
        if require_widths and mode is not None:
            for call in traffic:
                widths = call.get("window_q_rows_by_width", {})
                if (widths.keys() != {"1", "2", "4"}
                        or any(type(count) is not int or count < 0 for count in widths.values())
                        or sum(widths.values()) != batch):
                    raise ValueError(f"Invalid deferred final-window width counts: {directory}")
                if mode == 0:
                    if sum((4 // int(width)) * count for width, count in widths.items()) > LARGE_WINDOW_AIVS:
                        raise ValueError(f"Automatic width counts exceed the one-wave AIV budget: {directory}")
                elif widths[str(LARGE_WINDOW_FIXED_WIDTHS[mode])] != batch:
                    raise ValueError(f"Requested fixed width disagrees with the final-window receipts: {directory}")
        if any(
            len(call[key + "_by_request"]) != batch or sum(call[key + "_by_request"]) != call[key]
            or any(count < 0 for count in call[key + "_by_request"])
            for call in traffic for key in ("prefetch", "final")
        ):
            raise ValueError(f"Missing packed per-request GET counts: {directory}")
        rows[arm] = dict(mean_us={**times, **stages}, traffic=traffic)
        contexts.append(context)
        bridges.append(bridge)
    if any(ctx != contexts[0] for ctx in contexts[1:]) or any(bridge != bridges[0] for bridge in bridges[1:]):
        raise ValueError(f"Native large routes used different inputs, runtime, bridge, or memory placement: {block}")
    return dict(arms=rows, context=contexts[0], fused_bridge_sha256=bridges[0])


def cell_summary(root, group, batch):
    cell = root / f'g{group}/bs{batch}'
    observations = []
    cohort_count = max(1, 16 // batch)
    for cohort in range(cohort_count):
        directory = cell if cohort_count == 1 else cell / f'cohort{cohort}'
        for block in (1, 2):
            observations.append(read_pair(directory / f'block{block}', group, batch, cohort, root))
    times = {arm: {s: mean(r[arm][s] for r in observations) for s in STAGES}
             for arm in ('serial', 'fused')}
    saved = {s: times['serial'][s] - times['fused'][s] for s in STAGES}
    gain = 100 * saved['graph'] / times['serial']['graph']
    return dict(group=group, batch=batch, cohorts=cohort_count, blocks=2, calls_per_graph=10,
                mean_us=times, saved_us=saved, graph_gain_pct=gain,
                reached_20pct=times['fused']['graph'] <= 0.8 * times['serial']['graph'])


def report_cell(row):
    calls = row['cohorts'] * row['blocks'] * row['calls_per_graph']
    print(f"G{row['group']} BS{row['batch']} CHECK TopK_score/KV/Index=PASS "
          f"calls_per_arm={calls} queries_per_arm={4 * row['batch'] * calls}")
    for arm, values in row['mean_us'].items():
        print(f"G{row['group']} BS{row['batch']} {arm} graph_mean_us={values['graph']:.2f} "
              f"LI_mean_us={values['LI']:.2f} tail_mean_us={values['tail']:.2f}")
    saved = row['saved_us']
    print(f"G{row['group']} BS{row['batch']} serial_minus_fused graph_saved_us={saved['graph']:+.2f} "
          f"LI_saved_us={saved['LI']:+.2f} tail_saved_us={saved['tail']:+.2f} "
          f"graph_gain_pct={row['graph_gain_pct']:+.2f} target20={'PASS' if row['reached_20pct'] else 'MISS'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='mode', required=True)
    source = subs.add_parser('verify-source')
    source.add_argument('out', type=Path)
    source.add_argument('archive', type=Path)
    source.add_argument('repo', type=Path)
    cell = subs.add_parser('cell')
    cell.add_argument('out', type=Path)
    cell.add_argument('group', type=int)
    cell.add_argument('batch', type=int)
    summary = subs.add_parser('summary')
    summary.add_argument('out', type=Path)
    summary.add_argument('--groups', type=int, required=True, nargs='+')
    summary.add_argument('--batches', type=int, required=True, nargs='+')
    args = parser.parse_args()
    if args.mode == 'verify-source':
        verify_source(args.out, args.archive, args.repo)
    elif args.mode == 'cell':
        report_cell(cell_summary(args.out, args.group, args.batch))
    else:
        cells = [cell_summary(args.out, g, b) for g in args.groups for b in args.batches]
        passed = sum(row['reached_20pct'] for row in cells)
        path = args.out / 'packed_summary.json'
        payload = dict(protocol='ten_independent_calls_one_device_event', blocks=2, cells=cells)
        archive = Path(field(args.out, 'packed_source'))
        old_path = archive / 'fixed_q4_acceptance.json'
        if 16 in args.batches and old_path.is_file():
            previous = json.loads(old_path.read_text())
            prior = {p['group']: p['new_packed_us'] for p in previous.get('packed', [])
                     if p.get('context_matched') and p.get('physical_npu') == 3}
            for cell in cells:
                group = cell['group']
                if cell['batch'] == 16 and group in prior and len(prior[group]) == 2:
                    historical = mean(prior[group])
                    if isfinite(historical) and historical > 0:
                        cell['historical_bs16_candidate_us'] = historical
                        print(f"G{group} BS16 historical_candidate_mean_us={historical:.2f} "
                              f"fresh_candidate_mean_us={cell['mean_us']['fused']['graph']:.2f}")
        atomic_json(path, payload)
        print(f'PACKED_TARGET cells_at_20pct={passed}/{len(cells)} SUMMARY={path}')


if __name__ == '__main__':
    main()
