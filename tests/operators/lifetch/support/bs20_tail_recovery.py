# SPDX-License-Identifier: Apache-2.0
"""Time the candidate tail on one ten-call graph against the local archived schedule."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
from statistics import mean

import numpy as np

from bs20_tail_candidate import attach
from bs20_tail_pair_report import natural_graphs
from export_large_rank_evidence import observation
from fixed_q4_packed_timing import profile_fixed_graph_batch
from large_batch_pair import verify_assignments
from reporting import atomic_json


def compare_gets(archived, measured):
    if len(archived) != 10 or len(measured) != 10:
        raise ValueError("Missing ordered GET receipts from the ten graph calls")
    identical_destinations = 0
    for i, (left, right) in enumerate(zip(archived, measured, strict=True)):
        a, b = left["ordered"], right["ordered"]
        if (left["phase"] != right["phase"] or left["owners"] != right["owners"]
                or not a["ordered_prefetch_match"] or not b["ordered_prefetch_match"]
                or a["actual_window_sha256"] != b["actual_window_sha256"]
                or a["actual_final_sources_sha256"] != b["actual_final_sources_sha256"]):
            raise ValueError(f"Call {i}: window ownership, ordered window GETs or per-Q tail sources changed")
        identical_destinations += a["actual_final_destinations_sha256"] == b["actual_final_destinations_sha256"]
    return dict(exact_window_calls=10, exact_per_Q_source_calls=10,
                exact_final_destination_calls=identical_destinations)


def check_natural_index(state, inputs):
    # The production image keeps ordered destination slots. Resolve their source from
    # the completed map and independently reconstruct all entries and valid bits.
    layout = state.storage.logical_ids[1:].cpu().numpy()
    valid = state.storage.hot_valid[1:].cpu().numpy()
    slots = state.rotating.change_slots.cpu().numpy()
    counts = state.rotating.change_count.cpu().numpy()
    for row, n in enumerate(counts):
        start = inputs.captured_layout[row]
        inverse = np.empty_like(start)
        inverse[start] = np.arange(len(start), dtype=start.dtype)
        dst = slots[row, :int(n)].astype(np.int64)
        src = inverse[layout[row, dst]]
        verify_assignments(start, layout[row], inputs.captured_hot_valid[row], valid[row], src, dst)


def scheduling_receipt(schedule, final_counts):
    words = np.asarray(schedule).view(np.uint32)
    counts = np.asarray(final_counts)
    if words.shape != (4, 32) or counts.shape != (20, 4) or words[0, 19] not in (0, 1):
        raise ValueError("Malformed BS20 row-team scheduling ledger")
    direct = bool(words[0, 19])
    successors = {}
    if direct:
        for team, raw in enumerate(words[0, 3:19]):
            raw = int(raw)
            if not raw & (1 << 31):
                raise ValueError(f"Team {team} did not finish its early-claim vote")
            claimed = raw & 0x7fffffff
            if claimed < 20:
                successors[team] = claimed
            elif claimed != 20:
                raise ValueError("Invalid successor in the device team receipt")
        if (len(successors) > 4 or len(set(successors.values())) != len(successors)
                or not set(successors.values()).issubset(set(map(int, words[1,16:20])))):
            raise ValueError("Unexpected duplicate or first-wave successor")
    eligible = ((counts.sum(axis=1) >= 256)[:,None] & (counts > 1)).sum()
    return dict(direct_layout=direct, early_successors=successors, multi_prefix_queries=int(eligible))


def measure_candidate(ex, torch, states, sequence, config, directory, args, oracle, control, scope, proof, *, stage_arm=None, index_workers=None, flow=None):
    from fixed_q4_packed_worker import FrozenPackedRound

    if len(states) != 10 or len(sequence.rounds) != 1 or config.warmup != 4 or config.mode != "bench":
        raise ValueError("Expected four warmups and one graph containing ten independent states")
    if stage_arm:
        from bs20_stage_candidate import attach as attach_stage, read_schedule
        final_counts = [t["row_query_final"] for t in control["traffic"]] if scope == "guarded" else None
        options = {"index_workers": index_workers} if index_workers else {}
        if flow is not None:
            options["flow"] = flow
        symbol, fingerprint = attach_stage(states, args.timed, stage_arm, final_counts=final_counts, **options)
    else:
        symbol, fingerprint = attach(states, args.timed)
    frozen = FrozenPackedRound(states, sequence.inputs, oracle, True, roster_dir=args.output)
    diagnostics = nullcontext()
    if flow is not None:
        restore_state = frozen.reset

        def reset_with_receipt(state):
            restore_state(state)
            state._bs20_flow[1:].zero_()

        frozen.reset = reset_with_receipt
    elif stage_arm and scope == "guarded":
        from bs20_stage_diagnostic import collect_at_validation_end
        diagnostics = collect_at_validation_end(torch, states, frozen, stage_arm, index_workers, read_schedule, proof)
    if control is None:
        if scope != "natural" or flow is None:
            raise ValueError("An archive-free arm must be natural and use the live flow pair")
        from bs20_roster import ROLLING_SYMBOL
        cold = ROLLING_SYMBOL
    else:
        cold = control["measured_cold_symbol"]

    def profile(*pargs, **kwargs):
        result = profile_fixed_graph_batch(*pargs, **kwargs, batch=20, expected_li23=cold, expected_tail=symbol)
        proof.update(result["packed"])
        return result

    with diagnostics:
        measured = ex.measure_replay_batch(torch, states, sequence, config, directory, fused=True, profile=profile, frozen=frozen)
    if measured["correctness"] != "PASS" or measured["failures"] or len(frozen.roster_checks) != 10:
        raise ValueError(f"Candidate measured states failed: {measured['failures']}")
    if control is not None and proof["graph_protocol"] != control["graph_protocol"]:
        raise ValueError("Archived and candidate graph protocols differ")

    if scope == "guarded":
        proof["get_control"] = compare_gets(control["bs20_measured"], frozen.roster_checks)
        fixed, rolling = (Path(os.environ[k]) for k in ("BS20_TAIL_PAIR_FIXED_ROOT", "BS20_TAIL_PAIR_ROLLING_ROOT"))
        _, key = observation(rolling, rolling/f"g{args.group}/bs20/block1", args.group, 20, "fused")
        proof["natural_control"] = natural_graphs((None,fixed,None,key), (None,rolling,None,key), args.group)
    else:
        for state in states:
            check_natural_index(state, sequence.inputs)
    if stage_arm:
        proof.update(stage_arm=stage_arm, index_workers=index_workers)
        if scope == "natural" or flow is not None:
            proof["scheduling"] = [read_schedule(s,stage_arm) for s in states]
        elif len(proof.get("stage_calls",[])) != 10:
            raise ValueError("Missing confirmed guarded stage clocks")
        if flow is not None:
            from bs20_combined_pair import arm_receipts
            proof["gate_receipt"], proof["flow_work"] = arm_receipts(states, frozen, proof["scheduling"], flow, scope)
    else:
        proof["scheduling"] = [
            scheduling_receipt(state.forward.terminal.row_schedule.cpu().numpy(), traffic["row_query_final"])
            for state, traffic in zip(states, frozen.traffic, strict=True)
        ]
    proof.update(scope=scope, group=args.group, symbol=symbol, tail_build_fingerprint=fingerprint,
                 li_build_fingerprint=states[0].large_window_launch.source_fingerprint, checked_queries=800, checked_rows=200,
                 private_CQ_checked_queries=800, exact_score_ID_sets=frozen.exact,
                 traffic={k:mean(c[k] for c in frozen.traffic) for k in ("prefetch","final")})
    if control is None:
        proof["natural_work_receipts"] = frozen.roster_checks
    else:
        old = control["mean_us"]
        proof.update(control_mean_us=old, control_P50_us=control["p50_us"],
                     saved_us={k:old[k]-proof["mean_us"][k] for k in ("graph","LI","tail")},
                     archived_traffic={k:mean(c[k] for c in control["traffic"]) for k in ("prefetch","final")})
    return measured


def read_result(path):
    rec = json.loads(path.read_bytes())
    combined = os.environ.get("BS20_TAIL_COMBINED") == "1"
    expected_arm = None
    if os.environ.get("BS20_TAIL_STAGES") == "1":
        expected_arm = "fine_order" if os.environ.get("BS20_TAIL_FINE") == "1" else "stage_order"
    if (rec["correctness"] != "PASS" or rec["controller"] != os.environ["BS20_TAIL_CONTROLLER_REV"]
            or rec.get("stage_arm") != expected_arm
            or bool(rec.get("combined_pair")) != combined
            or bool(rec.get("index_pair")) != (os.environ.get("BS20_TAIL_INDEX") == "1")
            or (rec["scope"] == "guarded" and not combined and bool(rec.get("strict_pair")) != (os.environ.get("BS20_TAIL_STRICT") == "1"))):
        raise ValueError(f"Incomplete or stale candidate: {path}")
    return rec


def promotion(result):
    if result.get('index_pair'):
        return None
    control = result["natural_control"]
    if result.get("strict_pair") or result.get("combined_pair"):
        # The guarded arm freezes destinations and records decisions. Measure the
        # unguarded candidate against its archive even when guarded timing regresses.
        return control["arms"]["rolling"]["archive"] if control else None
    arm = result.get("stage_arm")
    comparisons = {"stage_order": ("stage_over_row",), "fine_order": ("fine_over_stage","fine_over_row")}
    for key in comparisons.get(arm, ()):
        if any(result[key]["saved_mean_us"][stage] <= 0 for stage in ("graph","tail")):
            return None
    if control and all(result["saved_us"][k] > 0 for k in ("graph","tail")):
        return control["arms"]["rolling"]["archive"]


def describe(result):
    group, scope = result["group"], result["scope"]
    print(f"G{group} BS20 {scope} TopK_score/KV/Index/private_CQ=PASS calls=10/10 rows=200/200 queries=800/800")
    if "get_control" in result:
        checks = result["get_control"]
        print(f"G{group} frozen_window_GETs=10/10 per_Q_ordered_final_sources=10/10 "
              f"exact_final_destinations={checks['exact_final_destination_calls']}/10")
    if result.get("combined_pair"):
        for name in ("off", "on"):
            rec = result["flow_" + name]
            print(f"G{group} {scope} flow={name} graph/LI/tail_mean_us=" +
                  "/".join(f"{rec['mean_us'][k]:.2f}" for k in ("graph", "LI", "tail")))
        counts = result["flow_diagnostics"]["on"]["totals"]
        print(f"G{group} {scope} flow_off_minus_on graph/LI/tail_saved_us=" +
              "/".join(f"{result['flow_saved_us'][k]:+.2f}" for k in ("graph", "LI", "tail")) +
              f" same_work_calls={result['flow_same_work_calls']}/10 gate_receipts={counts}")
        if result.get("control_root") is None and "control_mean_us" not in result:
            return
    elif result.get("stage_arm"):
        from bs20_stage_compare import describe_stages
        describe_stages(result)
    else:
        sched = result["scheduling"]
        print(f"G{group} {scope} early_successors_per_call="
              + "/".join(str(len(s["early_successors"])) for s in sched)
              + f" direct_layout_calls={sum(s['direct_layout'] for s in sched)}/10 "
              + f"multi_prefix_Q_per_call={mean(s['multi_prefix_queries'] for s in sched):.1f}")
    for name, data in (("archive",result["control_mean_us"]),("candidate",result["mean_us"]),("saved",result["saved_us"])):
        print(f"G{group} {scope} {name} graph/LI/tail_mean_us=" + "/".join(f"{data[k]:.2f}" for k in ("graph","LI","tail")))
    for name, data in (("archive",result["control_P50_us"]),("candidate",result["p50_us"])):
        print(f"G{group} {scope} {name} LI/tail_P50_us={data['LI']:.2f}/{data['tail']:.2f}")


def publish(root, target):
    records = []
    for g in (4,7):
        guarded = read_result(root/f"g{g}/rolling/candidate.json")
        records.append(guarded)
        if guarded.get("index_pair"):
            continue
        ref = promotion(guarded)
        if not ref:
            print(f"G{g} natural skipped: guarded graph/tail did not both improve, or no matched natural archive")
            continue
        rec = read_result(root/f"g{g}/natural/rolling/candidate.json")
        if Path(ref) != Path(rec["control_root"]):
            raise ValueError("Natural run belongs to another rolling control")
        serial = guarded["natural_control"]["serial"]
        if serial:
            t, s = rec["mean_us"]["graph"], serial["graph"]
            rec["vs_serial"] = dict(**serial, saved_graph_us=s-t, gain_pct=100*(1-t/s),
                                    gap_to_15_us=t-.85*s, gap_to_20_us=t-.80*s)
            print(f"G{g} natural vs_same_card_serial graph_saved_us={s-t:+.2f} gain_pct={100*(1-t/s):+.2f} "
                  f"gap_to_15/20_us={t-.85*s:+.2f}/{t-.80*s:+.2f}")
        else:
            print(f"G{g} natural vs_same_card_serial=UNAVAILABLE missing_matching_archive")
        records.append(rec)
    atomic_json(target, dict(result_root=str(root), records=records))
    target.chmod(0o644)
    if not target.is_file() or not target.stat().st_size:
        raise ValueError(f"Export missing: {target}")
    with target.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    print(f"EXPORT_VERIFIED bytes={target.stat().st_size} sha256={checksum}")
    print(f"RETURN_FILE={target.resolve()}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=("promote","describe","publish"))
    cli.add_argument("path", type=Path)
    cli.add_argument("target", type=Path, nargs="?")
    a = cli.parse_args()
    if a.command == "publish":
        publish(a.path, a.target)
    else:
        result = read_result(a.path)
        if a.command == "promote":
            print(promotion(result) or "")
        else:
            describe(result)
