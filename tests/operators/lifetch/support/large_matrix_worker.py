# SPDX-License-Identifier: Apache-2.0
"""Measure the combined fixed-Q4 candidate on the original large-batch captures."""
import argparse
import json
import os
from pathlib import Path

from bs20_stage_candidate import BATCHES, attach, read_schedule
from bs20_tail_recovery import check_natural_index
from fixed_q4_packed_timing import profile_fixed_graph_batch
from fixed_q4_packed_worker import FrozenPackedRound
from large_batch_pair import CALLS, WARMUP
from workloads import digest


def sha256(path):
    return digest(Path(path))


def measurement_block(directory, group, batch):
    folder = Path(directory)
    if (folder.name != "fused" or folder.parent.name not in ("block1", "block2")
            or folder.parents[1].name != f"bs{batch}" or folder.parents[2].name != f"g{group}"):
        raise ValueError(f"Expected the original two-block directory layout, got {directory}")
    return int(folder.parent.name[-1])


def bind_natural_w2(states, directory, arm, *, factorial=False):
    """Apply one calibrated BS32 policy before capturing the ordinary ten-call graph."""
    import large_two_cold as cold
    from reporting import atomic_json
    from window_post_phase import step_ticks

    cell = Path(directory).parent
    batch = states[0].batch
    arms = ("off", "w2", "three", "both") if factorial else ("off", "w2")
    if (arm not in arms or cell.name != "fused" or cell.parents[3].name != arm
            or cell.parents[1].name != f"bs{batch}" or any(s.batch != batch for s in states)
            or batch not in (BATCHES if factorial else (32,))):
        raise ValueError("Unexpected natural W2 performance cell")
    # The outer runner holds the physical-card lock. Pin the original calibration
    # for the entire multi-trace job, including retries and reverse-order blocks.
    phase_file = cell.parents[4] / "w2_step_ticks.json"
    if not phase_file.exists():
        mhz = float(states[0].forward.calibrate_counter_mhz())
        atomic_json(phase_file, dict(counter_mhz=mhz, step_ticks=step_ticks(mhz)))
    calibration = json.loads(phase_file.read_bytes())
    mhz, ticks = calibration["counter_mhz"], calibration["step_ticks"]
    if type(ticks) is not int or ticks <= 0 or ticks != step_ticks(mhz):
        raise ValueError("Invalid saved W2 counter calibration")
    enabled = arm in ("w2", "both") and batch != 20
    if enabled:
        if factorial:
            launch = cold.build_natural_w2(states[0].large_window_build_args, ticks, selective=True)
            if launch.natural_w2_min_tokens != 128:
                raise ValueError("Selective W2 did not bind the minimum row size")
        else:
            launch = cold.build_natural_w2(states[0].large_window_build_args, ticks)
        if getattr(launch, "natural_w2_step_ticks", None) != ticks:
            raise ValueError("Cold image did not bind the selected W2 delay")
        for state in states:
            cold.attach(state, launch)
    else:
        if any(getattr(s.large_window_launch, "natural_w2_step_ticks", 0) != 0 for s in states):
            raise ValueError("Control arm already carries a W2 delay")
    return dict(natural_phase_arm=arm, natural_phase_step_ticks=ticks if enabled else 0,
                natural_phase_counter_mhz=mhz)


def measure_matrix(ex, proofs, oracle, torch, states, sequence, config, directory, *, fused, timed):
    from large_two_cold import FOUR_WINDOW_RANKS, MATRIX_SYMBOL

    batch = states[0].batch
    if (not fused or batch not in BATCHES or len(states) != CALLS or len(sequence.rounds) != 1
            or config.mode != "bench" or config.warmup != WARMUP):
        raise ValueError("Expected four warmups and one graph with ten independent large-BS calls")
    launch = states[0].large_window_launch
    if (not getattr(launch, "matrix_li", False) or launch.trace_only or launch.window_policy != "four-ranks"
            or any(s.batch != batch or s.large_window_launch is not launch for s in states)):
        raise ValueError("Unexpected LI combination or capture shape")
    policy = os.environ.get("PEER_MATRIX_TAIL", "fine_order")
    study = os.environ.get("PEER_MATRIX_STUDY")
    private_progress = study == "dedicated-post-progress"
    private_token_cap = 128 if study == "dedicated-post-credit" else 0
    private_pipeline = study == "dedicated-post-pipeline"
    row_owned_prefetch = private_pipeline or study in ("dedicated-post-row-cq", "dedicated-post-progress", "dedicated-post-credit")
    dedicated_natural = row_owned_prefetch or study == "dedicated-post-natural"
    if dedicated_natural:
        post_cores = int(os.environ["PEER_DEDICATED_POST"])
        if (post_cores not in (16, 8, 4) or (row_owned_prefetch and post_cores != 8) or batch != 32 or policy != "fine_order"
                or launch.matrix_scorer != "current" or hasattr(launch, "frozen_guard_sha256")
                or getattr(launch, "natural_w2_step_ticks", 0)
                or any(hasattr(s, "frozen_binding") for s in states)):
            raise ValueError("Natural BS32 timing requires the ordinary four-window LI and dedicated tail")
    if study == "dedicated-post":
        from dedicated_post_worker import measure
        if batch != 32 or policy != "fine_order":
            raise ValueError("Dedicated Post requires BS32 and the fixed two-row preparation")
        return measure(ex, proofs, oracle, torch, states, sequence, config, directory, timed=timed)
    credit = study == "cq-credit-flow"
    factorial = study in ("window-tail-factorial", "cq-credit-flow")
    if factorial or study == "window-w2-natural":
        if policy != "fine_order":
            raise ValueError("Natural W2 comparison requires the ordinary fixed two-row terminal")
        arm = os.environ.get("PEER_MATRIX_PHASE_ARM")
        if factorial and not credit and os.environ.get("KVIP_LARGE_MATRIX_THREE_BATCH") != str(int(arm in ("three", "both"))):
            raise ValueError("Wrong heavy-row completion policy for the selected arm")
        if credit:
            from cq_credit_arms import credit_arms, final_shape
            spec = credit_arms()
            cell = Path(directory).parent
            if (arm not in spec or cell.parents[3].name != arm
                    or any(getattr(s.large_window_launch, "natural_w2_step_ticks", 0) for s in states)):
                raise ValueError("CQ flow requires a natural no-delay LI and the declared source arm")
            pool, final_batches = spec[arm]
            shape = final_shape(arm)
            if (os.environ.get("KVIP_LARGE_MATRIX_FINAL_BATCHES") != str(final_batches)
                    or os.environ.get("KVIP_LARGE_MATRIX_FINAL_SHAPE", "original") != shape):
                raise ValueError("Tail policy not set for this admission arm")
            proofs.update(natural_phase_arm=arm, natural_phase_step_ticks=0, prefetch_pool_tokens=0,
                          prefetch_row_credit_tokens=0)
            if pool:
                from prefetch_cq_admission import attach_prefetch_credit
                proofs.update(attach_prefetch_credit(states, pool_tokens=pool))
                if (proofs["prefetch_pool_tokens"] != pool
                        or proofs["prefetch_row_credit_tokens"] != pool // batch):
                    raise ValueError("Prefetch credit could not be bound to the selected LI")
        elif factorial:
            proofs.update(bind_natural_w2(states, directory, arm, factorial=True))
        else:
            proofs.update(bind_natural_w2(states, directory, arm))
        launch = states[0].large_window_launch
        if credit:
            scorer = os.environ.get("PEER_MATRIX_SCORER", "current")
            if launch.matrix_scorer != scorer or scorer != "current":
                raise ValueError("Measured LI does not match the declared cold scorer")
            proofs["measured_scorer"] = scorer
    clocks = study in ("staged-clocks", "first-wave-visibility")
    if study == "first-wave-visibility" and batch != 32:
        raise ValueError("First-wave visibility requires BS32")
    if clocks and (batch not in (20, 24, 32) or policy != "fine_order"):
        raise ValueError("Expected BS20/24/32 and the natural fine-order tail in the diagnostic graph")
    if policy == "dynamic":
        from large_matrix_dynamic import bind_dynamic, read_dynamic_schedule
        tail_symbol, tail_key, tail_library = bind_dynamic(states, launch)
        expected_tail = None  # Profiler default checks the exact production large-tail symbol.
    elif policy == "fine_order":
        kwargs = {"post_cores": post_cores} if dedicated_natural else {}
        if row_owned_prefetch:
            kwargs["row_owned_prefetch"] = True
        if private_token_cap:
            kwargs["private_token_cap"] = private_token_cap
        if private_pipeline:
            kwargs["private_pipeline"] = True
        if private_progress:
            kwargs["private_progress"] = True
        tail_symbol, tail_key = attach(states, timed, "fine_order", **kwargs)
        if tail_symbol != f"v9_parallel_terminal_large_bs{batch}_fine_order":
            raise ValueError(f"Unexpected measured tail: {tail_symbol}")
        expected_tail = tail_symbol
        tail_library = states[0]._bs20_stage_libraries[-1]._name
    else:
        raise ValueError(f"Unknown large-matrix tail policy {policy!r}")
    if any(getattr(s, "_bs20_flow", None) is not None or getattr(s, "_bs20_stage_guard", None) is not None
           for s in states):
        raise ValueError("The combined candidate requires natural GETs and an ungated tail")
    if study in ("window-flow", "window-phase"):
        if study == "window-phase":
            from window_phase_worker import measure
        else:
            from window_flow_worker import measure
        if batch != 32 or policy != "fine_order":
            raise ValueError("Four-window flow comparison requires G7 BS32 and the fixed tail")
        return measure(ex, proofs, oracle, torch, states, sequence, config, directory, timed=timed)
    if study in ("last-window-pair", "ready-cq-prefix"):
        from last_window_gate_worker import measure
        if batch != 32 or policy != "fine_order":
            raise ValueError("The W4 overlap experiment requires BS32 and fixed two-row teams")
        return measure(ex, proofs, oracle, torch, states, sequence, config, directory,
                       timed=timed, retire_prefix=study == "ready-cq-prefix")
    if clocks:
        from staged_clock_worker import measure
        proofs.update(li_binary_sha256=sha256(launch.matrix_library),
                      ordinary_tail_binary_sha256=sha256(tail_library), ordinary_tail_build_fingerprint=tail_key)
        return measure(ex, proofs, oracle, torch, states, sequence.inputs, timed, visibility=study == "first-wave-visibility")
    # FrozenPackedRound validates the TopK score, all selected KV bytes, per-Q
    # transport receipts, slot mappings and private queue isolation for every call.
    if dedicated_natural:
        from dedicated_post_worker import OrderedRound
        frozen = OrderedRound(states, sequence.inputs, oracle, True)
    else:
        frozen = FrozenPackedRound(states, sequence.inputs, oracle, True)

    def profile(*args, **kwargs):
        measurement = profile_fixed_graph_batch(*args, batch=batch, expected_li23=MATRIX_SYMBOL,
                                                 expected_tail=expected_tail, **kwargs)
        proofs.update(measurement["packed"])
        return measurement

    if factorial or dedicated_natural:
        proofs["unprofiled_graph_us"] = []
    extra = {"unprofiled_graph_us": proofs["unprofiled_graph_us"]} if factorial or dedicated_natural else {}
    result = ex.measure_replay_batch(torch, states, sequence, config, directory,
                                     fused=True, profile=profile, frozen=frozen, **extra)
    if result["correctness"] != "PASS" or result["failures"] or len(frozen.traffic) != CALLS:
        raise ValueError("The ten-call combined candidate did not pass its measured checks")
    for state in states:
        check_natural_index(state, sequence.inputs)
    if policy == "dynamic":
        schedules = [read_dynamic_schedule(s) for s in states]
    else:
        schedules = [read_schedule(s, "fine_order") for s in states]
        if any(s["staged_pairs"] != batch - 16 for s in schedules):
            raise ValueError("Unexpected staged pair count")
    if any(s["retired_queries"] != batch * 4 for s in schedules):
        raise ValueError("Unexpected two-row route or unfinished private CQ")
    if study in ("tail-pair", "window-w2-natural", "window-tail-factorial", "cq-credit-flow"):
        from bs20_roster_replay import committed
        proofs["committed_work"] = [
            committed(state, sequence.inputs, counts, resolve_queries=True)
            for state, counts in zip(states, frozen.traffic, strict=True)
        ]
    proofs.update(measured_cold_symbol=MATRIX_SYMBOL, measured_tail_symbol=tail_symbol, donor_phase=0,
                  li_build_fingerprint=launch.source_fingerprint, tail_build_fingerprint=tail_key,
                  li_binary_sha256=sha256(launch.matrix_library),
                  tail_binary_sha256=sha256(tail_library),
                  window_ranks=list(FOUR_WINDOW_RANKS), tail_policy=policy, flow_gate=False,
                  ordered_Index_checked_rows=CALLS*batch, private_CQ_checked_queries=CALLS*batch*4,
                  exact_ID_sets=frozen.exact, traffic=frozen.traffic, schedules=schedules)
    if dedicated_natural:
        from dedicated_post_worker import collect_natural
        proofs.update(li_hot_binary_sha256=sha256(states[0].large_window_build_args[1]), guarded_li=False,
                      measured_scorer=launch.matrix_scorer, natural_phase_arm="off", natural_phase_step_ticks=0,
                      prefetch_pool_tokens=0, terminal_long_row_batches=4, terminal_final_shape="original")
        proofs["row_owned_prefetch"] = row_owned_prefetch
        proofs["private_progress"] = private_progress
        proofs["private_token_cap"] = private_token_cap
        proofs["private_pipeline"] = private_pipeline
        collect_natural(ex, proofs, torch, states, frozen, sequence, config, directory, timed, post_cores)
    if factorial:
        batches = final_batches if credit else (3 if arm in ("three", "both") else 4)
        if any(s.terminal_long_row_batches != batches for s in states):
            raise ValueError("The active tail kernel did not bind the requested heavy-row batch count")
        proofs["terminal_long_row_batches"] = batches
        if credit:
            if any(s.terminal_final_shape != shape for s in states):
                raise ValueError("The active tail kernel did not bind the requested first-batch fraction")
            proofs["terminal_final_shape"] = shape
        if credit and pool:
            from prefetch_cq_admission import read_prefetch_credit
            proofs["prefetch_credit_evidence"] = read_prefetch_credit(states, frozen.traffic)
        needs_clock = (os.environ.get("KVIP_CQ_FLOW_CLOCK") == "1" if credit
                       else os.environ.get("PEER_FLOW_CLOCKS") == "1" and arm in ("off", "both"))
        if needs_clock and proofs["measurement_block"] == 1:
            from flow_bandwidth_diagnostic import collect
            from reporting import atomic_json

            collect(ex, proofs, oracle, torch, states, sequence.inputs, timed)
            atomic_json(Path(directory).parent / "flow_bandwidth_diagnostic.json",
                        proofs["flow_bandwidth_diagnostic"])
    return result


def run(args):
    from large_batch_pair import run as replay
    from packed_hbm import CARDS

    if args.timed != Path(__file__).resolve().parents[4]:
        raise ValueError("LI, tail and replay controller require one clean, pinned checkout")
    if os.environ.get("PEER_MATRIX_STUDY") in ("staged-clocks", "first-wave-visibility", "last-window-pair", "ready-cq-prefix", "window-flow", "window-phase") and args.group != 7:
        raise ValueError("Staged-clock replay requires the G7 input")
    card = os.environ.get("PEER_PHYSICAL_NPU")
    if card not in CARDS or os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != card:
        raise ValueError("Expected a single visible physical NPU matching the selected card 0 through 7")
    if any(os.environ.get(key) for key in ("BS20_ROSTER_ARM", "BS20_ROSTER_FIXED_ROOT", "BS32_STREAM_ARM",
                                           "BS32_STREAM_FIXED_ROOT", "PEER_BS32_LI")):
        raise ValueError("A conflicting LI kernel or ordered GET replay override is set")
    if os.environ.get("BS20_SCORE_DONOR_PHASE", "0") != "0":
        raise ValueError("The B24 comparison requires the original donor rows")
    os.environ["KVIP_LARGE_MATRIX_LI"] = "1"
    args.round, args.cohort, args.arm, args.serial_result = 1, 0, "fused", None
    args.large_window_policy, args.compare_packed_candidate, args.packed_ten = "four-ranks", True, True
    args.captured_score_oracle, args.carry_credit, args.compare_archived_pair = True, False, False
    args.keep_trace, args.reuse_serial_archive, args.window_density = False, None, False
    replay(args)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    def path(value):
        return Path(value).resolve()
    cli.add_argument("timed", type=path)
    cli.add_argument("group", type=int, choices=(10, 4, 17, 7, 2))
    cli.add_argument("batch", type=int, choices=BATCHES)
    cli.add_argument("trace", type=path)
    cli.add_argument("kvaf_root", type=path)
    cli.add_argument("kvaf_server")
    cli.add_argument("prepared", type=path)
    cli.add_argument("output", type=path)
    run(cli.parse_args())
