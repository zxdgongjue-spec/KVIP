# SPDX-License-Identifier: Apache-2.0
"""Measure the combined fixed-Q4 candidate on the original large-batch captures."""
import argparse
import hashlib
import os
from pathlib import Path

from bs20_stage_candidate import BATCHES, attach, read_schedule
from bs20_tail_recovery import check_natural_index
from fixed_q4_packed_timing import profile_fixed_graph_batch
from fixed_q4_packed_worker import FrozenPackedRound
from large_batch_pair import CALLS, WARMUP


class MatrixTopKPairRound(FrozenPackedRound):
    def __init__(self, *args):
        super().__init__(*args)
        self.work = []

    def validate(self, state, inputs, index):
        from bs20_roster_replay import committed

        super().validate(state, inputs, index)
        self.work.append(committed(state, inputs, self.traffic[-1]))


def sha256(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def measurement_block(directory, group, batch):
    folder = Path(directory)
    if (folder.name != "fused" or folder.parent.name not in ("block1", "block2")
            or folder.parents[1].name != f"bs{batch}" or folder.parents[2].name != f"g{group}"):
        raise ValueError(f"Expected the original two-block directory layout, got {directory}")
    return int(folder.parent.name[-1])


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
    tail_symbol, tail_key = attach(states, timed, "fine_order")
    if tail_symbol != f"v9_parallel_terminal_large_bs{batch}_fine_order":
        raise ValueError(f"Unexpected measured tail: {tail_symbol}")
    if any(getattr(s, "_bs20_flow", None) is not None or s._bs20_stage_guard is not None for s in states):
        raise ValueError("The combined candidate requires natural GETs and an ungated tail")
    # FrozenPackedRound validates the TopK score, all selected KV bytes, per-Q
    # transport receipts, slot mappings and private queue isolation for every call.
    paired_topk = os.environ.get("PEER_LI_TOPK_PAIR") == "1"
    round_class = MatrixTopKPairRound if paired_topk else FrozenPackedRound
    frozen = round_class(states, sequence.inputs, oracle, True)

    def profile(*args, **kwargs):
        measurement = profile_fixed_graph_batch(*args, batch=batch, expected_li23=MATRIX_SYMBOL,
                                                 expected_tail=tail_symbol, **kwargs)
        proofs.update(measurement["packed"])
        return measurement

    result = ex.measure_replay_batch(torch, states, sequence, config, directory,
                                     fused=True, profile=profile, frozen=frozen)
    if result["correctness"] != "PASS" or result["failures"] or len(frozen.traffic) != CALLS:
        raise ValueError("The ten-call combined candidate did not pass its measured checks")
    for state in states:
        check_natural_index(state, sequence.inputs)
    schedules = [read_schedule(s, "fine_order") for s in states]
    if any(s["retired_queries"] != batch * 4 or s["staged_pairs"] != batch - 16 for s in schedules):
        raise ValueError("Unexpected two-row route or unfinished private CQ")
    proofs.update(measured_cold_symbol=MATRIX_SYMBOL, measured_tail_symbol=tail_symbol, donor_phase=0,
                  li_build_fingerprint=launch.source_fingerprint, tail_build_fingerprint=tail_key,
                  li_binary_sha256=sha256(launch.matrix_library),
                  tail_binary_sha256=sha256(states[0]._bs20_stage_libraries[-1]._name),
                  window_ranks=list(FOUR_WINDOW_RANKS), tail_policy="fine_order", flow_gate=False,
                  ordered_Index_checked_rows=CALLS*batch, private_CQ_checked_queries=CALLS*batch*4,
                  exact_ID_sets=frozen.exact, traffic=frozen.traffic, schedules=schedules)
    if paired_topk:
        proofs.update(li_skip_unchanged_topk=launch.skip_unchanged_topk, li_cold_key_ahead=launch.cold_key_ahead,
                      li_cold_page_pipe=launch.cold_page_pipe,
                      ordered_row_work=frozen.work)
    return result


def run(args):
    from large_batch_pair import run as replay

    if args.timed != Path(__file__).resolve().parents[4]:
        raise ValueError("LI, tail and replay controller require one clean, pinned checkout")
    card = os.environ.get("PEER_PHYSICAL_NPU")
    if card not in ("0", "3", "7") or os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != card:
        raise ValueError("Expected one matching physical card, B20 NPU0/NPU7 or B24 NPU3")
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
