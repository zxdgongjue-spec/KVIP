# SPDX-License-Identifier: Apache-2.0
"""Compare real W2 and W3 Post timing against identical ordered work in one graph."""
import numpy as np

from window_flow_worker import FlowReplay
from window_flow_cq import FINAL_MAGIC

ORDER = ["off", "w3", "w2"]


def completion_clocks(stamps, private_counts, first):
    """All ticks use the device system counter; receipt times are software observations."""
    active = private_counts > 0
    enter = stamps[:, :, 0]
    last = stamps[:, :, 23]
    if (not active.any() or np.any(enter <= 0) or np.any(first[active] < enter[active])
            or np.any(last[active] < first[active]) or np.any(last[active] > stamps[:, :, 10][active])):
        raise ValueError("Missing ordered tail entry, observed first/last private CQ, or exit")
    return dict(tail_enter_tick=int(enter.min()), first_private_cq_tick=int(first[active].min()),
                last_private_cq_tick=int(last[active].max()))


def check_prefetch_retirement(status, counts):
    # These arms leave every prefetch CQE to the ordinary terminal owner.
    # Each nonempty row/window produced exactly one batched, signalled GET.
    if status.ndim != 2 or status.shape[0] != 64 or status.shape[1] < 6:
        raise ValueError("Missing BS32 physical prefetch SQ/CQ status")
    even = status[::2]
    if (not np.array_equal(even[:, 1], counts.sum(axis=1))
            or not np.array_equal(even[:, 3], (counts != 0).sum(axis=1))
            or np.any(even[:, 2]) or np.any(even[:, 0] != FINAL_MAGIC)):
        raise ValueError("Unequal posted and retired prefetch operations or device queue error")


class WindowPhaseReplay(FlowReplay):
    budget_by_arm = dict.fromkeys(ORDER, 1024)
    records_key = "phase_samples"
    build_options = {"window_phase": True}

    def set_control(self, state, label):
        from window_post_phase import set_phase
        set_phase(state, label, self.mhz)

    def window_record(self, state, windows, label, per_q, stamps, first):
        from window_post_phase import read_phase
        check_prefetch_retirement(state.rotating.prefetch_status.cpu().numpy().view(np.uint64), windows)
        record = read_phase(state, windows, label, self.mhz)
        return dict(**record, window_tokens=windows.tolist(), **completion_clocks(stamps, per_q, first))


def measure(ex, proofs, oracle, torch, states, sequence, config, directory, *, timed):
    if (len(states) != 10 or len(set(map(id, states))) != len(states) or config.warmup != 4
            or any(s.batch != 32 or s.lease is not states[0].lease for s in states)):
        raise ValueError("Expected ten independent BS32 states on one lease")
    replay = WindowPhaseReplay(ex, torch, states, sequence, config, directory, oracle, timed)
    # This ordinary allocator run supplies each state's live GET addresses and private reservations.
    # Its timing is not a performance baseline; both timed comparators below use the guarded build.
    replay.run_orders([["off"]], False, reference_arms={"off"}, warmup=0, reference_only=True)
    if replay.reference_address_checks != {1024: len(states)}:
        raise ValueError("Missing live registered source address checks for the reference")
    blocks = replay.run_orders([ORDER, ORDER[::-1]], True, reference_arms=set(), warmup=config.warmup)
    proofs.update(phase_blocks=blocks, captured_work=replay.captured["1024"], images=replay.images,
                  restored_address_checks=replay.reference_address_checks, counter_mhz=float(replay.mhz))
    return dict(correctness="PASS", failures=[])
