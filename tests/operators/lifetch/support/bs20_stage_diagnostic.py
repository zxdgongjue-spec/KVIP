# SPDX-License-Identifier: Apache-2.0
"""Read official GET receipts before an optional untimed replay of the same graph."""
import copy
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np


def signatures(states, frozen, schedules):
    from bs20_stage_compare import address_digest
    calls = []
    for state, traffic, rec, schedule in zip(states, frozen.traffic, frozen.roster_checks, schedules, strict=True):
        counts = np.asarray(traffic["row_query_final"])
        ts = state.forward.terminal.times.cpu().numpy()
        if not np.array_equal(counts, ts[:,:,20]):
            raise ValueError("Terminal GET count differs from the device journal")
        ordered = rec["ordered"]
        calls.append((rec["phase"],rec["owners"],schedule,ordered["actual_window_sha256"],
                      ordered["actual_final_sha256"],address_digest(state,counts,ts)))
    return calls


def missing_stage_clocks(state, schedule, arm):
    ts = state.forward.terminal.times.cpu().numpy()
    rows = [r for pair in schedule["pairs"] for r in pair]
    slots = (2,3,14,15,24) if arm=="fine_order" else (2,3,14,24)
    return any(np.any(ts[rows,:,slot] == 0) for slot in slots)


@contextmanager
def collect_at_validation_end(torch, states, frozen, arm, index_workers, read_schedule, proof):
    """Observe this arm's capture and collect clocks after the ten official validations."""
    from bs20_stage_compare import guarded_calls
    if len(states) != 10:
        raise ValueError("Expected ten states sharing one capture lease")
    lease = states[0].lease
    if any(s.lease is not lease for s in states):
        raise ValueError("Expected ten states sharing one capture lease")
    graph = None
    original_retain = getattr(lease, "retain_graph", None)
    official_validate = frozen.validate

    def on_capture(captured):
        nonlocal graph
        if graph is not None:
            raise ValueError("Strict pair captured multiple graphs for one timed arm")
        if original_retain is not None:
            original_retain(captured)
        graph = captured

    def validate(state, inputs, ordinal):
        official_validate(state, inputs, ordinal)
        if ordinal != len(states)-1:
            return
        if graph is None:
            raise ValueError("Strict pair received no captured graph for this timed arm")
        schedules = [read_schedule(s,arm) for s in states]
        proof["scheduling"] = schedules
        detail = frozen
        separate = bool(index_workers) or any(missing_stage_clocks(s, sched, arm)
                                             for s,sched in zip(states,schedules,strict=True))
        if separate:
            expected = signatures(states, frozen, schedules)
            stream = torch.npu.current_stream(states[0].device)
            detail = copy.copy(frozen)
            del detail.validate  # The second ledger uses the original class validator.
            detail.traffic, detail.roster_checks = [], []
            detail.stream_work, detail.stream_controls, detail.exact = [], [], 0
            for s in states:
                frozen.reset(s)
                s.forward.set_diagnostics(True)
                s.forward.terminal.times.zero_()
                if index_workers:
                    probe = s._bs20_index_probe
                    if probe.numel()!=16*(1+s.batch*4) or int(probe[0].item()) != index_workers:
                        raise ValueError("Unexpected Index clock mailbox or worker setting")
                    probe[1:].zero_()
                    probe[0] = index_workers | 16
            stream.synchronize()
            # The outer replay validator quarantines the lease on an uncertain completion.
            graph.replay()
            stream.synchronize()
            for idx, s in enumerate(states):
                s.check_completion()
                detail.validate(s, inputs, idx)
            actual = [read_schedule(s,arm) for s in states]
            if signatures(states,detail,actual)!=expected:
                raise ValueError("Diagnostic replay changed a route, four-window list, ordered final GET, address or private queue")
        proof["stage_calls"] = guarded_calls(states, detail.traffic, detail.roster_checks, schedules, arm,
                                             index_workers=index_workers)
        proof["stage_evidence"] = dict(source="additional_untimed_same_graph" if separate else "official_guard_journal",
                                       official_submissions=1, additional_untimed_submissions=int(separate),
                                       matched_states=10, matched_GET_address_and_route_calls=10 if separate else None)
        if index_workers:
            for s in states:
                s._bs20_index_probe[0] = index_workers
    # The archived capture code passes its actual graph to the optional lease hook.
    # Scope both callbacks to this measurement so consecutive arms cannot share a graph.
    with patch.object(lease, "retain_graph", on_capture, create=True), patch.object(frozen, "validate", validate):
        yield


def index_envelope(words, rows, timestamps, frequency, workers):
    words = np.asarray(words, dtype=np.int64)
    batch = len(timestamps)
    if words.shape!=(16*(1+4*batch),) or int(words[0])!=16+workers:
        raise ValueError("Missing detailed same-kernel Index probe")
    data = words[16:].reshape(batch,4,16)
    first, second = rows
    if np.any(data[second]) or np.any(data[first,:,2:]):
        raise ValueError("Index probe wrote outside the four paired first-row private cache lines")
    enter, leave = data[first,:,0], data[first,:,1]
    lower = np.maximum(timestamps[first,:,4], timestamps[second,:,4])
    upper = np.minimum(timestamps[first,:,10], timestamps[second,:,10])
    if np.any(enter<=0) or np.any(enter<lower) or np.any(leave<=enter) or np.any(leave>upper):
        raise ValueError("Complete Index clock interval is invalid or outside the query lifetime")
    for row in rows:
        starts, ends = timestamps[row,:,8], timestamps[row,:,16]
        active = starts != 0
        if not np.array_equal(active,ends != 0) or np.any(enter[active] > starts[active]) or np.any(ends[active] > leave[active]):
            raise ValueError("Full Index interval does not enclose the worker's recorded Index execution")
    return dict(team_join_span_us=(int(leave.max())-int(enter.min()))/frequency,
                by_q_us=((leave-enter)/frequency).tolist())
