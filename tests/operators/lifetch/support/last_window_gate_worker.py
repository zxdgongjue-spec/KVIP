# SPDX-License-Identifier: Apache-2.0
"""BS32 G7: toggle one gate in one captured graph, preserving its four-window and private GETs."""
from contextlib import ExitStack
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
from statistics import mean, median

import numpy as np

from bs20_roster_replay import bind_ordered
from bs20_stage_candidate import attach, read_schedule
from bs20_stage_compare import address_digest
from fixed_q4_packed_worker import FrozenPackedRound
from four_rank_accept_worker import device_journal
from four_rank_controlled import clear_evidence, controlled_build, evidence, list_digest
from large_batch_pair import KERNEL_SUFFIX
from large_two_cold import MATRIX_SYMBOL


def relative_offsets(traffic, absolute):
    """Slot reservations can complete in a different Q order on each original row."""
    counts = np.asarray(traffic["row_query_final"])
    begin = np.asarray(traffic["row_window_prefetch"]).sum(axis=1)
    starts = np.asarray(absolute, dtype=np.int64)
    if counts.shape != (32, 4) or starts.shape != counts.shape or begin.shape != (32,) or np.any(counts < 0):
        raise ValueError("Invalid BS32 reservation records")
    offsets = np.where(counts > 0, starts - begin[:, None], 0)
    for row in range(32):
        next_slot = 0
        for start, size in sorted((int(a), int(n)) for a, n in zip(offsets[row], counts[row], strict=True) if n):
            if start != next_slot:
                raise ValueError(f"R{row} has a gap or overlap in the performed private reservation")
            next_slot += size
    return offsets.astype("<i4")


def descriptor(state, traffic, journal):
    layout = hashlib.sha256()
    for tensor in (state.storage.logical_ids[1:], state.storage.hot_valid[1:]):
        layout.update(tensor.cpu().contiguous().numpy().tobytes())
    route = read_schedule(state, "fine_order")
    ev = state.rotating.events.cpu().numpy().view("<u8")
    if (ev.shape[:2] != (4, 32) or not np.all((ev[:, :, 3] & 0xffffffff) == 1)
            or not np.all(ev[:, :, 2] >> 32 == np.arange(4)[:, None])):
        raise ValueError("Window owners or completion markers missing from the recorded route")
    route["post_owners_per_window"] = (ev[:, :, 2] & 0xffffffff).tolist()
    schedule = json.dumps(route, sort_keys=True, separators=(",", ":")).encode()
    address = address_digest(state, np.asarray(traffic["row_query_final"]), state.forward.terminal.times.cpu().numpy())
    return dict(windows=list_digest(journal, "w"), tail_by_q=list_digest(journal, "q"),
                complete_index=layout.hexdigest(), wqe_addresses_and_private_queues=address,
                schedule=hashlib.sha256(schedule).hexdigest())


def first_private_sample(stamps, first_success, counts, schedule, mhz):
    """Measure software-observed first private CQ after the first Post returns."""
    counts = np.asarray(counts)
    first = np.asarray(first_success, dtype=np.int64)
    if (counts.shape != (32, 4) or first.shape != counts.shape or stamps.shape[:2] != counts.shape
            or not 0 < mhz < float("inf") or np.any(counts < 0)):
        raise ValueError("Invalid BS32 private first-CQ diagnostic")
    mask = counts > 0
    if not mask.any() or np.any(first[~mask]):
        raise ValueError("Missing live private streams or a first CQ on an empty stream")
    posted = np.asarray(stamps[:, :, 4], dtype=np.int64)
    exits = np.asarray(stamps[:, :, 10], dtype=np.int64)
    last = np.asarray(stamps[:, :, 23], dtype=np.int64)
    if (np.any(posted[mask] <= 0) or np.any(first[mask] < posted[mask]) or
            np.any(last[mask] < first[mask]) or np.any(exits[mask] < last[mask])):
        raise ValueError("A nonempty private stream lacks ordered Post, first CQ, last CQ or exit")
    # Select the last-finishing team, then its last private completion.
    # Keep ambiguous or empty critical streams out of the critical-Q aggregate.
    teams = schedule["pairs"]
    if len(teams) != 16 or sorted(r for team in teams for r in team) != list(range(32)):
        raise ValueError("Incomplete fixed two-row schedule")
    closing = [team for team in teams if exits[team].max() == exits.max()]
    critical = None
    if len(closing) == 1:
        rows = closing[0]
        latest = np.where(mask[rows], last[rows], -1)
        holders = np.argwhere(latest == latest.max())
        if latest.max() > 0 and len(holders) == 1:
            i, q = holders[0]
            r = rows[i]
            critical = float(first[r, q] - posted[r, q]) / mhz
    success = first[mask]
    post = posted[mask]
    return dict(q_count=int(mask.sum()), post_to_first_cq_us=((success - post) / mhz).tolist(),
                earliest_private_success_from_first_post_us=float(success.min() - post.min()) / mhz,
                last_post_to_first_success_us=float(success.min() - post.max()) / mhz,
                critical_team_last_private_stream_first_wait_us=critical)


def capture_original(states, inputs, frozen, stream, quarantine):
    journals, offsets, work = [], [], []
    for n, state in enumerate(states):
        frozen.reset(state)
        state.forward.set_diagnostics(True)
        state.forward.events_src.fill_(-1)
        state.forward.events_dst.fill_(-1)
        state.forward.terminal.times.zero_()
        try:
            state.forward()
            stream.synchronize()
            state.check_completion()
        except BaseException as error:
            quarantine("last_window_original_execution_uncertain", error)
            raise
        frozen.validate(state, inputs, n)
        traffic = frozen.traffic[-1]
        journal = device_journal(state, inputs, state.pages, traffic)
        journals.append(journal)
        offsets.append(relative_offsets(traffic, state.forward.terminal.times.cpu().numpy()[:, :, 22]))
        work.append(descriptor(state, traffic, journal))
        frozen.reset(state)
    stream.synchronize()
    return journals, offsets, work


def paired_profile(events, scope, elapsed_us, gate_symbol, tail_symbol):
    from fixed_q4_packed_timing import _profile_result
    from large_batch_pair import fixed_stage_records, fixed_invocation_intervals

    spans = [e for e in events if e.get("ph") == "X" and e.get("name") == scope]
    if len(spans) != 1:
        raise ValueError("Missing unique paired graph profiler scope")
    origin = Decimal(str(spans[0]["ts"]))
    stop = float(spans[0]["dur"])
    pattern = re.compile(re.escape(gate_symbol) + KERNEL_SUFFIX, re.I)
    ordinary, gates = [], []
    for e in events:
        if e.get("ph") != "X" or not pattern.fullmatch(e.get("name", "")):
            ordinary.append(e)
            continue
        a = float(Decimal(str(e["ts"])) - origin)
        b = a + float(e.get("dur", 0))
        category = e.get("cat", "").lower()
        task = str((e.get("args") or {}).get("Task Type", "")).upper()
        hardware = ("kernel" in category or task.startswith("KERNEL") or task in ("AIV", "AI_VECTOR_CORE", "AI_CORE"))
        if hardware and not any(k in category for k in ("cpu", "annotation", "runtime", "python")) and b > 0 and a < stop:
            if not 0 <= a < b <= stop:
                raise ValueError("Gate kernel crosses the official graph scope")
            gates.append((a, b))
    cold_tail = dict(fused=True, batch=32, expected_li23=MATRIX_SYMBOL, expected_tail=tail_symbol)
    result = _profile_result(ordinary, scope, elapsed_us, calls=10, **cold_tail)
    rows = fixed_stage_records(ordinary, scope, strict_bounds=True, **cold_tail)
    gates.sort()
    if len(gates) != 10:
        raise ValueError(f"Expected ten single-AIV gate launches in the profiled graph, found {len(gates)}")
    samples = result["packed"]["samples"]
    for i, ((a, b), sample) in enumerate(zip(gates, samples, strict=True)):
        previous = gates[i-1][1] if i else -float("inf")
        following = gates[i+1][0] if i+1 < len(gates) else float("inf")
        inputs = {"LI23": [r for r in rows["LI23"] if previous <= r[0] < a],
                  "tail": [r for r in rows["tail"] if b <= r[0] < following]}
        intervals = fixed_invocation_intervals(inputs, f"{scope}/gate{i}")
        cold_end = intervals["LI23"][0][1]
        if cold_end > a:
            raise ValueError("A gate overlapped the LI that supplies its W4 queues")
        sample.update(gate=b-a, post_li_span=intervals["tail"][0][1]-cold_end)
        sample["inter_kernel_gap"] -= b-a
        if sample["inter_kernel_gap"] < -0.002:
            raise ValueError("Gate does not fit in the invocation's LI-to-tail interval")
        # Also include the gate as an observed device interval in the raw profile.
        prof = result["samples"][i]
        prof["intervals_us"]["gate"] = [(a,b)]
        prof["stages_us"]["gate"] = b-a
        prof["inter_kernel_gap_us"] -= b-a
    result["accounting"]["intervals_us"]["gate"] = gates
    for k in ("gate", "post_li_span", "inter_kernel_gap"):
        result["packed"]["mean_us"][k] = mean(s[k] for s in samples)
        result["packed"]["p50_us"][k] = median(s[k] for s in samples)
    return result


class OfficialGraph:
    """Count actual submissions by the device-event profiler."""
    def __init__(self, graph):
        self.graph = graph
        self.submitted = 0
        self.retired = 0

    def replay(self):
        if self.submitted:
            raise RuntimeError("Profiler requested a second official graph submission")
        self.submitted += 1
        self.graph.replay()

    def completed(self):
        if self.submitted != 1 or self.retired:
            raise RuntimeError("Invalid event synchronization for the official graph")
        self.retired += 1


def measure(ex, proofs, oracle, torch, states, sequence, config, directory, *, timed, retire_prefix=False):
    from large_matrix_worker import sha256
    from large_two_cold import build
    if retire_prefix:
        import ready_prefix as gate_driver
    else:
        import last_window_gate as gate_driver
    from performance import profile_graph_batch

    if (len(states) != 10 or len({id(s) for s in states}) != 10 or config.warmup != 4
            or any(s.batch != 32 or s.lease is not states[0].lease for s in states)):
        raise ValueError("Expected ten independent BS32 states on one lease")
    inputs = sequence.inputs
    stream = torch.npu.current_stream(states[0].device)
    frozen = FrozenPackedRound(states, inputs, oracle, True)
    journals, offsets, original = capture_original(states, inputs, frozen, stream, ex.NativeFetchSession.quarantine)
    counts = [t["row_query_final"] for t in frozen.traffic]
    guarded = controlled_build(build)(*states[0].large_window_build_args)
    if not guarded.matrix_li or not guarded.frozen_guard_sha256:
        raise ValueError("Ordered matrix LI build did not bind the recorded input membership guard")
    for state, journal in zip(states, journals, strict=True):
        state.large_window_launch = guarded
        bind_ordered(state, journal)
    tail_symbol, tail_key = attach(states, timed, "fine_order", final_counts=counts, ready_prefix=retire_prefix)
    private_mhz = states[0].forward.calibrate_counter_mhz() if retire_prefix else None
    for state, off in zip(states, offsets, strict=True):
        state._bs20_stage_guard[:, :, 1].copy_(torch.from_numpy(off).to(state.device))
    gate = gate_driver.attach(states, timed, guarded)
    binaries = dict(li_binary_sha256=sha256(guarded.matrix_library), tail_binary_sha256=sha256(
                    states[0]._bs20_stage_libraries[-1]._name), gate_binary_sha256=gate.binary_sha256)
    def restore():
        gate.reset()
        for state in states:
            frozen.reset(state)
            clear_evidence(state)
            state._bs20_stage_guard[:, :, 2:].zero_()
            if retire_prefix:
                state._bs32_first_private_tick.zero_()
        stream.synchronize()

    def finish():
        stream.synchronize()
        for state in states:
            state.check_completion()

    gate.set_enabled(False)
    restore()
    graph = torch.npu.NPUGraph()
    capture = torch.npu.Stream()
    pending = False
    proofs.update(captured_work=original, gate_blocks=[], **binaries)
    try:
        pending = True
        with ExitStack() as scopes:
            scopes.enter_context(states[0].lease.capture_scope())
            scopes.enter_context(torch.npu.stream(capture))
            with torch.npu.graph(graph, stream=capture):
                for state in states:
                    state.forward()
        capture.synchronize()
        pending = False
        if hasattr(states[0].lease, "retain_graph"):
            states[0].lease.retain_graph(graph)
        for num, order in enumerate((("off","on"), ("on","off")), 1):
            block = dict(order=list(order))
            for label in order:
                gate.set_enabled(label == "on")
                for _ in range(config.warmup):
                    restore()
                    pending = True
                    graph.replay()
                    finish()
                    pending = False
                    gate.records()
                restore()
                pending = True
                measured = OfficialGraph(graph)
                try:
                    m = profile_graph_batch(torch, measured, calls=10, stream=stream, transport="urma",
                        folder=Path(directory)/f"pair{num}"/label, result_parser=lambda events, scope, elapsed:
                        paired_profile(events, scope, elapsed, gate_driver.SYMBOL, tail_symbol))
                except BaseException:
                    # Preserve profiler/decoder failures after a completed graph and validated transport.
                    if measured.retired:
                        finish()
                        pending = False
                    elif measured.submitted == 0:
                        pending = False
                    raise
                finish()
                pending = False
                observed = gate.records()
                if (measured.submitted, measured.retired) != (1, 1):
                    raise ValueError("The official ten-call graph did not retire inside its profiler event pair")
                if any(r["enabled"] != (label == "on") for call in observed for r in call):
                    raise ValueError("Device read a gate flag different from the requested arm")
                frozen.traffic.clear()
                work = []
                private = []
                prefetch_receipts = []
                for n, (state, journal) in enumerate(zip(states, journals, strict=True)):
                    frozen.validate(state, inputs, n)
                    traffic = frozen.traffic[-1]
                    actual = device_journal(state, inputs, state.pages, traffic)
                    proof = evidence(journal, actual, np.asarray(traffic["row_window_prefetch"]),
                                     state.frozen_binding[2].cpu().numpy(), state.frozen_binding[4][:,:,0].cpu().numpy())
                    bad_slots = np.argwhere(state._bs20_stage_guard.cpu().numpy()[:, :, 2] != 0)
                    if not proof["ordered_match"] or bad_slots.size:
                        raise ValueError(f"Block {num} {label} state {n}: first_GET={proof['first_mismatch']} "
                                         f"bad_private_row_Q={bad_slots[:1].tolist()} window_guard_failures="
                                         f"{proof['guard_failures']} membership_mismatches={proof['window_membership_mismatches']}")
                    current = descriptor(state, traffic, actual)
                    changed = [k for k in current if current[k] != original[n][k]]
                    if changed:
                        raise ValueError(f"Block {num} {label} state {n}: changed {changed}; "
                                         f"actual={current[changed[0]]} original={original[n][changed[0]]}")
                    work.append(current)
                    if retire_prefix:
                        # The even lease view belongs to the row's prefetch queue.
                        # Preserve the per-call device status after the ordinary Q2 retirement.
                        status = state.rotating.prefetch_status.cpu().numpy().view(np.uint64)
                        prefetch_receipts.append(status[::2, [1, 3, 5, 2, 0]].tolist())
                        private.append(first_private_sample(state.forward.terminal.times.cpu().numpy(),
                            state._bs32_first_private_tick[:, :, 0].cpu().numpy(), traffic["row_query_final"],
                            read_schedule(state, "fine_order"), private_mhz))
                block[label] = dict(**m["packed"], **binaries, gate_records=observed, work=work,
                                    correctness="PASS", checked_queries=1280, checked_rows=320,
                                    graph_protocol=dict(captured_graphs=1, calls_per_graph=10, independent_states=10,
                                        official_graph_submissions=measured.submitted, device_event_pairs=1,
                                        warmup_graph_submissions=config.warmup, profiled_calls=len(m["packed"]["samples"])))
                if retire_prefix:
                    block[label].update(private_first=private, private_clock_mhz=private_mhz,
                                        prefetch_final_receipts=prefetch_receipts)
            proofs["gate_blocks"].append(block)
        proofs.update(checked_queries=1280, checked_rows=320, li_build_fingerprint=guarded.source_fingerprint,
                      tail_build_fingerprint=tail_key, shared_capture=True, measured_graphs=4, input_journals=10)
        return dict(correctness="PASS", failures=[])
    except BaseException as error:
        if pending:
            ex.NativeFetchSession.quarantine("last_window_pair_completion_uncertain", error)
        raise
    finally:
        if not pending:
            graph.reset()
