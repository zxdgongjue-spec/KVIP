# SPDX-License-Identifier: Apache-2.0
"""One restored fixed-Q4 batch per state, ten independent states per measured graph."""

import os
from pathlib import Path
import shutil

import numpy as np

from large_batch_pair import (
    CALLS, LARGE_WINDOW_AIVS, LARGE_WINDOW_FIXED_WIDTHS, WARMUP, TopKSelectionError, check_scores, mutable_buffers,
    read_selected,
)
from reporting import atomic_json

SNAPSHOT_PHASES = ("before_last_window", "after_last_window", "terminal_topk")
SNAPSHOT_HEADER_WORDS = 32
TOPK_COUNT = 2048
TOPK_TOKEN_MASK = np.uint32(0x3fffffff)
TOPK_PADDING = np.uint32(0xffffffff)


def save_topk_snapshots(state, snapshots, output, call_index):
    """Archive the device's three TopK handoffs after graph synchronization."""
    words = snapshots.cpu().numpy().view(np.uint32)
    expected = (state.batch, 4, len(SNAPSHOT_PHASES), SNAPSHOT_HEADER_WORDS + TOPK_COUNT)
    if words.shape != expected:
        raise ValueError(f"Call {call_index}: unexpected TopK snapshots shape {words.shape}")
    headers = words[..., :SNAPSHOT_HEADER_WORDS]
    tagged_ids = words[..., SNAPSHOT_HEADER_WORDS:]
    # Carry the hot/tail tags in the archive, but count duplicates using the
    # same physical IDs that Terminal publishes (without converting padding).
    physical_ids = np.where(tagged_ids == TOPK_PADDING, tagged_ids, tagged_ids & TOPK_TOKEN_MASK)
    rows = []
    for row, q in np.ndindex((state.batch, 4)):
        phases = {}
        for phase, name in enumerate(SNAPSHOT_PHASES):
            header = headers[row, q, phase]
            ids = physical_ids[row, q, phase]
            present = bool(header[0] or header[1])
            record = dict(captured=present)
            if present:
                in_bounds = ids < state.history
                unique, counts = np.unique(ids[in_bounds], return_counts=True)
                repeated = unique[counts > 1]
                record.update(
                    cursor=header[2:4].tolist(), ready=header[8:10].tolist(),
                    cutoff=int(header[4]) & 0xffff, invalid_count=int(np.count_nonzero(~in_bounds)),
                    duplicate_physical_ids=repeated.tolist(),
                    duplicate_logical_ids=state.input_layout[row, repeated].tolist(),
                )
            phases[name] = record
        rows.append(dict(device_request=row, device_q=q, phases=phases))
    folder = output / "topk_snapshots"
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / f"call-{call_index:02d}.npz"
    np.savez_compressed(archive, headers=headers, physical_ids=physical_ids, tagged_ids=tagged_ids,
                        phases=np.asarray(SNAPSHOT_PHASES))
    report = archive.with_suffix(".json")
    atomic_json(report, dict(call_index=call_index, zero_based_indices=True,
                             history=state.history, archive=archive.name, rows=rows))
    return report, rows


class FrozenPackedRound:
    """All invocations start with identical contents at distinct writable addresses."""

    def __init__(self, states, inputs, serial, fused, *, topk_output=None, capture_topk=False):
        self.inputs = inputs
        self.serial = serial
        self.fused = fused
        self.exact = 0
        self.traffic = []
        self.topk_output = Path(topk_output) if topk_output is not None else None
        self.snapshots = {}
        if capture_topk and (not fused or self.topk_output is None):
            raise ValueError("TopK snapshots require a fused packed round and an output directory")
        self.destinations = {}
        seen = set()
        first = states[0]
        # The run_path eager sanity check advanced the first state's map and LRU.
        first.reset()
        for state in states:
            if state.initial is not inputs:
                raise ValueError("Packed states were built from different input captures")
            targets = mutable_buffers(state, fused)
            self.destinations[state] = targets
            persistent = [*targets]
            if fused:
                terminal = state.forward.terminal
                if terminal is None or len(terminal.queue_views) != 4 * state.batch or (
                    np.unique(terminal.queue_views).size != 4 * state.batch
                ):
                    raise ValueError("Missing private per-Q terminal queues")
                workers, jettys = (32, (5 * state.batch + 31) // 32) if state.batch > 16 else (40, 2)
                context = terminal.owner.context
                if (context["worker_count"], context["jettys_per_core"]) != (workers, jettys):
                    raise ValueError("Unexpected packed fused transport geometry")
                if state.lease is not first.lease:
                    raise ValueError("Expected one shared stream-ordered KVAF lease")
                persistent += [state.workspace.topk, state.update.logical_output, terminal.owner.core_status]
                ready = getattr(terminal, "fixed_score_ready", None)
                if ready is not None:
                    persistent.append(ready)
                window_q1_scratch = getattr(terminal, "window_q1_scratch", None)
                if window_q1_scratch is not None:
                    persistent.append(window_q1_scratch)
                early_scratch = getattr(terminal, "early_window_q1_scratch", None)
                if early_scratch is not None:
                    persistent.append(early_scratch)
                if capture_topk:
                    terminal.attach_topk_snapshots()
                    self.snapshots[state] = terminal.topk_snapshots
                    persistent.append(terminal.topk_snapshots)
            else:
                if state.native.owner.session.runtime is not first.native.owner.session.runtime:
                    raise ValueError("Expected one shared strong-serial GET runtime")
                persistent += [state.native.destinations, state.native.counts]
            pointers = {tensor.data_ptr() for tensor in persistent}
            if seen & pointers:
                raise ValueError("Two packed invocations share mutable device state")
            seen.update(pointers)
        # Save only one copy for all ten destinations. The live queue pointers
        # and registered outputs remain bound; queue cursors must never rewind.
        self.template = [tensor.clone() for tensor in self.destinations[first]]
        first.torch.npu.current_stream(first.device).synchronize()

    def reset(self, state):
        for target, initial in zip(self.destinations[state], self.template, strict=True):
            target.copy_(initial)
        if state in self.snapshots:
            self.snapshots[state].zero_()

    def validate(self, state, inputs, index):
        if inputs is not self.inputs or index != len(self.traffic):
            raise ValueError("Unexpected measured packed invocation")
        snapshot_report = None
        if state in self.snapshots:
            snapshot_report, snapshot_rows = save_topk_snapshots(
                state, self.snapshots[state], self.topk_output, index,
            )
        try:
            selected, counts = read_selected(state, inputs, self.fused)
        except TopKSelectionError as error:
            if self.topk_output is not None:
                path = self.topk_output / "topk_failure.json"
                diagnostic = dict(call_index=index, zero_based_indices=True, rows=error.rows)
                if snapshot_report is not None:
                    diagnostic["snapshots"] = str(snapshot_report.relative_to(self.topk_output))
                    for row in error.rows:
                        source = snapshot_rows[row["device_request"] * 4 + row["device_q"]]
                        row["stages"] = source["phases"]
                atomic_json(path, diagnostic)
                print(f"TOPK_FAIL call={index} {error}. Diagnostics: {path}", flush=True)
            raise ValueError(f"Measured call={index}: {error}") from error
        self.exact += check_scores(inputs, selected, self.serial[index])
        state.validate(inputs)
        if self.fused:
            terminal = state.forward.terminal
            scratch = getattr(terminal, "window_q1_scratch", None)
            if scratch is not None:
                # This runs after graph synchronization, outside the device event.
                receipts = scratch[:state.batch, 1:, :5].cpu().numpy()
                ready = receipts[:, :, 0]
                if ready.shape != (state.batch, 4) or not np.all(ready == 1):
                    raise ValueError(f"Call {index}: missing last-window Q1 device completion receipts")
                counts["window_q1_ready_flags"] = int(ready.size)
                if getattr(terminal, "small_window_queries_per_worker", None) == 2:
                    if not np.all(receipts[:, :, 4] == 2):
                        raise ValueError(f"Call {index}: missing BS16 Q2 width receipts")
                    counts["small_window_queries_per_worker"] = 2
                mode = getattr(terminal, "large_window_queries_per_worker", None)
                if mode is not None and mode != 2:
                    counts["window_q_rows_by_width"] = window_q_rows_by_width(receipts[:, :, 4], mode)
            early_scratch = getattr(terminal, "early_window_q1_scratch", None)
            if early_scratch is not None:
                counts["early_window_q1_ready_flags"] = verify_early_window_q1(early_scratch.cpu().numpy(), state.batch)
        self.traffic.append(counts)


def verify_early_window_q1(scratch, batch):
    if scratch.shape != (6 * batch, 32):
        raise ValueError("Unexpected early Q1 scratch shape")
    ready = scratch[:5 * batch].reshape(batch, 5, 32)[:, 1:5, 0]
    posted = scratch[5 * batch:, :2]
    if not np.all(ready == 1) or not np.all(posted == 1):
        raise ValueError("Missing early Q1 query completion or dedicated Service post receipts")
    return int(ready.size)


def middle_window_incremental_cycles(events, lanes):
    """Read maximum per-request advance duration for each middle window."""
    words = np.asarray(events).reshape(-1, 128).copy().view("<u8").reshape(-1, 16)
    if lanes != 2 or len(words) != 4 * lanes:
        raise ValueError("Expected four two-lane Service windows in the BS2 control")
    measured = {}
    for epoch in (1, 2):
        durations = []
        for event in words[epoch * lanes:(epoch + 1) * lanes]:
            if int(event.view("<u4")[5]) != epoch or not 0 < int(event[13]) < int(event[14]):
                raise ValueError(f"Missing BS2 control incremental stamps for W{epoch}")
            durations.append(int(event[14]) - int(event[13]))
        measured[f"w{epoch}"] = max(durations)
    return measured


def measure_middle_window_baseline(ex, state, frozen):
    frozen.reset(state)
    state.rotating.events.zero_()
    state.forward.set_diagnostics(True)
    try:
        state.forward()
        state.torch.npu.current_stream(state.device).synchronize()
    except BaseException as error:
        ex.NativeFetchSession.quarantine("middle_window_baseline_completion_unknown", error)
        raise
    finally:
        state.forward.set_diagnostics(False)
    selected, _ = read_selected(state, frozen.inputs, True)
    check_scores(frozen.inputs, selected, frozen.serial[0])
    state.validate(frozen.inputs)
    return middle_window_incremental_cycles(state.rotating.events.cpu().numpy(), state.rotating.service_lanes)


def window_q_rows_by_width(widths, mode):
    per_row = widths[:, 0]
    if not np.all(widths == per_row[:, None]):
        raise ValueError("Last-window Q receipts disagree on a request's Q width")
    if not np.all(np.isin(per_row, (1, 2, 4))):
        raise ValueError("Last-window Q receipts contain an invalid Q width")
    rows = {str(width): int(np.count_nonzero(per_row == width)) for width in (1, 2, 4)}
    if mode == 0:
        used = sum((4 // int(width)) * count for width, count in rows.items())
        if used > LARGE_WINDOW_AIVS:
            raise ValueError("Automatic last-window Q split exceeds its one-wave AIV budget")
    elif rows[str(LARGE_WINDOW_FIXED_WIDTHS[mode])] != len(per_row):
        raise ValueError("Last-window Q receipts disagree with the requested fixed Q width")
    return rows


def measure_packed(ex, proofs, serial, torch, states, sequence, config, directory, *, fused,
                   large_window_queries_per_worker=None, topk_output=None, score_reassign=False,
                   early_window_q1=False, measure_middle_windows=False):
    from fixed_q4_packed_timing import profile_fixed_graph_batch

    if len(states) != CALLS or len(sequence.rounds) != 1 or config.warmup != WARMUP or config.mode != "bench":
        raise ValueError("Expected a single frozen round, four graph warmups and ten independent measured states")
    capture_topk = (fused and states[0].batch == 32 and large_window_queries_per_worker == 1
                    and os.environ.get("KVIP_A5_BS32_TOPK_SNAPSHOTS") == "1")
    frozen = FrozenPackedRound(states, sequence.inputs, serial, fused,
                               topk_output=topk_output, capture_topk=capture_topk)
    if capture_topk:
        print(f"TOPK_SNAPSHOTS={Path(topk_output) / 'topk_snapshots'}", flush=True)

    def profile(*args, **kwargs):
        result = profile_fixed_graph_batch(*args, batch=states[0].batch,
                                           large_window_queries_per_worker=large_window_queries_per_worker,
                                           score_reassign=score_reassign, early_window_q1=early_window_q1, **kwargs)
        proofs.update(result["packed"])
        return result

    result = ex.measure_replay_batch(torch, states, sequence, config, directory,
                                     fused=fused, profile=profile, frozen=frozen)
    if result["correctness"] == "PASS":
        if len(frozen.traffic) != CALLS:
            raise ValueError("Missing packed-state verification or transport counts")
        if measure_middle_windows:
            proofs["baseline_incremental_cycles_by_window"] = measure_middle_window_baseline(ex, states[0], frozen)
    proofs.update(exact_ID_sets=frozen.exact, traffic=frozen.traffic)
    return result


def save_packed(args, identity, inputs, proofs, workers, scratch_existed):
    checked = CALLS * args.batch * 4
    if proofs["calls"] != CALLS or len(proofs["samples"]) != CALLS:
        raise ValueError("Packed profile did not contain ten complete invocations")
    summary = dict(identity=identity, arm=args.arm, correctness="PASS", get_workers=workers,
                   checked_queries=checked, checked_rows=CALLS * args.batch, full_KV_Index_checked_calls=CALLS,
                   serial_oracle=str(args.serial_result.resolve()),
                   **proofs)
    if not args.keep_trace:
        trace = args.output / "path/diagnose" / f"round-{inputs.source_round}/trace.json"
        trace.unlink(missing_ok=True)
        scratch = args.output / "export_only_prof_dir"
        if args.output.resolve() == Path.cwd() and not scratch_existed and scratch.is_dir() and not scratch.is_symlink():
            shutil.rmtree(scratch)
    atomic_json(args.output / "packed_result.json", summary)
    print(f"CHECK G{args.group} BS{args.batch} {args.arm} TopK_score_vs_strong_serial=PASS "
          f"queries={checked}/{checked} exact_ID_sets={proofs['exact_ID_sets']}/{checked} "
          f"KV_and_Index_rows={CALLS * args.batch}/{CALLS * args.batch} get_workers={workers}")
    print(f"TIMING G{args.group} BS{args.batch} {args.arm} graph_calls={CALLS} "
          f"event_total_us={proofs['graph_event_us']:.2f} graph_mean_us={proofs['graph_mean_us']:.2f} "
          f"LI_mean_us={proofs['mean_us']['LI']:.2f} tail_mean_us={proofs['mean_us']['tail']:.2f}")
