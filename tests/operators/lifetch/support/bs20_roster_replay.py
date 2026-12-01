# SPDX-License-Identifier: Apache-2.0
"""Binding, device receipts and same-host ordered-journal checks for BS20."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import numpy as np

if __package__:
    from .bs20_roster import FOCUS, IDLE, SCORE_ARMS, SCORE_GROUPS, duties
else:
    from bs20_roster import FOCUS, IDLE, SCORE_ARMS, SCORE_GROUPS, duties


DUTY_WORDS = 3 * 32
SCORE_END = DUTY_WORDS + 20 * 2 * 32
TRACE_END = SCORE_END + 3 * 20 * 2 * 32


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


@lru_cache(maxsize=2)
def reference(root, group, batch=20):
    prefix = f"bs{batch}"
    cell = Path(root) / f"g{group}/{prefix}/block1/fused"
    rec = json.loads((cell/"packed_result.json").read_bytes())
    path = cell/f"{prefix}-journal.npz"
    if (rec["correctness"] != "PASS" or rec["bs20_arm" if batch == 20 else "bs32_stream_arm"] != "fixed"
            or rec[f"{prefix}_guarded"] or rec[f"{prefix}_journal_sha256"] != sha(path)):
        raise ValueError(f"Expected a verified natural fixed-owner journal in {cell}")
    with np.load(path, allow_pickle=False) as archive:
        journal = {k: archive[k] for k in archive.files}
    return rec, journal


def preflight(args, identity, inputs, pages):
    score_helpers = os.environ.get("BS20_SCORE_HELPERS") == "1"
    groups = SCORE_GROUPS if score_helpers else FOCUS
    arms = SCORE_ARMS if score_helpers else ("fixed", "team", "global")
    ends = (np.max(inputs.query_ends, axis=1) + 127) // 128
    if (os.environ.get("BS20_ROSTER_ARM") not in arms or args.group not in groups or args.batch != 20
            or not args.window_density or not args.captured_score_oracle
            or os.environ["BS20_ROSTER_GROUP"] != str(args.group) or args.large_window_policy != "four-ranks"
            or np.unique(ends).size != 1):
        raise ValueError(f"Expected arms={arms}, groups={groups} with equal-tile BS20 four-window inputs")
    if score_helpers and int(ends[0]) - inputs.geometry["resident"] // 128 < 24:
        raise ValueError("Rolling scoring helpers require at least 24 cold tiles per row")
    root = os.environ.get("BS20_ROSTER_FIXED_ROOT")
    if root:
        from four_rank_controlled import validate_physical_operands
        rec, journal = reference(root, args.group)
        expected = identity
        resumed_native = os.environ.get("BS20_RESUMED_NATIVE")
        if score_helpers and resumed_native:
            expected = dict(identity, native=resumed_native)
        if rec["identity"] != expected:
            raise ValueError("Pinned journal differs in input, host, physical card, SDK, build or protocol")
        validate_physical_operands(journal, inputs, pages)


def bind_ordered(state, records):
    from four_rank_controlled import clear_evidence, extend_state, validate_bound_addresses, window_inputs
    validate_bound_addresses(state, records)
    ids, counts = window_inputs(records, state.batch, state.history)
    extend_state(state, ids, counts)
    clear_evidence(state)


def bind(state, arm):
    phase_base = int(os.environ["BS20_ROSTER_PHASE"])
    if not 0 <= phase_base < 32 or not 0 <= state.roster_index < 10:
        raise ValueError("Invalid phase base or graph state index")
    phase = (phase_base + state.roster_index) % 32
    table = duties(arm, phase)
    if state.batch != 20 or state.rotating.runtime_shape.rounds != 4:
        raise ValueError("Refusing to attach a BS20 roster to a different shape")
    torch = state.torch
    words = state.forward.terminal.workspace.view(torch.int64)
    if words.numel() != 16 or int(words[12].item()) != 0:
        raise ValueError("Expected free terminal binding reserved[5]")
    buf = torch.zeros(TRACE_END, dtype=torch.int32, device=state.device)
    buf[:DUTY_WORDS].copy_(torch.tensor(table, dtype=torch.int32, device=state.device).reshape(-1))
    state.bs20_buffer, state.bs20_duties, state.bs20_phase = buf, table, phase
    words[12] = buf.data_ptr()
    root = os.environ.get("BS20_ROSTER_FIXED_ROOT")
    if root:
        _, records = reference(root, int(os.environ["BS20_ROSTER_GROUP"]))
        bind_ordered(state, records)
        state.bs20_reference = records


def check_owners(events, table):
    e = np.asarray(events, dtype=np.uint64)
    if (e.shape != (4, 20, 16) or not np.all(e[:, :, 3] == 1)
            or not np.all(e[:, :, 2] >> 32 == np.arange(4)[:, None])):
        raise ValueError("Missing or stale row/window completion")
    owners = (e[:, :, 2] & 0xffffffff).tolist()
    if owners[0] != list(range(20)):
        raise ValueError("First-window posting owners changed")
    for w, groups in enumerate(table):
        actual = owners[w+1]
        if len(set(actual)) != 20 or any(actual[r] != g for g, r in enumerate(groups) if r != IDLE):
            raise ValueError(f"Device did not execute scheduled owners in cold window {w+1}")
    return owners


def work_hashes(slots, layout, totals, windows, tails, inputs, pages, *, trace=None, winners=None,
                reservations=None):
    """After retirement sources are erased, but dst[ordinal] and committed Index[dst] survive."""
    from four_rank_controlled import list_digest
    chunks = {}
    queries, ambiguous = {}, []
    for r, (win, tail) in enumerate(zip(windows, tails, strict=True)):
        n = int(totals[r])
        if n != sum(win) + sum(tail) or n > slots.shape[1]:
            raise ValueError("Slot ledger and completed GET counts disagree")
        dst = slots[r, :n]
        if np.any(dst < 0) or np.any(dst >= layout.shape[1]) or np.unique(dst).size != n:
            raise ValueError("Invalid or repeated GET destination in the committed slot ledger")
        token = layout[r, dst]
        if (np.any(token < 0) or np.any(token >= inputs.logical_address_valid.shape[1])
                or not np.all(inputs.logical_address_valid[r, token])):
            raise ValueError("Committed GET destination does not resolve to a captured logical source")
        start = inputs.captured_layout[r]
        inverse = np.empty(len(start), dtype=np.int32)
        inverse[start] = np.arange(len(start), dtype=np.int32)
        records = np.column_stack((inverse[token], token, pages.page_indices[r, token//128],
                                   token % 128 * inputs.geometry["token_bytes"], dst)).astype("<i4")
        off = 0
        for w, count in enumerate(win):
            name = f"r{r}_w{w}"
            chunks[name] = records[off:off+count]
            if reservations is not None:
                reservations[1][name] = chunks[name]
            if trace and not np.array_equal(chunks[name], trace[0][name]):
                raise ValueError(f"{name}: committed ledger differs from pre-retirement GET journal")
            off += count
        chunks[f"r{r}_qall"] = records[off:]
        if reservations is not None:
            starts, journal = reservations
            # The producer ticket retains its actual row-relative slot reservation.
            # Different Qs can win the allocator race in a different order.
            cursor = off
            for begin, size in sorted((int(a), int(n)) for a, n in zip(starts[r], tail, strict=True) if n):
                if size < 0 or begin != cursor:
                    raise ValueError(f"R{r}: private GET reservations overlap or leave a gap")
                cursor += size
            if cursor != n:
                raise ValueError(f"R{r}: private GET reservations do not cover committed work")
            for q, count in enumerate(tail):
                begin = int(starts[r, q]) if count else 0
                key = f"r{r}_q{q}"
                queries[key] = journal[key] = records[begin:begin+count]
        if winners is not None:
            from bs32_stream_work import tail_partition
            partition = tail_partition(records[off:, 0], tail, winners[r])
            if partition is None:
                ambiguous.append(r)
            else:
                for q, begin in enumerate(partition):
                    queries[f"r{r}_q{q}"] = records[off+begin:off+begin+tail[q]]
        if trace:
            journal, starts = trace
            for q, count in enumerate(tail):
                begin = int(starts[r, q])
                if not np.array_equal(records[begin:begin+count], journal[f"r{r}_q{q}"]):
                    raise ValueError(f"R{r} Q{q} terminal ledger differs from direct journal")
    out = {k: list_digest(chunks, kind) for k, kind in (("windows", "w"), ("tail", "q"))}
    if winners is not None or reservations is not None:
        out.update(tail_by_q=None if ambiguous else list_digest(queries, "q"), ambiguous_rows=ambiguous)
    return out


def committed(state, inputs, counts, *, trace=None, resolve_queries=False, reservations=None):
    return work_hashes(state.rotating.change_slots.cpu().numpy(),
                       state.storage.logical_ids[1:, :state.resident].cpu().numpy(),
                       state.rotating.change_count.cpu().numpy(), counts["row_window_prefetch"],
                       counts["row_query_final"], inputs, state.pages, trace=trace, reservations=reservations,
                       winners=state.workspace.topk.cpu().numpy().reshape(state.batch, 4, -1) if resolve_queries else None)


def guard_receipt(state, journal, counts, *, failure_path=None):
    from four_rank_controlled import evidence
    score_helpers = os.environ.get("BS20_SCORE_HELPERS") == "1"
    seen, status = state.frozen_binding[2], state.frozen_binding[4]
    proof = evidence(state.bs20_reference, journal, np.asarray(counts["row_window_prefetch"]),
                     seen.cpu().numpy(), status[:, :, 0].cpu().numpy())
    gate = "ordered_prefetch_match" if score_helpers else "ordered_match"
    if not proof[gate]:
        if failure_path is not None:
            from reporting import atomic_json
            atomic_json(failure_path, proof)
        raise ValueError(f"GET guard {gate}=False, first={proof['first_mismatch']} "
                         f"guard={proof['guard_failures']} membership={proof['window_membership_mismatches']} "
                         f"window={proof['ordered_prefetch_mismatches']} tail={proof['ordered_tail_mismatches']}")
    return proof


def receipt(state, inputs, counts, *, failure_path=None):
    from four_rank_accept_worker import device_journal
    events = state.rotating.events.cpu().numpy().view("<u8")
    out = {"phase": state.bs20_phase, "owners": check_owners(events, state.bs20_duties)}
    if hasattr(state, "bs20_reference"):
        journal = device_journal(state, inputs, state.pages, counts)
        starts = state.forward.terminal.times.cpu().numpy()[:, :, 22]
        out["work"] = committed(state, inputs, counts, trace=(journal, starts))
        out["ordered"] = guard_receipt(state, journal, counts, failure_path=failure_path)
    else:
        out["work"] = committed(state, inputs, counts, resolve_queries=os.environ.get("BS20_SCORE_HELPERS") == "1")
    return out


def clock_inputs(buffer, clocks, events):
    """Decode producer and duty clocks without reading another owner's cache line."""
    if buffer.shape != (TRACE_END,) or buffer.dtype != np.int32:
        raise ValueError(f"Unexpected BS20 clock buffer: {buffer.shape} {buffer.dtype}")
    producer = buffer[DUTY_WORDS:SCORE_END].view("<u8").reshape(20, 2, 16)
    duty = buffer[SCORE_END:].view("<u8").reshape(3, 20, 2, 16)
    score = producer[:, :, 1:10].reshape(20, 2, 3, 3)
    row_clocks = clocks.copy()
    query = row_clocks[64*20:128*20].reshape(20, 4, 16)
    query[:, :, 2] = producer[:, 0, 10, None]
    query[:, :, 3] = duty[-1, :, 0, 2, None]
    for r in range(20):
        start, finish = map(int, query[r, 0, 2:4])
        if not 0 < start <= events[0][r][0] <= events[-1][r][1] <= finish:
            raise ValueError(f"Invalid BS20 LI3 boundary R{r}: start={start} finish={finish} "
                             f"first_service={events[0][r][0]} last_commit={events[-1][r][1]}")
        for w in range(3):
            arrived, joined = map(int, duty[w, r, 1, :2])
            event = events[w+1][r]
            for lane, arrival in enumerate((event[4], arrived)):
                begin, end, ready = map(int, score[r, lane, w])
                if not 0 < begin <= end <= ready <= arrival <= event[1]:
                    raise ValueError(f"Invalid BS20 producer R{r} epoch={w+1} lane={lane}: "
                                     f"begin={begin} end={end} ready={ready} arrival={arrival} commit={event[1]}")
            if not max(events[w][r][1], arrived) <= joined <= event[1]:
                raise ValueError(f"Invalid BS20 duty R{r} epoch={w+1}: arrival={arrived} joined={joined} "
                                 f"previous_commit={events[w][r][1]} commit={event[1]}")
    checks = duty[:, :, 1, :2].transpose(1, 0, 2).tolist()
    spans = {name: score[:, lane, :, :2].tolist() for lane, name in enumerate(("producer_even", "producer_odd"))}
    return row_clocks, score, checks, spans


def diagnostic(state, inputs, counts, li, events, out, score):
    from four_rank_accept_worker import device_journal
    from four_rank_controlled import list_digest
    journal = device_journal(state, inputs, state.pages, counts)
    terminal_stamps = state.forward.terminal.times.cpu().numpy()
    committed(state, inputs, counts, trace=(journal, terminal_stamps[:, :, 22]))
    guard = (guard_receipt(state, journal, counts, failure_path=out/"bs20-guard-diagnostic-failed.json")
             if hasattr(state, "bs20_reference") else None)
    path = out/"bs20-journal.npz"
    np.savez_compressed(path, **journal)
    owners = check_owners(events, state.bs20_duties)
    mhz = li["clock_mhz"]
    origin = min(q[2] for row in li["per_query_cycle_stamps"] for q in row)
    winners = state.workspace.topk.cpu().numpy().reshape(20, -1)
    group_us = [0.]*32
    rows = []
    for w in range(3):
        for r in range(20):
            e = events[w+1][r]
            ready = int(score[r, :, w, 2].max())
            begin = score[r, :, w, 0]
            if not origin <= ready <= e[1]:
                raise ValueError(f"Invalid producer clock R{r} cold window {w+1}")
            eligible = max(ready, events[w][r][1])
            useful = bool(np.isin(journal[f"r{r}_w{w+1}"][:, 0], winners[r]).any())
            if useful and not eligible <= e[11] <= e[1]:
                raise ValueError("Useful GET doorbell outside eligible service")
            group_us[owners[w+1][r]] += (e[1]-e[13])/mhz
            rows.append(dict(row=r, window=w+1, group=owners[w+1][r], ready_us=(ready-origin)/mhz,
                             primary_prefix_score_us=[(int(end)-int(start))/mhz for start, end in score[r, :, w, :2]],
                             after_primary_prefix_to_ready_us=[(int(join)-int(end))/mhz for end, join in score[r, :, w, 1:]],
                             score_begin_minus_prior_commit_us=[(int(t)-events[w][r][1])/mhz for t in begin],
                             score_ready_to_useful_post_us=(e[11]-ready)/mhz if useful else None,
                             eligible_to_useful_post_us=(e[11]-eligible)/mhz if useful else None))
    result = dict(bs20_arm=state.large_window_launch.bs20_arm, bs20_guarded=hasattr(state, "bs20_reference"),
                bs20_journal_sha256=sha(path), bs20_window_sha256=list_digest(journal, "w"),
                bs20_tail_sha256=list_digest(journal, "q"), bs20_clocks=rows, bs20_window_us_by_group=group_us)
    if os.environ.get("BS20_SCORE_HELPERS") == "1":
        result["separate_terminal_query_stamps"] = terminal_stamps.tolist()
        result["separate_staged_final_markers"] = state.forward.terminal.li_ready[:, :4, 0].cpu().tolist()
    if guard is not None:
        result["bs20_direct_control"] = guard
    return result
