# SPDX-License-Identifier: Apache-2.0
"""Binding, device receipts and same-host ordered-journal checks for BS20."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from bs20_roster import FOCUS, IDLE, duties


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


@lru_cache(maxsize=2)
def reference(root, group):
    cell = Path(root) / f"g{group}/bs20/block1/fused"
    rec = json.loads((cell/"packed_result.json").read_bytes())
    path = cell/"bs20-journal.npz"
    if (rec["correctness"] != "PASS" or rec["bs20_arm"] != "fixed" or rec["bs20_guarded"]
            or rec["bs20_journal_sha256"] != sha(path)):
        raise ValueError(f"Expected a verified natural fixed-owner journal in {cell}")
    with np.load(path, allow_pickle=False) as archive:
        journal = {k: archive[k] for k in archive.files}
    return rec, journal


def preflight(args, identity, inputs, pages):
    if (args.group not in FOCUS or args.batch != 20 or not args.window_density or not args.captured_score_oracle
            or os.environ["BS20_ROSTER_GROUP"] != str(args.group) or args.large_window_policy != "four-ranks"
            or len(set((np.max(inputs.query_ends, axis=1)+127)//128)) != 1):
        raise ValueError("Duty experiment requires an equal-tile G2/G7 BS20 four-window capture")
    root = os.environ.get("BS20_ROSTER_FIXED_ROOT")
    if root:
        from four_rank_controlled import validate_physical_operands
        rec, journal = reference(root, args.group)
        if rec["identity"] != identity:
            raise ValueError("Pinned journal differs in input, host, physical card, SDK, build or protocol")
        validate_physical_operands(journal, inputs, pages)


def bind(state, arm):
    from four_rank_controlled import clear_evidence, extend_state, validate_bound_addresses, window_inputs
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
    buf = torch.zeros(3*32 + 20*2*32, dtype=torch.int32, device=state.device)
    buf[:96].copy_(torch.tensor(table, dtype=torch.int32, device=state.device).reshape(-1))
    state.bs20_buffer, state.bs20_duties, state.bs20_phase = buf, table, phase
    words[12] = buf.data_ptr()
    root = os.environ.get("BS20_ROSTER_FIXED_ROOT")
    if root:
        _, records = reference(root, int(os.environ["BS20_ROSTER_GROUP"]))
        validate_bound_addresses(state, records)
        ids, counts = window_inputs(records, 20, state.history)
        extend_state(state, ids, counts)
        clear_evidence(state)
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


def work_hashes(slots, layout, totals, windows, tails, inputs, pages, *, trace=None):
    """After retirement sources are erased, but dst[ordinal] and committed Index[dst] survive."""
    from four_rank_controlled import list_digest
    chunks = {}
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
            if trace and not np.array_equal(chunks[name], trace[0][name]):
                raise ValueError(f"{name}: committed ledger differs from pre-retirement GET journal")
            off += count
        chunks[f"r{r}_qall"] = records[off:]
        if trace:
            journal, starts = trace
            for q, count in enumerate(tail):
                begin = int(starts[r, q])
                if not np.array_equal(records[begin:begin+count], journal[f"r{r}_q{q}"]):
                    raise ValueError(f"R{r} Q{q} terminal ledger differs from direct journal")
    return {k: list_digest(chunks, kind) for k, kind in (("windows", "w"), ("tail", "q"))}


def committed(state, inputs, counts, *, trace=None):
    return work_hashes(state.rotating.change_slots.cpu().numpy(),
                       state.storage.logical_ids[1:, :state.resident].cpu().numpy(),
                       state.rotating.change_count.cpu().numpy(), counts["row_window_prefetch"],
                       counts["row_query_final"], inputs, state.pages, trace=trace)


def receipt(state, inputs, counts):
    from four_rank_accept_worker import device_journal
    from four_rank_controlled import evidence
    events = state.rotating.events.cpu().numpy().view("<u8")
    out = {"phase": state.bs20_phase, "owners": check_owners(events, state.bs20_duties),
           "work": committed(state, inputs, counts)}
    if hasattr(state, "bs20_reference"):
        actual = device_journal(state, inputs, state.pages, counts)
        seen, status = state.frozen_binding[2], state.frozen_binding[4]
        proof = evidence(state.bs20_reference, actual, np.asarray(counts["row_window_prefetch"]),
                         seen.cpu().numpy(), status[:, :, 0].cpu().numpy())
        if not proof["ordered_match"]:
            raise ValueError(f"Cold-window membership, source/order/slot or tail differs: {proof}")
        out["ordered"] = proof
    return out


def diagnostic(state, inputs, counts, li, events, out):
    from four_rank_accept_worker import device_journal
    from four_rank_controlled import list_digest
    journal = device_journal(state, inputs, state.pages, counts)
    committed(state, inputs, counts, trace=(journal, state.forward.terminal.times.cpu().numpy()[:, :, 22]))
    path = out/"bs20-journal.npz"
    np.savez_compressed(path, **journal)
    owners = check_owners(events, state.bs20_duties)
    stamps = state.bs20_buffer[96:].cpu().numpy().view("<u8").reshape(20, 2, 16)
    mhz = li["clock_mhz"]
    origin = min(q[2] for row in li["per_query_cycle_stamps"] for q in row)
    winners = state.workspace.topk.cpu().numpy().reshape(20, -1)
    group_us = [0.]*32
    rows = []
    for w in range(3):
        for r in range(20):
            e = events[w+1][r]
            ready = max(int(v) for v in stamps[r, :, 3+3*w])
            begin = stamps[r, :, 1+3*w]
            end = stamps[r, :, 2+3*w]
            if (np.any(begin == 0) or np.any(end < begin) or np.any(stamps[r, :, 3+3*w] < end)
                    or not origin <= ready <= e[1]):
                raise ValueError(f"Invalid producer clock R{r} cold window {w+1}")
            eligible = max(ready, events[w][r][1])
            useful = bool(np.isin(journal[f"r{r}_w{w+1}"][:, 0], winners[r]).any())
            if useful and not eligible <= e[11] <= e[1]:
                raise ValueError("Useful GET doorbell outside eligible service")
            group_us[owners[w+1][r]] += (e[1]-e[13])/mhz
            rows.append(dict(row=r, window=w+1, group=owners[w+1][r], ready_us=(ready-origin)/mhz,
                             score_begin_minus_prior_commit_us=[(int(t)-events[w][r][1])/mhz for t in begin],
                             score_ready_to_useful_post_us=(e[11]-ready)/mhz if useful else None,
                             eligible_to_useful_post_us=(e[11]-eligible)/mhz if useful else None))
    return dict(bs20_arm=state.large_window_launch.bs20_arm, bs20_guarded=hasattr(state, "bs20_reference"),
                bs20_journal_sha256=sha(path), bs20_window_sha256=list_digest(journal, "w"),
                bs20_tail_sha256=list_digest(journal, "q"), bs20_clocks=rows, bs20_window_us_by_group=group_us)
