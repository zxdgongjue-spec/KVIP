# SPDX-License-Identifier: Apache-2.0
"""BS32 tail role comparison on a persisted ten-call ordered GET journal."""
from contextlib import ExitStack
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from bs20_roster_replay import bind_ordered, committed
from bs20_stage_candidate import attach, read_schedule
from fixed_q4_packed_worker import FrozenPackedRound
from four_rank_accept_worker import device_journal
from four_rank_controlled import clear_evidence, controlled_build, evidence, list_digest, validate_physical_operands
from four_rank_tail_clocks import expected_final_prefixes
from last_window_gate_worker import relative_offsets

SCRATCH_LINES = 257
CALLS = 10
BATCH = 32
KEYS = tuple(f"r{r}_{kind}{k}" for r in range(BATCH) for kind in ("w", "q") for k in range(4))


def save_plan(path, journals, offsets):
    """Atomic publication: a retry either gets all ten ordered calls or starts a fresh seed."""
    if len(journals) != CALLS or offsets.shape != (CALLS, BATCH, 4):
        raise ValueError("Exactly ten independent calls are required to publish a frozen plan")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temp:
        pending = Path(temp.name)
    try:
        shapes = [[len(j[k]) for k in KEYS] for j in journals]
        rows = np.concatenate([j[k] for j in journals for k in KEYS])
        np.savez_compressed(pending, sizes=np.asarray(shapes, dtype="<i4"), rows=rows, offsets=offsets)
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def load_plan(path):
    with np.load(path, allow_pickle=False) as f:
        sizes, rows, offsets = (f[k] for k in ("sizes", "rows", "offsets"))
    if (sizes.shape != (CALLS, len(KEYS)) or sizes.dtype != np.dtype("<i4") or np.any(sizes < 0)
            or np.any(sizes > 2048) or rows.shape != (int(sizes.sum()), 5)
            or rows.dtype != np.dtype("<i4") or offsets.shape != (CALLS, BATCH, 4)
            or offsets.dtype != np.dtype("<i4")):
        raise ValueError(f"Invalid ten-call BS32 frozen journal: {path}")
    result, at = [], 0
    for call in sizes:
        journal = {}
        for size, key in zip(call, KEYS, strict=True):
            journal[key] = rows[at:at+size]
            at += size
        result.append(journal)
    return result, offsets


def seed_on_candidate(path, states, inputs, frozen, stream, quarantine):
    journals, offsets = [], []
    for i, state in enumerate(states):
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
            quarantine("dedicated_post_seed_completion_uncertain", error)
            raise
        frozen.validate(state, inputs, i)
        counts = frozen.traffic[-1]
        journal = device_journal(state, inputs, state.pages, counts)
        validate_physical_operands(journal, inputs, state.pages)
        journals.append(journal)
        offsets.append(relative_offsets(counts, state.forward.terminal.times.cpu().numpy()[:, :, 22]))
        # The journal uses pre-call source positions. Index has just swapped them;
        # restore the input snapshot after reading the journal and keep CQ cursors live.
        frozen.reset(state)
    stream.synchronize()
    save_plan(path, journals, np.stack(offsets))
    print(f"FROZEN_PLAN_SOURCE=untimed_candidate calls={CALLS} file={path}", flush=True)


def read_cqs(scratch, tails, route, post_cores, mhz=None, *, pipeline=False):
    shapes = [(SCRATCH_LINES, 16)]
    if post_cores == 8:
        shapes.extend([(SCRATCH_LINES + BATCH, 16), (SCRATCH_LINES + BATCH + post_cores, 16)])
    if scratch.shape not in shapes or post_cores not in (4, 8, 16):
        raise ValueError("Invalid dedicated Post/CQ geometry")
    entry = int(scratch[0, 0])
    if mhz is not None and (not np.isfinite(mhz) or mhz <= 0 or entry <= 0):
        raise ValueError("Missing calibrated terminal entry clock")
    pairs = route["pairs"]
    if len(pairs) != 16 or sorted(r for pair in pairs for r in pair) != list(range(32)):
        raise ValueError("Incomplete native two-row route")
    teams = {row: t for t, pair in enumerate(pairs) for row in pair}
    first_post, first_cq, last_cq = [], [], []
    pipe = dict(nonempty_Q=0, long_Q=0, depth_two_Q=0, second_before_first_CQ_Q=0,
                peak_batches_in_flight=0, Q_fallback_depth_one=0)
    for row, qs in enumerate(tails):
        total = sum(qs)
        for q, own in enumerate(qs):
            at = 1 + 2*(4*row + q)
            ticket, result = scratch[at:at+2]
            ends = expected_final_prefixes(own, total)
            if (ticket[0] != 1 or ticket[2] != own or ticket[3] != len(ends)
                    or ticket[4:4+len(ends)].tolist() != ends or result[0] != 1 or result[1]
                    or result[6] != len(ends) or result[7] != len(ends)):
                raise ValueError(f"R{row}/Q{q} prepared, issued or retired a different four-prefix plan")
            owner = (teams[row] + q) % post_cores
            if result[5] != (owner+1 if own else 0):
                raise ValueError(f"R{row}/Q{q} was posted by the wrong physical AIV")
            if pipeline:
                peak, packed, second_tick = map(int, result[13:16])
                limit, before_first = divmod(packed, 1 << 32)
                if own and limit not in (1, 2):
                    raise ValueError(f"R{row}/Q{q} invalid private pipeline depth")
                primed = min(len(ends), limit)
                if peak != primed or before_first != primed or (not own and limit != 0):
                    raise ValueError(f"R{row}/Q{q} missing ordered pipeline receipts")
                if mhz is not None and len(ends) > 1:
                    first, first_seen, last = map(int, result[2:5])
                    if (not first <= second_tick <= last or
                            (limit == 2 and second_tick > first_seen) or
                            (limit == 1 and second_tick < first_seen)):
                        raise ValueError(f"R{row}/Q{q} second doorbell chronology is invalid")
                elif second_tick:
                    raise ValueError(f"R{row}/Q{q} unexpected second doorbell timestamp")
                pipe["nonempty_Q"] += int(bool(ends))
                pipe["long_Q"] += int(len(ends) > 1)
                pipe["depth_two_Q"] += int(len(ends) > 1 and limit == 2)
                pipe["Q_fallback_depth_one"] += int(len(ends) > 1 and limit == 1)
                pipe["second_before_first_CQ_Q"] += int(before_first == 2)
                pipe["peak_batches_in_flight"] = max(pipe["peak_batches_in_flight"], peak)
            if mhz is not None and own:
                post, first, last = map(int, result[2:5])
                if not entry <= post <= first <= last or not post:
                    raise ValueError(f"R{row}/Q{q} missing ordered Post/first/last CQ ticks")
                first_post.append(post)
                first_cq.append(first)
                last_cq.append(last)
    sample = dict.fromkeys(("first_post_to_first_cq_us", "first_post_to_last_cq_us",
                            "tail_entry_to_first_cq_us", "tail_entry_to_last_cq_us"))
    if first_post:
        start, first, last = min(first_post), min(first_cq), max(last_cq)
        sample.update(first_post_to_first_cq_us=(first-start)/mhz, first_post_to_last_cq_us=(last-start)/mhz,
                      tail_entry_to_first_cq_us=(first-entry)/mhz, tail_entry_to_last_cq_us=(last-entry)/mhz)
    if pipeline:
        sample["private_pipeline"] = pipe
        sample["final_tokens"] = sum(sum(map(int, qs)) for qs in tails)
    return sample


def pair_finish_order(scratch, route, tails):
    """Read the team leader's decision after all four Qs have left the row join."""
    decisions = []
    for first, second in route["pairs"]:
        ticket = scratch[1 + 8*first]
        word = int(ticket[14])
        code = word >> 32
        both_empty = not any(tails[first]) and not any(tails[second])
        if word & 0xFFFFFFFF or code not in (1, 2, 3) or (code == 3) != both_empty:
            raise ValueError(f"Invalid paired retirement decision for rows {first}/{second}: {word}")
        decisions.append(code)
    return decisions


def read_owner_credit(scratch, route, tails, cap):
    """Cross-check hardware credit accounting against each private Q's original prefix plan."""
    if cap != 128 or scratch.shape != (SCRATCH_LINES + BATCH + 8, 16):
        raise ValueError("Unexpected private token-credit workspace or limit")
    jobs = [[] for _ in range(8)]
    for team, pair in enumerate(route["pairs"]):
        for q in range(4):
            for row in pair:
                own = tails[row][q]
                ends = expected_final_prefixes(own, sum(tails[row]))
                batches = [end - start for start, end in zip([0] + ends, ends)]
                jobs[(team + q) % 8].append(batches)
    summaries = []
    for owner, queues in enumerate(jobs):
        line = scratch[SCRATCH_LINES + BATCH + owner]
        version, source, limit, peak, alone, mask, posted, retired, pending, failed, largest, issued, seen = map(int, line[:13])
        sizes = [size for batches in queues for size in batches]
        active = sum(1 << i for i, batches in enumerate(queues) if batches)
        if (len(queues) != 16 or (version, source, limit) != (1, owner + 1, cap)
                or pending or failed or mask < 0 or mask & ~active
                or posted != sum(sizes) or retired != posted or issued != len(sizes) or seen != issued
                or largest != max(sizes, default=0) or alone != sum(size > cap for size in sizes)
                or not largest <= peak <= min(posted, max(cap, largest))):
            raise ValueError(f"P{owner} private credit receipt does not match its submitted and retired GET batches")
        summaries.append(dict(owner=owner, posted_tokens=posted, retired_tokens=retired, peak_tokens=peak,
                              max_batch_tokens=largest, oversize_alone=alone, blocked_Qs=mask.bit_count()))
    return summaries


def read_row_prefetch(scratch, schedule, mhz):
    """Decode the independent clock graph after the native four-Index completion fence."""
    if (scratch.shape not in ((SCRATCH_LINES + BATCH, 16), (SCRATCH_LINES + BATCH + 8, 16)) or not np.isfinite(mhz)
            or mhz <= 0 or int(scratch[0, 0]) <= 0):
        raise ValueError("Invalid row-owned prefetch clock graph")
    entry = int(scratch[0, 0])
    rows = schedule["pairs"]
    if len(rows) != 16 or any(len(pair) != 2 for pair in rows) or sorted(
            r for pair in rows for r in pair) != list(range(BATCH)):
        raise ValueError("Incomplete BS32 row schedule")
    by_row = [None] * BATCH
    for team, pair in enumerate(rows):
        for side, row in enumerate(pair):
            gen, owner, start, end, ready = map(int, scratch[SCRATCH_LINES + row, :5])
            expected = 4*(team+2) + 2 + side if team < 2 else 4*team + side
            qgen = int(scratch[1 + 2*(4*row + 1), 8])
            if owner != expected + 1 or gen != qgen or ready != gen or not entry <= start <= end:
                raise ValueError(f"R{row} incomplete, stale or foreign prefetch drain")
            by_row[row] = dict(owner=owner - 1, start_us=(start - entry) / mhz,
                               end_us=(end - entry) / mhz, span_us=(end - start) / mhz)
    return dict(drained_rows=len(by_row), owners=sorted(r["owner"] for r in by_row), by_row=by_row,
                last_prefetch_observed_from_entry_us=max(r["end_us"] for r in by_row),
                max_owner_drain_span_us=max(r["span_us"] for r in by_row))


class OrderedRound(FrozenPackedRound):
    def reset(self, state):
        super().reset(state)
        if hasattr(state, "frozen_binding"):
            clear_evidence(state)
        if getattr(state, "_bs20_stage_guard", None) is not None:
            state._bs20_stage_guard[:, :, 2:].zero_()


def clock_replay(ex, torch, states, frozen, stream, *, clocks=True):
    """Isolate first/last CQ clock reads from the performance graph."""
    mhz = states[0].forward.calibrate_counter_mhz() if clocks else None
    graph, capture = torch.npu.NPUGraph(), torch.npu.Stream()
    pending = False
    try:
        for state in states:
            state._dedicated_scratch[0, 1] = int(clocks)
            frozen.reset(state)
        stream.synchronize()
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
        for state in states:
            frozen.reset(state)
            if clocks and state._dedicated_scratch.shape[0] > SCRATCH_LINES:
                state._dedicated_scratch[SCRATCH_LINES:].zero_()
        stream.synchronize()
        pending = True
        graph.replay()
        stream.synchronize()
        for state in states:
            state.check_completion()
        pending = False
    except BaseException as error:
        if pending:
            ex.NativeFetchSession.quarantine("dedicated_post_clock_completion_uncertain", error)
        raise
    finally:
        if not pending:
            graph.reset()
    return mhz


def verify_call(state, inputs, traffic, journal, cores, mhz=None):
    actual = device_journal(state, inputs, state.pages, traffic)
    windows, tails = traffic["row_window_prefetch"], traffic["row_query_final"]
    proof = evidence(journal, actual, np.asarray(windows), state.frozen_binding[2].cpu().numpy(),
                     state.frozen_binding[4][:, :, 0].cpu().numpy())
    if not proof["ordered_match"] or state._bs20_stage_guard[:, :, 2:].cpu().numpy().any():
        raise ValueError(f"Ordered GET guard failed: {proof}")
    route = read_schedule(state, "fine_order")
    stamps = state.forward.terminal.times.cpu().numpy()
    work = committed(state, inputs, traffic, trace=(journal, stamps[:, :, 22]))
    work.update(tail_by_q=list_digest(actual, "q"), ambiguous_rows=[])
    scratch = state._dedicated_scratch.cpu().numpy()
    clocks = read_cqs(scratch, tails, route, cores, mhz, pipeline=getattr(state, "_dedicated_private_pipeline", False))
    cap = getattr(state, "_dedicated_private_token_cap", 0)
    if cap:
        clocks["credit_by_owner"] = read_owner_credit(scratch, route, tails, cap)
    if getattr(state, "_dedicated_ready_pair", False):
        clocks["pair_finish_order_codes"] = pair_finish_order(scratch, route, tails)
    return route, work, clocks


def bind_fixed(states, inputs, timed, journals, offsets, cores, *, row_owned_prefetch=False, private_progress=False, private_token_cap=0, private_pipeline=False):
    from large_two_cold import build

    launch = controlled_build(build)(*states[0].large_window_build_args)
    counts = []
    for i, (state, journal) in enumerate(zip(states, journals, strict=True)):
        validate_physical_operands(journal, inputs, state.pages)
        final = np.array([[len(journal[f"r{r}_q{q}"]) for q in range(4)] for r in range(32)], dtype="<i4")
        win = np.array([[len(journal[f"r{r}_w{q}"]) for q in range(4)] for r in range(32)], dtype="<i4")
        starts = win.sum(axis=1)[:, None] + offsets[i]
        if not np.array_equal(relative_offsets({"row_query_final":final, "row_window_prefetch":win}, starts),
                              offsets[i]):
            raise ValueError("Corrupt frozen private reservation")
        counts.append(final)
        state.large_window_launch = launch
        bind_ordered(state, journal)
    options = {"row_owned_prefetch": True} if row_owned_prefetch else {}
    if private_token_cap:
        options["private_token_cap"] = private_token_cap
    if private_pipeline:
        options["private_pipeline"] = True
    if private_progress:
        options["private_progress"] = True
    symbol, key = attach(states, timed, "fine_order", final_counts=counts, post_cores=cores, **options)
    if len({s._dedicated_scratch.data_ptr() for s in states}) != CALLS:
        raise ValueError("Two graph invocations alias the same Post/Index workspace")
    for state, offset in zip(states, offsets, strict=True):
        state._bs20_stage_guard[:, :, 1].copy_(state.torch.from_numpy(offset).to(state.device))
        state._dedicated_scratch[0, 1] = 0
    return launch, symbol, key


def natural_call(state, inputs, counts, schedule, cores, mhz=None):
    scratch = state._dedicated_scratch.cpu().numpy()
    sample = read_cqs(scratch, counts["row_query_final"], schedule, cores, mhz,
                      pipeline=getattr(state, "_dedicated_private_pipeline", False))
    cap = getattr(state, "_dedicated_private_token_cap", 0)
    if cap:
        sample["credit_by_owner"] = read_owner_credit(scratch, schedule, counts["row_query_final"], cap)
    if getattr(state, "_dedicated_ready_pair", False):
        sample["pair_finish_order_codes"] = pair_finish_order(scratch, schedule, counts["row_query_final"])
    starts = scratch[1:SCRATCH_LINES:2, 15].reshape(BATCH, 4)
    offsets = relative_offsets(counts, starts)
    journal = {}
    work = committed(state, inputs, counts, reservations=(starts, journal))
    if mhz is not None and scratch.shape[0] > SCRATCH_LINES:
        pre = read_row_prefetch(scratch, schedule, mhz)
        last_private = sample["tail_entry_to_last_cq_us"]
        pre["last_prefetch_minus_last_private_cq_us"] = (
            None if last_private is None else pre["last_prefetch_observed_from_entry_us"] - last_private)
        sample["row_prefetch"] = pre
    return sample, work, journal, offsets


def time_fixed(ex, torch, states, sequence, config, directory, frozen, symbol, receipt):
    from fixed_q4_packed_timing import profile_fixed_graph_batch
    from large_two_cold import MATRIX_SYMBOL

    def profile(*args, **kwargs):
        sample = profile_fixed_graph_batch(*args, batch=BATCH, expected_li23=MATRIX_SYMBOL,
                                           expected_tail=symbol, **kwargs)
        receipt.update(sample["packed"])
        return sample

    receipt["unprofiled_graph_us"] = []
    result = ex.measure_replay_batch(torch, states, sequence, config, directory, fused=True, profile=profile,
                                     frozen=frozen, unprofiled_graph_us=receipt["unprofiled_graph_us"])
    if result["correctness"] != "PASS" or result["failures"] or len(frozen.traffic) != CALLS:
        raise ValueError("Incomplete BS32 fixed-work measurement")
    return result


def measure_frozen_transfers(ex, torch, states, frozen, stream, inputs, journals, fixed_work, repo, cores):
    from bs20_pure_get import measure_p8

    frozen.traffic = []
    frozen.exact = 0
    mhz = clock_replay(ex, torch, states, frozen, stream)
    verified, timed = [], []
    for i, (state, journal) in enumerate(zip(states, journals, strict=True)):
        frozen.validate(state, inputs, i)
        traffic = frozen.traffic[i]
        route, work, sample = verify_call(state, inputs, traffic, journal, cores, mhz)
        if work != fixed_work[i]:
            raise ValueError(f"Fixed transfer clock graph changed the ordered work for call {i}")
        timed.append(dict(ordinal=i, bytes=sample["final_tokens"] * state.token_bytes,
                          first_post_to_first_cq_us=sample["first_post_to_first_cq_us"],
                          first_post_to_last_cq_us=sample["first_post_to_last_cq_us"]))
        verified.append(dict(route=route, traffic=traffic, clocks=sample))
    probe = measure_p8(torch, states, journals, verified, mhz, repo, ex.NativeFetchSession.quarantine)
    probe["fused_fixed"] = dict(calls=timed)
    return probe


def collect_natural(ex, proofs, torch, states, frozen, sequence, config, directory, timed, cores):
    """Keep natural timings separate from the clock replay and optional fixed-work measurement."""
    from large_matrix_worker import sha256

    if (len({s._dedicated_scratch.data_ptr() for s in states}) != CALLS
            or any(s.terminal_long_row_batches != 4 or s.terminal_final_shape != "original"
                   for s in states)):
        raise ValueError("Expected independent natural BS32 workspaces and original four-batch policy")
    if any(hasattr(s, "frozen_binding") or s._bs20_stage_guard is not None for s in states):
        raise ValueError("Natural timing unexpectedly ran with a bound ordered-GET guard")
    path = Path(os.environ["PEER_DEDICATED_JOURNAL"])
    stream = torch.npu.current_stream(states[0].device)
    inputs, official = sequence.inputs, proofs["traffic"]
    measured, journals, offsets = [], [], []
    progress = proofs.get("private_progress", False)
    cap = proofs.get("private_token_cap", 0)
    pipe = proofs.get("private_pipeline", False)
    pipe_calls = {"natural": [], "clock": [], "fixed": []}
    routes = {"natural": [], "clock": [], "fixed": []}
    credits = {"natural": [], "clock": [], "fixed": []}
    seed = not path.is_file()
    for state, counts, schedule in zip(states, official, proofs["schedules"], strict=True):
        sample, work, journal, starts = natural_call(state, inputs, counts, schedule, cores)
        if pipe:
            pipe_calls["natural"].append(sample.pop("private_pipeline"))
        if cap:
            credits["natural"].append(sample["credit_by_owner"])
        if progress:
            routes["natural"].append(sample["pair_finish_order_codes"])
        measured.append(work)
        if seed:
            validate_physical_operands(journal, inputs, state.pages)
            journals.append(journal)
            offsets.append(starts)
    if journals:
        save_plan(path, journals, np.stack(offsets))
        print(f"FROZEN_PLAN_SOURCE=natural_committed_ledger calls={CALLS} file={path}", flush=True)

    # Keep normal LI diagnostics disabled. Only the dedicated tail's local clock switch changes.
    frozen.traffic = []
    frozen.exact = 0
    mhz = clock_replay(ex, torch, states, frozen, stream)
    samples = []
    row_clocks = []
    row_owned = proofs.get("row_owned_prefetch", False)
    clock_match, clock_work_match = 0, 0
    for i, state in enumerate(states):
        frozen.validate(state, inputs, i)
        counts = frozen.traffic[i]
        sample, work, _, _ = natural_call(state, inputs, counts, read_schedule(state, "fine_order"), cores, mhz)
        if row_owned:
            row_clocks.append(sample.pop("row_prefetch"))
        if pipe:
            pipe_calls["clock"].append(sample.pop("private_pipeline"))
        if cap:
            credits["clock"].append(sample.pop("credit_by_owner"))
        if progress:
            routes["clock"].append(sample.pop("pair_finish_order_codes"))
        samples.append(sample)
        same_counts = all(counts[k] == official[i][k] for k in ("row_window_prefetch", "row_query_final"))
        clock_match += int(same_counts)
        clock_work_match += int(same_counts and work == measured[i])
    # All natural observations are now on host. Restore each pre-call address table
    # before installing the checked overlay, exactly once and outside the timed graph.
    for state in states:
        frozen.reset(state)
    stream.synchronize()
    journals, offsets = load_plan(path)
    opts = {"row_owned_prefetch": True} if row_owned else {}
    if cap:
        opts["private_token_cap"] = cap
    if pipe:
        opts["private_pipeline"] = True
    if progress:
        opts["private_progress"] = True
    fixed_li, symbol, _ = bind_fixed(states, inputs, timed, journals, offsets, cores, **opts)
    frozen.traffic = []
    frozen.exact = 0
    previous = os.environ.get("PEER_DEDICATED_PREVIOUS_CELL")
    if previous:
        perf = dict(previous_cell=previous, row_owned_prefetch=row_owned, private_progress=progress, private_token_cap=cap, private_pipeline=pipe,
                    li_binary_sha256=sha256(fixed_li.matrix_library),
                    tail_binary_sha256=sha256(states[0]._bs20_stage_libraries[-1]._name))
        time_fixed(ex, torch, states, sequence, config, Path(directory).parent/"frozen-performance",
                   frozen, symbol, perf)
        perf["traffic"] = frozen.traffic
        proofs["fixed_performance"] = perf
    else:
        clock_replay(ex, torch, states, frozen, stream, clocks=False)
    fixed_work = []
    for i, (state, journal) in enumerate(zip(states, journals, strict=True)):
        if not previous:
            frozen.validate(state, inputs, i)
        _, work, sample = verify_call(state, inputs, frozen.traffic[i], journal, cores)
        if pipe:
            pipe_calls["fixed"].append(sample.pop("private_pipeline"))
        if cap:
            credits["fixed"].append(sample["credit_by_owner"])
        if progress:
            routes["fixed"].append(sample["pair_finish_order_codes"])
        fixed_work.append(work)
    if pipe:
        proofs["private_pipeline_calls"] = pipe_calls
        if proofs["measurement_block"] == 1 and any(call["final"] for call in frozen.traffic):
            proofs["isolated_private_get"] = measure_frozen_transfers(
                ex, torch, states, frozen, stream, inputs, journals, fixed_work, timed, cores)
    if cap:
        proofs["private_credit_by_owner"] = credits
    if progress:
        proofs["pair_finish_order_codes"] = routes
    if row_owned:
        proofs["row_prefetch_diagnostics"] = row_clocks
    proofs.update(committed_work=measured, dedicated_post_cores=cores, dedicated_first_last=samples,
                  dedicated_clock_match_calls=clock_match, dedicated_clock_work_matches=clock_work_match,
                  dedicated_counter_mhz=mhz, four_batch_boundaries_checked_calls=len(measured),
                  fixed_get_checked_calls=len(fixed_work), fixed_plan_sha256=sha256(path), fixed_work=fixed_work)


def measure(ex, proofs, oracle, torch, states, sequence, config, directory, *, timed):
    from large_matrix_worker import sha256
    from large_two_cold import FOUR_WINDOW_RANKS, MATRIX_SYMBOL
    from reporting import atomic_json

    cores = int(os.environ["PEER_DEDICATED_POST"])
    if cores not in (4, 8, 16) or len(states) != CALLS or len(set(map(id, states))) != CALLS:
        raise ValueError("Expected ten independent calls and 16, 8 or 4 Post cores")
    path = Path(os.environ["PEER_DEDICATED_JOURNAL"])
    stream = torch.npu.current_stream(states[0].device)
    inputs = sequence.inputs
    frozen = OrderedRound(states, inputs, oracle, True)
    if not path.is_file():
        attach(states, timed, "fine_order", post_cores=cores)
        seed_on_candidate(path, states, inputs, frozen, stream, ex.NativeFetchSession.quarantine)
        frozen.traffic.clear()
        frozen.exact = 0
    journals, offsets = load_plan(path)
    launch, symbol, key = bind_fixed(states, inputs, timed, journals, offsets, cores)

    result = time_fixed(ex, torch, states, sequence, config, directory, frozen, symbol, proofs)
    schedules, work, _ = zip(*(verify_call(s, inputs, traffic, j, cores) for s, traffic, j in
                               zip(states, frozen.traffic, journals, strict=True)), strict=True)
    traffic, exact = frozen.traffic.copy(), frozen.exact
    frozen.traffic.clear()
    mhz = clock_replay(ex, torch, states, frozen, stream)
    samples = []
    for i, state in enumerate(states):
        frozen.validate(state, inputs, i)
        _, clock_work, sample = verify_call(state, inputs, frozen.traffic[i], journals[i], cores, mhz)
        if clock_work != work[i]:
            raise ValueError("Clock graph work differs from the timed graph")
        samples.append(sample)
    proofs.update(dedicated_post_cores=cores, guarded_li=True,
                  fixed_plan_sha256=sha256(path), dedicated_first_last=samples, four_batch_boundaries_checked_calls=CALLS,
                  committed_work=list(work), schedules=list(schedules), traffic=traffic, exact_ID_sets=exact,
                  measured_cold_symbol=MATRIX_SYMBOL, measured_tail_symbol=symbol, measured_scorer="current",
                  donor_phase=0, li_build_fingerprint=launch.source_fingerprint, tail_build_fingerprint=key,
                  li_binary_sha256=sha256(launch.matrix_library),
                  tail_binary_sha256=sha256(states[0]._bs20_stage_libraries[-1]._name),
                  window_ranks=list(FOUR_WINDOW_RANKS), tail_policy="fine_order", flow_gate=False, terminal_long_row_batches=4,
                  terminal_final_shape="original", ordered_Index_checked_rows=320, private_CQ_checked_queries=1280)
    atomic_json(Path(directory).parent/"dedicated_cq.json", dict(counter_mhz=mhz, samples=samples))
    return result
