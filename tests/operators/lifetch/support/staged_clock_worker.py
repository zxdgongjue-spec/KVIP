# SPDX-License-Identifier: Apache-2.0
"""Decode the fixed-team tail's sampled AIV clocks on an independent ten-state graph."""
import math

from four_rank_tail_clocks import expected_final_prefixes


def require(ok, message):
    if not ok:
        raise ValueError(message)


def work_digests(journal):
    import numpy as np
    from four_rank_controlled import list_digest
    sources = [0, 1, 2, 3]
    # Use all four source fields and preserve multiplicity within each row/window or Q.
    sorted_sources = {name: items[np.lexsort(items[:, sources].T[::-1])] for name, items in journal.items()}
    return {name: dict(ordered_source=list_digest(journal, key, sources),
                       source_multiset=list_digest(sorted_sources, key, sources),
                       ordered_destination=list_digest(journal, key, [4]), ordered_GET=list_digest(journal, key))
            for name, key in (("windows", "w"), ("tail_by_q", "q"))}


def decode_call(stamps, extra, observed, window_events, traffic, schedule, mhz, *, long_row_batches=4, final_shape="original",
                all_window_posts=False):
    batch = len(stamps)
    teams = [[r] for r in schedule["singles"]] + schedule["pairs"]
    require(len(teams) == 16 and sorted(r for team in teams for r in team) == list(range(batch))
            and schedule["retired_queries"] == 4*batch, "Incomplete diagnostic team retirement")
    require(math.isfinite(mhz) and mhz > 0, "Invalid AIV counter calibration")
    origins = [q[0] for row in stamps for q in row]
    origin = min(origins)
    require(origin > 0, "Missing tail entry stamp")

    def us(tick):
        return round((tick-origin)/mhz, 4)

    def interval(lo, hi, *, optional=False):
        if optional and lo == hi == 0:
            return None
        require(origin <= lo <= hi, f"Invalid staged interval {lo}..{hi}")
        return [us(lo), us(hi)]

    routes = {r: (team, ("single" if len(rows) == 1 else ("first", "second")[i]))
              for team, rows in enumerate(teams) for i, r in enumerate(rows)}
    rows = []
    for r, (wcounts, qcounts) in enumerate(zip(traffic["row_window_prefetch"], traffic["row_query_final"], strict=True)):
        team, role = routes[r]
        queries = []
        for q, own in enumerate(qcounts):
            s, x, seen = stamps[r][q], extra[r][q], observed[r][q]
            ends = expected_final_prefixes(own, sum(qcounts), long_row_batches, final_shape)
            require(s[0] <= s[1] <= s[2] <= s[3] <= s[14] <= s[15] <= s[4] <= s[10]
                    and s[20] == own and x[0] == len(ends) and x[1:1+len(ends)] == ends,
                    f"R{r} Q{q+1}: incomplete stages or different GET prefix")
            require(not any(seen[len(ends):]) and not any(x[8+4*len(ends):24]),
                    f"R{r} Q{q+1}: stale clocks after last GET")
            batches = []
            previous, prev_end = 0, 0
            for k, end in enumerate(ends):
                pb, pe, poll, returned = x[8+4*k:12+4*k]
                require(s[0] <= pb <= pe <= poll <= seen[k] <= returned <= s[10] and previous <= pb,
                        f"R{r} Q{q+1} batch{k+1}: unordered private Post/poll/seen")
                batches.append(dict(tokens=end-prev_end, post_begin_us=us(pb), post_end_us=us(pe),
                                    first_poll_us=us(poll), cq_seen_us=us(seen[k]), poll_return_us=us(returned)))
                previous, prev_end = returned, end
            queries.append(dict(query=q+1, entry_us=us(s[0]), exit_us=us(s[10]),
                                topk_us=interval(s[1], s[2]), pack_us=interval(s[3], s[14]),
                                index_us=interval(s[8], s[16], optional=True), final_tokens=own, batches=batches))

        pending, begin, end, polls, *recv = extra[r][1][24:32]
        active = [w for w, count in enumerate(wcounts) if count]
        drain_sampled = bool(begin or end)
        join = interval(stamps[r][1][24], stamps[r][1][17])
        require(0 <= pending <= 4 and polls >= pending
                and (stamps[r][1][24] <= begin <= end <= stamps[r][1][17] if drain_sampled else pending == polls == 0)
                and not any(recv[pending:]) and all(begin <= tick <= end for tick in recv[:pending])
                and recv[:pending] == sorted(recv[:pending]), f"R{r}: invalid prefetch CQ receipts")
        require(all(not any(extra[r][lane][24:]) for lane in (0, 2, 3)), f"R{r}: unexpected prefetch consumer")
        pf = dict(drain_sampled=drain_sampled, join_us=join, pending=pending if drain_sampled else None,
                  begin_us=us(begin) if drain_sampled else None, end_us=us(end) if drain_sampled else None,
                  polls=polls if drain_sampled else None,
                  observed_us=[us(t) for t in recv[:pending]], last_window_cq_us=None, last_window_last_post_us=None)
        # CompletePrefetch retires the remaining queue in order. Bind the last
        # window only when every nonempty window is represented by one receipt.
        events = [w[r] for w in window_events]
        known = all(e[2] >> 32 == w and e[3] & 0xffffffff == 1 and e[10] == wcounts[w]
                    for w, e in enumerate(events))
        if all_window_posts:
            pf["window_transfers"] = []
            if known and pending == len(active):
                for w, tick in zip(active, recv[:pending], strict=True):
                    event = events[w]
                    if 0 < event[11] <= event[12] <= tick:
                        pf["window_transfers"].append(dict(window=w, tokens=wcounts[w],
                            first_post_us=us(event[11]), last_post_us=us(event[12]), cq_seen_us=us(tick)))
        if known and pending == len(active) and 3 in active:
            pf["last_window_cq_us"] = us(recv[pending-1])
            if 0 < events[3][11] <= events[3][12] <= begin:
                pf["last_window_last_post_us"] = us(events[3][12])
        rows.append(dict(row=r, team=team, role=role, windows=wcounts, prefetch=pf, queries=queries))
    exits = [(s[10], r, q+1) for r, row in enumerate(stamps) for q, s in enumerate(row)]
    latest = max(v[0] for v in exits)
    ties = [[r, q] for tick, r, q in exits if tick == latest]
    r, q = ties[0]
    return dict(origin_tick=origin, rows=rows, terminal_span_us=us(latest),
                last_finishing=dict(row=r, query=q, team=routes[r][0], exit_us=us(latest), ties=ties))


def measure(ex, proofs, oracle, torch, states, inputs, timed, *, visibility=False, all_window_posts=False):
    from types import SimpleNamespace
    from bs20_stage_candidate import build, read_schedule
    from bs20_tail_graph import replay
    from fixed_q4_packed_worker import FrozenPackedRound
    from four_rank_accept_worker import device_journal
    from four_rank_tail_clocks import bind_probe_image, restore_probe
    from large_matrix_worker import sha256

    first = states[0]
    _, normal, sdk, soc, _ = first.large_window_build_args
    if visibility and first.batch != 32:
        raise ValueError("First-wave visibility is defined for the G7 BS32 staged graph")
    long_row_batches = getattr(first, "terminal_long_row_batches", 4)
    final_shape = getattr(first, "terminal_final_shape", "original")
    if any(getattr(s, "terminal_long_row_batches", 4) != long_row_batches or
           getattr(s, "terminal_final_shape", "original") != final_shape for s in states):
        raise ValueError("Clocked calls disagree on the timed final GET schedule")
    options = {"clocks": True, "final_batches": long_row_batches, "final_shape": final_shape}
    if visibility:
        options["visibility"] = True
    lib, fingerprint = build(timed, normal, sdk, soc, "fine_order", first.batch, **options)
    frozen = FrozenPackedRound(states, inputs, oracle, True)

    def bind(state, repo, shared):
        return bind_probe_image(state, lib, "kvip_bs20_tail", planes=4 if visibility else 3)

    def reset(state):
        frozen.reset(state)
        if all_window_posts:
            state.rotating.events.zero_()
        # Restore the trace sentinels before each graph replay so an unwritten
        # journal entry cannot be inherited from a warmup.
        state.forward.events_src.fill_(-1)
        state.forward.events_dst.fill_(-1)

    probe = SimpleNamespace(attach_probe=bind, restore_probe=restore_probe)
    mhz = replay(torch, states, reset, probe, timed, ex.NativeFetchSession.quarantine)
    calls = []
    for n, state in enumerate(states):
        words = state._terminal_probe[0]
        # Native validators and device_journal read plane zero at its normal ABI.
        state.forward.terminal.times.copy_(words[0])
        frozen.validate(state, inputs, n)
        traffic = frozen.traffic[-1]
        schedule = read_schedule(state, "fine_order")
        planes = words.cpu().tolist()
        require(len(planes) == (4 if visibility else 3), "Unexpected staged clock planes")
        stamps, extra, observed = planes[:3]
        events = state.rotating.events.cpu().numpy().view("<u8").tolist()
        call = decode_call(stamps, extra, observed, events, traffic, schedule, mhz,
                           long_row_batches=long_row_batches, final_shape=final_shape, all_window_posts=all_window_posts)
        if visibility:
            from first_wave_visibility_report import add_snapshots
            add_snapshots(call, planes[3], stamps, extra, observed, mhz)
        call["work"] = work_digests(device_journal(state, inputs, state.pages, traffic))
        calls.append(call)
    proofs.update(diagnostic_protocol="one_diagnostic_graph_ten_independent_states", clock_mhz=mhz, calls=calls,
                  li_build_fingerprint=first.large_window_launch.source_fingerprint,
                  clock_tail_build_fingerprint=fingerprint, clock_tail_binary_sha256=sha256(lib._name),
                  tail_profile="fine_order_with_per_prefix_clocks", exact_ID_sets=frozen.exact,
                  checked_queries=40*first.batch, checked_rows=10*first.batch)
    if visibility:
        from first_wave_visibility_report import SCHEMA
        proofs.update(first_wave_visibility_schema=SCHEMA, tail_profile="fine_order_with_first_wave_visibility")
    return dict(correctness="PASS", failures=[])
