# SPDX-License-Identifier: Apache-2.0
"""Check the device FIFO and CCU ownership after a synchronized replay."""


def wave_suffix(policy, reads):
    """Count whole W64s. Keep the dual prefix nonempty even for short rows."""
    if policy == 4:
        return 0 if reads < 96 else min(448, (reads + 64) // 128 * 64)
    if policy == 5:
        return min(448, reads // 64 * 64)
    raise ValueError("Unknown wave policy")


def ccu_counts(tickets, policy):
    if policy in (1, 2, 3):
        return [n if i % 4 < policy else 0 for i, n in enumerate(tickets)]
    return [wave_suffix(policy, n) if i % 4 == policy-4 else 0 for i, n in enumerate(tickets)]


def delivery_ranges(tickets, policy):
    """Return the AIV prefix, CCU suffix and immediately following AIV ticket in FIFO ordinals."""
    if policy not in (4, 5) or not len(tickets) or len(tickets) % 4:
        raise ValueError("Invalid hybrid delivery geometry")
    result = []
    first = 0
    for base in range(0, len(tickets), 4):
        ticket = base + policy - 4
        end = first + sum(tickets[base:ticket+1])
        cut = end - wave_suffix(policy, tickets[ticket])
        result.append(([first, cut], [cut, end], [end, end + tickets[ticket+1]]))
        first += sum(tickets[base:base+4])
    return result


def inspect_split(counts, quota, fifo, stamps, before, issued, iterations):
    batch = len(counts)
    if (batch not in (16, 24, 32) or quota not in (1, 2, 3, 4, 5) or iterations < 1
            or len(fifo) != batch or not len(stamps) == len(before) == len(issued) == batch // 4):
        raise AssertionError("Invalid hybrid replay geometry")

    # PushFetchPlan atomically reserves an ordinal range and a ticket, in
    # readiness order. The high bit of the *signed* int32 FIFO is EOF.
    ends = [0]
    for i, raw in enumerate(fifo):
        if bool(raw & (1 << 31)) != (i + 1 == batch):
            raise AssertionError(f"Invalid FIFO end flag for ticket {i}")
        ends.append((raw & 0x7fffffff) - 1)
    tickets = [end - start for start, end in zip(ends, ends[1:])]
    if sorted(tickets) != sorted(counts) or any(n < 0 or n > 8192 for n in tickets):
        raise AssertionError("FIFO reservations differ from Post row counts")

    # Compare the final replay's actual prefix, not a fixed fraction of
    # reads. Ticket boundaries and the split can change between replays.
    posted = 0
    ordered = sorted(counts)
    lo, hi = sum(ordered[:quota]), sum(ordered[-quota:])
    for i, state in enumerate(stamps):
        if quota < 4:
            first = ends[i * 4]
            n = ends[i * 4 + quota] - first
        else:
            pos = i * 4 + quota - 4
            n = wave_suffix(quota, tickets[pos])
            first = ends[pos + 1] - n
            lo, hi = wave_suffix(quota, ordered[0]), wave_suffix(quota, ordered[-1])
        delta = state[16] - before[i]
        if (state[0] != 1 or state[2] or state[3] != first or state[4] != n or issued[i] != n
                or not lo * (iterations - 1) <= delta - n <= hi * (iterations - 1)):
            raise AssertionError(f"Invalid CCU FIFO release for lease {i}, expected [{first}, {first+n}), "
                                 f"status={state[:5]}, reads={issued[i]}, cumulative delta={delta}")
        posted += delta
    return dict(hybrid_tickets=quota, ticket_counts=tickets, ccu_posted=posted)


def confirm_trace(trace, ready, lanes, receipts, reads, ccu_reads):
    """Decode one untimed replay. CCU packing only bounds host-independent publication."""
    from b16_stage_diagnostics import _device_events, _producer_stages

    if (len(receipts) != 4 or len(lanes) != 4 or (ccu_reads and len(ccu_reads) * 4 != len(trace))
            or any(int(error) or not 0 <= int(size) <= len(lanes[i])
                   for i, (_, error, _, size) in enumerate(row[:4] for row in receipts))
            or sum(int(row[2]) for row in receipts) + sum(ccu_reads) != reads):
        raise AssertionError("Hybrid trace is missing an AIV or CCU receipt")
    stages = _producer_stages(trace, 2, ready, None)
    origin = int(trace[:, :, 7].min())
    events = _device_events(trace, origin, stages, ready, None, (lanes, receipts), False, False)
    # Each lease has exactly one publisher. Its local order is fixed even if
    # another worker posts the following lease before this one.
    next_group = list(range(4))
    for event in events:
        if event["stage"] != "ccu_pack":
            continue
        lane = event["worker"]
        i = next_group[lane]
        if i >= len(ccu_reads):
            raise AssertionError("Unexpected CCU publication in Fetch trace")
        event.update(group=i, reads=ccu_reads[i])
        next_group[lane] += 4
    if min(next_group) < len(ccu_reads):
        raise AssertionError("Incomplete hybrid publication trace")
    return dict(clock="GetSystemCycle", origin_cycle=origin, unit="device_ticks", device_events=events,
                aiv_reads=[int(r[2]) for r in receipts], ccu_reads=ccu_reads,
                aiv_completion_bound_tick=int(trace[:, :, 5].min()) - origin,
                scope="One untimed confirmation replay. ccu_pack ends after publication, not DMA completion.")


def verify_delivery_targets(lanes, reads, seeded, stride, inverse, payload, markers):
    """Restrict the diagnostic to distinct, zero-filled, synthetic destinations."""
    import numpy as np
    ordinal = np.arange(reads)
    targets = lanes[ordinal % 4, ordinal // 4]
    if (inverse.shape[1] != stride or markers.shape != (inverse.size, 8) or len(np.unique(targets)) != reads
            or (targets < 0).any() or (targets >= len(markers)).any() or (targets % stride < seeded).any()):
        raise AssertionError("Delivery probe destination is reused, seeded or outside the synthetic buffer")
    tokens = inverse.reshape(-1)[targets]
    if ((tokens < 0).any() or (tokens >= len(payload)).any() or not markers[targets].any(axis=1).all()
            or not np.array_equal(payload[tokens, :8], markers[targets])):
        raise AssertionError("Delivery marker is ambiguous or does not match the final KV")
