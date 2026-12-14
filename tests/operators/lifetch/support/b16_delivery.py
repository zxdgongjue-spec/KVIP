# SPDX-License-Identifier: Apache-2.0
"""Conservative evidence from one untimed, zero-initialized hybrid delivery replay."""
from numbers import Integral

import numpy as np

from b16_hybrid_audit import ccu_counts


def _mask(bits):
    # Bit j describes the same sampled output position throughout this group.
    return sum(int(value) << j for j, value in enumerate(bits))


def _lost(previous, current, count):
    if count >= 16:
        return bool(previous & ~current)
    # ObserveDelivery repeats some positions for a short prefix. Once a
    # word was visible, every subsequent probe of that word must see it.
    seen = {j*(count-1)//15 for j in range(16) if previous & (1 << j)}
    return any(j*(count-1)//15 in seen and not current & (1 << j) for j in range(16))


def _observe(group, rows, origin, first, split, end):
    observations = []
    errors = []
    for slot, row in enumerate(rows):
        begin, finish = map(int, row[:2])
        if not begin and not finish:
            if row[16:].any():
                errors.append(f"slot {slot} has data without a timestamp")
            continue
        if not begin or not finish or begin < origin or finish < begin:
            errors.append(f"slot {slot} has an invalid clock interval")
        observations.append(dict(slot=slot, begin_tick=begin-origin, end_tick=finish-origin,
                                 aiv_mask=_mask(row[16:32]), ccu_mask=_mask(row[32:])))

    result = dict(group=group, aiv_range=[first, split], ccu_range=[split, end], observations=observations,
                  eligible=first < split < end, status="missing", errors=errors, witness_slots=[],
                  overlap_start_tick=None, overlap_end_tick=None, overlap_lower_bound_ticks=0)
    # One Fetch lane owns each group's snapshots in slot order. A previously
    # visible word must stay visible even if more words arrived in between.
    for previous, current in zip(observations, observations[1:]):
        if previous["end_tick"] > current["begin_tick"]:
            errors.append(f"invalid clock order at slot {current['slot']}")
        if result["eligible"] and (_lost(previous["aiv_mask"], current["aiv_mask"], split-first)
                                   or _lost(previous["ccu_mask"], current["ccu_mask"], end-split)):
            errors.append(f"nonmonotone visibility at slot {current['slot']}")

    # The earliest observation of both paths and the last incomplete
    # observation give the largest interval with a positive lower bound.
    early = next((o for o in observations if o["aiv_mask"] and o["ccu_mask"]), None)
    late = next((o for o in reversed(observations) if o["aiv_mask"] != 0xffff and o["ccu_mask"] != 0xffff), None)
    if not result["eligible"]:
        result["status"] = "ineligible"
    elif errors:
        result["status"] = "untrusted"
    elif early and late and early["end_tick"] < late["begin_tick"]:
        result.update(status="overlap", witness_slots=[early["slot"], late["slot"]],
                      overlap_start_tick=early["end_tick"], overlap_end_tick=late["begin_tick"],
                      overlap_lower_bound_ticks=late["begin_tick"] - early["end_tick"])
    elif observations and observations[0]["end_tick"] < observations[-1]["begin_tick"]:
        result["status"] = "inconclusive"
    return result


def parse_delivery(policy, tickets, samples, origin):
    """Bound overlap of sampled delivery spans, never concurrent DMA cycles.

    The caller checks zero initialization and final nonzero payload words.
    Ranges are half-open FIFO ordinals, restricted to the sampled prefix and
    suffix. The common interval starts after both first sightings and ends
    before both last missing words arrive. Ticks belong to this replay only.
    """
    def integer(value):
        return isinstance(value, Integral) and not isinstance(value, bool)

    if (not integer(policy) or policy not in (4, 5) or not integer(origin) or origin < 0
            or not len(tickets) or len(tickets) % 4
            or any(not integer(n) or not 0 <= n <= 8192 for n in tickets)):
        raise ValueError("Invalid hybrid delivery policy, FIFO counts or clock origin")
    if (not isinstance(samples, np.ndarray) or samples.dtype != np.int64
            or samples.shape != (len(tickets)//4, 8, 48)
            or np.any((samples[:, :, 16:] != 0) & (samples[:, :, 16:] != 1))):
        raise ValueError("Expected eight pairs of sixteen binary delivery observations per group")
    policy, tickets, origin = int(policy), list(map(int, tickets)), int(origin)
    cc = ccu_counts(tickets, policy)
    groups = []
    first = 0
    for group, rows in enumerate(samples):
        base = group*4
        ticket = base + policy - 4
        end = first + sum(tickets[base:ticket+1])
        groups.append(_observe(group, rows, origin, first, end-cc[ticket], end))
        first += sum(tickets[base:base+4])

    # The groups can progress concurrently. Count shared evidence only once.
    spans = sorted((g["overlap_start_tick"], g["overlap_end_tick"]) for g in groups if g["status"] == "overlap")
    total = previous = 0
    for start, finish in spans:
        total += max(0, finish - max(start, previous))
        previous = max(previous, finish)
    return dict(policy=policy, ticket_counts=tickets, clock="GetSystemCycle", origin_cycle=origin,
                unit="device_ticks", groups=groups, total_groups=len(groups),
                eligible_groups=sum(g["eligible"] for g in groups),
                covered_groups=sum(g["status"] in ("overlap", "inconclusive") for g in groups),
                missing_groups=sum(g["status"] == "missing" for g in groups),
                untrusted_groups=sum(g["status"] == "untrusted" for g in groups),
                overlap_groups=len(spans), overlap_lower_bound_ticks=total,
                scope="Union of same-group sampled delivery span overlaps on a separate replay. "
                      "This does not establish simultaneous DMA or a duration on the timed graph.")
