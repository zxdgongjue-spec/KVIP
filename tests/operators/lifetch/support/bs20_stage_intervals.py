# SPDX-License-Identifier: Apache-2.0
"""Check the observed order for each paired query and measure wall-clock overlap."""
from statistics import mean, median


STAGES = {"topk": (0, 2), "dedup_wqe": (3, 14), "first_post": (15, 4), "index": (8, 16)}


def union_ticks(intervals):
    total = 0
    right = 0
    for start, end in sorted(intervals):
        total += max(0, end - max(start, right))
        right = max(right, end)
    return total


def joint_dedup(stamps, rows, origin, mhz):
    path = set()
    bounds = []
    reused = []
    vector_intervals = {"claims": [], "compact": []}
    for row in rows:
        receipts = [int(x) for x in stamps[row,:,18]]
        if any(x & ~7 or (x & 3) not in (1,2) for x in receipts):
            raise ValueError("Missing real paired dedup path receipt")
        path.update(x & 3 for x in receipts)
        reused.append([bool(x & 4) for x in receipts])
        limits = set(int(x) for x in stamps[row,:,25])
        if len(limits) != 1 or next(iter(limits)) < 0:
            raise ValueError("Inconsistent same-row candidate capacity")
        bounds.append(limits.pop())
    fast = max(bounds) <= 2048
    if path != {1 if fast else 2}:
        raise ValueError("Measured paired dedup path differs from the live capacity check")
    for q in range(4):
        a,b = rows
        cols = [27,28,29,31]
        clocks = tuple(map(int,stamps[a,q,cols]))
        if clocks != tuple(map(int,stamps[b,q,cols])):
            raise ValueError("Two logical rows report different clocks for a shared vector call")
        if not fast:
            if any(clocks):
                raise ValueError("Fallback path reported a paired vector call")
            continue
        lo = max(int(stamps[r,q,3]) for r in rows)
        hi = min(int(stamps[r,q,14]) for r in rows)
        if not 0 < lo <= clocks[0] <= clocks[1] <= clocks[2] <= clocks[3] <= hi:
            raise ValueError("Invalid shared claim/compact clocks")
        vector_intervals["claims"].append(clocks[0:2])
        vector_intervals["compact"].append(clocks[2:4])
    return dict(paired_vector=fast, row_candidate_upper=bounds, reused_topk_by_row_query=reused,
                shared_VF_intervals_by_Q_us={
                    k:[[(start-origin)/mhz,(end-origin)/mhz] for start,end in v] for k,v in vector_intervals.items()},
                shared_VF_union_us={k:union_ticks(v)/mhz for k,v in vector_intervals.items()})


def inspect_pair(stamps, counts, rows, origin, mhz, *, require_team_order, row_totals=None, index_workers=2):
    """Times are scalar observations on the original four per-Q workers."""
    ticks = {}
    prior_q = [int(origin)] * 4
    prior_team = int(origin)
    metrics = {}
    for name, (enter, leave) in STAGES.items():
        by_row, movement = [], []
        for row in rows:
            by_query, performed = [], []
            for q in range(4):
                start, end = map(int, stamps[row, q, [enter, leave]])
                if name == "index" and (start,end) == (0,0):
                    by_query.append(None)
                    performed.append(None)
                    continue
                lifetime = int(stamps[row,q,10])
                if not 0 < origin <= start <= end <= lifetime:
                    raise ValueError(f"Invalid {name} range in row {row} Q{q + 1}")
                by_query.append((start, end))
                performed.append(None if name == "first_post" and not counts[row,q] else (start,end))
            by_row.append(by_query)
            movement.append(performed)
        left, right = by_row
        if require_team_order and name in ("topk","first_post"):
            for q in range(4):
                lead, follow = (left[q],right[q]) if q < 2 else (right[q],left[q])
                if lead[1] > follow[0]:
                    raise ValueError(f"Q{q+1} did not process the two {name} operations in assigned order")
        if name == "index" and row_totals is not None:
            active = [[i for i,v in enumerate(row) if v is not None] for row in by_row]
            expected = [[0,1,2,3],[0,1,2,3]] if index_workers==4 or max(row_totals)>2048 else [[0,1],[2,3]]
            if active != expected:
                raise ValueError(f"Unexpected Index worker sets {active} for row totals {row_totals}")
        points = [interval for row in by_row for interval in row if interval is not None]
        for q in range(4):
            current = [v for v in (left[q],right[q]) if v is not None]
            if current:
                if min(start for start,_ in current) < prior_q[q]:
                    raise ValueError(f"Q{q+1} entered {name} before both rows finished the preceding stage")
                prior_q[q] = max(end for _,end in current)
        team_gap = None
        if points:
            first = min(s for s,_ in points)
            team_gap = (first - prior_team) / mhz
            if require_team_order and first < prior_team:
                raise ValueError(f"Team entered {name} before both rows finished preceding work")
            prior_team = max(prior_team, max(e for _,e in points))
        # All Qs pass the first-post barrier, including empty private lists.
        # An empty list contributes no physical-doorbell active interval.
        left, right = movement
        same, cross = [], []
        for i,a in enumerate(left):
            if a is None:
                continue
            for j,b in enumerate(right):
                if b is None:
                    continue
                start, end = max(a[0], b[0]), min(a[1], b[1])
                if end > start:
                    (same if i==j else cross).append((start,end))
        metrics[name] = dict(
            matched_any=bool(points),
            work_qs=[[i for i,v in enumerate(row) if v is not None] for row in movement],
            both_rows_active=any(v is not None for v in left) and any(v is not None for v in right),
            cross_q_overlap_us=union_ticks(cross)/mhz,
            same_q_envelope_overlap_us=union_ticks(same)/mhz,
            team_stage_span_us=(max(e for _,e in points)-min(s for s,_ in points))/mhz if points else None,
            team_transition_gap_us=team_gap,
        )
        ticks[name] = [[None if v is None else [(v[0]-origin)/mhz,(v[1]-origin)/mhz] for v in row]
                       for row in by_row]
    result = dict(query_order_verified=4, require_team_order=require_team_order,
                  intervals_from_tail_entry_us=ticks, phase_summary=metrics)
    if require_team_order:
        result["dedup_execution"] = joint_dedup(stamps,rows,origin,mhz)
    return result


def phase_report(calls):
    pairs = [p["phase_order"] for call in calls for p in call["pair_clocks"]]
    if len(pairs) != 40 or any(p["query_order_verified"] != 4 for p in pairs):
        raise ValueError("Expected ten calls with four verified paired teams per call")
    summary = {}
    for name in STAGES:
        phases = [p["phase_summary"][name] for p in pairs]
        both = [p for p in phases if p["both_rows_active"]]
        active = [p for p in phases if p["matched_any"]]
        cross = [p["cross_q_overlap_us"] for p in both]
        rows = {}
        for k in ("cross_q_overlap_us","same_q_envelope_overlap_us","team_stage_span_us","team_transition_gap_us"):
            values = [p[k] for p in (both if "overlap" in k else active)]
            rows[k] = dict(mean=mean(values),P50=median(values)) if values else None
        summary[name] = dict(verified_pairs=len(phases), both_rows_active=len(both),
                             observed_cross_q_overlap_pairs=sum(v>0 for v in cross),
                             all_queries_prior_stage_done_pairs=sum(p["team_transition_gap_us"]>=0 for p in active),
                             stage_active_pairs=len(active), **rows)
    return summary


def shared_dedup_report(calls):
    rows = [p["phase_order"]["dedup_execution"] for c in calls for p in c["pair_clocks"]]
    fast = [x for x in rows if x["paired_vector"]]
    reused = sum(sum(sum(row) for row in x["reused_topk_by_row_query"]) for x in rows)
    stats = {}
    for name in ("claims","compact"):
        values = [r["shared_VF_union_us"][name] for r in fast]
        stats[name] = dict(mean=mean(values), P50=median(values)) if values else None
    return dict(shared_vector_pairs=len(fast), fallback_pairs=len(rows)-len(fast),
                topk_from_LI=reused, topk_computed=8*len(rows)-reused, shared_VF_union_us=stats)
