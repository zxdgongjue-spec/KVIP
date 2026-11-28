# SPDX-License-Identifier: Apache-2.0
"""Paired row/stage scheduling on the same ten states, registrations and four-window input."""
import hashlib
import os
from pathlib import Path
from statistics import mean, median

import numpy as np


def address_digest(state, counts, stamps):
    """Resolve each measured event's source and destination in its actual bound queue."""
    term = state.forward.terminal
    owners = np.asarray(state.workspace.inputs.row_owners.cpu().tolist()).reshape(-1)
    src = state.forward.events_src.cpu().numpy()
    dst = state.forward.events_dst.cpu().numpy()
    if (counts.shape != (20, 4) or np.any(counts < 0) or src.shape != dst.shape
            or src.ndim != 2 or src.shape[0] != 20 or len(term.bindings) != 80
            or len(term.queue_views) != 80 or len(set(term.queue_views)) != 80):
        raise ValueError("Incomplete private queue bindings or final GET intervals")
    digest = hashlib.sha256()
    for i, binding in enumerate(term.bindings):
        r, q = divmod(i, 4)
        n = int(counts[r, q])
        off = int(stamps[r, q, 22]) if n else 0
        if (binding.row != r or binding.query != q or binding.view != term.queue_views[i]
                or binding.output_address != state.output.data_ptr()
                or not 0 <= owners[r] < state.output.shape[0] or not 0 <= off <= src.shape[1]-n):
            raise ValueError(f"Invalid queue binding or recorded interval for R{r}/Q{q+1}")
        pos, slots = src[r,off:off+n], dst[r,off:off+n]
        if np.any(pos < 0) or np.any(pos >= state.history) or np.any(slots < 0) or np.any(slots >= state.resident):
            raise ValueError("Measured terminal event references an invalid token or output slot")
        tokens = state.input_layout[r,pos]
        if np.any(tokens < 0) or np.any(tokens >= state.history):
            raise ValueError("Final GET input map contains an invalid token")
        remote = np.asarray(state.logical_addresses[r,tokens], dtype="<u8")
        flat = np.uint64(owners[r])*np.uint64(state.stride) + slots.astype("<u8")
        local = np.uint64(binding.output_address) + flat*np.uint64(state.token_bytes)
        if not remote.all():
            raise ValueError("Final GET targets an unregistered source")
        digest.update(np.asarray([i,n,binding.queue_address,binding.entity_address,binding.view,
                                  binding.output_address], dtype="<u8").tobytes())
        digest.update(remote.tobytes())
        digest.update(local.tobytes())
    return digest.hexdigest()


def guarded_calls(states, traffic, receipts, schedules):
    calls = []
    mhz = states[0].forward.calibrate_counter_mhz()
    if mhz is None or not np.isfinite(mhz) or mhz <= 0:
        raise ValueError("Invalid tail device clock frequency")
    for state, work, rec, schedule in zip(states, traffic, receipts, schedules, strict=True):
        counts = np.asarray(work["row_query_final"])
        ts = state.forward.terminal.times.cpu().numpy().astype(np.int64)
        pairs, singles = schedule["pairs"], schedule["singles"]
        if (ts.shape != (20,4,32) or not np.array_equal(ts[:,:,20], counts)
                or len(pairs) != 4 or len(singles) != 12
                or sorted([r for p in pairs for r in p]+singles) != list(range(20))):
            raise ValueError("Missing a measured row, query or route")
        t0 = ts[:,:,0].min()
        pair_clocks = []
        for a, b in pairs:
            def first_post(row):
                active = counts[row] > 0
                if not active.any():
                    return None
                times = ts[row,active,4]
                if np.any(times < ts[row,active,0]) or np.any(times > ts[row,active,10]):
                    raise ValueError("Missing first private Post timestamp")
                return int(times.min())
            pa, pb = first_post(a), first_post(b)
            if np.any(ts[[a,b],:,10] < ts[[a,b],:,0]) or not t0:
                raise ValueError("Invalid paired worker start/finish")
            pair_clocks.append(dict(first=a, second=b, first_post_us=None if pa is None else (pa-t0)/mhz,
                                    second_post_us=None if pb is None else (pb-t0)/mhz,
                                    finish_us=(int(ts[[a,b],:,10].max())-t0)/mhz))
        ordered = rec["ordered"]
        calls.append(dict(phase=rec["phase"], owners=rec["owners"], pairs=pairs, singles=singles,
                          window=ordered["actual_window_sha256"], final=ordered["actual_final_sha256"],
                          bound_private_GETs=address_digest(state, counts, ts), pair_clocks=pair_clocks))
    return calls


def paired_result(row, stage):
    if (row["stage_arm"] != "row_order" or stage["stage_arm"] != "stage_order" or row["symbol"] == stage["symbol"]
            or row["li_build_fingerprint"] != stage["li_build_fingerprint"]
            or row["graph_protocol"] != stage["graph_protocol"] or len(row["stage_calls"]) != 10
            or len(stage["stage_calls"]) != 10):
        raise ValueError("Expected two distinct tail images on the same ten-call LI protocol")
    delta = {key: [] for key in ("first_post_us","second_post_us","finish_us")}
    for i, (a,b) in enumerate(zip(row["stage_calls"],stage["stage_calls"],strict=True)):
        for k in ("phase","owners","pairs","singles","window","final","bound_private_GETs"):
            if a[k] != b[k]:
                raise ValueError(f"Scheduling arms differ in call {i}: {k}")
        for left,right in zip(a["pair_clocks"],b["pair_clocks"],strict=True):
            for key in delta:
                x,y=left[key],right[key]
                if (x is None) != (y is None):
                    raise ValueError("Nonempty private GET list differs between scheduling arms")
                if x is not None:
                    delta[key].append(x-y)
    return dict(equal_registered_final_GETs_and_private_queues=10, identical_pairs_and_singles=10,
                saved_mean_us={k:row["mean_us"][k]-stage["mean_us"][k] for k in ("graph","LI","tail")},
                saved_P50_us={k:row["p50_us"][k]-stage["p50_us"][k] for k in ("LI","tail")},
                per_pair_critical_timing_saved_us={
                    k:dict(matched=len(v),mean=mean(v),P50=median(v)) if v else dict(matched=0)
                    for k,v in delta.items()})


def measure(run, ex, torch, states, sequence, config, directory, args, oracle, control, scope, proof):
    if scope == "natural":
        return run(ex,torch,states,sequence,config,directory,args,oracle,control,scope,proof,stage_arm="stage_order")
    # Counterbalance across G4/G7 on each host and reverse between hosts.
    first_row = (os.environ["BS20_TAIL_SITE"] == "B20") == (args.group == 4)
    order = ["row_order","stage_order"] if first_row else ["stage_order","row_order"]
    records, results = {}, {}
    for arm in order:
        records[arm] = {}
        results[arm] = run(ex,torch,states,sequence,config,Path(directory)/arm,args,oracle,control,scope,
                           records[arm],stage_arm=arm)
    row, stage = records["row_order"], records["stage_order"]
    comparison = paired_result(row, stage)
    proof.update(stage, matched_row=row, stage_over_row=comparison, execution_order=order)
    return results["stage_order"]


def describe_stages(result):
    if result["scope"] != "guarded":
        return
    row = result["matched_row"]
    comp = result["stage_over_row"]
    tag = f"G{result['group']} BS20"
    print(f"{tag} guarded same_four_pairs/single_rows/window_GETs/bound_private_final_GETs_and_queues=10/10 "
          f"order={'/'.join(result['execution_order'])} routed_pairs_first_call={row['scheduling'][0]['pairs']}")
    for label,rec in (("matched_row_order",row["mean_us"]),("stage_saved_vs_matched_row",comp["saved_mean_us"])):
        print(f"{tag} {label} graph/LI/tail_mean_us=" + "/".join(f"{rec[k]:+.2f}" for k in ("graph","LI","tail")))
    for k,s in comp["per_pair_critical_timing_saved_us"].items():
        if s["matched"]:
            print(f"{tag} paired_teams {k} row_minus_stage_mean/P50={s['mean']:+.2f}/{s['P50']:+.2f} "
                  f"matched_team_calls={s['matched']}/40")
