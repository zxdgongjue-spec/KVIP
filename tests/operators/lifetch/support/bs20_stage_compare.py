# SPDX-License-Identifier: Apache-2.0
"""Paired row/stage scheduling on the same ten states, registrations and four-window input."""
import hashlib
import os
from pathlib import Path
from statistics import mean, median

import numpy as np

from bs20_stage_intervals import inspect_pair, phase_report, shared_dedup_report


def address_digest(state, counts, stamps):
    """Resolve each measured event's source and destination in its actual bound queue."""
    term = state.forward.terminal
    owners = np.asarray(state.workspace.inputs.row_owners.cpu().tolist()).reshape(-1)
    src = state.forward.events_src.cpu().numpy()
    dst = state.forward.events_dst.cpu().numpy()
    batch = len(owners)
    if (batch not in (20, 32) or counts.shape != (batch, 4) or np.any(counts < 0) or src.shape != dst.shape
            or src.ndim != 2 or src.shape[0] != batch or len(term.bindings) != 4 * batch
            or len(term.queue_views) != 4 * batch or len(set(term.queue_views)) != 4 * batch):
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


# Timestamps are software observations. Slot 24 on the stage arm can also
# include work for the sibling row before this row's own retirement routine.
QUERY_MARKS = {"wqes_ready": 14, "first_post_returned": 4, "index_done": 16,
               "retirement_entered": 24, "query_finished": 10}


def query_marks(stamps, count, origin, mhz, *, fine=False):
    start, end = int(stamps[0]), int(stamps[10])
    if not 0 < origin <= start <= end:
        raise ValueError("Invalid terminal lifetime")
    marks = {}
    for name, slot in QUERY_MARKS.items():
        if name == "first_post_returned" and not count:
            marks[name] = None
            continue
        tick = int(stamps[slot])
        if name == "index_done" and fine and int(stamps[8]) == 0 and tick == 0:
            marks[name] = None  # Only two workers per row on the short Index path.
            continue
        if not start <= tick <= end:
            raise ValueError(f"Missing guarded terminal clock {name}")
        marks[name] = (tick - origin) / mhz
    if count and marks["wqes_ready"] > marks["first_post_returned"]:
        raise ValueError("First doorbell predates prepared WQEs")
    if fine:
        consumed = int(stamps[23])
        if count:
            if not int(stamps[4]) <= consumed <= int(stamps[24]):
                raise ValueError("Missing or out-of-order last private CQ consumption")
            marks["last_private_cq_consumed"] = (consumed - origin) / mhz
        elif consumed:
            raise ValueError("An empty GET list recorded a private CQ")
        else:
            marks["last_private_cq_consumed"] = None
    return marks


def guarded_calls(states, traffic, receipts, schedules, arm, *, index_workers=None):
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
        if arm == "fine_order":
            changes = state.rotating.change_count.cpu().numpy()
            if not np.array_equal(changes, np.asarray(work["row_window_prefetch"]).sum(axis=1) + counts.sum(axis=1)):
                raise ValueError("Index path does not agree with the actual recorded number of assignments")
        for a, b in pairs:
            q_clocks = [[query_marks(ts[row,q], counts[row,q], t0, mhz, fine=arm == "fine_order")
                         for q in range(4)] for row in (a,b)]
            first_posts = [min((q["first_post_returned"] for q in row if q["first_post_returned"] is not None),
                               default=None) for row in q_clocks]
            pair_clocks.append(dict(first=a, second=b, per_query=q_clocks, first_post_us=first_posts[0],
                                    second_post_us=first_posts[1],
                                    finish_us=max(q["query_finished"] for row in q_clocks for q in row)))
            if arm == "fine_order":
                pair_clocks[-1]["phase_order"] = inspect_pair(
                    ts, counts, (a,b), int(t0), mhz, require_team_order=True,
                    row_totals=[int(changes[a]),int(changes[b])], index_workers=index_workers or 2)
                if index_workers:
                    from bs20_stage_diagnostic import index_envelope
                    pair_clocks[-1]["index_envelope"] = index_envelope(
                        state._bs20_index_probe.cpu().numpy(), (a,b), ts, mhz, index_workers)
        last = int(ts[:,:,10].max())
        last_rows = np.flatnonzero(ts[:,:,10].max(axis=1) == last).tolist()
        ordered = rec["ordered"]
        calls.append(dict(phase=rec["phase"], owners=rec["owners"], pairs=pairs, singles=singles,
                          window=ordered["actual_window_sha256"], final=ordered["actual_final_sha256"],
                          bound_private_GETs=address_digest(state, counts, ts), pair_clocks=pair_clocks,
                          tail_last_exit_us=(last-int(t0))/mhz, last_rows=last_rows))
    return calls


def paired_result(row, stage):
    allowed = {("row_order", "stage_order"), ("row_order", "fine_order"), ("stage_order", "fine_order")}
    if ((row["stage_arm"],stage["stage_arm"]) not in allowed or row["symbol"] == stage["symbol"]
            or row["li_build_fingerprint"] != stage["li_build_fingerprint"]
            or row["graph_protocol"] != stage["graph_protocol"] or len(row["stage_calls"]) != 10
            or len(stage["stage_calls"]) != 10):
        raise ValueError("Expected two distinct tail images on the same ten-call LI protocol")
    delta = {key: [] for key in ("first_post_us","second_post_us","finish_us")}
    query_delta = {role: {k: [] for k in QUERY_MARKS} for role in ("first", "second")}
    row_index = {"first": [], "second": []}
    last_exits = []
    for i, (a,b) in enumerate(zip(row["stage_calls"],stage["stage_calls"],strict=True)):
        for k in ("phase","owners","pairs","singles","window","final","bound_private_GETs"):
            if a[k] != b[k]:
                raise ValueError(f"Scheduling arms differ in call {i}: {k}")
        last_exits.append(a["tail_last_exit_us"] - b["tail_last_exit_us"])
        for left,right in zip(a["pair_clocks"],b["pair_clocks"],strict=True):
            if (left["first"], left["second"]) != (right["first"], right["second"]):
                raise ValueError("Different rows in guarded team clock records")
            for role_index, role in enumerate(query_delta):
                row_ends = [max(q["index_done"] for q in rec["per_query"][role_index]
                                if q["index_done"] is not None) for rec in (left,right)]
                row_index[role].append(row_ends[0]-row_ends[1])
                for q in range(4):
                    for mark in QUERY_MARKS:
                        x = left["per_query"][role_index][q][mark]
                        y = right["per_query"][role_index][q][mark]
                        if (x is None) != (y is None):
                            if mark == "index_done" and stage["stage_arm"] == "fine_order":
                                continue
                            raise ValueError("Measured Post eligibility differs between scheduling arms")
                        if x is not None:
                            query_delta[role][mark].append(x-y)
            for key in delta:
                x,y=left[key],right[key]
                if (x is None) != (y is None):
                    raise ValueError("Nonempty private GET list differs between scheduling arms")
                if x is not None:
                    delta[key].append(x-y)
    return dict(equal_registered_final_GETs_and_private_queues=10, identical_pairs_and_singles=10,
                saved_mean_us={k:row["mean_us"][k]-stage["mean_us"][k] for k in ("graph","LI","tail")},
                saved_P50_us={k:row["p50_us"][k]-stage["p50_us"][k] for k in ("LI","tail")},
                last_exit_over_all_twenty_rows_saved_us=dict(mean=mean(last_exits),P50=median(last_exits)),
                last_index_in_row_saved_us={r:dict(mean=mean(v),P50=median(v),matched=len(v))
                                             for r,v in row_index.items()},
                query_marks_saved_us={role:{k:dict(matched=len(v), mean=mean(v), P50=median(v))
                                                  if v else dict(matched=0) for k,v in samples.items()}
                                      for role,samples in query_delta.items()},
                per_pair_critical_timing_saved_us={
                    k:dict(matched=len(v),mean=mean(v),P50=median(v)) if v else dict(matched=0)
                    for k,v in delta.items()})


def compare_index(four, two):
    if (four["index_workers"], two["index_workers"]) != (4,2) or any(
        four[k]!=two[k] for k in ("symbol","tail_build_fingerprint","li_build_fingerprint","graph_protocol")):
        raise ValueError("Expected one common tail/LI binary and graph, with only Index workers changed")
    if (four["stage_arm"],two["stage_arm"]) != ("fine_order","fine_order"):
        raise ValueError("The two requests must use the same strict phases for both Index settings")
    for arm in (four,two):
        if len(arm["stage_calls"])!=10 or arm["stage_evidence"]["additional_untimed_submissions"]!=1:
            raise ValueError("Missing independent same-graph Index clocks")
    deltas, end_deltas, fallback = [], [], 0
    for a,b in zip(four["stage_calls"],two["stage_calls"],strict=True):
        for key in ("phase","owners","pairs","singles","window","final","bound_private_GETs"):
            if a[key]!=b[key]:
                raise ValueError(f"Changing Index workers changed {key}")
        end_deltas.append(a["tail_last_exit_us"]-b["tail_last_exit_us"])
        if len(a["pair_clocks"]) != 4 or len(b["pair_clocks"]) != 4:
            raise ValueError("Missing measured Index team")
        for x,y in zip(a["pair_clocks"],b["pair_clocks"],strict=True):
            if (x["first"],x["second"])!=(y["first"],y["second"]):
                raise ValueError("Index clocks belong to different request pairs")
            for stage in ("topk", "dedup_wqe", "first_post"):
                if x["phase_order"]["phase_summary"][stage]["work_qs"] != y["phase_order"]["phase_summary"][stage]["work_qs"]:
                    raise ValueError("Changing Index workers changed an earlier stage's active Qs")
            if x["phase_order"]["dedup_execution"]["paired_vector"] != y["phase_order"]["dedup_execution"]["paired_vector"]:
                raise ValueError("Changing Index scheduling changed the packing path")
            fallback += y["phase_order"]["phase_summary"]["index"]["work_qs"] == [[0,1,2,3],[0,1,2,3]]
            deltas.append(x["index_envelope"]["team_join_span_us"] - y["index_envelope"]["team_join_span_us"])
    return dict(saved_mean_us={k:four["mean_us"][k]-two["mean_us"][k] for k in ("graph","LI","tail")},
                saved_P50_us={k:four["p50_us"][k]-two["p50_us"][k] for k in ("LI","tail")},
                team_join_span_saved_us=dict(mean=mean(deltas),P50=median(deltas),n=len(deltas)),
                all_rows_last_exit_saved_us=dict(mean=mean(end_deltas),P50=median(end_deltas),n=len(end_deltas)),
                same_address_queue_route_calls=10, two_worker_fallback_pairs=fallback)


def measure(run, ex, torch, states, sequence, config, directory, args, oracle, control, scope, proof):
    if os.environ.get("BS20_TAIL_COMBINED") == "1":
        from bs20_combined_pair import measure as measure_flow_pair
        return measure_flow_pair(run, ex, torch, states, sequence, config, directory, args, oracle,
                                 control, scope, proof, os.environ["BS20_TAIL_SITE"])
    fine = os.environ.get("BS20_TAIL_FINE") == "1"
    target = "fine_order" if fine else "stage_order"
    if scope == "natural":
        return run(ex,torch,states,sequence,config,directory,args,oracle,control,scope,proof,stage_arm=target)
    site = os.environ["BS20_TAIL_SITE"]
    if os.environ.get("BS20_TAIL_INDEX") == "1":
        if not fine or scope!="guarded":
            raise ValueError("Index comparison requires the strict paired guarded graph")
        order = (4,2) if (site=="B20")== (args.group==4) else (2,4)
        records, results = {}, {}
        for workers in order:
            records[workers]={}
            results[workers]=run(ex,torch,states,sequence,config,Path(directory)/f"index-{workers}",
                                 args,oracle,control,scope,records[workers],
                                 stage_arm="fine_order",index_workers=workers)
        comparison=compare_index(records[4], records[2])
        proof.update(records[2], matched_four_workers=records[4], index_pair=comparison, index_order=order)
        return results[2]
    if fine:
        orders = {("B20",4): ("row_order","stage_order","fine_order"),
                  ("B20",7): ("fine_order","row_order","stage_order"),
                  ("B24",4): ("stage_order","fine_order","row_order"),
                  ("B24",7): ("row_order","fine_order","stage_order")}
        order = list(orders[site,args.group])
        if os.environ.get("BS20_TAIL_STRICT") == "1":
            # Each site and group alternates order. Both images use the same registered states.
            row_first = (site == "B20") == (args.group == 4)
            order = ["row_order", target] if row_first else [target, "row_order"]
    else:
        first_row = (site == "B20") == (args.group == 4)
        order = ["row_order","stage_order"] if first_row else ["stage_order","row_order"]
    records, results = {}, {}
    for arm in order:
        records[arm] = {}
        results[arm] = run(ex,torch,states,sequence,config,Path(directory)/arm,args,oracle,control,scope,
                           records[arm],stage_arm=arm)
    row = records["row_order"]
    proof.update(records[target], matched_row=row, execution_order=order)
    if "stage_order" in records:
        proof["stage_over_row"] = paired_result(row, records["stage_order"])
    if fine:
        proof.update(private_cq_timing_us=fine_cq_stats(records[target]["stage_calls"]),
                     phase_order=phase_report(records[target]["stage_calls"]),
                     shared_dedup=shared_dedup_report(records[target]["stage_calls"]),
                     fine_over_row=paired_result(row, records[target]))
        if "stage_order" in records:
            proof.update(matched_stage=records["stage_order"],
                         fine_over_stage=paired_result(records["stage_order"], records[target]))
        else:
            proof["strict_pair"] = True
    return results[target]


def fine_cq_stats(calls):
    out = {}
    for i, role in enumerate(("first","second")):
        consumed, after_first_post, to_retire = [], [], []
        for call in calls:
            for pair in call["pair_clocks"]:
                for q in pair["per_query"][i]:
                    tick = q["last_private_cq_consumed"]
                    if tick is not None:
                        consumed.append(tick)
                        after_first_post.append(tick - q["first_post_returned"])
                        to_retire.append(q["retirement_entered"] - tick)
        out[role] = {k:dict(matched=len(v),mean=mean(v),P50=median(v)) if v else dict(matched=0)
                     for k,v in (("last_private_cq_from_tail_entry",consumed),
                                 ("first_post_to_last_private_cq",after_first_post),
                                 ("last_private_cq_to_retire",to_retire))}
    return out


def describe_stages(result):
    if result["scope"] != "guarded":
        return
    if result.get("strict_pair"):
        comp = result["fine_over_row"]
        tag = f"G{result['group']} BS20"
        print(f"{tag} strict_pair matched_four_window_GETs/private_GET_addresses/queues/routes=10/10 "
              f"strict_stages_verified_groups=40/40 order={'/'.join(result['execution_order'])}")
        for name, means in (("row_order", result["matched_row"]["mean_us"]), ("strict_order", result["mean_us"]),
                            ("row_minus_strict", comp["saved_mean_us"])):
            print(f"{tag} {name} graph/LI/tail_mean_us=" + "/".join(f"{means[k]:.2f}" for k in ("graph","LI","tail")))
        last = comp["last_exit_over_all_twenty_rows_saved_us"]
        print(f"{tag} all_20_rows_last_exit_saved_mean/P50_us={last['mean']:+.2f}/{last['P50']:+.2f}")
        return
    if "index_pair" in result:
        tag=f"G{result['group']} BS20"
        comp=result["index_pair"]
        for workers, rec in ((4,result["matched_four_workers"]),(2,result)):
            means=rec["mean_us"]
            print(f"{tag} workers_per_request={workers} graph/LI/tail_mean_us=" +
                  "/".join(f"{means[k]:.2f}" for k in ("graph","LI","tail")))
        print(f"{tag} Index_4_to_2 saved_graph/LI/tail_mean_us=" +
              "/".join(f"{comp['saved_mean_us'][k]:+.2f}" for k in ("graph","LI","tail")))
        span=comp["team_join_span_saved_us"]
        whole=comp["all_rows_last_exit_saved_us"]
        print(f"{tag} untimed_same_graph matched_GET_addresses_queues_routes=10/10 "
              f"Index_including_join_saved_mean/P50_us={span['mean']:+.2f}/{span['P50']:+.2f} groups={span['n']} "
              f"all_rows_last_exit_saved_mean/P50_us={whole['mean']:+.2f}/{whole['P50']:+.2f} "
              f"capacity_fallback_pairs={comp['two_worker_fallback_pairs']}/40")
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

    if result["stage_arm"] == "fine_order":
        fine = result["fine_over_stage"]
        for name in ("fine_over_stage","fine_over_row"):
            comp = result[name]
            saved = comp["saved_mean_us"]
            print(f"{tag} {name} saved_graph/LI/tail_mean_us="
                  + "/".join(f"{saved[key]:+.2f}" for key in ("graph","LI","tail")))
        for role, marks in fine["query_marks_saved_us"].items():
            details = " ".join(f"{name}={stats['mean']:+.2f}/{stats['P50']:+.2f}(n={stats['matched']})"
                               for name,stats in marks.items() if stats["matched"])
            print(f"{tag} {role}_row guard_relative_to_tail_entry stage_minus_fine_mean/P50_us {details}")

        for role, marks in result["private_cq_timing_us"].items():
            detail = " ".join(f"{k}={v['mean']:.2f}/{v['P50']:.2f}(n={v['matched']})"
                              for k,v in marks.items() if v["matched"])
            print(f"{tag} {role}_row fine_only_private_CQ_software_consumption_mean/P50_us {detail}")

        print(f"{tag} fine strict_group_order=40/40 paired_Q_calls=160/160 "
              "TopK_both -> dedup_and_WQE_both -> first_Post_both -> Index_both")
        for name, rec in result["phase_order"].items():
            overlap = rec["cross_q_overlap_us"]
            span = rec["team_stage_span_us"]
            delta = rec["same_q_envelope_overlap_us"]
            def show(x):
                return "NA" if x is None else f"{x['mean']:.2f}/{x['P50']:.2f}"
            print(f"{tag} fine {name} distinct_AIV_interval_overlap_mean/P50_us={show(overlap)} "
                  f"observed_pairs={rec['observed_cross_q_overlap_pairs']}/{rec['both_rows_active']} "
                  f"same_AIV_interval_overlap_mean/P50_us={show(delta)} "
                  f"team_wall_span_mean/P50_us={show(span)}")
        last = fine["last_exit_over_all_twenty_rows_saved_us"]
        ix = fine["last_index_in_row_saved_us"]
        print(f"{tag} stage_minus_fine all_row_latest_exit_mean/P50_us={last['mean']:+.2f}/{last['P50']:+.2f} "
              f"first_row_latest_Index_mean/P50_us={ix['first']['mean']:+.2f}/{ix['first']['P50']:+.2f} "
              f"second_row_latest_Index_mean/P50_us={ix['second']['mean']:+.2f}/{ix['second']['P50']:+.2f}")
        dedup = result["shared_dedup"]
        print(f"{tag} fine guarded shared_dedup_pairs={dedup['shared_vector_pairs']}/40 "
              f"capacity_fallback_pairs={dedup['fallback_pairs']}/40 "
              f"topk_reused_from_LI/recomputed_Q={dedup['topk_from_LI']}/{dedup['topk_computed']}")
        for name, data in dedup["shared_VF_union_us"].items():
            if data:
                print(f"{tag} shared_{name}_one_launch_both_rows "
                      f"team_interval_union_mean/P50_us={data['mean']:.2f}/{data['P50']:.2f}")
