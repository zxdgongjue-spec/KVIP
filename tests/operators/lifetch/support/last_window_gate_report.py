# SPDX-License-Identifier: Apache-2.0
"""Score the same-card W4 gate intervention with the gate and launch gaps inside the measured graph."""
import argparse
import gzip
import json
import math
import re
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

from large_batch_placement import field, placement
from last_window_gate import decode, STATUSES


FORMAT = "large_q4_last_window_gate_v1"
WORK = ("windows", "tail_by_q", "complete_index", "wqe_addresses_and_private_queues", "schedule")
BINARIES = ("li_binary_sha256", "tail_binary_sha256", "gate_binary_sha256")
STAGES = ("graph", "LI", "gate", "tail", "post_li_span")
SHA = re.compile(r"[0-9a-f]{64}")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def valid_work(call):
    return isinstance(call, dict) and all(isinstance(call.get(k), str) and SHA.fullmatch(call[k]) for k in WORK)


def measurements(arm):
    graph = arm["graph_event_us"]
    samples = arm["samples"]
    require(len(samples) == 10 and math.isfinite(graph) and graph > 0
            and math.isclose(graph/10, arm["graph_mean_us"], abs_tol=0.01),
            "Missing synchronized graph event or independent call samples")
    times = {k: [] for k in ("LI", "gate", "tail", "post_li_span")}
    for s in samples:
        require(all(isinstance(s[k], (float, int)) and math.isfinite(s[k]) and s[k] >= 0
                    for k in ("LI1", "LI23", "gate", "tail", "post_li_span")), "Invalid device stage duration")
        require(s["post_li_span"] + .02 >= s["gate"] + s["tail"], "Post-LI interval does not include the gate and tail")
        times["LI"].append(s["LI1"] + s["LI23"])
        for k in ("gate", "tail", "post_li_span"):
            times[k].append(s[k])
    return dict(graph=graph/10, **{k:mean(values) for k,values in times.items()})


def gate_coverage(records, arm):
    require(len(records)==10 and all(len(call)==32 for call in records), "Missing per-row gate receipts")
    valid=True
    rows_w4=[]
    pending_calls=[]
    wait_calls=[]
    other_active=[]
    polls=[]
    for call in records:
        n_pending=n_wait=n_w4=n_other=0
        for r in call:
            windows=r["window_counts"]
            require(len(windows)==4 and all(isinstance(x,int) and x>=0 for x in windows), "Invalid row counts")
            last=max((i for i,n in enumerate(windows,1) if n),default=0)
            st=r["status"]
            code = next((n for n,name in STATUSES.items() if name==st), 0)
            raw = [r["gate_begin_tick"], r["gate_end_tick"], int(r["enabled"]), code, r["pending_cq"], last,
                   r["cursor"], r["sequence"], r["polls"], int(r["first_visible"]), r["raw_cqe"], r["depth"], *windows]
            try:
                decoded = decode(raw, arm=="on")
            except ValueError:
                valid = False
            else:
                valid &= decoded == r
            n_other += 0 < last < 4
            if last==4:
                n_w4+=1
                n_pending+=st=="pending"
                n_wait+=st=="visible" and not r["first_visible"] and r["polls"]>1
                polls.append(r["polls"])
        other_active.append(n_other)
        rows_w4.append(n_w4)
        pending_calls.append(n_pending)
        wait_calls.append(n_wait)
    return dict(valid=bool(valid), rows_with_W4_by_call=rows_w4, other_last_active_window_by_call=other_active,
                observed_pending_by_call=pending_calls,
                waited_until_W4_visible_by_call=wait_calls, max_polls=max(polls,default=0))


def check_gate(gate_info):
    reasons = set()
    if any(any(arm["other_last_active_window_by_call"]) for arm in gate_info.values()):
        reasons.add("gate_also_treated_rows_without_W4")
    if not any(gate_info["off"]["observed_pending_by_call"]) or not any(gate_info["on"]["waited_until_W4_visible_by_call"]):
        reasons.add("no_observed_W4_wait_on_this_block")
    return reasons


def compare_arms(data, *, coverage=gate_coverage, check_intervention=check_gate):
    blocks = data["gate_blocks"]
    require(isinstance(blocks, list) and len(blocks) == 2, "Expected two reverse-order blocks")
    captured = data["captured_work"]
    require(len(captured) == 10 and all(valid_work(x) for x in captured), "Missing captured GET or Index ledger")
    reasons = set()
    if (data.get("shared_capture") is not True or data.get("input_journals") != 10
            or data.get("measured_graphs") != 4):
        reasons.add("missing_shared_capture")

    details = []
    binaries = None
    for block, order in zip(blocks, (["off","on"],["on","off"]), strict=True):
        require(block["order"] == order, "Expected fresh order off/on followed by on/off")
        metrics = {}
        work_matches = {}
        gate_info = {}
        for name in order:
            a = block[name]
            if (a.get("correctness"), a.get("checked_queries"),a.get("checked_rows")) != ("PASS",1280,320):
                reasons.add("missing_correctness")
            protocol = a["graph_protocol"]
            required = {"captured_graphs":1, "calls_per_graph":10, "independent_states":10, "official_graph_submissions":1,
                        "device_event_pairs":1,"profiled_calls":10}
            if any(protocol.get(k) != n for k,n in required.items()):
                reasons.add("unexpected_graph_protocol")
            current = tuple(a.get(k) for k in BINARIES)
            if not all(isinstance(x,str) and SHA.fullmatch(x) for x in current):
                reasons.add("missing_binary_identity")
            if binaries is None:
                binaries = current
            elif binaries != current:
                reasons.add("changed_binary")
            work = a["work"]
            require(len(work) == 10, "Incomplete measured work ledger")
            counts = {k:sum(valid_work(x) and x[k] == y[k] for x,y in zip(work,captured,strict=True)) for k in WORK}
            counts["all_fields"] = sum(valid_work(x) and all(x[k]==y[k] for k in WORK)
                                      for x,y in zip(work,captured,strict=True))
            if counts["all_fields"] != 10:
                reasons.add("changed_GET_Index_queue_or_schedule")
            work_matches[name] = counts
            metrics[name] = measurements(a)
            gate_info[name] = coverage(a["gate_records"], name)
            if not gate_info[name]["valid"]:
                reasons.add("gate_protocol_not_verified")
        reasons.update(check_intervention(gate_info))
        details.append(dict(order=order, means_us=metrics, captured_same_ordinal=work_matches, gate=gate_info))
    info = dict(status="INCONCLUSIVE", reasons=sorted(reasons), blocks=details, savings_us=None)
    if reasons:
        return info
    changes = [{k:b["means_us"]["off"][k]-b["means_us"]["on"][k] for k in STAGES} for b in details]
    for b, delta in zip(details, changes):
        b["off_minus_on_us"]=delta
    avg = {k:mean(x[k] for x in changes) for k in STAGES}
    before = mean(b["means_us"]["off"]["graph"] for b in details)
    if all(x["graph"]>0 and x["post_li_span"]>0 for x in changes):
        status = "FASTER_IN_BOTH_BLOCKS"
    elif all(x["graph"]<0 and x["post_li_span"]<0 for x in changes):
        status = "SLOWER_IN_BOTH_BLOCKS"
    else:
        status = "INCONCLUSIVE_ORDER_OR_STAGE"
    info.update(status=status, savings_us=avg, graph_gain_pct=100*avg["graph"]/before)
    return info


def report_pair(out, *, name, expected_format, control, treatment, compare, print_coverage):
    cell = out / "g7/bs32/block1/fused"
    require((cell/"placement_verified").is_file(), f"Missing measured placement receipt: {cell}")
    d = json.loads((cell/(name+".json")).read_bytes())
    identity=d["identity"]
    site,card=field(out,"site"),int(field(out,"physical_npu"))
    require(d["format"] == expected_format and site in ("B16","B20","B24") and 0 <= card <= 7 and
            (identity["group"],identity["batch"],identity["physical_npu"],identity["host"],identity["native"]) ==
            (7,32,card,field(out,"host"),field(out,"native")), "Unexpected gate experiment, capture or card")
    paired=compare(d)
    if d.get("correctness") != "PASS":
        raise ValueError("TopK/KV/Index/transport validation did not pass")
    result=dict(format="large_q4_"+name+"_bundle_v1", site=site,physical_npu=card, placement=placement(cell/"thp.json"),
                control=control, treatment=treatment,
                assessment=paired, experiment=d)
    target=out.parent.parent/f"{site}-NPU{card}-G7-BS32-{name.replace('_', '-')}.json.gz"
    payload=json.dumps(result, separators=(",",":"),allow_nan=False).encode()
    with NamedTemporaryFile(dir=target.parent,delete=False) as fh:
        tmp=Path(fh.name)
    try:
        tmp.write_bytes(gzip.compress(payload,mtime=0))
        require(gzip.decompress(tmp.read_bytes()) == payload,"Unable to round-trip compressed report")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    for n,block in enumerate(paired["blocks"],1):
        print_coverage(n, block)
        for arm in block["order"]:
            ts=block["means_us"][arm]
            print(f"G7 BS32 block={n} {arm} graph/LI/gate/tail/post_LI_mean_us="
                  + "/".join(f"{ts[k]:.2f}" for k in STAGES))
    print(f"G7 BS32 {name} {paired['status']} reasons={','.join(paired['reasons']) or '-'}")
    if paired["savings_us"] is not None:
        print("G7 BS32 off_minus_on graph/LI/gate/tail/post_LI_mean_us="+
              "/".join(f"{paired['savings_us'][k]:+.2f}" for k in STAGES) +
              f" graph_gain_pct={paired['graph_gain_pct']:+.2f}")
    print(f"RETURN_FILE={target} bytes={target.stat().st_size}")


def print_gate_coverage(n, block):
    pending = sum(block["gate"]["off"]["observed_pending_by_call"])
    waited = sum(block["gate"]["on"]["waited_until_W4_visible_by_call"])
    matches = {name: block["captured_same_ordinal"][name]["all_fields"] for name in ("off","on")}
    print(f"G7 BS32 block={n} W4_rows_pending_off/waited_on={pending}/{waited} "
          f"all_work_matches_off/on={matches['off']}/{matches['on']} of 10 each")


def report(out):
    return report_pair(out, name="last_window_gate", expected_format=FORMAT,
                       control="same_gate_image_single_read_when_pending",
                       treatment="wait_for_last_nonempty_window_CQ_before_starting_tail",
                       compare=compare_arms, print_coverage=print_gate_coverage)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    report(cli.parse_args().root.resolve())
