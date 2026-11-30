# SPDX-License-Identifier: Apache-2.0
"""Compare the live last-window gate on identical BS20 graph resources."""
from pathlib import Path

import numpy as np


STATUS = ("disabled", "ineligible", "inactive", "ready", "cleared", "expired")


def read_receipt(words, enabled, final_counts):
    counts = np.asarray(final_counts)
    if words.shape != (81, 16) or counts.shape != (20, 4) or words[0, 0] != int(enabled):
        raise ValueError("Invalid BS20 gate control or per-Q receipt layout")
    codes = words[1:, 0].reshape(20, 4)
    # Only Q3/Q4 may defer, and only when the ordinary planner splits that Q.
    eligible = (counts.sum(axis=1)[:, None] >= 256) & (counts > 1)
    eligible[:, :2] = False
    if enabled:
        valid = np.where(eligible, (3 <= codes) & (codes <= 6), codes == 2)
    else:
        valid = codes == 1
    if not valid.all():
        row, q = np.argwhere(~valid)[0]
        raise ValueError(f"Invalid or unwritten first-Post receipt for row {row}, Q{q+1}: {codes[row,q]}")
    return {name: int((codes == code).sum()) for code, name in enumerate(STATUS, 1)}


def arm_receipts(states, frozen, schedules, enabled, scope):
    from bs20_stage_diagnostic import signatures

    calls = [read_receipt(s._bs20_flow.cpu().numpy(), enabled, t["row_query_final"])
             for s, t in zip(states, frozen.traffic, strict=True)]
    totals = {name: sum(c[name] for c in calls) for name in STATUS}
    if len(calls) != 10 or sum(totals.values()) != 800:
        raise ValueError("Expected 80 gate decisions for each of ten independent states")
    decisions = dict(per_call=calls, totals=totals, confirmed_pending_queries=totals["cleared"] + totals["expired"])
    if scope == "guarded":
        work = signatures(states, frozen, schedules)
    else:
        work = [(r["phase"], r["owners"], r["work"]["windows"], r["work"]["tail"])
                for r in frozen.roster_checks]
    return decisions, work


def measure(run, ex, torch, states, sequence, config, directory, args, oracle, control, scope, proof, site):
    if site not in ("B20", "B24") or args.group not in (4, 7, 10, 17, 2):
        raise ValueError("Expected a paired site and an archived BS20 trace")
    # Reverse the arm order across sites; alternate the first arm over traces.
    first_enabled = (site == "B20") == (args.group in (7, 17))
    arms, results = {}, {}
    for enabled in (first_enabled, not first_enabled):
        label = "on" if enabled else "off"
        record = arms[label] = {}
        results[label] = run(ex, torch, states, sequence, config, Path(directory)/label, args, oracle,
                             control, scope, record, stage_arm="fine_order", flow=enabled)
    off, on = arms["off"], arms["on"]
    for field in ("symbol", "li_build_fingerprint", "tail_build_fingerprint", "graph_protocol", "scope"):
        if on[field] != off[field]:
            raise ValueError(f"Flow arms differ in {field}")
    same_work = sum(a == b for a, b in zip(off.pop("flow_work"), on.pop("flow_work"), strict=True))
    if scope == "guarded" and (same_work != 10 or on["scheduling"] != off["scheduling"]):
        raise ValueError("Frozen flow arms changed four-window GETs, routes, addresses or private queues")
    keys = ("graph", "LI", "tail")
    diagnostics = {label: rec.pop("gate_receipt") for label, rec in arms.items()}
    proof.update(on, combined_pair=True, flow_diagnostics=diagnostics, flow_order=list(arms),
                 flow_same_work_calls=same_work,
                 flow_saved_us={k: off["mean_us"][k] - on["mean_us"][k] for k in keys})
    if "natural_work_receipts" in off:
        proof.pop("natural_work_receipts")
        proof["natural_work_by_arm"] = {label: record["natural_work_receipts"] for label, record in arms.items()}
    for label, record in arms.items():
        proof["flow_" + label] = {k: record[k] for k in ("mean_us", "p50_us", "graph_protocol", "traffic")}
    return results["on"]
