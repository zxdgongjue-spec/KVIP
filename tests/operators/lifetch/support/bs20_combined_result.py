# SPDX-License-Identifier: Apache-2.0
"""Publish same-card BS20 five-trace natural timing and frozen-GET control receipts."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from bs20_card_archives import natural_references
from bs20_tail_recovery import read_result
from fixed_q4_packed_archive import IDENTITY_KEYS
from four_rank_followup import serial_reference
from large_batch_placement import field, placement
from reporting import atomic_json

GROUPS = (4, 7, 10, 17, 2)
STAGES = ("graph", "LI", "tail")
PRIOR_STRICT = "8d0cda831bcb7ae543e2b65ec9f57d1791220125"


def saved(reference, candidate):
    return {stage: reference[stage] - candidate[stage] for stage in STAGES}


def print_difference(group, label, delta):
    metrics = "/".join(f"{delta[stage]:+.2f}" for stage in STAGES)
    print(f"G{group} BS20 {label} graph/LI/tail_saved_mean_us={metrics}")


def checked_arm(folder, group, site, scope, card=None):
    record = read_result(folder / "candidate.json")
    protocol = record["graph_protocol"]
    expected = {"calls_per_graph": 10, "captured_graphs": 1, "independent_states": 10,
                "warmup_graph_submissions": 4, "official_graph_submissions": 1, "device_event_pairs": 1}
    if card is None:
        card = {"B20": 7, "B24": 0}[site]
    if (not (folder / "placement_verified").is_file()
            or record["identity"]["physical_npu"] != card or record["identity"]["batch"] != 20
            or record["group"] != group or record["identity"]["group"] != group or record["scope"] != scope
            or not record.get("combined_pair") or record["checked_rows"] != 200
            or record["checked_queries"] != 800 or record["private_CQ_checked_queries"] != 800
            or record["flow_on"]["graph_protocol"] != protocol or record["flow_off"]["graph_protocol"] != protocol
            or any(protocol.get(key) != value for key, value in expected.items())):
        raise ValueError(f"Incomplete BS20 combined graph or placement: {folder}")
    return record


def previous_strict(root, group, site, natural, folder):
    if natural["identity"]["physical_npu"] != {"B20": 7, "B24": 0}[site]:
        return None
    directory = root.parent / f"bs20-tail-packed-strict-{site}-{PRIOR_STRICT}" / f"g{group}/natural/rolling"
    if not (directory / "placement_verified").is_file() or not (directory / "candidate.json").is_file():
        return None
    old = json.loads((directory / "candidate.json").read_bytes())
    if (old["correctness"] != "PASS" or old["controller"] != PRIOR_STRICT or old["group"] != group
            or old["scope"] != "natural" or old["stage_arm"] != "fine_order"
            or old["control_root"] != natural["control_root"] or old["identity"] != natural["identity"]
            or old["graph_protocol"] != natural["graph_protocol"] or old["checked_rows"] != 200
            or placement(directory / "thp.json") != placement(folder / "thp.json")):
        raise ValueError(f"Incompatible strict natural archive: {directory}")
    return {"archive": str(directory), "mean_us": old["mean_us"], "p50_us": old["p50_us"]}


def publish(root, target, site):
    card = int(os.environ.get("BS20_TAIL_TARGET_CARD", {"B20": 7, "B24": 0}[site]))
    live = os.environ.get("BS20_TAIL_LIVE") == "1"
    if live and (site != "B20" or card != 0 or field(root, "physical_npu") != "0"):
        raise ValueError("Expected a live B20 NPU0 result root")
    cells = []
    for group in GROUPS:
        guarded_dir = root / f"g{group}/rolling"
        natural_dir = root / f"g{group}/natural/rolling"
        natural = checked_arm(natural_dir, group, site, "natural", card)
        if live:
            identity = natural["identity"]
            if (field(root, "host") != identity["host"] or field(root, "native") != identity["native"]
                    or natural["host_boot_id"] != field(root, "boot_id")):
                raise ValueError(f"G{group} natural result belongs to another run")
            guard = natural["live_guarded"]
            has_guard = guard.get("status") != "unavailable"
            if has_guard and (guard["correctness"] != "PASS" or guard["flow_same_work_calls"] != 10 or
                              guard["physical_npu"] != card or guard["graph_protocol"] != natural["graph_protocol"]):
                raise ValueError(f"G{group} local guarded result is incomplete")
            key = ({k: identity[k] for k in IDENTITY_KEYS}, placement(natural_dir / "thp.json"))
            refs = dict(arms=natural_references(root, group, key), serial=serial_reference(root, key, group, 20))
            print(f"G{group} BS20 frozen_GET_same_work_calls=" +
                  ("10/10" if has_guard else f"UNAVAILABLE {guard.get('reason', '')}"))
        else:
            guard = checked_arm(guarded_dir, group, site, "guarded", card)
            has_guard = True
            refs = guard["natural_control"]
            if (guard["identity"] != natural["identity"] or guard["graph_protocol"] != natural["graph_protocol"]
                    or guard["flow_same_work_calls"] != 10 or natural["control_root"] != refs["arms"]["rolling"]["archive"]):
                raise ValueError(f"G{group} natural and guarded runs do not share the matched archive")
        tested = natural["flow_on"]["mean_us"]
        comparisons = {"flow_off_same_session": saved(natural["flow_off"]["mean_us"], tested)}
        for arm, ref in refs["arms"].items():
            comparisons[f"{arm}_natural_archive"] = saved(ref["mean_us"], tested)
        old = previous_strict(root, group, site, natural, natural_dir)
        if old:
            comparisons["strict_natural_archive"] = saved(old["mean_us"], tested)
        for label, delta in comparisons.items():
            print_difference(group, label, delta)
        serial = refs["serial"]
        if serial:
            gain = 100 * (1 - tested["graph"] / serial["graph"])
            comparisons["same_card_serial_archive"] = dict(saved(serial, tested), graph_gain_pct=gain)
            print(f"G{group} BS20 same_card_serial graph_gain_pct={gain:+.2f} archive={serial['source']}")
        else:
            print(f"G{group} BS20 same_card_serial=UNAVAILABLE")
        cells.append(dict(group=group, identity=natural["identity"], graph_protocol=natural["graph_protocol"],
                          flow_off=natural["flow_off"], flow_on=natural["flow_on"],
                          natural_same_work_calls=natural["flow_same_work_calls"],
                          guarded_same_work_calls=guard["flow_same_work_calls"] if has_guard else None,
                          flow_diagnostics=natural["flow_diagnostics"], guarded_flow_diagnostics=guard.get("flow_diagnostics"),
                          guarded_status=guard.get("status", "pass"),
                          get_control=guard.get("get_control"),
                          guarded_file=str((natural_dir if live else guarded_dir) / "candidate.json") if has_guard else None,
                          natural_file=str(natural_dir / "candidate.json"), references=refs,
                          strict_archive=old, saved_mean_us=comparisons))
    atomic_json(target, dict(site=site, physical_npu=card, controller=os.environ["BS20_TAIL_CONTROLLER_REV"],
                             result_root=str(root), groups=list(GROUPS), cases=cells))
    target.chmod(0o644)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    serial_gains = [case["saved_mean_us"]["same_card_serial_archive"]["graph_gain_pct"]
                    for case in cells if "same_card_serial_archive" in case["saved_mean_us"]]
    print(f"SAME_CARD_SERIAL matched={len(serial_gains)}/{len(cells)} "
          f"at_least_15pct={sum(g >= 15 for g in serial_gains)} at_least_20pct={sum(g >= 20 for g in serial_gains)}")
    print(f"RETURN_FILE={target.resolve()} bytes={target.stat().st_size} sha256={digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    publish(args.root, args.target, os.environ["BS20_TAIL_SITE"])
