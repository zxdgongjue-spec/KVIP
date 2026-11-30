# SPDX-License-Identifier: Apache-2.0
"""Find an already paired five-trace BS20 comparison on this host and physical NPU."""
import argparse
import json
import os
from pathlib import Path

from large_batch_placement import field, same_card

GROUPS = {2, 4, 7, 10, 17}


def paired_roots(area, card, native, hostname, machine, boot):
    def compatible(root, arm):
        if root.parent != area or not root.is_dir() or root.resolve() != root:
            return False
        local_machine = field(root, "machine_id")
        same_machine = (local_machine == machine if local_machine and machine
                        else bool(boot and boot == field(root, "boot_id")))
        return (same_machine and field(root, "host") == hostname and field(root, "physical_npu") == str(card)
                and field(root, "native") == native and field(root, "bs20_roster_arm") == arm
                and field(root, "bs20_score_donor_phase") == "2"
                and field(root, "kvaf") == "813f1750a50b7e6c92d5f5397f2fbc05befef6da"
                and field(root, "kvaf_tree") == "1de18e8315137d7a0227c3ae4c82afd45b5fe743"
                and field(root, "selection_oracle") == "captured_logical_scores"
                and field(root, "candidate_blocks") == "1")

    for path in sorted(area.glob("bs20-score-helpers.*/comparison.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
        record = json.loads(path.read_bytes())
        if (record.get("physical_npu"), record.get("donor_phase"), record.get("phase_base")) != (card, 2, 0):
            continue
        roots = []
        for phase, arm in (("guarded", "fixed"), ("guarded", "rolling"), ("natural", "fixed"), ("natural", "rolling")):
            rows = [r for r in record.get(phase, []) if r["arm"] == arm]
            paths = {Path(r["root"]) for r in rows}
            if {r["group"] for r in rows} != GROUPS or len(rows) != 5 or len(paths) != 1:
                break
            root = paths.pop()
            if not compatible(root, arm):
                break
            names = ("placement_verified", "packed_result.json", "thp.json", "bs20-journal.npz")
            if not all((root / f"g{g}/bs20/block1/fused" / name).is_file() for g in GROUPS for name in names):
                break
            roots.append(root)
        if len(set(roots)) == 4:
            return roots[:3]
    return []


def natural_references(current, group, identity):
    from export_large_rank_evidence import observation

    refs = {}
    candidates = current.parent.glob("fixed-q4-four-ranks-one-block.*")
    for base in sorted(candidates, key=lambda p: p.stat().st_mtime_ns, reverse=True):
        arm = field(base, "bs20_roster_arm")
        if (arm not in ("fixed", "rolling") or arm in refs or not same_card(current, base)
                or field(base, "bs20_score_donor_phase") != "2" or
                any(field(base, k) != field(current, k) for k in ("native", "kvaf", "kvaf_tree"))):
            continue
        block = base / f"g{group}/bs20/block1"
        try:
            data = json.loads((block / "fused/packed_result.json").read_bytes())
            if (data.get("bs20_guarded") is not False or data.get("bs20_arm") != arm or
                    data.get("selection_oracle") != "captured_logical_scores"):
                continue
            times, old_identity = observation(base, block, group, 20, "fused")
        except (OSError, KeyError, ValueError, TypeError):
            continue
        if old_identity == identity:
            refs[arm] = dict(archive=str(base), mean_us=times)
    return refs


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("area", type=Path)
    cli.add_argument("card", type=int)
    cli.add_argument("native")
    args = cli.parse_args()
    machine_file = Path("/etc/machine-id")
    machine_id = machine_file.read_text().strip() if machine_file.is_file() else ""
    boot_file = Path("/proc/sys/kernel/random/boot_id")
    boot_id = boot_file.read_text().strip() if boot_file.is_file() else ""
    for match in paired_roots(args.area.resolve(), args.card, args.native, os.uname().nodename, machine_id, boot_id):
        print(match)
