#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Put each complete large-batch native comparison on one idle A5 card."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


BATCHES = (32, 28, 24, 20)
RUNNER = "tests/operators/lifetch/run_mr46_baseline_a5.sh"
FILES = ("summary.csv", "rounds.csv", "deltas.csv")
ACL_MAP = r"""
import ctypes as c
import json

acl = c.CDLL("libascendcl.so")
if acl.aclInit(None):
    raise SystemExit("aclInit failed")
try:
    count = c.c_uint32()
    if acl.aclrtGetDeviceCount(c.byref(count)):
        raise SystemExit("aclrtGetDeviceCount failed")
    cards = {}
    for ordinal in range(count.value):
        logical, physical = c.c_int32(), c.c_int32()
        if acl.aclrtGetLogicDevIdByUserDevId(ordinal, c.byref(logical)):
            continue
        if acl.aclrtGetPhyDevIdByLogicDevId(logical.value, c.byref(physical)):
            continue
        cards[physical.value] = ordinal
    print("KVIP_ACL_MAP=" + json.dumps(cards))
finally:
    acl.aclFinalize()
"""
CANN = r"""
set -eo pipefail
cann=$(sed -n 's/^ASCEND_CANN_PACKAGE_PATH:[^=]*=//p' "$1/build-npu/CMakeCache.txt")
test -n "$cann"
source "$cann/set_env.sh"
exec "$2" -B -
"""


def capture(*command, **kwargs):
    return subprocess.check_output(command, text=True, **kwargs).strip()


def idle_cards():
    return {int(card) for card in re.findall(r"No running processes found in NPU\s+(\d+)\b",
                                            capture("npu-smi", "info"))}


def visible_cards(container, kvaf, python):
    output = capture("docker", "exec", "-i", "-w", "/", container, "bash", "-c",
                     CANN, "probe", str(kvaf), python, input=ACL_MAP)
    record = next((line for line in output.splitlines() if line.startswith("KVIP_ACL_MAP=")), "")
    if not record:
        raise ValueError(f"Missing ACL card map from {container}")
    return {int(physical): ordinal for physical, ordinal in json.loads(record.split("=", 1)[1]).items()}


def placements(values, parser):
    result = {}
    for value in values:
        card, _, placement = value.partition(":")
        numa, _, adapter = placement.partition(":")
        if not card.isdecimal() or not numa.isdecimal() or not adapter or int(card) in result:
            parser.error(f"Invalid --placement {value!r}; expected PHYSICAL:NUMA:UB_DEVICE")
        result[int(card)] = numa, adapter
    return result


def assign(batches, idle, visible, requested, placement, jobs):
    cards = sorted(idle & visible.keys() & (set(requested) if requested else idle))
    selected = []
    used_adapters = set()
    for physical in cards:
        numa, adapter = placement.get(physical, ("", ""))
        if adapter and adapter in used_adapters:
            continue
        container, ordinal = visible[physical]
        selected.append(dict(physical=physical, container=container, ordinal=ordinal,
                             numa=numa, adapter=adapter, batches=[]))
        if adapter:
            used_adapters.add(adapter)
        if len(selected) == min(len(batches), jobs):
            break
    if not selected:
        raise ValueError("No requested idle physical NPU is visible in the A5 container")
    for index, batch in enumerate(batches):
        selected[index % len(selected)]["batches"].append(batch)
    return selected


def run_card(slot, args, repo, root, results, job, revision):
    physical = slot["physical"]
    env = {
        "KVIP_A5_ROOT": root, "KVIP_A5_RESULTS": results, "KVIP_MR46_ROOT": repo,
        "KVIP_MR46_EXPECTED_HEAD": revision, "KVIP_KVAF_ROOT": args.kvaf,
        "KVIP_LIDU_ROOT": args.lidu, "KVIP_PYTHON": args.python,
        "KVIP_A5_PHYSICAL_NPU": physical, "KVIP_A5_DEVICE": slot["ordinal"],
        "KVIP_A5_CPU_NUMA": slot["numa"], "KVAF_CPU_UB_DEVICE": slot["adapter"],
    }
    command = ["docker", "exec", "-w", str(repo)]
    for key, value in env.items():
        command.extend(("-e", f"{key}={value}"))
    command.extend((slot["container"], "bash", str(repo / RUNNER), "--native-only",
                    "--timeout-seconds", str(args.timeout_seconds)))
    if args.include_serial:
        command.append("--include-serial")
    outcomes = []
    for batch in slot["batches"]:
        log = job / f"bs{batch}-card{physical}.log"
        entry = dict(batch=batch, physical=physical, container=slot["container"], ordinal=slot["ordinal"],
                     log=str(log), status="FAILED")
        print(f"START BS{batch} card={physical} log={log}", flush=True)
        try:
            if physical not in idle_cards():
                raise ValueError(f"Card {physical} is no longer idle")
            with log.open("w") as stream:
                subprocess.run([*command, "--batch", str(batch)], stdout=stream,
                               stderr=subprocess.STDOUT, check=True)
            with log.open() as stream:
                result = next((line.split("=", 1)[1].strip() for line in stream
                               if line.startswith("RESULT_ROOT=")), "")
            if not result:
                raise ValueError("Worker did not report RESULT_ROOT")
            result = Path(result)
            if result.resolve().parent != results:
                raise ValueError(f"Unexpected result path {result}")
            manifest = json.loads((result / "manifest.json").read_text())
            if (manifest["status"], manifest["batches_complete"], manifest["physical_npu"],
                manifest["runner_revision"]) != ("COMPLETED", [batch], physical, revision):
                raise ValueError(f"Unexpected manifest in {result}")
            if not all((result / name).is_file() for name in FILES):
                raise ValueError(f"Missing CSV artifacts in {result}")
            entry.update(status="PASS", result=str(result), cpu_numa=manifest["cpu_numa"],
                         cpu_ub_device=manifest["cpu_ub_device"])
        except (OSError, subprocess.CalledProcessError, KeyError, ValueError) as error:
            entry["error"] = str(error)
        outcomes.append(entry)
        print(f"END BS{batch} card={physical} status={entry['status']} log={log}", flush=True)
    return outcomes


def merge_csv(job, outcomes):
    for name in FILES:
        rows = []
        for entry in outcomes:
            if entry["status"] != "PASS":
                continue
            with (Path(entry["result"]) / name).open(newline="") as stream:
                rows.extend(dict(row, physical_npu=entry["physical"], result_root=entry["result"])
                            for row in csv.DictReader(stream))
        if rows:
            fields = list(dict.fromkeys(key for row in rows for key in row))
            with (job / name).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/home/w00568585/vLLM-DSA"))
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--container", action="append",
                        help="existing A5 container; repeat when separately mapped cards need other containers")
    parser.add_argument("--kvaf", type=Path)
    parser.add_argument("--lidu", type=Path)
    parser.add_argument("--python", default="/usr/local/python3.12.13/bin/python3")
    parser.add_argument("--batch", type=int, choices=BATCHES, action="append")
    parser.add_argument("--card", type=int, action="append")
    parser.add_argument("--placement", action="append", default=[], metavar="PHYSICAL:NUMA:UB_DEVICE")
    parser.add_argument("--jobs", type=int, default=len(BATCHES))
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    parser.add_argument("--include-serial", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1 or args.timeout_seconds < 1:
        parser.error("jobs and timeout must be positive")
    placement = placements(args.placement, parser)
    root, repo = args.root.resolve(), args.repo.resolve()
    args.kvaf = args.kvaf or root / "third_party/KVAF-unified-813f1750"
    args.lidu = args.lidu or root / "third_party/KVIP-mr32/csrc/operators/lidu"
    results = root / "results"
    revision = capture("git", "-C", str(repo), "rev-parse", "HEAD")
    containers = args.container or [os.environ.get("KVIP_A5_CONTAINER", "kvip-mr32-a5")]
    visible = {}
    for container in dict.fromkeys(containers):
        inside = capture("docker", "exec", "-w", "/", container, "git", "-C", str(repo), "rev-parse", "HEAD")
        if inside != revision:
            raise SystemExit(f"{container} does not see the host experiment checkout {repo} at {revision}")
        for physical, ordinal in visible_cards(container, args.kvaf, args.python).items():
            visible.setdefault(physical, (container, ordinal))
    batches = list(dict.fromkeys(args.batch or BATCHES))
    slots = assign(batches, idle_cards(), visible, args.card, placement, args.jobs)
    plan = dict(revision=revision, serial_timing=args.include_serial, slots=slots)
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run:
        return
    results.mkdir(parents=True, exist_ok=True)
    job = Path(tempfile.mkdtemp(prefix="mr46-native-parallel.", dir=results))
    (job / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(f"PARALLEL_ROOT={job}", flush=True)
    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        workers = [pool.submit(run_card, slot, args, repo, root, results, job, revision) for slot in slots]
        outcomes = sorted((entry for worker in workers for entry in worker.result()), key=lambda row: row["batch"])
    (job / "outcomes.json").write_text(json.dumps(outcomes, indent=2) + "\n")
    merge_csv(job, outcomes)
    failed = [entry["batch"] for entry in outcomes if entry["status"] != "PASS"]
    if failed:
        raise SystemExit(f"Incomplete batches {failed}; see {job / 'outcomes.json'}")
    print(f"PARALLEL_COMPLETE cells={len(outcomes)} SUMMARY={job / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
