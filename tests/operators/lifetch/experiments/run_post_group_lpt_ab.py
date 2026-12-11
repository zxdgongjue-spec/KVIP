#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Paired Host20 validation for the already-merged PostGroup Second-Slot LPT policy.

Runs RR/LPT in ABBA order for the original R3 equal-length and R4 variable-length
BS8 profiles. Prefetch stays OFF. This is a validation harness; it does not
change KVIP kernels, KVAF, LIDU OPP, or the default PostGroup policy.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys

LIFETCH = Path(__file__).resolve().parents[1]
ROOT = LIFETCH.parents[2]
TEST = LIFETCH / "test_lifetch.py"

CASES = {
    "r3_equal_128k": [131072] * 8,
    "r4_varlen_128k_64k_32k_16k": [131072, 65536, 32768, 16384] * 2,
}
ORDERS = ("rr", "second-slot-lpt", "second-slot-lpt", "rr")
METRICS = (
    "fused_mean_us",
    "fused_p50_us",
    "fused_p90_us",
    "last_post_ticks",
    "second_slot_queue_mean_ticks",
    "second_slot_queue_max_ticks",
    "cq_tail_ticks",
    "commit_tail_ticks",
    "last_commit_ticks",
    "first_wqe_to_last_cq_ticks",
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def make_environment(kvaf_root):
    env = os.environ.copy()
    kvaf_python = kvaf_root / "build-npu" / "python"
    get_kernel = kvaf_root / "build-npu" / "bin" / "kvaf_execute_batch_get_kernels.o"
    put_kernel = kvaf_root / "build-npu" / "bin" / "kvaf_execute_batch_put_kernels.o"
    opp = ROOT / "csrc/operators/lidu/_custom_opp/vendors/customize"
    opp_so = opp / "op_api/lib/libcust_opapi.so"

    for path in (kvaf_python / "kvaf/__init__.py", get_kernel, put_kernel, opp_so):
        require(path.is_file(), f"required dependency missing: {path}")

    # Do not inherit KVIP/KVAF paths from another worktree or prior experiment.
    extra_pythonpath = [
        item for item in env.get("PYTHONPATH", "").split(os.pathsep)
        if item and "KVIP" not in item and "KVAF" not in item
    ]
    pythonpath = [str(ROOT / "python"), str(kvaf_python), *extra_pythonpath]
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    env["KVAF_BATCH_GET_KERNEL"] = str(get_kernel)
    env["KVAF_BATCH_PUT_KERNEL"] = str(put_kernel)
    env["ASCEND_CUSTOM_OPP_PATH"] = str(opp)
    env["NANOVLLM_CUST_OPAPI_LIB"] = str(opp_so)

    # Keep Block Select identical in both arms; this experiment isolates PostGroup.
    env["KVIP_LIFETCHV2_BLOCK_SELECT_B1"] = "0"
    return env


def check_service(server):
    host, port_text = server.rsplit(":", 1)
    with socket.create_connection((host, int(port_text)), timeout=3):
        return


def import_preflight(env):
    command = [
        sys.executable, "-c",
        "import kvip, kvaf; "
        "print('KVIP_MODULE=' + kvip.__file__); "
        "print('KVAF_MODULE=' + kvaf.__file__); "
        "print('IMPORT=PASS')",
    ]
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def build_command(args, lengths, policy, output):
    return [
        sys.executable, str(TEST), "diagnose",
        "--level", "3",
        "--operator", "lifetchv2",
        "--transport", "urma",
        "--device", str(args.device),
        "--kvaf-root", str(args.kvaf_root.resolve()),
        "--kvaf-server", args.kvaf_server,
        "--history", "131072",
        "--resident", "16384",
        "--queries", "4",
        "--index-heads", "32",
        "--seed", "43",
        "--batch-per-round", "8",
        "--post-aiv-count", "16",
        "--post-group-policy", policy,
        "--prefetch-tokens", "0",
        "--batches", "8",
        "--key-lengths", ",".join(map(str, lengths)),
        "--miss-percent", str(args.miss_percent),
        "--warmup", str(args.warmup),
        "--iterations", str(args.iterations),
        "--timeout-seconds", str(args.timeout_seconds),
        "--output", str(output),
    ]


def locate_report(output):
    reports = list(output.glob("*/cases/diagnose/miss*/case-b*/report.json"))
    require(len(reports) == 1, f"expected one report under {output}, found {len(reports)}")
    return reports[0]


def read_run(output, lengths, policy, iterations):
    report_path = locate_report(output)
    report = json.loads(report_path.read_text())
    require(report.get("execution") == "COMPLETED", f"incomplete execution: {report_path}")
    require(report.get("correctness") == "PASS", f"correctness did not PASS: {report_path}")
    require(report.get("key_lengths") == lengths, f"key_lengths mismatch: {report_path}")

    timing = report["timing"]["prototype_with_update"]
    require(timing.get("samples") == iterations, f"expected {iterations} graph samples: {report_path}")

    timeline_path = report_path.with_name("v2_timeline.json")
    require(timeline_path.is_file(), f"timeline missing: {timeline_path}")
    timeline = json.loads(timeline_path.read_text())

    require(timeline.get("post_group_policy_requested") == policy,
            f"requested policy mismatch in {timeline_path}")
    require(timeline.get("post_group_policy_applied") == policy,
            f"policy fell back or was not applied in {timeline_path}")

    rows = timeline.get("rows", [])
    group_rows = timeline.get("post_group_rows", [])
    require(len(rows) == len(lengths), f"timeline row count mismatch: {timeline_path}")
    require(len(group_rows) == 4 and all(len(g.get("requests", [])) == 2 for g in group_rows),
            f"expected four 2-row PostGroups: {timeline_path}")

    request_rows = {int(row["request"]): row for row in rows}
    require(len(request_rows) == len(lengths), f"duplicate/missing timeline request: {timeline_path}")
    second_requests = [int(g["requests"][1]) for g in group_rows]
    second_queues = [int(request_rows[row]["queue"]) for row in second_requests]

    planner_ticks = timeline.get("post_group_planner_ticks", [])
    if policy == "second-slot-lpt":
        require(len(planner_ticks) == 4, f"missing device Planner trace: {timeline_path}")
        require(all(len(item.get("by_q", [])) == 4 for item in planner_ticks),
                f"invalid per-Q Planner trace: {timeline_path}")
        require(all(max(item["by_q"]) > 0 for item in planner_ticks),
                f"Second-Slot LPT Planner did not execute: {timeline_path}")

    return {
        "policy": policy,
        "execution": report["execution"],
        "correctness": report["correctness"],
        "key_lengths": report["key_lengths"],
        "v2_misses": report.get("v2_misses"),
        "fused_mean_us": float(timing["mean_us"]),
        "fused_p50_us": float(timing["p50_us"]),
        "fused_p90_us": float(timing["p90_us"]),
        "last_post_ticks": int(timeline["last_post"]),
        "second_slot_queue_mean_ticks": statistics.mean(second_queues),
        "second_slot_queue_max_ticks": max(second_queues),
        "second_slot_queue_by_request": dict(zip(second_requests, second_queues)),
        "cq_tail_ticks": int(timeline["cq_tail"]),
        "commit_tail_ticks": int(timeline["commit_tail"]),
        "last_commit_ticks": int(timeline["last_commit"]),
        "first_wqe_to_last_cq_ticks": int(timeline["first_wqe_to_last_cq"]),
        "post_group_rows": group_rows,
        "post_group_planner_ticks": planner_ticks,
        "report_path": str(report_path),
        "timeline_path": str(timeline_path),
    }


def run_one(args, env, case_name, lengths, index, policy):
    output = args.output / case_name / f"{index:02d}-{policy}"
    output.mkdir(parents=True, exist_ok=False)
    command = build_command(args, lengths, policy, output)
    (output / "command.json").write_text(json.dumps(command, indent=2) + "\n")

    console = output / "console.log"
    with console.open("w") as stream:
        result = subprocess.run(command, cwd=ROOT, env=env,
                                stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        tail = console.read_text(errors="replace").splitlines()[-60:]
        raise RuntimeError(
            f"{case_name} {policy} failed with rc={result.returncode}; "
            f"log={console}\n" + "\n".join(tail)
        )
    return read_run(output, lengths, policy, args.iterations)


def median_metric(runs, key):
    return statistics.median(float(run[key]) for run in runs)


def summarize_case(case_name, case_runs):
    policies = {
        policy: [run for run in case_runs if run["policy"] == policy]
        for policy in ("rr", "second-slot-lpt")
    }
    require(len(policies["rr"]) == 2 and len(policies["second-slot-lpt"]) == 2,
            f"{case_name}: expected two runs per policy")

    rr_misses = [json.dumps(run["v2_misses"], sort_keys=True) for run in policies["rr"]]
    lpt_misses = [json.dumps(run["v2_misses"], sort_keys=True) for run in policies["second-slot-lpt"]]
    require(len(set(rr_misses + lpt_misses)) == 1,
            f"{case_name}: per-request V2 miss counts differ between A/B runs")

    summary = {"case": case_name, "policies": {}, "delta": {}}
    for policy, runs in policies.items():
        summary["policies"][policy] = {
            key: median_metric(runs, key) for key in METRICS
        }
        summary["policies"][policy]["post_group_rows"] = runs[-1]["post_group_rows"]

    rr = summary["policies"]["rr"]
    lpt = summary["policies"]["second-slot-lpt"]
    for key in METRICS:
        base = rr[key]
        candidate = lpt[key]
        saved = base - candidate
        summary["delta"][key] = {
            "rr": base,
            "second_slot_lpt": candidate,
            "saved": saved,
            "saved_percent": (saved / base * 100.0) if base else 0.0,
        }
    return summary


def write_outputs(root, conditions, all_runs, summaries):
    (root / "conditions.json").write_text(json.dumps(conditions, indent=2) + "\n")
    (root / "runs.json").write_text(json.dumps(all_runs, indent=2) + "\n")
    (root / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")

    with (root / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "metric", "RR", "SecondSlotLPT", "saved", "saved_percent"])
        for summary in summaries:
            for metric, values in summary["delta"].items():
                writer.writerow([
                    summary["case"], metric, values["rr"], values["second_slot_lpt"],
                    values["saved"], values["saved_percent"],
                ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True, help="NPU device ID, e.g. 7")
    parser.add_argument("--kvaf-root", type=Path, required=True)
    parser.add_argument("--kvaf-server", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--matrix", choices=("r3", "r4", "both"), default="both")
    parser.add_argument("--miss-percent", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--timeout-seconds", type=int, default=900)
    args = parser.parse_args()

    require(0 <= args.device <= 7, "device must be in [0,7]")
    require(args.iterations >= 2 and args.warmup >= 0, "invalid warmup/iteration count")
    require(not args.output.exists(), f"output already exists: {args.output}")
    require(TEST.is_file(), f"test entry missing: {TEST}")
    args.output.mkdir(parents=True, exist_ok=False)

    env = make_environment(args.kvaf_root.resolve())
    check_service(args.kvaf_server)
    import_preflight(env)

    selected_cases = (
        list(CASES.items()) if args.matrix == "both"
        else [(name, lengths) for name, lengths in CASES.items()
              if (args.matrix == "r3" and name.startswith("r3")) or
                 (args.matrix == "r4" and name.startswith("r4"))]
    )
    conditions = {
        "repository": "zxdgongjue-spec/KVIP",
        "base_ref": "main-nextgen",
        "device": args.device,
        "kvaf_server": args.kvaf_server,
        "transport": "urma",
        "input": "synthetic",
        "batch": 8,
        "batch_per_round": 8,
        "history": 131072,
        "resident": 16384,
        "queries": 4,
        "index_heads": 32,
        "post_aiv_count": 16,
        "miss_percent": args.miss_percent,
        "prefetch": "OFF",
        "prefetch_tokens": 0,
        "block_select_b1": "OFF",
        "seed": 43,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "timeout_seconds": args.timeout_seconds,
        "orders": list(ORDERS),
        "lengths": {name: lengths for name, lengths in selected_cases},
    }
    all_runs = []
    summaries = []

    print(f"SESSION=host20 TASK=POSTGROUP_SECOND_SLOT_LPT_AB PHASE={args.matrix.upper()}")
    print(f"DEVICE={args.device} PREFETCH=OFF KVAF={args.kvaf_server}")
    print("ORDER=RR,LPT,LPT,RR")

    for case_name, lengths in selected_cases:
        case_runs = []
        print(f"\n===== CASE {case_name} lengths={lengths} =====")
        for index, policy in enumerate(ORDERS, start=1):
            print(f"START {case_name} RUN={index} POLICY={policy}", flush=True)
            result = run_one(args, env, case_name, lengths, index, policy)
            case_runs.append(result)
            all_runs.append({"case": case_name, **result})
            print(
                f"PASS {case_name} RUN={index} POLICY={policy} "
                f"FUSED_P50={result['fused_p50_us']:.3f}us "
                f"LAST_POST={result['last_post_ticks']}ticks "
                f"SECOND_QUEUE={result['second_slot_queue_mean_ticks']:.1f}ticks",
                flush=True,
            )
        summary = summarize_case(case_name, case_runs)
        summaries.append(summary)
        print(f"\n===== SUMMARY {case_name} =====")
        for metric, values in summary["delta"].items():
            print(
                f"{metric}: RR={values['rr']:.3f} "
                f"LPT={values['second_slot_lpt']:.3f} "
                f"SAVED={values['saved']:.3f} "
                f"SAVED_PCT={values['saved_percent']:.2f}%"
            )

    write_outputs(args.output, conditions, all_runs, summaries)
    print(f"\nPOSTGROUP_LPT_AB_PASS output={args.output}")
    print(f"SUMMARY={args.output / 'summary.csv'}")


if __name__ == "__main__":
    main()
