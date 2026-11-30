#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail

base=${KVIP_A5_ROOT:-/home/w00568585/vLLM-DSA}
source_repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
repo=${KVIP_MR46_ROOT:-"$source_repo"}
revision=$(git -C "$repo" rev-parse HEAD)
if [[ -n ${KVIP_MR46_EXPECTED_HEAD:-} && $revision != "$KVIP_MR46_EXPECTED_HEAD" ]]; then
  printf 'Expected MR46 %s at %s, found %s\n' "$KVIP_MR46_EXPECTED_HEAD" "$repo" "$revision" >&2
  exit 1
fi
if ! git -C "$repo" diff --quiet HEAD --; then
  printf 'Expected a clean tracked MR46 checkout at %s\n' "$repo" >&2
  exit 1
fi

export KVIP_KVAF_ROOT=${KVIP_KVAF_ROOT:-"$base/third_party/KVAF-unified-813f1750"}
export KVIP_A5_RESULTS=${KVIP_A5_RESULTS:-"$base/results"}
export KVIP_A5_PHYSICAL_NPU=${KVIP_A5_PHYSICAL_NPU:-0}
export KVIP_A5_DEVICE=${KVIP_A5_DEVICE:-0}
py=${KVIP_PYTHON:-/usr/local/python3.12.13/bin/python3}
dry=false
for option in "$@"; do
  case "$option" in --dry-run|-h|--help) dry=true ;; esac
done
if ! "$dry"; then
  case "$KVIP_A5_PHYSICAL_NPU" in ''|*[!0-9]*) printf 'Invalid physical NPU number\n' >&2; exit 2 ;; esac
  build="$KVIP_KVAF_ROOT/build-npu"
  test "$(git -C "$KVIP_KVAF_ROOT" rev-parse HEAD)" = 813f1750a50b7e6c92d5f5397f2fbc05befef6da
  test -s "$build/bin/kvaf_execute_batch_get_kernels.o"
  test -s "$build/bin/kvaf_execute_batch_put_kernels.o"
  cann=$(sed -n 's/^ASCEND_CANN_PACKAGE_PATH:[^=]*=//p' "$build/CMakeCache.txt")
  if [[ -z $cann || ! -r "$cann/set_env.sh" ]]; then
    printf 'Cannot find the CANN environment recorded in %s\n' "$build/CMakeCache.txt" >&2
    exit 1
  fi
  source "$cann/set_env.sh"
  lidu=${KVIP_LIDU_ROOT:-"$base/third_party/KVIP-mr32/csrc/operators/lidu"}
  libs=("$lidu"/_custom_opp/vendors/*/op_api/lib/libcust_opapi.so)
  if [[ ${#libs[@]} != 1 || ! -f ${libs[0]} ]]; then
    printf 'Expected built LIDU OPP under %s\n' "$lidu" >&2
    exit 1
  fi
  export KVIP_LIDU_OPP="${libs[0]%/op_api/lib/libcust_opapi.so}"
  export ASCEND_CUSTOM_OPP_PATH="$KVIP_LIDU_OPP${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
  export PYTHONPATH="$repo/python:$build/python:$lidu/torch_extension${PYTHONPATH:+:$PYTHONPATH}"
  export KVIP_LIFETCH_WINDOW_Q=0
  mkdir -p "$KVIP_A5_RESULTS"
  exec 9>"$KVIP_A5_RESULTS/.lifetch-a5-12-physical${KVIP_A5_PHYSICAL_NPU}.lock"
  flock -n 9 || { printf 'The selected physical NPU is busy\n' >&2; exit 1; }
fi

exec "$py" -B - "$repo" "$revision" "$@" <<'PY'
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from statistics import mean

repo = Path(sys.argv[1])
revision = sys.argv[2]
sys.path.insert(0, str(repo / "tests/operators/lifetch/support"))
import fixed_q4_a5_12 as bench
from fixed_q4_packed_archive import verify_q1_production
from fixed_q4_packed_report import packed_arm, read_large_q1_block, read_q1_pair
from reporting import atomic_json

SMALL = {
    "off": {},
    "on": {"window_q1": True},
    "reassign": {"score_reassign": True},
    "q2": {"window_q2": True},
}
WIDE = {"native": None, "deferred_q2": 3, "deferred_q4": 4}
LABELS = {
    "serial": "serial", "off": "native", "native": "native", "on": "last_q1",
    "reassign": "last_q1_cold", "q2": "last_q2",
    "deferred_q2": "deferred_dense_q2", "deferred_q4": "deferred_q4",
}
STAGES = {
    "graph": "kv_ready", "LI": "li", "tail": "tail", "li": "serial_li",
    "lidu_prepare": "serial_lidu_prepare", "fetch": "serial_get",
    "LI1": "hot", "LI2": "resident_threshold", "LI3": "cold_service",
    "LI23": "threshold_cold_service", "last_window": "deferred_last_window",
    "inter_kernel_gap": "within_call_kernel_gap", "between_calls": "between_calls",
    "event_edges": "graph_edges",
}


def arms(batch):
    if batch in bench.SMALL_REASSIGN_BATCHES:
        return ("serial", "off", "on", "reassign")
    if batch == 16:
        return ("serial", "off", "on", "q2")
    return ("serial", *WIDE)


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_block(path, result, group, batch):
    serial, _, context = packed_arm(path / "serial", "serial", group, batch, bench.COHORT, result)
    if batch <= 16:
        fused = read_q1_pair(path, group, batch, bench.COHORT, result,
                             with_q2=batch == 16, with_reassign=batch != 16)
    else:
        fused = read_large_q1_block(path, group, batch, bench.COHORT, result,
                                    modes=WIDE, require_widths=True)
    if fused["context"] != context:
        raise ValueError(f"Serial and fused workload, device or placement differ in {path}")
    if serial["full_KV_Index_checked_calls"] != bench.CALLS or len(serial["traffic"]) != bench.CALLS:
        raise ValueError(f"Incomplete serial checks in {path}")
    rows = {"serial": serial}
    for arm in fused["arms"]:
        rows[arm] = json.loads((path / arm / "packed_result.json").read_text())
    return dict(rows=rows, context=context, bridge=fused["fused_bridge_sha256"])


def summarize_arm(batch, label, runs):
    measures = {alias + "_us": mean(run["mean_us"][key] for run in runs)
                for key, alias in STAGES.items() if all(key in run["mean_us"] for run in runs)}
    if batch > 16 and label != "serial":
        measures["threshold_cold_service_and_w3_us"] = (
            measures["threshold_cold_service_us"] + measures.get("deferred_last_window_us", 0)
        )
    measures["kv_ready_forward_us"], measures["kv_ready_reverse_us"] = (
        run["graph_mean_us"] for run in runs
    )
    calls = [call for run in runs for call in run["traffic"]]
    if label == "serial":
        counts = {"final_get_per_call": mean(call["fetch"] for call in calls)}
        counts["total_get_per_call"] = counts["final_get_per_call"]
    else:
        counts = {f"{key}_get_per_call": mean(call[key] for call in calls) for key in ("prefetch", "final")}
        counts["total_get_per_call"] = counts["prefetch_get_per_call"] + counts["final_get_per_call"]
    return dict(batch=batch, arm=label, correctness="PASS", **measures, **counts)


def summarize(batch, forward, reverse):
    if (forward["context"], forward["bridge"]) != (reverse["context"], reverse["bridge"]):
        raise ValueError(f"BS{batch} used different inputs, placement or fused libraries across orders")
    rows = [summarize_arm(batch, LABELS[arm], [block["rows"][arm] for block in (forward, reverse)])
            for arm in arms(batch)]
    reference = {row["arm"]: row for row in rows}
    gains = []
    for row in rows[1:]:
        bases = ["serial"]
        if row["arm"] != "native":
            bases.append("native")
        if row["arm"] == "last_q1_cold":
            bases.append("last_q1")
        for base in bases:
            previous = reference[base]
            savings = {key.removesuffix("_us") + "_saved_us": previous[key] - value
                       for key, value in row.items() if key.endswith("_us") and key in previous}
            metrics = dict(batch=batch, arm=row["arm"], reference=base, **savings,
                           kv_ready_gain_percent=100 * savings["kv_ready_saved_us"] / previous["kv_ready_us"],
                           total_get_delta=row["total_get_per_call"] - previous["total_get_per_call"])
            if base != "serial":
                arm = next(key for key in arms(batch) if LABELS[key] == row["arm"])
                ref = next(key for key in arms(batch) if LABELS[key] == base)
                before = [dict(arms={"a": block["rows"][ref], "b": block["rows"][arm]})
                          for block in (forward, reverse)]
                split, totals = bench.changed_get_counts(before, "a", "b")
                metrics.update(changed_request_get_split=split, changed_request_get_totals=totals)
            gains.append(metrics)
    return rows, gains


def main():
    parser = argparse.ArgumentParser(description="Same-device MR46 serial, native and window policy timings")
    parser.add_argument("--batch", action="append", type=int, choices=bench.FIXED_BATCHES)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--keep-trace", action="store_true")
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    args = parser.parse_args(sys.argv[3:])
    batches = list(dict.fromkeys(args.batch or bench.FIXED_BATCHES))
    if args.timeout_seconds <= 0:
        parser.error("timeout must be positive")
    manifest = dict(revision=revision, batches=batches, calls_per_graph=bench.CALLS,
                    warmup_graphs=bench.WARMUP, fixture=bench.SYNTHETIC_FIXTURE, queries=4,
                    prefetch_tokens=1024, prefetch_rank_start=1024, requested_windows=4,
                    serial_oracles=len(batches), measured_graphs=sum(2 * len(arms(bs)) for bs in batches),
                    order={bs: [LABELS[arm] for arm in arms(bs)] for bs in batches})
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return

    verify_q1_production(repo, revision)
    from nanovllm_dsa_lidu_fused_batch_get_prepare_mtp import lidu_fused_batch_get_prepare_mtp_out
    from large_batch_pair import selected_device
    from workloads import prepare_compact_fixture

    if not callable(lidu_fused_batch_get_prepare_mtp_out):
        raise ValueError("LIDU registration is unavailable")
    args.device, args.physical_npu = selected_device(int(os.environ["KVIP_A5_DEVICE"]),
                                                     int(os.environ["KVIP_A5_PHYSICAL_NPU"]))
    args.kvaf_root = Path(os.environ["KVIP_KVAF_ROOT"]).resolve(strict=True)
    args.cpu_service = args.kvaf_root / "build-cpu/runtime/kvaf_cpu_service"
    args.taskset = shutil.which("taskset")
    if not args.taskset or not os.access(args.cpu_service, os.X_OK):
        raise ValueError(f"Required CPU service or taskset is unavailable: {args.cpu_service}")
    args.window_q1_pair = args.large_window_q1_pair = False
    args.window_q1_switch = True
    node, cpus = bench.cpu_affinity(None)
    adapter = os.environ.get("KVAF_CPU_UB_DEVICE")
    result = Path(tempfile.mkdtemp(prefix=f"mr46-paired-card{args.physical_npu}.",
                                   dir=os.environ["KVIP_A5_RESULTS"]))
    manifest.update(device=args.device, physical_npu=args.physical_npu, cpu_numa=node, status="RUNNING")
    atomic_json(result / "manifest.json", manifest)
    (result / "native.txt").write_text(revision + "\n")
    (result / "physical_npu.txt").write_text(f"{args.physical_npu}\n")
    (result / "host.txt").write_text(os.uname().nodename + "\n")
    print(f"RESULT_ROOT={result}", flush=True)
    fixture = result / "fixture"
    prepare_compact_fixture(fixture, **bench.SYNTHETIC_FIXTURE)
    source = ["--synthetic-fixture", str(fixture)]
    group = bench.SYNTHETIC_GROUP
    summary, gains = [], []
    for batch in batches:
        args.large_window_q_policy = batch > 16
        cell = result / f"bs{batch}"
        cell.mkdir()
        oracle = cell / "oracle" / "serial"
        oracle.parent.mkdir()
        adapter = bench.run_arm(args, oracle, batch, "serial", source, group, node, cpus, adapter=adapter)
        order = arms(batch)
        checked = []
        for index, sequence in enumerate((order, tuple(reversed(order))), 1):
            block = cell / f"block{index}"
            block.mkdir()
            for arm in sequence:
                options = ({"large_window_queries_per_worker": WIDE[arm]}
                           if arm in WIDE else SMALL.get(arm, {}))
                print(f"BS{batch} block={index} arm={LABELS[arm]}", flush=True)
                bench.run_arm(args, block / arm, batch, "serial" if arm == "serial" else "fused",
                              source, group, node, cpus, oracle=oracle, adapter=adapter, **options)
            checked.append(read_block(block, result, group, batch))
        rows, comparison = summarize(batch, *checked)
        summary.extend(rows)
        gains.extend(comparison)
        write_csv(result / "summary.csv", summary)
        write_csv(result / "deltas.csv", gains)
        print(f"BS{batch} PASS " + ", ".join(f"{row['arm']}={row['kv_ready_us']:.2f}us" for row in rows),
              flush=True)
    manifest["status"] = "COMPLETED"
    atomic_json(result / "manifest.json", manifest)
    print(f"PACKED_COMPLETE cells={len(batches)} SUMMARY={result / 'summary.csv'}", flush=True)
    print(f"DELTAS={result / 'deltas.csv'}", flush=True)


if __name__ == "__main__":
    main()
PY
