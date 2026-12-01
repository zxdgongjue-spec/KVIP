# SPDX-License-Identifier: Apache-2.0
"""Nine-batch paired A5 benchmark using the existing Fixed-Q4 packed workers."""

import argparse
import csv
import io
import json
import os
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import tarfile
import tempfile
from typing import NamedTuple

import fixed_q4_a5_12 as bench
from fixed_q4_packed_archive import NATIVE, verify_q1_production
from fixed_q4_packed_report import packed_arm, read_large_q1_block
from large_batch_pair import selected_device
from reporting import atomic_json


class Arm(NamedTuple):
    name: str
    source: str = "candidate"
    kind: str = "fused"
    small_width: int | None = None
    score_reassign: bool = False
    deferred_mode: int | None = None


SERIAL = Arm("serial", kind="serial")
NATIVE_CANDIDATE = Arm("candidate_native")
AF52 = Arm("af52_native", source="af52")
Q1 = Arm("last_q1", small_width=1)
COLD = Arm("last_q1_cold", small_width=1, score_reassign=True)
Q2 = Arm("last_q2", small_width=2)
DEFERRED = (Arm("deferred_dense_q2", deferred_mode=3), Arm("deferred_q4", deferred_mode=4))
SUPPORT = Path("tests/operators/lifetch/support")


def arms(batch, include_deferred):
    if batch < 16:
        return (SERIAL, NATIVE_CANDIDATE, Q1, COLD)
    if batch == 16:
        return (SERIAL, NATIVE_CANDIDATE, Q1, Q2)
    return (SERIAL, AF52, NATIVE_CANDIDATE, *(DEFERRED if include_deferred else ()))


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def plan(repo, batches, include_deferred):
    revision = git(repo, "rev-parse", "HEAD")
    matrix = {batch: arms(batch, include_deferred) for batch in batches}
    revisions = {"candidate": revision}
    if any(batch > 16 for batch in batches):
        revisions["af52"] = NATIVE
        git(repo, "merge-base", "--is-ancestor", NATIVE, revision)
    return dict(
        revisions=revisions, harness_tree=git(repo, "rev-parse", f"{revision}:{SUPPORT}"),
        input_kind="synthetic", batches=batches, fixture=bench.SYNTHETIC_FIXTURE, queries=4,
        requested_windows=4, prefetch_tokens=1024, prefetch_rank_start=1024,
        calls_per_graph=bench.CALLS, warmup_graphs=bench.WARMUP,
        serial_oracles=sum(1 + (batch > 16) for batch in batches),
        measured_graphs=2 * sum(map(len, matrix.values())),
        arms={batch: [arm._asdict() for arm in route] for batch, route in matrix.items()},
    )


def prepare_af52(repo, result, revision):
    """Run the same checked-in harness against the pinned local production source."""
    checkout = result / "source" / "af52"
    subprocess.run(
        ["git", "clone", "--quiet", "--shared", "--no-checkout", str(repo), str(checkout)],
        check=True,
    )
    git(checkout, "checkout", "--quiet", "--detach", NATIVE)
    archive = subprocess.check_output(["git", "-C", str(repo), "archive", revision, str(SUPPORT)])
    with tempfile.TemporaryDirectory(dir=result) as stage:
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(stage, filter="data")
        support = checkout / SUPPORT.with_name("cross_revision_support")
        shutil.move(str(Path(stage) / SUPPORT), support)
    return checkout, support


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def checked_arm(directory, arm, batch, identity_root):
    row, _, (identity, placement) = packed_arm(
        directory, arm.kind, bench.SYNTHETIC_GROUP, batch, bench.COHORT, identity_root,
    )
    calls = row["traffic"]
    if (row["full_KV_Index_checked_calls"] != bench.CALLS
            or len(calls) != bench.CALLS or len(row["samples"]) != bench.CALLS):
        raise ValueError(f"Incomplete graph checks in {directory}")
    bridge = None
    if arm.kind == "fused":
        if batch > 16:
            read_large_q1_block(directory.parent, bench.SYNTHETIC_GROUP, batch, bench.COHORT,
                                identity_root, modes={directory.name: arm.deferred_mode}, require_widths=True)
        else:
            expect_flags = 4 * batch if arm.small_width is not None else 0
            if (row["get_workers"] != 40 or row["small_window_queries_per_worker"] != arm.small_width
                    or row["score_reassign"] is not arm.score_reassign
                    or any(call.get("window_q1_ready_flags", 0) != expect_flags for call in calls)):
                raise ValueError(f"Unexpected small-batch route or Q completion receipts in {directory}")
            for call in calls:
                for kind in ("prefetch", "final"):
                    per_request = call[kind + "_by_request"]
                    if len(per_request) != batch or sum(per_request) != call[kind] or min(per_request) < 0:
                        raise ValueError(f"Invalid {kind} Get counts in {directory}")
        bridge = row["fused_bridge_sha256"]
        if not isinstance(bridge, str) or len(bridge) != 64:
            raise ValueError(f"Missing fused bridge identity in {directory}")
    return row, ({key: value for key, value in identity.items() if key != "native"}, placement), bridge


def performance_row(batch, arm, revision, block, record):
    calls = record["traffic"]
    early = mean(call["prefetch"] for call in calls) if arm.kind == "fused" else 0
    final = mean(call["final" if arm.kind == "fused" else "fetch"] for call in calls)
    stages = {f"{stage}_us": duration for stage, duration in record["mean_us"].items() if stage != "graph"}
    return dict(
        batch=batch, arm=arm.name, revision=revision, block=block, correctness="PASS",
        kv_ready_us=record["graph_mean_us"], prefetch_get_per_call=early,
        final_get_per_call=final, total_get_per_call=early + final, **stages,
    )


def gains_rows(summary, variants):
    by_name = {row["arm"]: row for row in summary}
    rows = []
    for arm in variants:
        if arm == SERIAL:
            continue
        row = by_name[arm.name]
        references = ["serial"]
        if arm == NATIVE_CANDIDATE and "af52_native" in by_name:
            references.append("af52_native")
        elif arm.source == "candidate" and arm != NATIVE_CANDIDATE:
            references.append("candidate_native")
        if arm == COLD:
            references.append("last_q1")
        for reference in references:
            base = by_name[reference]
            saved = base["kv_ready_us"] - row["kv_ready_us"]
            rows.append(dict(
                batch=row["batch"], arm=arm.name, reference=reference, kv_ready_saved_us=saved,
                kv_ready_gain_pct=100 * saved / base["kv_ready_us"],
                total_get_delta=row["total_get_per_call"] - base["total_get_per_call"],
            ))
    return rows


def write_gains(path, summary):
    rows_by_batch = {}
    for row in summary:
        rows_by_batch.setdefault(row["batch"], {})[row["arm"]] = row
    lines = [
        "# A5 LIFetch paired results",
        "",
        "KV ready in µs, mean of forward and reverse Graph Event timings.",
        "",
        "| BS | Serial | Candidate native | Q1 | Q1 + Cold | Q2 | af52 native | Deferred dense Q2 | Deferred Q4 | Selected vs serial | Selected vs native baseline |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    display = ("serial", "candidate_native", "last_q1", "last_q1_cold", "last_q2", "af52_native",
               "deferred_dense_q2", "deferred_q4")
    for batch, rows in rows_by_batch.items():
        mean_times = {name: row["kv_ready_us"] for name, row in rows.items()}
        values = [f"{mean_times[name]:.2f}" if name in mean_times else "—" for name in display]
        selected = mean_times["last_q1_cold" if batch < 16 else "candidate_native"]
        native = mean_times["af52_native" if batch > 16 else "candidate_native"]
        values += [f"{100 * (1 - selected / mean_times['serial']):+.2f}%",
                   "—" if batch == 16 else f"{100 * (1 - selected / native):+.2f}%"]
        lines.append("| " + " | ".join([str(batch), *values]) + " |")
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(path)


def run(args, repo, manifest):
    revision = manifest["revisions"]["candidate"]
    verify_q1_production(repo, revision)
    args.device, args.physical_npu = selected_device(args.device, args.physical_npu)
    args.kvaf_root = args.kvaf_root.resolve(strict=True)
    kvaf_revision = bench.checked_kvaf_revision(args.kvaf_root)
    args.cpu_service = args.kvaf_root / "build-cpu/runtime/kvaf_cpu_service"
    args.taskset = shutil.which("taskset")
    if not args.taskset or not os.access(args.cpu_service, os.X_OK):
        raise ValueError(f"Taskset or KVAF CPU service unavailable: {args.cpu_service}")
    args.window_q1_pair = args.large_window_q1_pair = args.large_window_q_policy = False
    node, cpus = bench.cpu_affinity(args.cpu_numa)
    adapter = os.environ.get("KVAF_CPU_UB_DEVICE")
    result = args.output.resolve()
    result.mkdir()
    revisions = manifest["revisions"]
    sources = {"candidate": (repo, repo / SUPPORT)}
    physical = args.physical_npu
    views = {}
    for label, sha in revisions.items():
        root = result / "identity" / label
        root.mkdir(parents=True)
        views[label] = root
        for name, value in (("native", sha), ("physical_npu", physical), ("host", os.uname().nodename)):
            (root / f"{name}.txt").write_text(f"{value}\n")
    manifest.update(status="RUNNING", device=args.device, physical_npu=physical, host=os.uname().nodename,
                    cpu_numa=node, kvaf_revision=kvaf_revision, batches_complete=[])
    atomic_json(result / "manifest.json", manifest)
    print(f"RESULT_ROOT={result}", flush=True)

    if "af52" in revisions:
        sources["af52"] = prepare_af52(repo, result, revision)
    fixture = result / "fixture"
    bench.prepare_compact_fixture(fixture, **bench.SYNTHETIC_FIXTURE)
    source = ["--synthetic-fixture", str(fixture)]
    cache = result / "build"
    bridges = {}

    def run_one(batch, directory, arm, oracle=None):
        tree, support = sources[arm.source]
        default_on = arm == COLD or (arm == NATIVE_CANDIDATE and batch > 16)
        pythonpath = os.pathsep.join(filter(None, (str(tree / "python"), os.environ.get("PYTHONPATH"))))
        env = dict(os.environ, PYTHONPATH=pythonpath, KVIP_LIFETCH_WINDOW_Q=str(int(default_on)),
                   KVIP_A5_CROSS_BUILD_CACHE=str(cache / arm.source))
        return bench.run_arm(
            args, directory, batch, arm.kind, source, bench.SYNTHETIC_GROUP, node, cpus,
            oracle=oracle, adapter=adapter, support=support, env=env,
            native_window=arm == NATIVE_CANDIDATE and batch <= 16,
            window_q1=arm == Q1, window_q2=arm == Q2, large_window_queries_per_worker=arm.deferred_mode,
        )

    all_summary, all_rounds, all_gains = [], [], []
    for batch in manifest["batches"]:
        order = arms(batch, args.include_deferred)
        cell = result / f"bs{batch}"
        active_sources = tuple(dict.fromkeys(arm.source for arm in order))
        oracles = {label: cell / "oracle" / label / "serial" for label in active_sources}
        for label, directory in oracles.items():
            adapter = run_one(batch, directory, SERIAL._replace(source=label))
        context = None
        by_arm = {arm.name: [] for arm in order}
        for block, sequence in enumerate((order, order[::-1]), 1):
            for arm in sequence:
                print(f"BS{batch} block={block} arm={arm.name}", flush=True)
                directory = cell / f"block{block}" / arm.name
                run_one(batch, directory, arm, oracle=oracles[arm.source])
                record, actual, bridge = checked_arm(directory, arm, batch, views[arm.source])
                if context is None:
                    context = actual
                if actual != context:
                    raise ValueError(f"Workload, device, runtime or placement changed in {directory}")
                if bridge and bridges.setdefault(arm.source, bridge) != bridge:
                    raise ValueError(f"Fused binary changed across paired graphs in {directory}")
                by_arm[arm.name].append(performance_row(batch, arm, revisions[arm.source], block, record))
        summary = []
        for records in by_arm.values():
            first, second = records
            row = {key: mean((value, second[key])) if key.endswith(("_us", "_per_call")) else value
                   for key, value in first.items() if key != "block"}
            row.update(kv_ready_forward_us=first["kv_ready_us"], kv_ready_reverse_us=second["kv_ready_us"])
            summary.append(row)
            all_rounds.extend(records)
        all_summary.extend(summary)
        all_gains.extend(gains_rows(summary, order))
        write_csv(result / "summary.csv", all_summary)
        write_csv(result / "rounds.csv", all_rounds)
        write_csv(result / "deltas.csv", all_gains)
        write_gains(result / "gains.md", all_summary)
        manifest["batches_complete"].append(batch)
        manifest["cpu_ub_device"] = adapter
        atomic_json(result / "manifest.json", manifest)
        print(f"BS{batch} PASS " + ", ".join(f"{r['arm']}={r['kv_ready_us']:.2f}us" for r in summary), flush=True)
    manifest["status"] = "COMPLETED"
    atomic_json(result / "manifest.json", manifest)
    print(f"PACKED_COMPLETE cells={len(manifest['batches'])} SUMMARY={result / 'summary.csv'}", flush=True)
    print(f"GAINS={result / 'gains.md'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, action="append", choices=bench.FIXED_BATCHES)
    parser.add_argument("--include-deferred", action="store_true",
                        help="include the two experimental wide deferred W3 routes")
    parser.add_argument("--keep-trace", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    parser.add_argument("--cpu-numa", type=int, default=os.environ.get("KVIP_A5_CPU_NUMA") or None)
    for key, kind in (("device", int), ("physical-npu", int), ("kvaf-root", Path), ("output", Path)):
        parser.add_argument("--" + key, type=kind)
    args = parser.parse_args()
    if args.timeout_seconds <= 0:
        parser.error("timeout must be positive")
    batches = list(dict.fromkeys(args.batch or bench.FIXED_BATCHES))
    repo = bench.REPO
    manifest = plan(repo, batches, args.include_deferred)
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return
    if any(value is None for value in (args.device, args.physical_npu, args.kvaf_root, args.output)):
        parser.error("Run through run_fixed_q4_a5_12.sh packed-full to configure the A5 environment")
    try:
        run(args, repo, manifest)
    except (Exception, KeyboardInterrupt) as error:
        if manifest.get("status") == "RUNNING":
            manifest.update(status="FAILED", error=str(error) or type(error).__name__)
            atomic_json(args.output / "manifest.json", manifest)
        raise


if __name__ == "__main__":
    main()
