#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail

root=${KVIP_A5_ROOT:-/home/w00568585/vLLM-DSA}
source_repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)
repo=${KVIP_MR46_ROOT:-"$source_repo"}
export KVIP_A5_RESULTS=${KVIP_A5_RESULTS:-"$root/results"}
export KVIP_KVAF_ROOT=${KVIP_KVAF_ROOT:-"$root/third_party/KVAF-unified-813f1750"}
export KVIP_A5_DEVICE=${KVIP_A5_DEVICE:-0}
export KVIP_A5_PHYSICAL_NPU=${KVIP_A5_PHYSICAL_NPU:-0}
py=${KVIP_PYTHON:-/usr/local/python3.12.13/bin/python3}

setup=true
for arg in "$@"; do
  case "$arg" in --dry-run|-h|--help) setup=false ;; esac
done
if "$setup"; then
  case "$KVIP_A5_PHYSICAL_NPU" in ''|*[!0-9]*) echo "Invalid physical NPU number" >&2; exit 2 ;; esac
  KVIP_KVAF_ROOT=$(cd -- "$KVIP_KVAF_ROOT" && pwd -P)
  build="$KVIP_KVAF_ROOT/build-npu"
  test "$(git -C "$KVIP_KVAF_ROOT" rev-parse HEAD)" = 813f1750a50b7e6c92d5f5397f2fbc05befef6da
  test -s "$build/bin/kvaf_execute_batch_get_kernels.o"
  test -s "$build/bin/kvaf_execute_batch_put_kernels.o"
  cann=$(sed -n 's/^ASCEND_CANN_PACKAGE_PATH:[^=]*=//p' "$build/CMakeCache.txt")
  if [[ -z $cann || ! -r "$cann/set_env.sh" ]]; then
    printf 'Cannot locate CANN from %s\n' "$build/CMakeCache.txt" >&2
    exit 1
  fi
  source "$cann/set_env.sh"
  lidu=$(cd -- "${KVIP_LIDU_ROOT:-"$root/third_party/KVIP-mr32/csrc/operators/lidu"}" && pwd -P)
  libs=("$lidu"/_custom_opp/vendors/*/op_api/lib/libcust_opapi.so)
  if [[ ${#libs[@]} != 1 || ! -f ${libs[0]} ]]; then
    printf 'Expected built LIDU OPP under %s\n' "$lidu" >&2
    exit 1
  fi
  export KVIP_LIDU_OPP="${libs[0]%/op_api/lib/libcust_opapi.so}"
  export ASCEND_CUSTOM_OPP_PATH="$KVIP_LIDU_OPP${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
  export PYTHONPATH="$build/python:$lidu/torch_extension${PYTHONPATH:+:$PYTHONPATH}"
  export KVIP_LIFETCH_WINDOW_Q=0
  mkdir -p "$KVIP_A5_RESULTS"
  exec 9>"$KVIP_A5_RESULTS/.lifetch-a5-12-physical${KVIP_A5_PHYSICAL_NPU}.lock"
  flock -n 9 || { echo "The selected physical NPU is in use by another runner" >&2; exit 1; }
fi

exec "$py" -B - "$repo" "$@" <<'PY'
import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys
import tarfile
import tempfile

PINS = {
    "af52": "af52a02b97daddadd5d93b9d100f2ff1b03b499d",
    "mr46": "be893ded6f098c3486a1966ed18df085bac4b336",
}
HARNESS_REVISION = PINS["mr46"]
BATCHES = (20, 24, 28, 32)
ARMS = {
    "serial": ("mr46", "serial", None),
    "af52_native": ("af52", "fused", None),
    "mr46_native": ("mr46", "fused", None),
    "deferred_dense_q2": ("mr46", "fused", 3),
    "deferred_q4": ("mr46", "fused", 4),
}
SUPPORT = Path("tests/operators/lifetch/support")
OVERLAY = SUPPORT.with_name("cross_revision_support")
STAGES = {
    "graph": "kv_ready", "LI": "li", "tail": "tail",
    "LI1": "hot", "LI23": "threshold_cold_service", "last_window": "standalone_w3",
    "lidu_prepare": "serial_lidu_prepare", "fetch": "serial_get",
    "inter_kernel_gap": "within_call_kernel_gap",
    "between_calls": "between_calls", "event_edges": "graph_edges",
}
FIXTURE = dict(history=131072, resident=16384, miss_percent=10, index_heads=32, seed=43)

OLD_FORWARD = """        super().__init__(rotating, update, q_workers=q_workers,
                         large_window_queries_per_worker=int(width) if width is not None else None,
                         small_window_queries_per_worker=int(small_width) if small_width is not None else None,
                         score_reassign=os.environ.get("KVIP_SMALL_WINDOW_SCORE_REASSIGN") == "1")"""
COMPAT_FORWARD = """        options = {}
        if width is not None:
            options["large_window_queries_per_worker"] = int(width)
        if small_width is not None:
            options["small_window_queries_per_worker"] = int(small_width)
        if os.environ.get("KVIP_SMALL_WINDOW_SCORE_REASSIGN") == "1":
            options["score_reassign"] = True
        super().__init__(rotating, update, q_workers=q_workers, **options)"""
OLD_BUILD = "(library,) = build_libraries(cache_dir=build / 'lifetch', cann=cann, headers=headers, soc=soc)"
ISOLATED_BUILD = """cache_dir = Path(os.environ["KVIP_A5_CROSS_BUILD_CACHE"])
                (library,) = build_libraries(cache_dir=cache_dir, cann=cann, headers=headers, soc=soc)"""
OLD_GUARD = 'Q1_BASE = "555e1e51c3639fad47e0132eaab426582cddc543"'


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replace_once(text, before, after, name):
    if text.count(before) != 1:
        raise ValueError(f"Unexpected pinned harness source: {name}")
    return text.replace(before, after)


def harness_overrides(repo):
    execution = git(repo, "show", f"{HARNESS_REVISION}:{SUPPORT}/execution.py") + "\n"
    execution = replace_once(execution, OLD_FORWARD, COMPAT_FORWARD, "StreamingForward")
    execution = replace_once(execution, OLD_BUILD, ISOLATED_BUILD, "run_path build")
    archive = git(repo, "show", f"{HARNESS_REVISION}:{SUPPORT}/fixed_q4_packed_archive.py") + "\n"
    archive = replace_once(archive, OLD_GUARD, "Q1_BASE = NATIVE", "packed production guard")
    return {"execution.py": execution, "fixed_q4_packed_archive.py": archive}


def prepare_revisions(repo, result, overrides, revisions):
    src = result / "src"
    src.mkdir()
    trees = {}
    for label, sha in revisions.items():
        checkout = src / label
        subprocess.run(["git", "clone", "--quiet", "--shared", "--no-checkout", str(repo), str(checkout)], check=True)
        git(checkout, "checkout", "--quiet", "--detach", sha)
        trees[label] = checkout
    archive = subprocess.check_output(
        ["git", "-C", str(repo), "archive", HARNESS_REVISION, str(SUPPORT)])
    with tempfile.TemporaryDirectory(dir=result) as harness, tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(harness, filter="data")
        for checkout in trees.values():
            support = checkout / OVERLAY
            shutil.copytree(Path(harness) / SUPPORT, support)
            for name, source in overrides.items():
                (support / name).write_text(source)
    return trees


def reuse_native_inputs(repo, workspace, overrides, revisions):
    workspace.mkdir(parents=True, exist_ok=True)
    with (workspace / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (workspace / "src").exists():
            with tempfile.TemporaryDirectory(dir=workspace) as staging:
                prepare_revisions(repo, Path(staging), overrides, revisions)
                (Path(staging) / "src").rename(workspace / "src")
        trees = {label: workspace / "src" / label for label in revisions}
        for label, checkout in trees.items():
            if git(checkout, "rev-parse", "HEAD") != revisions[label] or git(
                checkout, "status", "--porcelain", "--untracked-files=no",
            ):
                raise ValueError(f"Unexpected native comparison checkout: {checkout}")
            for name, source in overrides.items():
                if (checkout / OVERLAY / name).read_text() != source:
                    raise ValueError(f"Unexpected native comparison harness: {checkout / OVERLAY / name}")
    return trees


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: round(value, 3) if isinstance(value, float) else value
                             for key, value in row.items()})
    temporary.replace(path)


def comparable(context, identity_keys):
    identity, placement = context
    return tuple(identity[key] for key in (*identity_keys, "protocol", "input_kind")), placement


def measurements(data, kind):
    times = {alias + "_us": data["mean_us"][key] for key, alias in STAGES.items()
             if key in data["mean_us"]}
    if kind == "fused":
        times["standalone_w3_us"] = times.get("standalone_w3_us", 0.0)
        times["threshold_cold_service_and_w3_us"] = (
            times["threshold_cold_service_us"] + times["standalone_w3_us"])
        times["terminal_us"] = times["tail_us"]
        early, final = (mean(call[key] for call in data["traffic"]) for key in ("prefetch", "final"))
    else:
        early, final = 0, mean(call["fetch"] for call in data["traffic"])
    return dict(**times, prefetch_get_per_call=early, final_get_per_call=final,
                total_get_per_call=early + final)


def summarize(batch, blocks, bench, arms, revisions):
    summary, rounds = {}, []
    for arm, (version, kind, mode) in arms.items():
        pair = [block[arm] for block in blocks]
        meta = dict(batch=batch, arm=arm, revision=revisions[version], route_mode=mode,
                    correctness="PASS", input_sha256=pair[0]["identity"]["sequence_sha256"],
                    fused_bridge_sha256=pair[0].get("fused_bridge_sha256", ""))
        metrics = [measurements(record, kind) for record in pair]
        rounds.extend(dict(**meta, block=i, **values) for i, values in enumerate(metrics, 1))
        summary[arm] = dict(**meta, **{key: mean(values[key] for values in metrics) for key in metrics[0]},
                            kv_ready_forward_us=metrics[0]["kv_ready_us"],
                            kv_ready_reverse_us=metrics[1]["kv_ready_us"])

    comparisons = []
    for arm, row in summary.items():
        if arm == "serial":
            continue
        references = ["serial"] if "serial" in summary else []
        if arm != "af52_native":
            references.append("af52_native")
        if arm in ("deferred_dense_q2", "deferred_q4"):
            references.append("mr46_native")
        for ref in references:
            previous = summary[ref]
            saved = {key.removesuffix("_us") + "_saved_us": previous[key] - row[key]
                     for key in row if key.endswith("_us") and key in previous}
            order_deltas = [previous[f"kv_ready_{order}_us"] - row[f"kv_ready_{order}_us"]
                            for order in ("forward", "reverse")]
            comparison = dict(batch=batch, arm=arm, reference=ref, revision=row["revision"],
                              reference_revision=previous["revision"], **saved,
                              kv_ready_gain_pct=100 * saved["kv_ready_saved_us"] / previous["kv_ready_us"],
                              kv_ready_gain_same_sign_in_both_orders=(order_deltas[0] * order_deltas[1] > 0))
            for key in ("prefetch", "final", "total"):
                field = f"{key}_get_per_call"
                comparison[field + "_delta"] = row[field] - previous[field]
            if ref != "serial":
                observations = [dict(arms=block) for block in blocks]
                changed, totals = bench.changed_get_counts(observations, ref, arm)
                comparison.update(changed_request_get_split=changed, changed_request_get_total=totals)
            comparisons.append(comparison)
    return list(summary.values()), rounds, comparisons


def run(args, repo, overrides, manifest, arms):
    result = Path(tempfile.mkdtemp(prefix=f"mr46-baseline-card{os.environ['KVIP_A5_PHYSICAL_NPU']}.",
                                   dir=Path(os.environ["KVIP_A5_RESULTS"]).resolve()))
    print(f"RESULT_ROOT={result}", flush=True)
    revisions = manifest["revisions"]
    workspace = result
    if args.native_only:
        workspace = result.parent / f".mr46-native-{revisions['mr46']}"
        trees = reuse_native_inputs(repo, workspace, overrides, revisions)
    else:
        trees = prepare_revisions(repo, result, overrides, revisions)
    sys.path.insert(0, str(trees["mr46"] / OVERLAY))
    import fixed_q4_a5_12 as bench
    from fixed_q4_packed_archive import IDENTITY_KEYS, PACKED, verify_q1_production
    from fixed_q4_packed_report import packed_arm, read_large_q1_block
    from large_batch_pair import selected_device
    from reporting import atomic_json

    for version, checkout in trees.items():
        verify_q1_production(checkout, revisions[version])
    if (bench.CALLS, bench.WARMUP, bench.SYNTHETIC_FIXTURE) != (10, 4, FIXTURE):
        raise ValueError("Unexpected MR46 packed workload")
    args.device, args.physical_npu = selected_device(int(os.environ["KVIP_A5_DEVICE"]),
                                                     int(os.environ["KVIP_A5_PHYSICAL_NPU"]))
    args.kvaf_root = Path(os.environ["KVIP_KVAF_ROOT"]).resolve(strict=True)
    args.cpu_service = args.kvaf_root / "build-cpu/runtime/kvaf_cpu_service"
    args.taskset = shutil.which("taskset")
    if not args.taskset or not os.access(args.cpu_service, os.X_OK):
        raise ValueError(f"Missing taskset or KVAF CPU service: {args.cpu_service}")
    args.window_q1_pair = args.large_window_q1_pair = args.window_q1_switch = False
    args.large_window_q_policy = not args.native_only
    node, cpus = bench.cpu_affinity(os.environ.get("KVIP_A5_CPU_NUMA") or None)
    adapter = os.environ.get("KVAF_CPU_UB_DEVICE")
    pythonpath = os.environ["PYTHONPATH"]
    identity_roots = {}
    for version in revisions:
        identity_root = result / "identity" / version
        identity_root.mkdir(parents=True)
        identity_roots[version] = identity_root
        for key, value in (("native", revisions[version]), ("physical_npu", args.physical_npu),
                           ("host", os.uname().nodename)):
            (identity_root / f"{key}.txt").write_text(f"{value}\n")
    manifest.update(status="RUNNING", device=args.device, physical_npu=args.physical_npu,
                    cpu_numa=node, host=os.uname().nodename, batches_complete=[], oracle_selection_sha256={},
                    kvaf_revision=bench.KVAF_REVISION,
                    lidu_opapi_sha256=digest(Path(os.environ["KVIP_LIDU_OPP"]) / "op_api/lib/libcust_opapi.so"))
    manifest_path = result / "manifest.json"
    atomic_json(manifest_path, manifest)
    fixture = workspace / "fixture"
    if args.native_only:
        with (workspace / "prepare.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not fixture.exists():
                with tempfile.TemporaryDirectory(dir=workspace) as staging:
                    snapshot = Path(staging) / "fixture"
                    bench.prepare_compact_fixture(snapshot, **FIXTURE)
                    snapshot.rename(fixture)
    else:
        bench.prepare_compact_fixture(fixture, **FIXTURE)
    source_options = ["--synthetic-fixture", str(fixture)]
    group, cohort = bench.SYNTHETIC_GROUP, bench.COHORT
    summary, rounds, deltas = [], [], []
    bridges = {}

    def run_one(version, directory, kind, *, oracle=None, mode=None):
        checkout = trees[version]
        bench.SUPPORT = checkout / OVERLAY
        os.environ["PYTHONPATH"] = str(checkout / "python") + ":" + pythonpath
        os.environ["KVIP_A5_CROSS_BUILD_CACHE"] = str(workspace / "build" / version)
        # Exercise the general opt-in on the guarded candidate. Do not pass
        # --native-window, which would clear the switch before graph capture.
        os.environ["KVIP_LIFETCH_WINDOW_Q"] = str(int(args.native_only and version == "mr46"))
        return bench.run_arm(args, directory, batch, kind, source_options, group, node, cpus,
                             oracle=oracle, adapter=adapter, large_window_queries_per_worker=mode)

    for batch in args.batches:
        cell = result / f"bs{batch}"
        oracles = {version: cell / "oracle" / version / "serial" for version in trees}
        for version, path in oracles.items():
            adapter = run_one(version, path, "serial")
        manifest["oracle_selection_sha256"][str(batch)] = {
            version: json.loads((path / "ARM_RESULT.json").read_text())["selection_sha256"]
            for version, path in oracles.items()
        }
        atomic_json(manifest_path, manifest)
        blocks = []
        context = None
        for index, order in enumerate((tuple(arms), tuple(reversed(arms))), 1):
            block = cell / f"block{index}"
            records = {}
            for arm in order:
                version, kind, mode = arms[arm]
                print(f"BS{batch} block={index} arm={arm} commit={revisions[version]}", flush=True)
                run_one(version, block / arm, kind, oracle=oracles[version], mode=mode)
                identity_root = identity_roots[version]
                data, _, arm_context = packed_arm(block / arm, kind, group, batch, cohort, identity_root)
                if kind == "fused":
                    proof = read_large_q1_block(block, group, batch, cohort, identity_root,
                                                modes={arm: mode}, require_widths=True)
                    bridge = proof["fused_bridge_sha256"]
                    if bridges.setdefault(version, bridge) != bridge:
                        raise ValueError(f"Fused library changed within {version}: {block / arm}")
                if (data["identity"]["protocol"] != PACKED or data["identity"]["input_kind"] != "synthetic"
                        or data["full_KV_Index_checked_calls"] != 10
                        or len(data["traffic"]) != 10 or len(data["samples"]) != 10
                        or not math.isclose(data["graph_mean_us"], data["mean_us"]["graph"])):
                    raise ValueError(f"Invalid packed measurement: {block / arm}")
                actual = comparable(arm_context, IDENTITY_KEYS)
                if context is None:
                    context = actual
                if actual != context:
                    raise ValueError(f"Workload, runtime, device or placement changed: {block / arm}")
                records[arm] = data
            blocks.append(records)
        rows, per_round, comparisons = summarize(batch, blocks, bench, arms, revisions)
        summary.extend(rows)
        rounds.extend(per_round)
        deltas.extend(comparisons)
        write_csv(result / "summary.csv", summary)
        write_csv(result / "rounds.csv", rounds)
        write_csv(result / "deltas.csv", deltas)
        manifest["batches_complete"].append(batch)
        manifest["cpu_ub_device"] = adapter
        atomic_json(manifest_path, manifest)
        print(f"BS{batch} PASS " + ", ".join(f"{r['arm']}={r['kv_ready_us']:.2f}us" for r in rows), flush=True)
    manifest["status"] = "COMPLETED"
    atomic_json(manifest_path, manifest)
    print(f"PACKED_COMPLETE cells={len(args.batches)} SUMMARY={result / 'summary.csv'}", flush=True)
    print(f"DELTAS={result / 'deltas.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="MR46 large-batch Graph comparison with the pinned af52 baseline")
    parser.add_argument("--batch", action="append", type=int, choices=BATCHES)
    parser.add_argument("--native-only", action="store_true",
                        help="compare af52 and the checked-out MR46 guard on the two native routes")
    parser.add_argument("--include-serial", action="store_true",
                        help="add the strong serial timing arm to the native comparison")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--keep-trace", action="store_true")
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    args = parser.parse_args(sys.argv[2:])
    args.batches = list(dict.fromkeys(args.batch or BATCHES))
    if args.timeout_seconds <= 0:
        parser.error("timeout must be positive")
    if args.include_serial and not args.native_only:
        parser.error("--include-serial requires --native-only")
    repo = Path(sys.argv[1]).resolve(strict=True)
    runner_revision = git(repo, "rev-parse", "HEAD")
    expected = os.environ.get("KVIP_MR46_EXPECTED_HEAD")
    if expected and runner_revision != expected:
        parser.error(f"Expected runner revision {expected} at {repo}, found {runner_revision}")
    if not (repo / SUPPORT).is_dir():
        parser.error(f"Expected an MR46 checkout at {repo}")
    for ancestor, descendant in ((PINS["af52"], PINS["mr46"]), (PINS["mr46"], runner_revision)):
        ancestry = subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor",
                                   ancestor, descendant], check=False)
        if ancestry.returncode != 0:
            parser.error(f"Pinned MR46 history unavailable at {repo}; sync the MR46 checkout on the host")
    overrides = harness_overrides(repo)
    for name, code in overrides.items():
        compile(code, name, "exec")
    if args.native_only:
        if git(repo, "status", "--porcelain", "--untracked-files=no"):
            parser.error("The guarded comparison requires a clean committed checkout")
    revisions = dict(PINS, mr46=runner_revision) if args.native_only else PINS
    arms = ARMS
    if args.native_only:
        names = ("serial", "af52_native", "mr46_native") if args.include_serial else ("af52_native", "mr46_native")
        arms = {name: ARMS[name] for name in names}
    forward = list(arms)
    manifest = dict(runner_revision=runner_revision, revisions=revisions, batches=args.batches, fixture=FIXTURE,
                    harness_tree=git(repo, "rev-parse", f"{HARNESS_REVISION}:{SUPPORT}"),
                    harness_overrides_sha256={name: hashlib.sha256(code.encode()).hexdigest()
                                              for name, code in overrides.items()},
                    queries=4, prefetch_tokens=1024, prefetch_rank_start=1024, requested_windows=4,
                    calls_per_graph=10, warmup_graphs=4, serial_oracles=2 * len(args.batches),
                    measured_graphs=2 * len(arms) * len(args.batches), keep_trace=args.keep_trace,
                    order={"forward": forward, "reverse": forward[::-1]},
                    arms={name: dict(revision=revisions[version], kind=kind, deferred_mode=mode,
                                     window_q_env=int(args.native_only and version == "mr46"))
                          for name, (version, kind, mode) in arms.items()})
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return
    run(args, repo, overrides, manifest, arms)


if __name__ == "__main__":
    main()
PY
