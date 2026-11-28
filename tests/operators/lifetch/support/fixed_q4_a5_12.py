# SPDX-License-Identifier: Apache-2.0
"""Run one captured or synthetic cohort at every fixed-Q4 batch size on A5."""

import argparse
from contextlib import ExitStack
import csv
import json
import os
from pathlib import Path
import shutil
import socket
from statistics import mean
import subprocess
import sys
import time

from fixed_q4_packed_archive import Q1_BASE, Q1_BATCHES, verify_q1_production
from fixed_q4_packed_report import (
    LARGE_WINDOW_MODES, LARGE_WINDOW_POLICY_MODES, LARGE_WINDOW_STAGES, Q1_STAGES, STAGES,
    read_large_q1_block, read_pair, read_q1_arms, read_q1_pair, report_cell,
)
from large_batch_input import BATCHES as NATIVE_LARGE_BATCHES
from large_batch_input import FIXED_BATCHES, SYNTHETIC_GROUP, read_source, save_source
from large_batch_pair import CALLS, LARGE_WINDOW_AIVS, WARMUP
from large_batch_placement import placement
from reporting import atomic_json
from workloads import prepare_compact_fixture

SUPPORT = Path(__file__).resolve().parent
REPO = SUPPORT.parents[3]
KVAF_REVISION = "813f1750a50b7e6c92d5f5397f2fbc05befef6da"
GROUP, COHORT = 2, 0
BLOCKS = (("serial", "fused"), ("fused", "serial"))
Q1_BLOCKS = (("off", "on"), ("on", "off"))
EARLY_Q1_EPOCHS = {1: {"early_w0": 0}, 2: {"early_w1": 1, "early_w2": 2}}
SMALL_REASSIGN_BATCHES = (1, 2, 4, 8)
SMALL_REASSIGN_BLOCKS = (("off", "on", "reassign"), ("reassign", "on", "off"))
BS16_Q_BLOCKS = (("off", "on", "q2"), ("q2", "on", "off"))
Q1_SWITCH_BATCHES = (*Q1_BATCHES, 32)
Q1_SWITCH_STAGES = tuple(dict.fromkeys((*Q1_STAGES, *LARGE_WINDOW_STAGES)))
LARGE_Q1_BASE = "4e4ffd5f6ad7232d6e90a83f76dc2c627d51657f"
LARGE_Q_POLICY_BASE = "c21add5543e32045c8e22da4e58e50f7b9e48f87"
LARGE_Q1_BLOCKS = (tuple(LARGE_WINDOW_MODES), tuple(reversed(LARGE_WINDOW_MODES)))
LARGE_Q1_COMPARISONS = (
    ("deferred_pair", "native"), ("deferred_q1", "deferred_pair"), ("deferred_q1", "native"),
)
SYNTHETIC_FIXTURE = dict(history=131072, resident=16384, miss_percent=10, index_heads=32, seed=43)
Q_POLICY_CHOICES = ("q1", "q2", "q4", "auto")


def large_policy_modes(q_policies):
    requested = {"native", *(f"deferred_{policy}" for policy in q_policies)}
    return {arm: mode for arm, mode in LARGE_WINDOW_POLICY_MODES.items() if arm in requested}


def large_policy_comparisons(modes):
    comparisons = [(arm, "native") for arm in modes if arm != "native"]
    if "deferred_q2" in modes:
        comparisons.extend((arm, "deferred_q2") for arm in modes if arm not in ("native", "deferred_q2"))
    return comparisons


def plan(
    synthetic=False, window_q1_pair=False, large_window_q1_pair=False, q_policies=None, *,
    revision=None, batch_filter=None, window_q1_switch=False, with_bs16_q2=False, with_small_reassign=False,
    early_q1_study=False,
):
    large = large_window_q1_pair or q_policies is not None
    if early_q1_study:
        supported, blocks = EARLY_Q1_EPOCHS, ()
    elif window_q1_switch:
        supported, blocks = Q1_SWITCH_BATCHES, Q1_BLOCKS
    else:
        supported = NATIVE_LARGE_BATCHES if large else FIXED_BATCHES
        blocks = LARGE_Q1_BLOCKS if large_window_q1_pair else BLOCKS
    batches = tuple(batch for batch in supported if batch_filter is None or batch in batch_filter)
    if q_policies is not None:
        modes = large_policy_modes(q_policies)
        blocks = (tuple(modes), tuple(reversed(modes)))
    data = dict(
        protocol="ten_independent_calls_one_device_event",
        production_revision=revision,
        input_kind="synthetic" if synthetic else "real",
        group=SYNTHETIC_GROUP if synthetic else GROUP,
        cohort=COHORT,
        batch_sizes=batches,
        blocks=blocks,
        oracles=len(batches),
        measured_graphs=len(batches) * sum(map(len, blocks)),
        calls_per_graph=CALLS,
        graph_warmups=WARMUP,
        prefetch=dict(tokens=1024, windows_requested=4, rank_start=1024),
    )
    if synthetic:
        data["synthetic_fixture_config"] = SYNTHETIC_FIXTURE
    if early_q1_study:
        by_batch = {batch: early_q1_blocks(batch) for batch in batches}
        data["measured_graphs"] = sum(len(block) for orders in by_batch.values() for block in orders)
        data["early_q1_study"] = dict(
            blocks_by_batch=by_batch, selection="mean of BS2 baseline max-request incremental cycles over two blocks",
            untimed_diagnostic_replays=2 if 2 in batches else 0,
        )
    if window_q1_switch:
        data["window_q1_switch"] = dict(
            small_batches=[batch for batch in batches if batch in Q1_BATCHES],
            native_batches=[batch for batch in batches if batch == 32],
            native_modes=large_policy_modes(("q1",)),
        )
    if with_bs16_q2 and 16 in batches:
        data["measured_graphs"] += 2
        data["window_q1_switch"]["bs16_blocks"] = BS16_Q_BLOCKS
    if with_small_reassign:
        selected = [batch for batch in batches if batch in SMALL_REASSIGN_BATCHES]
        data["measured_graphs"] += 2 * len(selected)
        data["window_q1_switch"]["score_reassign"] = dict(batches=selected, blocks=SMALL_REASSIGN_BLOCKS)
    if window_q1_pair:
        enabled = [batch for batch in batches if batch in Q1_BATCHES]
        q1_graphs = len(enabled) * sum(map(len, Q1_BLOCKS))
        data["measured_graphs"] += q1_graphs
        data["window_q1_pair"] = dict(
            baseline_revision=Q1_BASE, enabled_batches=enabled,
            unsupported_batches=[batch for batch in batches if batch not in Q1_BATCHES],
            blocks=Q1_BLOCKS, measured_graphs=q1_graphs, scope="last_window_only",
        )
    if large_window_q1_pair:
        data["large_window_q1_pair"] = dict(
            baseline_revision=LARGE_Q1_BASE, enabled_batches=list(batches),
            queries_per_worker=LARGE_WINDOW_MODES, scope="deferred_last_window_only",
        )
    if q_policies is not None:
        data["large_window_q_policy"] = dict(
            baseline_revision=LARGE_Q_POLICY_BASE, mode_codes=modes, scope="deferred_last_window_only",
            available_aivs=LARGE_WINDOW_AIVS, q_tasks={batch: 4 * batch for batch in batches},
            fixed_wave_capacity=dict(q1=LARGE_WINDOW_AIVS // 4, q2=LARGE_WINDOW_AIVS // 2, q4=LARGE_WINDOW_AIVS),
        )
    return data


def cpu_affinity(requested):
    available = os.sched_getaffinity(0)
    nodes = sorted(Path("/sys/devices/system/node").glob("node[0-9]*"))
    if requested is not None:
        nodes = [p for p in nodes if p.name == f"node{requested}"]
    for node in nodes:
        cpu_list = (node / "cpulist").read_text().strip()
        if not cpu_list:
            continue
        local = set()
        for item in cpu_list.split(","):
            first, _, last = item.partition("-")
            local.update(range(int(first), int(last or first) + 1))
        cpus = sorted(available & local)
        if cpus:
            return node.name.removeprefix("node"), ",".join(map(str, cpus))
    raise ValueError(f"No allowed CPUs on requested NUMA node {requested!r}")


def free_tcp_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def wait_for_service(process, log, port):
    deadline = time.monotonic() + 20
    marker = f"LISTEN address=127.0.0.1 port={port}"
    while time.monotonic() < deadline and process.poll() is None:
        if marker in log.read_text(errors="replace"):
            return
        time.sleep(0.1)
    raise RuntimeError(f"KVAF CPU service did not listen on port {port}; see {log}")


def run_arm(args, directory, batch, arm, source_options, group, node, cpus, *,
            oracle=None, adapter=None, window_q1=False, window_q2=False, score_reassign=False,
            large_window_queries_per_worker=None, topk_snapshots=False,
            early_window_q1_epoch=None, measure_middle_windows=False):
    small_trial = args.window_q1_pair or (args.window_q1_switch and batch in Q1_BATCHES)
    large_trial = args.large_window_q1_pair or args.large_window_q_policy or (args.window_q1_switch and batch == 32)
    directory.mkdir(parents=True)
    port = free_tcp_port()
    cpu_log = directory / "cpu.log"
    thp = directory / "thp.json"
    command = [
        args.taskset, "-c", cpus, str(args.cpu_service),
        "--listen", "127.0.0.1", "--port", str(port), "--memory-page-mode", "thp",
    ]
    if adapter:
        command += ["--ub-device", adapter]
    worker = [
        sys.executable, "-B", str(SUPPORT / "large_batch_pair.py"),
        *source_options, "--group", str(group), "--round", "1",
        "--batch", str(batch), "--cohort", str(COHORT),
        "--arm", arm, "--device", str(args.device), "--physical-npu", str(args.physical_npu),
        "--kvaf-root", str(args.kvaf_root), "--kvaf-server", f"127.0.0.1:{port}",
        "--output", str(directory),
    ]
    if oracle is not None:
        worker += ["--packed-ten", "--serial-result", str(oracle)]
    if args.keep_trace:
        worker.append("--keep-trace")
    worker.append("--q1-study")
    if ((small_trial or large_trial) and arm == "fused" and not (window_q1 or window_q2 or score_reassign)
            and large_window_queries_per_worker is None):
        worker.append("--native-window")
    if window_q1:
        worker.append("--window-q1")
    if window_q2:
        worker.append("--window-q2")
    if score_reassign:
        worker.append("--window-q1-reassign")
    if large_window_queries_per_worker is not None:
        worker += ["--large-window-queries-per-worker", str(large_window_queries_per_worker)]
    if early_window_q1_epoch is not None:
        worker += ["--early-window-q1", str(early_window_q1_epoch)]
    if measure_middle_windows:
        worker.append("--measure-middle-windows")

    label = "synthetic" if group == SYNTHETIC_GROUP else f"G{group}"
    switch = f" window_q1={int(window_q1)}" if small_trial and arm == "fused" else ""
    if window_q2 or score_reassign or early_window_q1_epoch is not None or (large_trial and arm == "fused"):
        switch = f" window_route={directory.name}"
    print(f"CASE_BEGIN {label} BS{batch} cohort={COHORT} arm={arm}{switch} output={directory}", flush=True)
    with ExitStack() as stack:
        def launch(command, log, *, env=None):
            output = stack.enter_context(log.open("w"))
            process = subprocess.Popen(command, cwd=directory, stdin=subprocess.DEVNULL,
                                       stdout=output, stderr=subprocess.STDOUT, env=env)
            stack.callback(stop, process)
            return process

        cpu = launch(command, cpu_log)
        wait_for_service(cpu, cpu_log, port)
        monitor_log = directory / "placement.log"
        monitor = launch(
            [sys.executable, "-B", str(SUPPORT / "peer_thp.py"), "--unified-sdk",
             "--pid", str(cpu.pid), "--log", str(cpu_log), "--output", str(thp),
             "--timeout", str(args.timeout_seconds)],
            monitor_log,
        )
        worker_log = directory / "worker.log"
        worker_env = dict(os.environ, KVIP_A5_BS32_TOPK_SNAPSHOTS="1" if topk_snapshots else "0")
        job = launch(worker, worker_log, env=worker_env)
        exit_code = job.wait(timeout=args.timeout_seconds)
        if exit_code:
            with worker_log.open("rb") as log:
                log.seek(0, os.SEEK_END)
                log.seek(max(0, log.tell() - 8192))
                tail = log.read().decode(errors="replace").splitlines()[-30:]
            if tail:
                print("\n".join(tail), file=sys.stderr, flush=True)
            raise RuntimeError(f"{label} BS{batch} {arm}{switch} worker failed (exit {exit_code}); see {worker_log}")
        if monitor.wait(timeout=10):
            raise RuntimeError(f"{label} BS{batch} {arm} placement probe failed; see {monitor_log}")
        actual_node, actual_adapter = placement(thp)
        if actual_node != node or (adapter and actual_adapter != adapter):
            raise ValueError(f"Requested NUMA/UB {node}/{adapter}, measured {actual_node}/{actual_adapter}: {thp}")
        (directory / "placement_verified").touch()
    return actual_adapter


def summarize_cell(out, cell, batch, group=GROUP):
    observations = [
        dict(order=order, mean_us=read_pair(cell / f"block{index}", group, batch, COHORT, out))
        for index, order in enumerate(BLOCKS, 1)
    ]
    times = {
        arm: {stage: mean(row["mean_us"][arm][stage] for row in observations) for stage in STAGES}
        for arm in BLOCKS[0]
    }
    saved = {stage: times["serial"][stage] - times["fused"][stage] for stage in STAGES}
    return dict(input_kind="synthetic" if group == SYNTHETIC_GROUP else "real",
                group=group, batch=batch, cohort=COHORT, cohorts=1, blocks=len(BLOCKS),
                calls_per_graph=CALLS, mean_us=times, saved_us=saved,
                graph_gain_pct=100 * saved["graph"] / times["serial"]["graph"],
                reached_20pct=times["fused"]["graph"] <= 0.8 * times["serial"]["graph"],
                observations=observations)


def q1_cell(args, out, cell, batch, oracle, source_options, group, node, cpus, adapter, *, with_q2=False, with_reassign=False):
    if batch not in Q1_BATCHES:
        return dict(status="unsupported")
    observations = []
    blocks = SMALL_REASSIGN_BLOCKS if with_reassign else BS16_Q_BLOCKS if with_q2 else Q1_BLOCKS
    for index, order in enumerate(blocks, 1):
        block = cell / "q1" / f"block{index}"
        for arm in order:
            options = {}
            if arm == "q2":
                options["window_q2"] = True
            elif arm == "reassign":
                options["score_reassign"] = True
            run_arm(args, block / arm, batch, "fused", source_options, group, node, cpus,
                    oracle=oracle, adapter=adapter, window_q1=arm == "on", **options)
        options = {}
        if with_q2:
            options["with_q2"] = True
        if with_reassign:
            options["with_reassign"] = True
        observations.append(dict(order=order, **read_q1_pair(block, group, batch, COHORT, out, **options)))
    left, right = observations
    if (left["context"], left["fused_bridge_sha256"]) != (right["context"], right["fused_bridge_sha256"]):
        raise ValueError(f"Q1 AB and BA used different paired contexts: {cell}")

    times, traffic = q1_arm_means(observations)
    changed_request_records, changed_totals = changed_get_counts(observations, "off", "on")
    saved = {stage: times["off"][stage] - times["on"][stage] for stage in Q1_STAGES}
    gain = 100 * saved["graph"] / times["off"]["graph"]
    print(f"BS{batch} window Q1 graph_off_us={times['off']['graph']:.2f} "
          f"graph_on_us={times['on']['graph']:.2f} graph_gain_pct={gain:+.2f} "
          f"changed_request_records={changed_request_records} changed_total_records={changed_totals}")
    extra = {}
    if with_q2:
        changed, total_changed = changed_get_counts(observations, "off", "q2")
        q2_gain = 100 * (times["off"]["graph"] - times["q2"]["graph"]) / times["off"]["graph"]
        print(f"BS{batch} window Q2 graph_q2_us={times['q2']['graph']:.2f} vs_native_gain_pct={q2_gain:+.2f} "
              f"changed_request_records={changed} changed_total_records={total_changed}")
        extra.update(q2_vs_native_gain_pct=q2_gain, q2_changed_request_records=changed,
                     q2_changed_total_records=total_changed)
    if with_reassign:
        changed, total_changed = changed_get_counts(observations, "on", "reassign")
        reassign_time = times["reassign"]["graph"]
        reassign_gain = 100 * (times["on"]["graph"] - reassign_time) / times["on"]["graph"]
        reassign_vs_native = 100 * (times["off"]["graph"] - reassign_time) / times["off"]["graph"]
        print(f"BS{batch} Q1 Score candidate graph={reassign_time:.2f} us vs_Q1_gain_pct={reassign_gain:+.2f} "
              f"changed_request_records={changed} changed_total_records={total_changed}")
        extra.update(reassign_vs_q1_gain_pct=reassign_gain, reassign_vs_native_gain_pct=reassign_vs_native,
                     reassign_changed_request_records=changed, reassign_changed_total_records=total_changed)
    return dict(status="completed", mean_us=times, saved_us=saved, graph_gain_pct=gain, traffic_mean=traffic,
                changed_request_records=changed_request_records, changed_total_records=changed_totals,
                observations=observations, **extra)


def q1_arm_means(observations):
    times, traffic = {}, {}
    for arm in observations[0]["order"]:
        runs = [obs["arms"][arm] for obs in observations]
        times[arm] = {stage: mean(run["mean_us"][stage] for run in runs) for stage in Q1_STAGES}
        calls = [call for run in runs for call in run["traffic"]]
        traffic[arm] = {key: mean(call[key] for call in calls) for key in ("prefetch", "final")}
        traffic[arm]["total"] = sum(traffic[arm].values())
    return times, traffic


def changed_get_counts(observations, before_arm, after_arm):
    changed_request_records = changed_totals = 0
    for obs in observations:
        before_calls = obs["arms"][before_arm]["traffic"]
        after_calls = obs["arms"][after_arm]["traffic"]
        for before, after in zip(before_calls, after_calls, strict=True):
            for p0, p1, f0, f1 in zip(before["prefetch_by_request"], after["prefetch_by_request"],
                                      before["final_by_request"], after["final_by_request"], strict=True):
                changed_request_records += p0 != p1 or f0 != f1
                changed_totals += p0 + f0 != p1 + f1
    return changed_request_records, changed_totals


def early_q1_blocks(batch):
    forward = ("on", *EARLY_Q1_EPOCHS[batch])
    return (forward, forward[::-1])


def early_q1_cell(args, out, cell, batch, oracle, source_options, group, node, cpus, adapter):
    epochs = EARLY_Q1_EPOCHS[batch]
    observations = []
    for index, order in enumerate(early_q1_blocks(batch), 1):
        block = cell / "early_q1" / f"block{index}"
        for arm in order:
            run_arm(args, block / arm, batch, "fused", source_options, group, node, cpus,
                    oracle=oracle, adapter=adapter, window_q1=arm == "on", early_window_q1_epoch=epochs.get(arm),
                    measure_middle_windows=batch == 2 and arm == "on")
        receipts = read_q1_arms(block, group, batch, COHORT, out, dict.fromkeys(order, 1), early_epochs=epochs)
        observations.append(dict(order=order, **receipts))
    left, right = observations
    if (left["context"], left["fused_bridge_sha256"]) != (right["context"], right["fused_bridge_sha256"]):
        raise ValueError(f"Early Q1 AB and BA used different paired contexts: {cell}")

    baseline_incremental = {}
    selected = 0
    if batch == 2:
        baseline_incremental = {
            window: mean(obs["arms"]["on"]["baseline_incremental_cycles_by_window"][window] for obs in observations)
            for window in ("w1", "w2")
        }
        selected = int(max(baseline_incremental, key=baseline_incremental.get)[1:])
        print(f"BS2 baseline incremental peak-by-request ticks W1={baseline_incremental['w1']:.0f} "
              f"W2={baseline_incremental['w2']:.0f}; selected W{selected}", flush=True)

    times, traffic = q1_arm_means(observations)
    comparisons = {}
    for arm, epoch in epochs.items():
        changed, totals = changed_get_counts(observations, "on", arm)
        saved = times["on"]["graph"] - times[arm]["graph"]
        gain = 100 * saved / times["on"]["graph"]
        comparisons[arm] = dict(epoch=epoch, graph_saved_us=saved, graph_gain_pct=gain,
                                changed_request_records=changed, changed_total_records=totals)
        print(f"BS{batch} early W{epoch} KV ready baseline={times['on']['graph']:.2f}us "
              f"candidate={times[arm]['graph']:.2f}us gain={gain:+.2f}% "
              f"prefetch/final={traffic['on']['prefetch']:.1f}/{traffic['on']['final']:.1f}"
              f"→{traffic[arm]['prefetch']:.1f}/{traffic[arm]['final']:.1f} "
              f"get_changed={changed} get_total_changed={totals}", flush=True)
    return dict(status="completed", batch=batch, group=group, cohort=COHORT, selected_early_window=selected,
                baseline_incremental_cycles_by_window=baseline_incremental, mean_us=times, traffic_mean=traffic,
                comparisons=comparisons, observations=observations)


def write_early_q1_summary(out, rows, metadata):
    completed = sum(len(block["order"]) for row in rows for block in row["observations"])
    atomic_json(out / "packed_summary.json", {
        **metadata, "complete": completed == metadata["measured_graphs"], "completed_graphs": completed, "cells": rows,
    })
    fields = [
        "batch", "candidate", "epoch", "selected", "graph_saved_us", "graph_gain_pct",
        "changed_request_records", "changed_total_records",
        *[f"{label}_{stage}_us" for label in ("baseline", "early") for stage in Q1_STAGES],
        *[f"{label}_{kind}_requests" for label in ("baseline", "early") for kind in ("prefetch", "final", "total")],
    ]
    with (out / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            for arm, comparison in row["comparisons"].items():
                values = dict(batch=row["batch"], candidate=arm, **comparison)
                values["selected"] = comparison["epoch"] == row["selected_early_window"]
                for label, route in (("baseline", "on"), ("early", arm)):
                    values.update({f"{label}_{stage}_us": value for stage, value in row["mean_us"][route].items()})
                    values.update({f"{label}_{kind}_requests": value for kind, value in row["traffic_mean"][route].items()})
                writer.writerow(values)


def large_q1_cell(args, out, cell, batch, oracle, source_options, group, node, cpus, adapter, *, policy_modes=None):
    modes = LARGE_WINDOW_MODES if policy_modes is None else policy_modes
    blocks = (tuple(modes), tuple(reversed(modes)))
    pairings = LARGE_Q1_COMPARISONS if policy_modes is None else large_policy_comparisons(modes)
    observations = []
    for index, order in enumerate(blocks, 1):
        block = cell / "large_window" / f"block{index}"
        for arm in order:
            directory = block / arm
            mode = modes[arm]
            try:
                run_arm(args, directory, batch, "fused", source_options, group, node, cpus, oracle=oracle,
                        adapter=adapter, large_window_queries_per_worker=mode)
            except RuntimeError:
                if args.window_q1_switch and batch == 32 and mode == 1 and (directory / "topk_failure.json").is_file():
                    diagnose = directory / "topk-diagnostic"
                    print(f"TOPK_DIAGNOSTIC_BEGIN {diagnose} (excluded from performance)", flush=True)
                    try:
                        run_arm(args, diagnose, batch, "fused", source_options, group, node, cpus, oracle=oracle,
                                adapter=adapter, large_window_queries_per_worker=mode, topk_snapshots=True)
                    except (RuntimeError, subprocess.TimeoutExpired) as error:
                        print(f"TOPK_DIAGNOSTIC_END {error}", file=sys.stderr, flush=True)
                    else:
                        print("TOPK_DIAGNOSTIC_END original failure did not reproduce", flush=True)
                raise
        checked = read_large_q1_block(block, group, batch, COHORT, out, modes=modes,
                                     require_widths=policy_modes is not None)
        observations.append(dict(order=order, **checked))
    left, right = observations
    if (left["context"], left["fused_bridge_sha256"]) != (right["context"], right["fused_bridge_sha256"]):
        raise ValueError(f"Native large forward and reverse groups used different paired contexts: {cell}")

    times, traffic, comparisons, widths = {}, {}, {}, {}
    for arm, mode in modes.items():
        runs = [row["arms"][arm] for row in observations]
        times[arm] = {stage: mean(run["mean_us"][stage] for run in runs) for stage in LARGE_WINDOW_STAGES}
        calls = [call for run in runs for call in run["traffic"]]
        traffic[arm] = {key: mean(call[key] for call in calls) for key in ("prefetch", "final")}
        traffic[arm]["total"] = sum(traffic[arm].values())
        if policy_modes is not None and mode is not None:
            widths[arm] = {
                width: mean(call["window_q_rows_by_width"][width] for call in calls) for width in ("1", "2", "4")
            }
    for arm, reference in pairings:
        changed, changed_totals = changed_get_counts(observations, reference, arm)
        saved = {stage: times[reference][stage] - times[arm][stage] for stage in LARGE_WINDOW_STAGES}
        comparisons[f"{arm}_vs_{reference}"] = dict(
            graph_gain_pct=100 * saved["graph"] / times[reference]["graph"], saved_us=saved,
            changed_request_records=changed, changed_total_records=changed_totals,
        )
    print(f"BS{batch} native large " + " ".join(f"{arm}_graph_us={t['graph']:.2f}" for arm, t in times.items()))
    for pairing, data in comparisons.items():
        print(f"BS{batch} {pairing} graph_gain_pct={data['graph_gain_pct']:+.2f} "
              f"changed_request_records={data['changed_request_records']} "
              f"changed_total_records={data['changed_total_records']}")
    result = dict(batch=batch, cohort=COHORT, group=group, mean_us=times, traffic_mean=traffic,
                  comparisons=comparisons, observations=observations)
    if policy_modes is not None:
        result["window_q_rows_by_width_mean"] = widths
        for arm, counts in widths.items():
            print(f"BS{batch} {arm} mean_rows_q1={counts['1']:.2f} "
                  f"mean_rows_q2={counts['2']:.2f} mean_rows_q4={counts['4']:.2f}")
    return result


def write_large_q1_summary(out, rows, metadata):
    policy = metadata.get("large_window_q_policy")
    modes = LARGE_WINDOW_MODES if policy is None else policy["mode_codes"]
    pairings = LARGE_Q1_COMPARISONS if policy is None else large_policy_comparisons(modes)
    graphs_per_cell = sum(map(len, metadata["blocks"]))
    atomic_json(out / "packed_summary.json", {
        **metadata, "complete": len(rows) == len(metadata["batch_sizes"]),
        "completed_graphs": len(rows) * graphs_per_cell, "cells": rows,
    })
    fields = [
        "input_kind", "group", "batch", "cohort",
        *[f"{arm}_{stage}_us" for arm in modes for stage in LARGE_WINDOW_STAGES],
        *[f"{arm}_{counter}_requests" for arm in modes for counter in ("prefetch", "final", "total")],
        *[f"{arm}_vs_{ref}_{key}" for arm, ref in pairings
          for key in ("graph_gain_pct", "changed_request_records", "changed_total_records")],
    ]
    if policy is not None:
        fields.extend(f"{arm}_mean_rows_q{width}" for arm, mode in modes.items()
                      if mode is not None for width in (1, 2, 4))
    with (out / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            values = {"input_kind": metadata["input_kind"], **{key: row[key] for key in ("group", "batch", "cohort")}}
            for arm in modes:
                values.update({f"{arm}_{stage}_us": value for stage, value in row["mean_us"][arm].items()})
                values.update({f"{arm}_{key}_requests": value for key, value in row["traffic_mean"][arm].items()})
            for arm, counts in row.get("window_q_rows_by_width_mean", {}).items():
                values.update({f"{arm}_mean_rows_q{width}": count for width, count in counts.items()})
            for pairing, comparison in row["comparisons"].items():
                for key in ("graph_gain_pct", "changed_request_records", "changed_total_records"):
                    values[f"{pairing}_{key}"] = comparison[key]
            writer.writerow(values)


def q1_switch_cell(args, out, cell, batch, oracle, source_options, group, node, cpus, adapter):
    inputs = (args, out, cell, batch, oracle, source_options, group, node, cpus, adapter)
    if batch in Q1_BATCHES:
        with_q2 = batch == 16 and getattr(args, "with_bs16_q2", False)
        with_reassign = batch in SMALL_REASSIGN_BATCHES and getattr(args, "with_small_reassign", False)
        result = q1_cell(*inputs, with_q2=with_q2, with_reassign=with_reassign)
        routes = dict(off="native", on="fixed_window_q1")
        if with_q2:
            routes["q2"] = "fixed_window_q2"
        if with_reassign:
            routes["reassign"] = "q1_cold_expanded" if batch <= 2 else "q1_cold_reassigned"
    else:
        pair = large_q1_cell(*inputs, policy_modes=large_policy_modes(("q1",)))
        routes = dict(off="native", on="deferred_q1")
        result = dict(
            **pair["comparisons"]["deferred_q1_vs_native"],
            mean_us={arm: pair["mean_us"][route] for arm, route in routes.items()},
            traffic_mean={arm: pair["traffic_mean"][route] for arm, route in routes.items()},
            window_q_rows_by_width_mean=pair["window_q_rows_by_width_mean"]["deferred_q1"],
            observations=pair["observations"],
        )
    return dict(batch=batch, group=group, cohort=COHORT, route=routes, **result)


def write_q1_switch_summary(out, rows, metadata):
    completed_graphs = sum(len(block["order"]) for row in rows for block in row["observations"])
    atomic_json(out / "packed_summary.json", {
        **metadata, "complete": completed_graphs == metadata["measured_graphs"],
        "completed_graphs": completed_graphs, "cells": rows,
    })
    keys = ("batch", "group", "cohort", "graph_gain_pct", "changed_request_records", "changed_total_records")
    with_q2 = "bs16_blocks" in metadata["window_q1_switch"]
    with_reassign = "score_reassign" in metadata["window_q1_switch"]
    arms = ["off", "on"]
    extra_keys = []
    if with_q2:
        arms.append("q2")
        extra_keys.extend(("q2_vs_native_gain_pct", "q2_changed_request_records", "q2_changed_total_records"))
    if with_reassign:
        arms.append("reassign")
        extra_keys.extend(("reassign_vs_q1_gain_pct", "reassign_vs_native_gain_pct",
                           "reassign_changed_request_records", "reassign_changed_total_records"))
    fields = [
        "input_kind", *keys, *extra_keys, *[f"{arm}_route" for arm in arms],
        *[f"{arm}_{stage}_us" for arm in arms for stage in Q1_SWITCH_STAGES],
        *[f"{arm}_{count}_requests" for arm in arms for count in ("prefetch", "final", "total")],
        *[f"on_mean_rows_q{width}" for width in (1, 2, 4)],
    ]
    with (out / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            values = {"input_kind": metadata["input_kind"], **{key: row[key] for key in keys}}
            values.update({key: row[key] for key in extra_keys if key in row})
            for arm in row["route"]:
                values[f"{arm}_route"] = row["route"][arm]
                values.update({f"{arm}_{stage}_us": time for stage, time in row["mean_us"][arm].items()})
                values.update({f"{arm}_{kind}_requests": count for kind, count in row["traffic_mean"][arm].items()})
            values.update({f"on_mean_rows_q{width}": count
                           for width, count in row.get("window_q_rows_by_width_mean", {}).items()})
            writer.writerow(values)


def write_summary(out, rows, metadata):
    q1_study = "window_q1_pair" in metadata
    q1_completed = sum(row.get("window_q1", {}).get("status") == "completed" for row in rows)
    completed_graphs = len(rows) * sum(map(len, BLOCKS)) + q1_completed * sum(map(len, Q1_BLOCKS))
    atomic_json(out / "packed_summary.json", {
        **metadata, "complete": len(rows) == len(metadata["batch_sizes"])
        and completed_graphs == metadata["measured_graphs"],
        "completed_graphs": completed_graphs,
        "cells": rows,
    })
    fields = [
        "input_kind", "group", "batch", "cohort", *[
            f"{arm}_{stage}_us" for arm in BLOCKS[0] for stage in STAGES
        ], "graph_gain_pct",
    ]
    if q1_study:
        fields += [
            "window_q1_status", "window_q1_graph_gain_pct", "window_q1_changed_request_records",
            "window_q1_changed_total_records",
            *[f"q1_{arm}_{stage}_us" for arm in ("off", "on") for stage in Q1_STAGES],
            *[f"q1_{arm}_{stage}_requests" for arm in ("off", "on") for stage in ("prefetch", "final", "total")],
        ]
    with (out / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            values = {key: row[key] for key in ("input_kind", "group", "batch", "cohort", "graph_gain_pct")}
            for arm in BLOCKS[0]:
                for stage in STAGES:
                    values[f"{arm}_{stage}_us"] = row["mean_us"][arm][stage]
            if q1_study:
                trial = row["window_q1"]
                values["window_q1_status"] = trial["status"]
                if trial["status"] == "completed":
                    for key in ("graph_gain_pct", "changed_request_records", "changed_total_records"):
                        values[f"window_q1_{key}"] = trial[key]
                    for arm in ("off", "on"):
                        for stage, value in trial["mean_us"][arm].items():
                            values[f"q1_{arm}_{stage}_us"] = value
                        for stage, value in trial["traffic_mean"][arm].items():
                            values[f"q1_{arm}_{stage}_requests"] = value
            writer.writerow(values)


def run(args):
    revision = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "-C", REPO, "status", "--porcelain", "-uno"], text=True).strip():
        raise ValueError("The checked-out measurement revision has tracked modifications")
    q_policies = args.q_policy if args.large_window_q_policy else None
    verify_q1_production(REPO, revision)
    args.kvaf_root = args.kvaf_root.resolve(strict=True)
    kvaf_revision = subprocess.check_output(
        ["git", "-C", args.kvaf_root, "rev-parse", "HEAD"], text=True
    ).strip()
    if kvaf_revision != KVAF_REVISION:
        raise ValueError(f"Expected KVAF {KVAF_REVISION}, found {kvaf_revision}")
    args.cpu_service = args.kvaf_root / "build-cpu/runtime/kvaf_cpu_service"
    args.taskset = shutil.which("taskset")
    if not os.access(args.cpu_service, os.X_OK) or not args.taskset:
        raise ValueError(f"Required CPU-service executable and taskset are unavailable: {args.cpu_service}")
    node, cpus = cpu_affinity(args.cpu_numa)

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Choose an empty output directory: {out}")
    (out / "native.txt").write_text(revision + "\n")
    (out / "physical_npu.txt").write_text(f"{args.physical_npu}\n")
    (out / "host.txt").write_text(os.uname().nodename + "\n")
    print(f"RESULT_ROOT={out}", flush=True)

    metadata = {
        **plan(args.synthetic, args.window_q1_pair, args.large_window_q1_pair, q_policies,
               revision=revision, batch_filter=args.batch, window_q1_switch=args.window_q1_switch,
               with_bs16_q2=getattr(args, "with_bs16_q2", False),
               with_small_reassign=getattr(args, "with_small_reassign", False),
               early_q1_study=getattr(args, "early_q1_study", False)),
        "test_revision": revision, "kvaf_revision": kvaf_revision,
        "physical_npu": args.physical_npu, "device": args.device, "cpu_numa": node,
    }
    group = metadata["group"]
    if args.synthetic:
        fixture = out / "fixture"
        print(f"PREPARE_SYNTHETIC_FIXTURE={fixture}", flush=True)
        metadata["synthetic_fixture"] = prepare_compact_fixture(fixture, **SYNTHETIC_FIXTURE)
        metadata["fixture"] = str(fixture)
        source_options = ["--synthetic-fixture", str(fixture)]
        group_root = out / "synthetic"
    else:
        trace = args.trace.resolve(strict=True)
        group_root = out / f"g{group}"
        source, refs = read_source(trace, group, 1)
        prepared = group_root / "donors"
        prepared.parent.mkdir()
        save_source(prepared, trace, group, 1, source, refs)
        metadata["trace"] = str(trace)
        source_options = ["--trace", str(trace), "--prepared", str(prepared)]
    cells = {batch: group_root / f"bs{batch}/cohort{COHORT}" for batch in metadata["batch_sizes"]}
    adapter = args.cpu_ub_device
    if getattr(args, "early_q1_study", False):
        rows = []
        for batch, cell in cells.items():
            oracle = cell / "oracle" / "serial"
            adapter = run_arm(args, oracle, batch, "serial", source_options, group, node, cpus, adapter=adapter)
            metadata["cpu_ub_device"] = adapter
            rows.append(early_q1_cell(args, out, cell, batch, oracle, source_options, group, node, cpus, adapter))
            write_early_q1_summary(out, rows, metadata)
        print(f"PACKED_COMPLETE cells={len(rows)} SUMMARY={out / 'packed_summary.json'}", flush=True)
        return
    if args.window_q1_switch:
        rows = []
        for batch, cell in cells.items():
            oracle = cell / "oracle" / "serial"
            adapter = run_arm(args, oracle, batch, "serial", source_options, group, node, cpus, adapter=adapter)
            metadata["cpu_ub_device"] = adapter
            rows.append(q1_switch_cell(args, out, cell, batch, oracle, source_options, group, node, cpus, adapter))
            write_q1_switch_summary(out, rows, metadata)
        print(f"PACKED_COMPLETE cells={len(rows)} SUMMARY={out / 'packed_summary.json'}", flush=True)
        return

    for batch, cell in cells.items():
        oracle = cell / "oracle" / "serial"
        adapter = run_arm(args, oracle, batch, "serial", source_options, group, node, cpus, adapter=adapter)
    metadata["cpu_ub_device"] = adapter

    if args.large_window_q1_pair or args.large_window_q_policy:
        policy_modes = large_policy_modes(q_policies) if q_policies is not None else None
        rows = []
        for batch, cell in cells.items():
            oracle = cell / "oracle" / "serial"
            rows.append(large_q1_cell(args, out, cell, batch, oracle, source_options, group, node, cpus, adapter,
                                      policy_modes=policy_modes))
            write_large_q1_summary(out, rows, metadata)
        print(f"PACKED_COMPLETE cells={len(rows)} SUMMARY={out / 'packed_summary.json'}", flush=True)
        return

    rows = []
    for batch, cell in cells.items():
        oracle = cell / "oracle" / "serial"
        for index, order in enumerate(BLOCKS, 1):
            for arm in order:
                run_arm(args, cell / f"block{index}" / arm, batch, arm, source_options, group, node, cpus,
                        oracle=oracle, adapter=adapter)
        row = summarize_cell(out, cell, batch, group)
        if args.window_q1_pair:
            row["window_q1"] = dict(status="pending" if batch in Q1_BATCHES else "unsupported")
        rows.append(row)
        report_cell(row)
        write_summary(out, rows, metadata)
    if args.window_q1_pair:
        for row in rows:
            batch = row["batch"]
            if batch in Q1_BATCHES:
                cell = cells[batch]
                oracle = cell / "oracle" / "serial"
                row["window_q1"] = q1_cell(args, out, cell, batch, oracle, source_options, group, node, cpus, adapter)
                write_summary(out, rows, metadata)
    print(f"PACKED_COMPLETE cells={len(rows)} SUMMARY={out / 'packed_summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--trace", type=Path, help="real Q4 capture containing G2, round 1")
    inputs.add_argument("--synthetic", action="store_true", help="generate deterministic Q4 input without a replay directory")
    parser.add_argument("--device", type=int, help="ACL user ordinal corresponding to the selected physical card")
    parser.add_argument("--physical-npu", type=int, default=2)
    parser.add_argument("--kvaf-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cpu-numa", type=int, help="CPU memory placement node; defaults to the first allowed node")
    parser.add_argument("--cpu-ub-device", default=os.environ.get("KVAF_CPU_UB_DEVICE"))
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    parser.add_argument("--keep-trace", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--batch", type=int, action="append", choices=FIXED_BATCHES,
                        help="Select a batch size. Repeat to select more than one.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--window-q1-pair", action="store_true",
                       help="Add same-binary fused off/on AB/BA for supported final-window Q1 shapes")
    modes.add_argument("--window-q1-switch", action="store_true",
                       help="Compare Q1 off/on on BS1, 2, 4, 8, 16 and native BS32")
    modes.add_argument("--early-q1-study", action="store_true",
                       help="Compare final Q1 with four independent Service AIVs in one early window")
    parser.add_argument("--with-bs16-q2", action="store_true", help="Add in-window Q2 to the BS16 Q1 switch cell")
    parser.add_argument("--with-small-reassign", action="store_true", help="Add Q1 plus Cold Score policy for BS1/2/4/8")
    modes.add_argument("--large-window-q1-pair", action="store_true",
                       help="Compare native and deferred two-Q / one-Q last windows on BS20, 24, 28, 32")
    modes.add_argument("--large-window-q-policy", action="store_true",
                       help="Compare native, fixed Q1/Q2/Q4 and automatic deferred last-window layouts")
    parser.add_argument("--q-policy", action="extend", nargs="+", choices=Q_POLICY_CHOICES,
                        help="Restrict the large Q policy matrix to selected deferred policies plus native")
    args = parser.parse_args()
    if args.early_q1_study and (not args.synthetic or
                                (args.batch is not None and any(b not in EARLY_Q1_EPOCHS for b in args.batch))):
        parser.error("--early-q1-study requires synthetic input and supports BS1 and BS2")
    if args.window_q1_pair and not args.synthetic:
        parser.error("--window-q1-pair requires --synthetic")
    if args.with_small_reassign and (not args.window_q1_switch or
                                      (args.batch is not None and not set(args.batch).intersection(SMALL_REASSIGN_BATCHES))):
        parser.error("--with-small-reassign requires a Q1 switch study including BS1, BS2, BS4 or BS8")
    if args.with_bs16_q2 and (not args.window_q1_switch or (args.batch is not None and 16 not in args.batch)):
        parser.error("--with-bs16-q2 requires a Q1 switch study including BS16")
    if args.window_q1_switch and not args.synthetic:
        parser.error("--window-q1-switch requires --synthetic")
    if args.window_q1_switch and args.batch is not None and any(batch not in Q1_SWITCH_BATCHES for batch in args.batch):
        parser.error("--window-q1-switch supports batch 1, 2, 4, 8, 16 or 32")
    if args.large_window_q1_pair and not args.synthetic:
        parser.error("--large-window-q1-pair requires --synthetic")
    if args.large_window_q_policy and not args.synthetic:
        parser.error("--large-window-q-policy requires --synthetic")
    if args.q_policy is not None and not args.large_window_q_policy:
        parser.error("--q-policy requires --large-window-q-policy")
    if ((args.large_window_q1_pair or args.large_window_q_policy)
            and args.batch is not None and any(batch not in NATIVE_LARGE_BATCHES for batch in args.batch)):
        parser.error("Native large-window modes support batch 20, 24, 28 or 32")
    if args.large_window_q_policy and args.q_policy is None:
        args.q_policy = Q_POLICY_CHOICES
    if args.dry_run:
        revision = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
        data = plan(args.synthetic, args.window_q1_pair, args.large_window_q1_pair, args.q_policy,
                    revision=revision, batch_filter=args.batch, window_q1_switch=args.window_q1_switch,
                    with_bs16_q2=args.with_bs16_q2, with_small_reassign=args.with_small_reassign,
                    early_q1_study=args.early_q1_study)
        print(json.dumps(data, indent=2))
        return
    if args.trace is None and not args.synthetic:
        parser.error("--trace or --synthetic is required for live measurement")
    for name in ("device", "kvaf_root", "output"):
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required for live measurement")
    if args.device < 0 or args.physical_npu < 0 or args.timeout_seconds <= 0:
        parser.error("device and physical card must be nonnegative and timeout must be positive")
    run(args)


if __name__ == "__main__":
    main()
