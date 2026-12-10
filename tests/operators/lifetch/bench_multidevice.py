#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the existing LIFetchV2 URMA bench concurrently on local devices."""

import argparse
import json
import os
import signal
from statistics import median
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "support"))


def summarize(root, devices, servers):
    from reporting import atomic_json, timing_summary

    reports = []
    for device in devices:
        folder = root / f"device-{device}"
        reports.append({str(path.parent.relative_to(bench)): json.loads(path.read_text())
                        for bench in folder.glob("*/cases/bench")
                        for path in bench.rglob("report.json")})
    case_names = set(reports[0])
    if not case_names or any(set(report) != case_names for report in reports):
        raise RuntimeError("Device workers did not report the same benchmark cases")
    cases = {}
    print("Case | Path | Device p50 (µs) | Slowest card per replay p50/p90 (µs) | Host launch skew p50/max (µs)")
    for name in sorted(case_names):
        cases[name] = {}
        for phase, timing_key in (("serial", "native_chain"), ("fused", "prototype_with_update")):
            data = [report[name] for report in reports]
            if any(row["correctness"] != "PASS" or row["execution"] != "COMPLETED" for row in data):
                raise RuntimeError(f"{name} did not pass on every device")
            timings = [row["timing"][timing_key] for row in data]
            samples = [timing["samples_us"] for timing in timings]
            marks = root / "sync" / name / phase / "measured"
            rounds = sorted(marks.iterdir(), key=lambda path: int(path.name))
            if not rounds or any(len(series) != len(rounds) for series in samples):
                raise RuntimeError(f"{name}/{phase}: missing replay timing or synchronization records")
            skews = []
            launches = []
            for folder in rounds:
                stamps = [tuple(map(int, (folder / f"{rank}.launch").read_text().split()))
                          for rank in range(len(devices))]
                launches.append(stamps)
                starts = [start for start, _ in stamps]
                skews.append((max(starts) - min(starts)) / 1000)
            worst = timing_summary([max(row) for row in zip(*samples)])
            high_skew = sum(skew >= min(row) for skew, row in zip(skews, zip(*samples)))
            if high_skew:
                print(f"WARNING: {name}/{phase}: {high_skew}/{len(skews)} host launch skews "
                      "reach the fastest card's replay duration; inspect before comparing concurrent results.")
            cases[name][phase] = dict(per_device=dict(zip(devices, timings)), slowest_per_replay=worst,
                                      host_launch_skew_us=skews, host_launch_monotonic_ns=launches,
                                      skews_at_least_fastest_replay=high_skew)
            p50s = ", ".join(f"{device}={timing['p50_us']:.2f}" for device, timing in zip(devices, timings))
            print(f"{name} | {phase} | {p50s} | {worst['p50_us']:.2f}/{worst['p90_us']:.2f} "
                  f"| {median(skews):.2f}/{max(skews):.2f}")
    atomic_json(root / "summary.json", dict(devices=list(devices), servers=servers, cases=cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--devices", required=True, help="comma-separated logical device IDs")
    parser.add_argument("--kvaf-servers", required=True, help="comma-separated KVAF endpoints in device order")
    parser.add_argument("--output", type=Path, default=HERE.parents[1] / "results" / "lifetch")
    options, args = parser.parse_known_args()
    try:
        devices = [int(item.strip()) for item in options.devices.replace("，", ",").split(",")]
    except ValueError:
        parser.error("--devices must contain integer device IDs")
    servers = [item.strip() for item in options.kvaf_servers.replace("，", ",").split(",")]
    if (len(devices) < 2 or min(devices) < 0 or len(set(devices)) != len(devices)
            or len(servers) != len(devices) or any(not item for item in servers)):
        parser.error("provide at least two distinct devices and one KVAF endpoint per device")
    if any(arg.split("=")[0] in {"--device", "--kvaf-server", "--operator", "--transport", "--output"} for arg in args):
        parser.error("device, endpoint, output, operator and transport are set by this launcher")
    from workloads import configuration

    bench_args = ["bench", "--operator", "lifetchv2", "--transport", "urma", *args]
    config = configuration([*bench_args, "--device", str(devices[0]), "--kvaf-server", servers[0]])
    options.output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="multi-", dir=options.output.resolve()))
    sync = root / "sync"
    sync.mkdir()
    print(f"Results: {root}", flush=True)
    workers = []
    try:
        for rank, (device, server) in enumerate(zip(devices, servers)):
            command = [sys.executable, "-u", str(HERE / "test_lifetch.py"), *bench_args,
                       "--device", str(device), "--kvaf-server", server, "--output", str(root / f"device-{device}")]
            env = dict(os.environ, KVIP_BENCH_REPLAY_SYNC=str(sync), KVIP_BENCH_REPLAY_RANK=str(rank),
                       KVIP_BENCH_REPLAY_SIZE=str(len(devices)),
                       KVIP_BENCH_REPLAY_TIMEOUT=str(config.timeout_seconds))
            with (root / f"device-{device}.log").open("w") as log:
                workers.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                                env=env, start_new_session=True))
        while any(worker.poll() is None for worker in workers):
            failed = [device for device, worker in zip(devices, workers) if worker.returncode not in (None, 0)]
            if failed:
                break
            time.sleep(0.1)
        failed = [device for device, worker in zip(devices, workers) if worker.poll() != 0]
        if failed:
            raise RuntimeError(f"Bench failed or was interrupted on devices {failed}")
        summarize(root, devices, servers)
    except (OSError, RuntimeError, KeyboardInterrupt) as error:
        print(f"FAIL: {error}. Per-device logs: {root}/device-*.log", file=sys.stderr)
        return 1
    finally:
        (sync / "abort").touch()
        for worker in workers:
            if worker.poll() is None:
                worker.send_signal(signal.SIGINT)
        for worker in workers:
            try:
                worker.wait(timeout=15)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
