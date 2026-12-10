#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the existing LIFetchV2 URMA bench concurrently on local devices."""

import argparse
from html import escape
import json
import os
import signal
from statistics import median
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "support"))


def write_timelines(root, devices, folders):
    sections = []
    for name in sorted(folders[0]):
        cards = []
        for device, cases in zip(devices, folders):
            timeline = cases[name] / "v2_core_timeline.html"
            if not timeline.is_file():
                raise RuntimeError(f"Missing device {device} timeline for {name}: {timeline}")
            url = quote(timeline.relative_to(root).as_posix())
            cards.append(f'<section><h3>Device {device}</h3><a href="{url}">Open full timeline</a>'
                         f'<iframe title="Device {device} timeline" loading="lazy" src="{url}"></iframe></section>')
        sections.append(f'<h2>{escape(name)}</h2><div class="cards">{"".join(cards)}</div>')
    page = root / "timelines.html"
    page.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>LIFetchV2 device timelines</title>'
        '<style>body{font:16px system-ui;margin:24px}.cards{display:grid;gap:16px;'
        'grid-template-columns:repeat(auto-fit,minmax(min(660px,100%),1fr))}'
        'iframe{display:block;width:100%;height:690px;border:1px solid #aaa;margin-top:8px}</style>'
        '<h1>LIFetchV2 device timelines</h1>'
        '<p>Each timeline uses its own device clock and a separate diagnostic replay.</p>'
        + "".join(sections) + '</html>',
        encoding="utf-8",
    )
    print(f"Device timelines: {page}")


def summarize(root, devices, servers, *, mode="bench"):
    from reporting import atomic_json, timing_summary

    folders, reports = [], []
    for device in devices:
        folder = root / f"device-{device}"
        paths = {str(path.parent.relative_to(run)): path.parent
                 for run in folder.glob(f"*/cases/{mode}") for path in run.rglob("report.json")}
        folders.append(paths)
        reports.append({name: json.loads((path / "report.json").read_text()) for name, path in paths.items()})
    case_names = set(reports[0])
    if not case_names or any(set(report) != case_names for report in reports):
        raise RuntimeError("Device workers did not report the same benchmark cases")
    serial_only = all("prototype_with_update" not in row["timing"]
                      for report in reports for row in report.values())
    phases_to_measure = [("serial", "native_chain")]
    if not serial_only:
        phases_to_measure.append(("fused", "prototype_with_update"))
    cases = {}
    print("Case | Path | Device p50 (µs) | Slowest card per replay p50/p90 (µs) | Host launch skew p50/max (µs)")
    for name in sorted(case_names):
        cases[name] = {}
        for phase, timing_key in phases_to_measure:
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
    print("\nCase | Path | Device | Avg | p50 | p90 | p99 | Min | Max | N (µs except N)")
    for name, phases in cases.items():
        for phase, timings in phases.items():
            for device, stats in timings["per_device"].items():
                columns = " | ".join(f"{stats[field + '_us']:.2f}"
                                     for field in ("mean", "p50", "p90", "p99", "min", "max"))
                print(f"{name} | {phase} | {device} | {columns} | {stats['samples']}")
    if serial_only:
        print("\nCase | Device | Backend | Payload bytes | Get span (µs) | Effective GB/s")
        for name, phases in cases.items():
            backend = reports[0][name]["serial_get_backend"]
            for device, stats in phases["serial"]["per_device"].items():
                bandwidth = stats.get("get_bandwidth", {})
                result = (f"{bandwidth['bytes']} | {bandwidth['fetch_span_us']:.2f} | "
                          f"{bandwidth['effective_gbps']:.2f}") if bandwidth else "— | — | —"
                print(f"{name} | {device} | {backend} | {result}")
    else:
        print("\nCase | Device | V2 avg gain | V2 p50 gain")
        for name, phases in cases.items():
            for device in devices:
                serial = phases["serial"]["per_device"][device]
                fused = phases["fused"]["per_device"][device]
                print(f"{name} | {device} | {1 - fused['mean_us'] / serial['mean_us']:+.2%} "
                      f"| {1 - fused['p50_us'] / serial['p50_us']:+.2%}")
        if mode == "diagnose":
            write_timelines(root, devices, folders)
    atomic_json(root / "summary.json", dict(devices=list(devices), servers=servers, mode=mode, cases=cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--devices", help="comma-separated logical device IDs")
    parser.add_argument("--kvaf-servers", help="comma-separated KVAF endpoints in device order")
    parser.add_argument("--output", type=Path, default=HERE.parents[1] / "results" / "lifetch")
    parser.add_argument("--diagnose", action="store_true", help="also collect a level-3 device timeline on each card")
    parser.add_argument("--summarize", type=Path, help="print per-device statistics for a completed multi-device run")
    options, args = parser.parse_known_args()
    if options.summarize is not None:
        if args or options.devices or options.kvaf_servers or options.diagnose:
            parser.error("--summarize takes an existing run directory only")
        try:
            previous = json.loads((options.summarize / "summary.json").read_text())
            summarize(options.summarize, previous["devices"], previous["servers"], mode=previous.get("mode", "bench"))
        except (OSError, ValueError, RuntimeError) as error:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        return 0
    if options.devices is None or options.kvaf_servers is None:
        parser.error("--devices and --kvaf-servers are required for a new run")
    try:
        devices = [int(item.strip()) for item in options.devices.replace("，", ",").split(",")]
    except ValueError:
        parser.error("--devices must contain integer device IDs")
    servers = [item.strip() for item in options.kvaf_servers.replace("，", ",").split(",")]
    if (len(devices) < 2 or min(devices) < 0 or len(set(devices)) != len(devices)
            or len(servers) != len(devices) or any(not item for item in servers)):
        parser.error("provide at least two distinct devices and one KVAF endpoint per device")
    if any(arg.split("=")[0] in {"--device", "--kvaf-server", "--operator", "--transport", "--output", "--level"} for arg in args):
        parser.error("device, endpoint, output, operator, transport and diagnostic level are set by this launcher")
    from workloads import configuration

    mode = "diagnose" if options.diagnose else "bench"
    bench_args = [mode, "--operator", "lifetchv2", "--transport", "urma", *args]
    if options.diagnose:
        bench_args.extend(("--level", "3"))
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
            for device, worker in zip(devices, workers):
                if worker.returncode not in (None, 0):
                    log = root / f"device-{device}.log"
                    tail = log.read_text(errors="replace").splitlines()
                    errors = [line for line in tail if "Error:" in line or "FAIL:" in line]
                    for line in errors[-3:]:
                        print(f"Device {device}: {line}", file=sys.stderr)
            raise RuntimeError(f"Bench failed or was interrupted on devices {failed}")
        summarize(root, devices, servers, mode=mode)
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
