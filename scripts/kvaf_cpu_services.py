#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Start, inspect and stop local KVAF CPU services for KVIP benchmarks."""

import argparse
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path


def process_identity(pid):
    try:
        stat = (Path("/proc") / str(pid) / "stat").read_text()
    except FileNotFoundError:
        return None
    fields = stat.rsplit(")", 1)[1].split()
    return None if fields[0] == "Z" else fields[19]


def manage(directory, stop):
    records = json.loads((directory / "services.json").read_text())
    all_running = True
    for entry in records:
        pid = entry["pid"]
        running = process_identity(pid) == entry["start_time"]
        if running and stop:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        state = ("SIGTERM sent" if stop else "running") if running else "stopped"
        all_running &= running
        print(f"port={entry['port']} pid={pid} {state} log={directory / entry['log']}")
    return 0 if stop or all_running else 1


def parse_ports(value):
    try:
        ports = [int(port.strip()) for port in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated port numbers") from error
    if len(ports) != len(set(ports)) or any(not 1 <= port <= 65535 for port in ports):
        raise argparse.ArgumentTypeError("ports must be distinct and in 1..65535")
    return ports


def numa_nodes(parser, value, count, flag):
    if value is None:
        return []
    nodes = value.split(",")
    if len(nodes) != count or any(not node.isdecimal() or
                                 not Path(f"/sys/devices/system/node/node{node}").is_dir() for node in nodes):
        parser.error(f"{flag} requires one valid NUMA node per port")
    return nodes


def check_page_pool(options, parser, memory_nodes):
    mode = options.memory_page_mode
    if mode in {"thp", "default"}:
        if options.reserve_hugepages:
            parser.error("--reserve-hugepages requires an explicit hugetlb page mode")
        return
    match = re.fullmatch(r"hugetlb-([1-9][0-9]*)([kmgtpe])", mode)
    if match is None:
        parser.error("--memory-page-mode must be thp, default, or hugetlb-<size> such as hugetlb-2m")
    if not memory_nodes:
        parser.error("explicit HugeTLB requires --memory-nodes to select the page pools")
    if options.min_free_pages_per_service < 1:
        parser.error("--min-free-pages-per-service must be positive")
    kb = int(match[1]) << (10 * "kmgtpe".index(match[2]))
    if kb & (kb - 1):
        parser.error("HugeTLB page size must be a power of two")
    for node, services in Counter(memory_nodes).items():
        pool = Path(f"/sys/devices/system/node/node{node}/hugepages/hugepages-{kb}kB")
        free_pages = pool / "free_hugepages"
        reserved_pages = pool / "nr_hugepages"
        available = int(free_pages.read_text())
        required = services * options.min_free_pages_per_service
        deficit = max(0, required - available)
        if deficit and options.reserve_hugepages:
            current = int(reserved_pages.read_text())
            target = current + deficit
            print(f"HugeTLB node={node} size={kb} KiB free={available} required={required} "
                  f"growing nr_hugepages={current}→{target}", flush=True)
            reserved_pages.write_text(f"{target}\n")
            available = int(free_pages.read_text())
        total = int(reserved_pages.read_text())
        print(f"HugeTLB node={node} size={kb} KiB total={total} free={available} "
              f"required={required} services={services}", flush=True)
        if available < required:
            raise RuntimeError(f"{pool}: need at least {required} free pages, have {available}")


def start(options, parser):
    binary = options.kvaf_root.resolve() / "build-cpu/runtime/kvaf_cpu_service"
    if not binary.is_file() or not os.access(binary, os.X_OK):
        parser.error(f"missing CPU service {binary}; run bash build.sh cpu in that KVAF checkout")
    routes = [entry.strip() for entry in options.ub_devices.split(",")] if options.ub_devices else []
    if routes and (len(routes) != len(options.ports) or any(not route for route in routes)):
        parser.error("--ub-devices requires one nonempty entry per port")
    if options.ready_timeout <= 0:
        parser.error("--ready-timeout must be positive")
    cpu_nodes = numa_nodes(parser, options.cpu_nodes, len(options.ports), "--cpu-nodes")
    memory_nodes = numa_nodes(parser, options.memory_nodes, len(options.ports), "--memory-nodes")
    if (cpu_nodes or memory_nodes) and shutil.which("numactl") is None:
        parser.error("NUMA binding requires numactl")
    for port in options.ports:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind((options.listen, port))
            except OSError as error:
                raise RuntimeError(f"Cannot bind {options.listen}:{port}: {error}") from error

    if options.log_dir is None:
        directory = Path(tempfile.mkdtemp(prefix="kvip-kvaf-cpu-"))
    else:
        directory = options.log_dir.resolve()
        directory.mkdir(parents=True, exist_ok=False)
    check_page_pool(options, parser, memory_nodes)
    print(f"Logs: {directory}", flush=True)

    children, records = [], []
    try:
        for index, port in enumerate(options.ports):
            command = [str(binary), "--listen", options.listen, "--port", str(port),
                       "--gather-mode", "active", "--memory-page-mode", options.memory_page_mode]
            if routes:
                command.extend(("--ub-device", routes[index]))
            numa = []
            if cpu_nodes:
                numa.append(f"--cpunodebind={cpu_nodes[index]}")
            if memory_nodes:
                numa.append(f"--membind={memory_nodes[index]}")
            if numa:
                command = ["numactl", *numa, *command]
            log_name = f"{port}.log"
            with (directory / log_name).open("w") as log:
                child = subprocess.Popen(command, cwd=options.kvaf_root, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            children.append(child)
            started = process_identity(child.pid)
            if started is None:
                raise RuntimeError(f"CPU service on port {port} exited during launch")
            records.append(dict(port=port, pid=child.pid, start_time=started, log=log_name, command=command))
        deadline = time.monotonic() + options.ready_timeout
        pending = set(range(len(children)))
        while pending:
            for index in tuple(pending):
                entry = records[index]
                log = directory / entry["log"]
                if children[index].poll() is not None:
                    detail = "\n".join(log.read_text(errors="replace").splitlines()[-10:])
                    raise RuntimeError(f"CPU service exited on port {entry['port']}\n{detail}")
                marker = f"[KVAF_CPU] LISTEN address={options.listen} port={entry['port']}"
                if marker in log.read_text(errors="replace").splitlines():
                    pending.remove(index)
            if pending and time.monotonic() >= deadline:
                ports = [records[index]["port"] for index in sorted(pending)]
                raise RuntimeError(f"CPU services did not report LISTEN for ports {ports}; logs: {directory}")
            if pending:
                time.sleep(0.1)
        if any(child.poll() is not None for child in children):
            raise RuntimeError(f"A CPU service exited after reporting LISTEN; logs: {directory}")
        (directory / "services.json").write_text(json.dumps(records, indent=2) + "\n")
    except BaseException:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        raise
    connect_host = "127.0.0.1" if options.listen == "0.0.0.0" else options.listen
    print("--kvaf-servers " + ",".join(f"{connect_host}:{port}" for port in options.ports))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    launch = commands.add_parser("start")
    launch.add_argument("--kvaf-root", type=Path, required=True)
    launch.add_argument("--ports", type=parse_ports, default="29884,29885,29886,29887")
    launch.add_argument("--ub-devices", help="comma-separated URMA devices, in port order")
    launch.add_argument("--listen", default="0.0.0.0")
    launch.add_argument("--memory-page-mode", default="thp")
    launch.add_argument("--cpu-nodes", help="comma-separated CPU NUMA nodes, in port order")
    launch.add_argument("--memory-nodes", help="comma-separated memory NUMA nodes, in port order")
    launch.add_argument("--reserve-hugepages", action="store_true",
                        help="grow the selected NUMA page pools by the free-page deficit before startup")
    launch.add_argument("--min-free-pages-per-service", type=int, default=1,
                        help="minimum HugeTLB free pages per service used for startup preflight")
    launch.add_argument("--log-dir", type=Path)
    launch.add_argument("--ready-timeout", type=float, default=30)
    for action in ("status", "stop"):
        commands.add_parser(action).add_argument("log_dir", type=Path)
    options = parser.parse_args()
    try:
        if options.action == "start":
            return start(options, launch)
        return manage(options.log_dir.resolve(), stop=options.action == "stop")
    except (OSError, RuntimeError, ValueError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
