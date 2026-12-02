# SPDX-License-Identifier: Apache-2.0
"""Assign independent msprof cases to idle physical NPUs visible to ACL."""

import argparse
import csv
import ctypes
from collections import deque
from contextlib import ExitStack
import fcntl
import math
import os
from pathlib import Path
import re
import signal
import subprocess
from tempfile import mkdtemp
import time


STATUS_MAX_AGE = 20


def idle_devices(updated_after=0):
    status_file = os.environ.get("KVIP_A5_NPU_STATUS_FILE")
    if status_file:
        try:
            with Path(status_file).open() as source:
                updated_at = os.fstat(source.fileno()).st_mtime
                age = time.time() - updated_at
                if not 0 <= age <= STATUS_MAX_AGE:
                    raise RuntimeError(f"Host NPU status is stale ({age:.1f}s) at {status_file}.")
                if updated_at < updated_after:
                    return set()
                snapshot = source.read()
        except OSError as error:
            raise RuntimeError(f"Cannot read host NPU status at {status_file}: {error}") from error
    else:
        try:
            snapshot = subprocess.check_output(
                ["npu-smi", "info"], text=True, timeout=15, env=dict(os.environ, LC_ALL="C"),
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise RuntimeError(
                f"Cannot run npu-smi info in this container: {error}. "
                "Run it on the A5 host and set KVIP_A5_NPU_STATUS_FILE to a refreshed shared file."
            ) from error
    return {
        int(card)
        for card in re.findall(r"No running processes found in NPU[ \t]+(\d+)\b", snapshot)
    }


def available_devices(idle):
    """Find the container ordinal and check the MIX capacity for each idle card."""
    acl = ctypes.CDLL("libascendcl.so")

    def check(status, label):
        if status:
            raise RuntimeError(f"{label} failed (ACL {status})")

    check(acl.aclInit(None), "aclInit")
    result = {}
    try:
        count = ctypes.c_uint32()
        check(acl.aclrtGetDeviceCount(ctypes.byref(count)), "aclrtGetDeviceCount")
        for device in range(count.value):
            logical, physical = ctypes.c_int32(), ctypes.c_int32()
            if (acl.aclrtGetLogicDevIdByUserDevId(device, ctypes.byref(logical))
                    or acl.aclrtGetPhyDevIdByLogicDevId(logical.value, ctypes.byref(physical))):
                continue
            if physical.value not in idle or acl.aclrtSetDevice(device):
                continue
            aic, aiv = ctypes.c_int64(), ctypes.c_int64()
            try:
                # ACL CUBE_CORE_NUM and VECTOR_CORE_NUM.
                cube_status = acl.aclrtGetDeviceInfo(device, 102, ctypes.byref(aic))
                vector_status = acl.aclrtGetDeviceInfo(device, 201, ctypes.byref(aiv))
            finally:
                check(acl.aclrtResetDevice(device), "Release ACL probe device")
            if cube_status == vector_status == 0 and aic.value >= 32 and aiv.value >= 64:
                result.setdefault(physical.value, device)
    finally:
        acl.aclFinalize()
    return result


def timeout_seconds(value):
    units = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    unit = value[-1:]
    try:
        seconds = float(value[:-1]) * units[unit] if unit in units else float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"Invalid trace timeout: {value}") from error
    if seconds < 0 or not math.isfinite(seconds):
        raise argparse.ArgumentTypeError(f"Invalid trace timeout: {value}")
    return seconds


def stop(process):
    """Stop the whole case, including descendants of an exited launcher."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    grace_deadline = time.monotonic() + 5
    while time.monotonic() < grace_deadline:
        process.poll()
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait()


def start_case(args, out, batch, card, device):
    folder = out / f"card{card}" / f"bs{batch}"
    folder.mkdir(parents=True)
    logfile = folder / "launcher.log"
    command = ["bash", str(args.runner), "--batch", str(batch)]
    if args.fused_only:
        command.append("--fused-only")
    if args.business_trace:
        command.append("--business-trace")
    if args.local_kvaf:
        command.append("--local-kvaf")
    env = dict(os.environ, KVIP_A5_DEVICE=str(device), KVIP_A5_RESULTS=str(folder),
               KVIP_A5_TRACE_DISPATCHED="1")
    print(f"START BS{batch} physical={card} device={device} log={logfile}", flush=True)
    with logfile.open("w") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
    return process, batch, device, logfile


def schedule(args, out, devices):
    waiting = deque(args.batch)
    active = {}
    finished = {}
    idle_deadline = None
    last_finished = 0
    try:
        while waiting or active:
            for card, (process, batch, device, logfile, expires) in list(active.items()):
                status = process.poll()
                if status is None:
                    if time.monotonic() < expires:
                        continue
                    print(f"TIMEOUT BS{batch} physical={card} after {args.timeout:g}s", flush=True)
                    status = 124
                if status:
                    stop(process)
                del active[card]
                last_finished = time.time()
                roots = [line.removeprefix("TRACE_ROOT=") for line in logfile.read_text(errors="replace").splitlines()
                         if line.startswith("TRACE_ROOT=")]
                trace = Path(roots[-1]) / f"bs{batch}" / "timelines.txt" if roots else None
                passed = status == 0 and trace is not None and trace.is_file() and trace.stat().st_size > 0
                finished[batch] = (card, device, "PASS" if passed else "FAIL", status,
                                   str(trace) if trace is not None else "", str(logfile))
                print(f"{finished[batch][2]} BS{batch} physical={card} rc={status} "
                      f"{trace if passed else logfile}", flush=True)

            free = sorted(set(devices) - active.keys())
            if waiting and free and len(active) < args.jobs:
                idle_error = None
                try:
                    idle_now = idle_devices(last_finished)
                except RuntimeError as error:
                    idle_now = set()
                    idle_error = str(error)
                for card in free:
                    if not waiting or len(active) == args.jobs:
                        break
                    if card in idle_now:
                        batch = waiting.popleft()
                        case = start_case(args, out, batch, card, devices[card])
                        expires = time.monotonic() + args.timeout if args.timeout else math.inf
                        active[card] = (*case, expires)
                if active:
                    idle_deadline = None
                elif waiting:
                    now = time.monotonic()
                    if idle_deadline is None:
                        idle_deadline = now + STATUS_MAX_AGE
                    if now >= idle_deadline:
                        print(idle_error or "Reserved cards did not become idle again.", flush=True)
                        break
            if waiting or active:
                time.sleep(1 if idle_deadline is not None else 0.25)
    finally:
        for process, *_ in active.values():
            stop(process)
        for batch in args.batch:
            finished.setdefault(batch, ("", "", "NOT_RUN", "", "", ""))
        path = out / "summary.tsv"
        with path.open("w", newline="") as output:
            writer = csv.writer(output, delimiter="\t")
            writer.writerow(("batch", "physical_npu", "device", "status", "exit_code", "timelines", "log"))
            writer.writerows((batch, *finished[batch]) for batch in args.batch)
        print(f"TRACE_SUMMARY={path}", flush=True)
    return int(any(row[2] != "PASS" for row in finished.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--jobs", type=int, required=True)
    parser.add_argument("--timeout", type=timeout_seconds, required=True)
    parser.add_argument("--batch", nargs="+", type=int, required=True)
    parser.add_argument("--fused-only", action="store_true")
    parser.add_argument("--business-trace", action="store_true")
    parser.add_argument("--local-kvaf", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1 or len(set(args.batch)) != len(args.batch):
        parser.error("Specify a positive concurrency limit and distinct batches")
    args.jobs = min(args.jobs, len(args.batch))
    if not args.local_kvaf and args.jobs > 1:
        print("Using one card for the shared KVAF_SERVER. Pass --local-kvaf for independent parallel services.",
              flush=True)
        args.jobs = 1

    try:
        idle = idle_devices()
    except RuntimeError as error:
        raise SystemExit(str(error)) from error
    candidates = available_devices(idle) if idle else {}
    if not candidates:
        raise SystemExit("No confirmed idle and visible NPU with 32 AIC / 64 AIV. Check npu-smi info and the container mapping.")
    args.results.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        devices = {}
        for card, device in sorted(candidates.items()):
            lock = (args.results / f".lifetch-a5-12-physical{card}.lock").open("a")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            locks.enter_context(lock)
            devices[card] = device
            if len(devices) == args.jobs:
                break
        if not devices:
            raise SystemExit("Idle cards are locked by other benchmark jobs.")
        out = Path(mkdtemp(prefix="mr49-msprof-auto.", dir=args.results.resolve()))
        print(f"TRACE_ROOT={out}", flush=True)
        print("CARDS " + " ".join(f"{card}→{device}" for card, device in devices.items()), flush=True)
        if len(devices) == 1 and len(args.batch) > 1:
            print("Running batches sequentially on one card.", flush=True)

        def interrupted(signum, _frame):
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        return schedule(args, out, devices)


if __name__ == "__main__":
    raise SystemExit(main())
