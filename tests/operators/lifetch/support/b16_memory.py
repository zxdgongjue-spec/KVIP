# SPDX-License-Identifier: Apache-2.0
"""Read-only setup evidence. A cgroup counter covers all its members."""

import json
import os
import re
import sys
import time
from pathlib import Path

PROC = Path("/proc")
UNKNOWN = "unknown"


def _read(path):
    try:
        return path.read_text(errors="replace").strip()
    except OSError:
        return ""


def _number(text, key):
    match = re.search(rf"^{key}:?[ \t]+([0-9]+)(?: kB)?$", text, re.M)
    return int(match[1]) if match else UNKNOWN


def mark(stage):
    status = _read(PROC / "self/status")
    ns = re.search(r"^NSpid:[ \t]+([0-9 \t]+)$", status, re.M)
    print(f"SETUP_STAGE step={stage} pid={os.getpid()} rss_kib={_number(status, 'VmRSS')} "
          f"peak_kib={_number(status, 'VmHWM')} nspid={','.join(ns[1].split()) if ns else UNKNOWN}", flush=True)


def peer_numa():
    """Report the owned peer's largest anonymous mapping, without addresses."""
    pid = os.getenv("B16_OWNED_PEER_PID", "")
    largest, nodes = 0, UNKNOWN
    if re.fullmatch(r"[1-9][0-9]*", pid):
        for line in _read(PROC / pid / "numa_maps").splitlines():
            match = re.search(r"\banon=(\d+)\b", line)
            if not match or int(match[1]) <= largest:
                continue
            largest = int(match[1])
            nodes = ",".join(re.findall(r"\bN\d+=\d+\b", line)) or UNKNOWN
    print(f"STREAM_PEER_NUMA scope=largest_anon_mapping pages={largest or UNKNOWN} node_pages={nodes}",
          flush=True)


def _cgroup():
    groups = [s.split(":", 2) for s in _read(PROC / "self/cgroup").splitlines()]
    for line in _read(PROC / "self/mountinfo").splitlines():
        left, _, right = line.partition(" - ")
        mount, fs = left.split(), right.split()
        if len(mount) < 5 or len(fs) < 3:
            continue
        v2 = fs[0] == "cgroup2"
        if not v2 and not (fs[0] == "cgroup" and "memory" in fs[2].split(",")):
            continue
        root, target = (Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), s)) for s in mount[3:5])
        for entry in groups:
            if len(entry) != 3 or (entry[1] != "" if v2 else "memory" not in entry[1].split(",")):
                continue
            group = Path(entry[2])
            if not group.is_absolute() or ".." in group.parts:
                continue
            # A container can see either a mount-relative or a host-relative path.
            directory = target / group.relative_to(root if group.is_relative_to(root) else "/")
            current = _read(directory / ("memory.current" if v2 else "memory.usage_in_bytes"))
            limit = _read(directory / ("memory.max" if v2 else "memory.limit_in_bytes"))
            counters = ("memory.events.local", "memory.events") if v2 else ("memory.oom_control",)
            for counter in counters:
                kills = _number(_read(directory / counter), "oom_kill")
                if kills != UNKNOWN:
                    break
            if current or limit or kills != UNKNOWN:
                try:
                    inode = directory.stat().st_ino
                except OSError:
                    inode = None
                return dict(version=2 if v2 else 1, group=str(group), path=str(directory), inode=inode,
                            current=current or UNKNOWN, max=limit or UNKNOWN, oom_kill=kills,
                            counter=counter if kills != UNKNOWN else UNKNOWN)
    return {}


def _delta(before, after):
    identity = ("boot_id", "version", "group", "path", "inode", "counter")
    if not all(after.get(k) and before.get(k) == after[k] for k in identity):
        return UNKNOWN
    start, end = before.get("oom_kill"), after.get("oom_kill")
    return end - start if type(start) is int and type(end) is int and 0 <= start <= end else UNKNOWN


def record(when, path):
    snapshot = dict(time_ns=time.time_ns(), boot_id=_read(PROC / "sys/kernel/random/boot_id"),
                    mem_available_kib=_number(_read(PROC / "meminfo"), "MemAvailable"), **_cgroup())
    data = {when: snapshot}
    if when == "after":
        try:
            before = json.loads(_read(path))["before"]
        except (ValueError, KeyError, TypeError):
            before = None
        if isinstance(before, dict):
            data["before"] = before
        print(f"HOST_MEMORY scope=cgroup version={snapshot.get('version', UNKNOWN)} "
              f"current_bytes={snapshot.get('current', UNKNOWN)} max_bytes={snapshot.get('max', UNKNOWN)} "
              f"counter={snapshot.get('counter', UNKNOWN)} oom_kill_delta={_delta(data.get('before', {}), snapshot)} "
              f"MemAvailable_kib={snapshot['mem_available_kib']}", flush=True)
    try:
        path.write_text(json.dumps(data) + "\n")
    except OSError:
        pass


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("before", "after"):
        sys.exit("Usage: b16_memory.py before|after FILE")
    record(sys.argv[1], Path(sys.argv[2]))
