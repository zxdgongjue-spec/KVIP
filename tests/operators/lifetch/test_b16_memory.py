# SPDX-License-Identifier: Apache-2.0
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import b16_memory as memory


@pytest.fixture
def proc(tmp_path, monkeypatch):
    root = tmp_path / "proc"
    monkeypatch.setattr(memory, "PROC", root)
    (root / "self").mkdir(parents=True)
    (root / "sys/kernel/random").mkdir(parents=True)
    (root / "sys/kernel/random/boot_id").write_text("boot\n")
    (root / "meminfo").write_text("MemAvailable:    12345 kB\n")
    return root


def test_peer_numa_reports_only_largest_anon_mapping(proc, capsys, monkeypatch):
    monkeypatch.setenv("B16_OWNED_PEER_PID", "123")
    (proc / "123").mkdir()
    memory.peer_numa()
    assert "pages=unknown node_pages=unknown" in capsys.readouterr().out
    (proc / "123/numa_maps").write_text(
        "ab10 default anon=17 N0=17\ncd20 default anon=200 N0=55 N1=145\nfe30 default file=other N2=360\n")
    memory.peer_numa()
    assert capsys.readouterr().out == "STREAM_PEER_NUMA scope=largest_anon_mapping pages=200 node_pages=N0=55,N1=145\n"


def test_worker_mark_only_reads_self_status(proc, capsys):
    (proc / "self/status").write_text("NSpid:\t17\t2\nVmHWM:\t  500 kB\nVmRSS:\t  452 kB\n")
    memory.mark("build")
    assert capsys.readouterr().out == f"SETUP_STAGE step=build pid={os.getpid()} rss_kib=452 peak_kib=500 nspid=17,2\n"


@pytest.mark.parametrize("counter", ["memory.events.local", "memory.events", "memory.oom_control"])
def test_cgroup_samples_distinguish_local_hierarchical_and_v1(proc, tmp_path, capsys, counter):
    v1 = counter == "memory.oom_control"
    group = tmp_path / "memory group" / "worker"
    group.mkdir(parents=True)
    mount = str(group.parent).replace(" ", r"\040")
    (proc / "self/cgroup").write_text("4:cpu,memory:/worker\n" if v1 else "0::/slice/worker\n")
    fs = "cgroup none rw,cpu,memory" if v1 else "cgroup2 none rw"
    (proc / "self/mountinfo").write_text(f"10 2 0:21 /slice {mount} rw - {fs}\n")
    (group / ("memory.usage_in_bytes" if v1 else "memory.current")).write_text("456\n")
    (group / ("memory.limit_in_bytes" if v1 else "memory.max")).write_text("8192\n" if v1 else "max\n")
    if not v1:
        (group / "memory.events").write_text("oom_kill 33\n")
    (group / counter).write_text("oom 9\noom_kill 1\n")
    output = tmp_path / "report"
    memory.record("before", output)
    (group / counter).write_text("oom 19\noom_kill 3\n")
    memory.record("after", output)
    result = json.loads(output.read_text())
    assert result["before"]["oom_kill"] == 1 and result["after"]["oom_kill"] == 3
    line, = capsys.readouterr().out.splitlines()
    assert line.startswith(f"HOST_MEMORY scope=cgroup version={1 if v1 else 2} current_bytes=456")
    assert f"max_bytes={'8192' if v1 else 'max'} counter={counter} oom_kill_delta=2 MemAvailable_kib=12345" in line


def test_delta_requires_the_same_counter_group_and_boot():
    sample = dict(boot_id="boot", version=2, group="/", path="/mnt", inode=123, counter="memory.events", oom_kill=4)
    assert memory._delta(sample, sample) == 0
    for key in sample:
        assert memory._delta(sample, {**sample, key: None}) == "unknown"
    assert memory._delta(sample, dict(sample, oom_kill=3)) == "unknown"
    assert memory._delta(sample, dict(sample, counter="memory.events.local")) == "unknown"


def test_missing_proc_and_unwritable_report_are_nonfatal(proc, capsys):
    memory.record("before", proc)
    memory.record("after", proc)
    memory.mark("setup")
    host, worker = capsys.readouterr().out.splitlines()
    assert "oom_kill_delta=unknown" in host and "rss_kib=unknown peak_kib=unknown" in worker


def test_cli(tmp_path):
    path = tmp_path / "memory.json"
    for step in ("before", "after"):
        run = subprocess.run([sys.executable, str(Path(memory.__file__)), step, str(path)],
                             text=True, capture_output=True, check=True, timeout=5)
    assert json.loads(path.read_text()).keys() == {"before", "after"}
    assert run.stdout.startswith("HOST_MEMORY scope=cgroup ")
