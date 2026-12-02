# SPDX-License-Identifier: Apache-2.0
"""Check the auto dispatcher without an Ascend runtime."""

import errno
import os
import signal
from types import SimpleNamespace

import pytest

from support import mr49_msprof_devices as dispatcher


def test_idle_devices_requires_an_explicit_no_process_record(monkeypatch):
    def npu_smi(*_args, **_kwargs):
        return (
            "| No running processes found in NPU 0 |\n"
            "| 1 Process ID 8888 |\n"
            "| No running processes found in NPU   4 |\n"
        )

    monkeypatch.setattr(dispatcher.subprocess, "check_output", npu_smi)
    assert dispatcher.idle_devices() == {0, 4}


def test_idle_devices_reads_fresh_host_snapshot_and_rejects_expired_file(tmp_path, monkeypatch):
    path = tmp_path / "npu-smi.info"
    path.write_text("| No running processes found in NPU 5 |\n")
    monkeypatch.setenv("KVIP_A5_NPU_STATUS_FILE", str(path))

    def unavailable(*_args, **_kwargs):
        raise AssertionError("Snapshot mode must not execute container npu-smi")

    monkeypatch.setattr(dispatcher.subprocess, "check_output", unavailable)
    assert dispatcher.idle_devices() == {5}
    assert not dispatcher.idle_devices(path.stat().st_mtime + 1)

    expired = dispatcher.time.time() - dispatcher.STATUS_MAX_AGE - 5
    os.utime(path, (expired, expired))
    with pytest.raises(RuntimeError, match="Host NPU status is stale"):
        dispatcher.idle_devices()


def test_idle_devices_reports_container_exec_format_error(monkeypatch):
    def bad_format(*_args, **_kwargs):
        raise OSError(errno.ENOEXEC, "Exec format error", "npu-smi")

    monkeypatch.delenv("KVIP_A5_NPU_STATUS_FILE", raising=False)
    monkeypatch.setattr(dispatcher.subprocess, "check_output", bad_format)
    with pytest.raises(RuntimeError, match="KVIP_A5_NPU_STATUS_FILE"):
        dispatcher.idle_devices()


def test_probe_preserves_physical_and_container_ids(monkeypatch):
    reset = []

    def write(value, output):
        output._obj.value = value
        return 0

    acl = SimpleNamespace(
        aclInit=lambda _: 0,
        aclFinalize=lambda: 0,
        aclrtGetDeviceCount=lambda out: write(3, out),
        aclrtGetLogicDevIdByUserDevId=lambda dev, out: write(dev + 10, out),
        aclrtGetPhyDevIdByLogicDevId=lambda logical, out: write({10: 4, 11: 1, 12: 0}[logical], out),
        aclrtSetDevice=lambda dev: 0,
        aclrtResetDevice=lambda dev: reset.append(dev) or 0,
        aclrtGetDeviceInfo=lambda dev, attribute, out: write(
            32 if attribute == 102 else (56 if dev == 1 else 64), out),
    )
    monkeypatch.setattr(dispatcher.ctypes, "CDLL", lambda _: acl)
    assert dispatcher.available_devices({4, 1}) == {4: 0}
    assert reset == [0, 1]


@pytest.mark.parametrize("devices, first_status", [({1: 3, 4: 0}, 1), ({4: 0}, 1), ({1: 3, 4: 0}, None)])
def test_capture_schedule_records_each_batch_and_waits_for_other_cards(
    tmp_path, monkeypatch, devices, first_status,
):
    active = set()
    peak = []
    calls = []

    class Process:
        def __init__(self, card, status):
            self.card = card
            self.status = status

        def poll(self):
            if self.status is not None:
                active.remove(self.card)
            return self.status

    def start_case(_args, out, batch, card, device):
        assert card not in active
        active.add(card)
        peak.append(len(active))
        calls.append((batch, card, device))
        root = out / f"card{card}"
        trace = root / f"bs{batch}" / "timelines.txt"
        trace.parent.mkdir(parents=True)
        trace.write_text("msprof_1.json\n")
        logfile = trace.parent / "launcher.log"
        logfile.write_text(f"TRACE_ROOT={root}\n")
        return Process(card, first_status if batch == 16 else 0), batch, device, logfile

    monkeypatch.setattr(dispatcher, "start_case", start_case)
    needs_refresh = iter((False, True)) if len(devices) == 1 else iter(())

    def idle_devices(_updated_after=0):
        if len(calls) == 1 and next(needs_refresh, True) is False:
            return set()
        return set(devices) - active

    monkeypatch.setattr(dispatcher, "idle_devices", idle_devices)
    clock = [0.0]

    def sleep(duration):
        clock[0] += duration

    monkeypatch.setattr(dispatcher, "stop", lambda process: active.discard(process.card))
    monkeypatch.setattr(dispatcher.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(dispatcher.time, "sleep", sleep)
    args = SimpleNamespace(batch=[16, 32], jobs=2, timeout=1)
    assert dispatcher.schedule(args, tmp_path, devices) == 1
    assert max(peak) == len(devices)
    assert [batch for batch, _, _ in calls] == [16, 32]
    summary = (tmp_path / "summary.tsv").read_text()
    assert summary.count("\tPASS\t") == 1
    expected = 124 if first_status is None else first_status
    assert summary.count(f"\tFAIL\t{expected}\t") == 1


def test_stop_escalates_after_launcher_exit_when_descendants_remain(monkeypatch):
    sent = []
    clock = [0.0]

    def kill_group(pid, signum):
        assert pid == 1234
        if signum:
            sent.append(signum)

    def sleep(duration):
        clock[0] += duration

    monkeypatch.setattr(dispatcher.os, "killpg", kill_group)
    monkeypatch.setattr(dispatcher.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(dispatcher.time, "sleep", sleep)
    dispatcher.stop(SimpleNamespace(pid=1234, poll=lambda: 1, wait=lambda: 1))
    assert sent == [signal.SIGTERM, signal.SIGKILL]
