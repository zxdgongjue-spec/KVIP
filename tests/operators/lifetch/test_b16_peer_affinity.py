# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

import b16_peer_affinity as affinity


GUARD = Path(__file__).parent / "support/b16_seed_guard.sh"


@pytest.mark.parametrize("card,policy,node", [("1", "auto", 2), ("1", "3", 3), ("4", "0", 0)])
def test_peer_uses_only_allowed_cpus_and_reports_actual_mask(tmp_path, monkeypatch, card, policy, node):
    folder = tmp_path / f"node{node}"
    folder.mkdir()
    (folder / "cpulist").write_text("2-7,10,20-24\n")
    calls = []

    def get(pid):
        assert pid == 0
        return {4, 10, 12, 20, 87} if not calls else {4, 20}

    def put(pid, cpus):
        calls.append((pid, cpus))

    monkeypatch.setattr(affinity, "os", SimpleNamespace(sched_getaffinity=get, sched_setaffinity=put))
    assert affinity.apply_affinity(card, policy, tmp_path) == f"node=N{node} action=bind cpus=4,20"
    assert calls == [(0, {4, 10, 20})]


@pytest.mark.parametrize("reason", ["off", "no_default", "invalid_node", "missing", "bad_ranges",
                                     "no_allowed_cpu", "denied", "unsupported"])
def test_peer_affinity_unavailable_keeps_original_launch(tmp_path, monkeypatch, reason):
    folder = tmp_path / "node2"
    folder.mkdir()
    if reason != "missing":
        (folder / "cpulist").write_text({"bad_ranges": "1,2-0", "no_allowed_cpu": "3-7"}.get(reason, "1"))

    def denied(pid, cpus):
        assert reason == "denied"
        raise PermissionError(1, "blocked")

    system = SimpleNamespace(sched_getaffinity=lambda pid: {1}, sched_setaffinity=denied)
    monkeypatch.setattr(affinity, "os", system if reason != "unsupported" else SimpleNamespace())
    card = "4" if reason == "no_default" else "1"
    policy = {"off": "off", "invalid_node": "../1"}.get(reason, "auto")
    assert "action=inherit" in affinity.apply_affinity(card, policy, tmp_path)


@pytest.mark.parametrize("mode", ["--pipeline-ccu", "--hybrid-ccu", "--official-ccu"])
def test_guard_preserves_service_pid_and_logs_affinity(tmp_path, mode):
    service = tmp_path / "peer service"
    service.write_text("""#!/usr/bin/env bash
set -eu
[[ $* == '--listen 127.0.0.1 --port 1234 --memory-page-mode thp' ]]
echo "service=$$"
echo "[KVAF_CPU] LISTEN address=127.0.0.1 port=1234"
exec sleep 15
""")
    service.chmod(0o700)
    script = """
set -Eeuo pipefail
source "$1"
py=$2 mode=$3 card=1 B16_PEER_NUMA=off
trap b16_stop_children EXIT
b16_start_owned_peer "$4" 1234 test.peer.log test
grep -Fxq "service=$pid" test.peer.log
b16_finish_owned_peer test test.peer.log
[[ -z $pid ]]
"""
    result = subprocess.run(["bash", "-c", script, "guard", str(GUARD), sys.executable, mode, str(service)],
                            cwd=tmp_path, capture_output=True, text=True, timeout=8, check=True)
    log = (tmp_path / "test.peer.log").read_text()
    pid = next(line.split("=")[1] for line in log.splitlines() if line.startswith("service="))
    assert f"PEER_REAPED arm=test pid={pid} " in result.stdout
    for text in (log, result.stdout):
        if mode in ("--pipeline-ccu", "--hybrid-ccu"):
            assert f"PEER_AFFINITY arm=test pid={pid} card=1 action=inherit reason=off memory_policy=inherited" in text
        else:
            assert "PEER_AFFINITY" not in text
