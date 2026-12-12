# SPDX-License-Identifier: Apache-2.0
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest


GUARD = Path(__file__).parent / "support/b16_seed_guard.sh"


@pytest.mark.parametrize(("outcome", "expected_rc", "peer_alive"), [
    ("success", 0, True), ("setup_error", 9, True), ("uncertain", 70, False),
])
def test_local_peer_is_reaped_before_releasing_uncertain_source(tmp_path, outcome, expected_rc, peer_alive):
    worker = tmp_path / "worker.py"
    worker.write_text("""
import os, sys
from pathlib import Path

outcome = sys.argv[1]
if outcome == "uncertain":
    peer = int(os.environ["TEST_PEER"])
    os.write(int(os.environ["B16_SEED_GUARD_WRITE_FD"]), b"!")
    assert os.read(int(os.environ["RAGGED_SEED_GUARD_FD"]), 1) == b"K"
    try:
        os.kill(peer, 0)
    except ProcessLookupError:
        Path(sys.argv[2]).touch()
    else:
        raise AssertionError("Peer still alive after ACK")
    sys.exit(70)
sys.exit(9 if outcome == "setup_error" else 0)
""")
    verified = tmp_path / "fenced"
    script = """
set -eu
source "$1"
sleep 60 &
pid=$!
export TEST_PEER=$pid
trap b16_stop_children EXIT
rc=0
b16_run_seed_worker "$2" 0 "$3" "$4" "$5" "$6" || rc=$?
if kill -0 "$TEST_PEER" 2>/dev/null; then alive=yes; else alive=no; fi
echo "$rc $alive"
"""
    result = subprocess.run(["bash", "-c", script, "b16", str(GUARD), str(tmp_path),
                             sys.executable, str(worker), outcome, str(verified)],
                            check=True, timeout=12, text=True, capture_output=True)
    assert result.stdout.strip() == f"{expected_rc} {'yes' if peer_alive else 'no'}"
    assert verified.exists() == (outcome == "uncertain")
    assert not list(tmp_path.glob("seed-*"))


def test_deadline_fences_the_local_peer_and_terminates_the_stalled_worker(tmp_path):
    script = """
set -eu
source "$1"
sleep 60 &
pid=$!
trap b16_stop_children EXIT
rc=0
b16_run_seed_worker "$2" 1 sleep 60 || rc=$?
[[ -z $pid && -z $b16_worker_pid ]]
echo "$rc"
"""
    result = subprocess.run(["bash", "-c", script, "b16", str(GUARD), str(tmp_path)],
                            check=True, timeout=8, text=True, capture_output=True)
    assert result.stdout.strip() == "124"


def make_service(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{sys.executable}\n" + """
import os, socket, sys
port = int(sys.argv[sys.argv.index("--port") + 1])
with socket.socket() as server:
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", port))
    server.listen()
    print(f"[KVAF_CPU] LISTEN address=127.0.0.1 port={port}", file=sys.stderr, flush=True)
    while True:
        conn, _ = server.accept()
        with conn:
            conn.sendall(str(os.getpid()).encode())
""")
    path.chmod(0o755)


@pytest.mark.parametrize("scope", ["per_arm", "shared_run", "external", "targeted", "split-first", "mix-ccu", "post-ccu"])
def test_runner_connects_all_arms_to_same_address_and_correct_process(tmp_path, scope):
    runner = GUARD.parent.parent / "b16_ccu.sh"
    source = runner.read_text()
    peer_and_workers = source.split("\nstage=peer\n", 1)[1]
    from b16_ccu_probe import FOCUSED_SUITES
    prefixes = tuple(name.replace("-", "_") + "_arms=(" for name in FOCUSED_SUITES)
    suites = "\n".join(line for line in source.splitlines() if line.startswith(prefixes))
    isolated = scope == "per_arm" or scope in FOCUSED_SUITES
    run = tmp_path / "run"
    run.mkdir()
    service = tmp_path / "sdk/build-cpu/runtime/kvaf_cpu_service"
    make_service(service)
    (tmp_path / "sdk/build.sh").write_text("exit 0\n")
    probe = tmp_path / "probe.py"
    probe.write_text("""
import json, os, socket, sys
from pathlib import Path
if sys.argv[1] == "run":
    address = sys.argv[sys.argv.index("--peer") + 1]
    host, port = address.split(":")
    with socket.create_connection((host, int(port))) as s:
        peer_pid = int(s.makefile("rb").read())
    assert sys.argv[sys.argv.index("--physical-device")+1] == "4"
    print("ACTIVE_NPU=4 logical_device=0 free_GiB=91.01")
    output = Path(sys.argv[sys.argv.index("--out") + 1])
    output.write_text(json.dumps(dict(address=address, pid=peer_pid, seed="--cpu-pull-seed" in sys.argv,
                                      targeted="--targeted" in sys.argv, split="--split-first" in sys.argv,
                                      mix="--mix-ccu" in sys.argv, post="--post-ccu" in sys.argv,
                                      historical="--historical" in sys.argv)))
    print("FIXTURE_DDR_READY backend=cpu_pull pages=1 source_closed=1")
    print("OPERATOR arm=aiv")
    print("RESULT arm=aiv")
    print("LIFetchV2 library=fixture")
    print("CAPTURE arm=aiv")
""")
    script = """
set -Eeuo pipefail
source "$guard"
optimized_arms=(historical-aiv aiv)
standard_arms=(aiv ccu)
""" + suites + "\nstage=peer\n" + peer_and_workers
    env = dict(os.environ, guard=str(GUARD), work=str(tmp_path), src=str(tmp_path / "sdk"),
               repo=str(runner.parents[3]), run=str(run), py=sys.executable, probe=str(probe),
               snapshot="x", revision="test", card="4", cpu_pull_seed="ON" if isolated else "OFF",
               mode=f"--{scope}" if scope in FOCUSED_SUITES else ("" if scope == "shared_run" else "--optimized"),
               audit_operator="1" if scope in FOCUSED_SUITES else "0", KVAF_CPU_SERVICE_ADDR="")
    external = None
    if scope == "external":
        # Keep an independent listener running across the caller's entire shell.
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        external = subprocess.Popen([str(service), "--port", str(port)], stderr=subprocess.PIPE, text=True)
        assert external.stderr.readline().startswith("[KVAF_CPU] LISTEN ")
        env["KVAF_CPU_SERVICE_ADDR"] = f"127.0.0.1:{port}"
    try:
        result = subprocess.run(["bash", "-c", script], env=env, timeout=12, text=True, capture_output=True)
        assert result.returncode == 0, result.stdout + result.stderr
        files = ("aiv", "ccu") if scope == "shared_run" else ("historical-aiv", "aiv")
        if scope in FOCUSED_SUITES:
            files = FOCUSED_SUITES[scope]
            assert (run / scope).is_file() and not (run / "optimized").exists()
        records = [json.loads((run / f"{name}.json").read_text()) for name in files]
        assert result.stdout.count("ACTIVE_NPU=4 logical_device=0 free_GiB=91.01") == len(files)
        first = records[0]
        assert len({r["address"] for r in records}) == 1
        pids = {r["pid"] for r in records}
        assert len(pids) == (len(files) if isolated else 1)
        assert all(r["seed"] == isolated and r["targeted"] == (scope == "targeted")
                   and r["split"] == (scope == "split-first") and r["mix"] == (scope == "mix-ccu")
                   and r["post"] == (scope == "post-ccu")
                   and r["historical"] == name.startswith("historical-") for r, name in zip(records, files))
        assert f"PEER_SETUP scope={'per_arm' if isolated else scope} address={first['address']}" in result.stdout
        if external:
            assert first["pid"] == external.pid and external.poll() is None
        else:
            for pid in pids:
                with pytest.raises(ProcessLookupError):
                    os.kill(pid, 0)
        if isolated:
            for name, record in zip(files, records):
                assert f"PEER_REAPED arm={name} pid={record['pid']}" in result.stdout
                assert "[KVAF_CPU] LISTEN " in (run / f"{name}.peer.log").read_text()
        else:
            assert not list(run.glob("*.peer.log"))
            assert (run / "peer.log").exists() == (scope == "shared_run")
    finally:
        if external:
            external.terminate()
            external.wait(timeout=2)


def test_peer_readiness_rejects_an_unrelated_listener(tmp_path):
    service = tmp_path / "server"
    make_service(service)
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        port = other.getsockname()[1]
        script = """
set -eu
source "$1"
b16_start_owned_peer "$2" "$3" "$4" aiv && exit 1
[[ -z $pid ]]
"""
        result = subprocess.run(["bash", "-c", script, "b16", str(GUARD), str(service), str(port),
                                 str(tmp_path / "peer.log")], text=True, capture_output=True, timeout=5)
        assert result.returncode == 0, result.stderr
        assert "Local peer failed to listen" in result.stderr
        assert "PEER_READY" not in result.stdout
