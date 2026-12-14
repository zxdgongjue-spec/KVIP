# SPDX-License-Identifier: Apache-2.0
import json
import os
import socket
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest


GUARD = Path(__file__).parent / "support/b16_seed_guard.sh"
TUNING_CHOICES = {
    "stream-ccu": "ccu-post7-c8-a4",
    "stripe-ccu": "ccu-post7-join-full",
    "bank-ccu": "ccu-post7-bank896-c16-a8",
    "fast-ccu": "ccu-post7-fast896-c16-a15",
}
POST_MODES = ("post-ccu", "flow-ccu", "scale-ccu", *TUNING_CHOICES)


@pytest.mark.parametrize("legacy,mode", [(True, "post-ccu"), *((False, mode) for mode in POST_MODES)])
def test_archive_existing_post_run_without_device_or_recomparison(tmp_path, legacy, mode):
    from b16_ccu_probe import FOCUSED_SUITES, POST_CCU_LEGACY_ARMS

    runner = GUARD.parent.parent / "b16_ccu.sh"
    run = tmp_path / "b16-lifetch-ccu-npu1.xyz123"
    run.mkdir()
    arms = POST_CCU_LEGACY_ARMS if legacy else FOCUSED_SUITES[mode]
    files = {mode, "compare.json", "run.log", "trace.json", *(arm + ".json" for arm in arms)}
    if mode == "fast-ccu":
        files.add("post.html")
    if mode in TUNING_CHOICES:
        (run / "confirm").mkdir()
        files.update({"confirm/selected", f"confirm/{arms[-1]}.json", "confirm/historical-aiv.json"})
    for name in files | {"post6-get.npz", "peer.log"}:
        (run / name).write_text("{}")
    if mode in TUNING_CHOICES:
        (run / "confirm/selected").write_text(arms[-1] + "\n")
    (run / mode).write_text("" if legacy else "\n".join(arms) + "\n")
    (run / "run.log").write_text("COMPLETE RUN_LOG=original\n8: Bad file descriptor\nFAILED stage=compare rc=1\n")
    env = dict(os.environ, PEER_G2_WORK=str(tmp_path), PEER_REPLAY_PYTHON="/bin/false")

    def recover(folder):
        return subprocess.run(["bash", str(runner), "--archive", str(folder)], text=True,
                              capture_output=True, env=env, timeout=12)

    path = tmp_path / "ccu-perf-analysis-xyz123.tar.gz"
    (run / "compare.json").write_text("")
    assert recover(run).returncode != 0
    assert not path.exists()
    (run / "compare.json").write_text('{"saved":true}')
    if mode in ("bank-ccu", "fast-ccu"):
        (run / "stripe-ccu").write_text("mixed")
        assert f"ambiguous {mode.split('-')[0]} suite marker" in recover(run).stderr
        (run / "stripe-ccu").unlink()
        (run / "confirm/selected").write_text("ccu-post7-stripe1\n")
        assert recover(run).returncode != 0
        assert not path.exists()
        (run / "confirm/selected").write_text(arms[-1] + "\n")
    if not legacy:
        for arm in arms[-2:]:
            (run / (arm + ".json")).unlink()
        assert recover(run).returncode != 0
        assert not path.exists()
        for arm in arms[-2:]:
            (run / (arm + ".json")).write_text("{}")
    result = recover(run.name)
    assert result.returncode == 0, result.stderr
    assert f"RESULT_ARCHIVE={path}" in result.stdout
    with tarfile.open(path) as bundle:
        assert set(bundle.getnames()) == files
        for name in files:
            assert bundle.extractfile(name).read() == (run / name).read_bytes()
    prior = path.read_bytes()
    assert recover(run).returncode != 0
    assert path.read_bytes() == prior
    assert not list(tmp_path.glob(".ccu-export.*"))


def test_bank_recomparison_uses_all_records_in_suite_order(tmp_path):
    from b16_ccu_probe import FOCUSED_SUITES

    runner = GUARD.parent.parent / "b16_ccu.sh"
    arms = FOCUSED_SUITES["bank-ccu"]
    run = tmp_path / "b16-lifetch-ccu-npu1.xyz123"
    run.mkdir()
    (run / "bank-ccu").write_text("\n".join(arms) + "\n")
    for arm in arms:
        (run / f"{arm}.json").write_text("{}")
    python = tmp_path / "fake-python"
    python.write_text('#!/bin/sh\nif [ "$1" != "-c" ]; then printf "%s\\n" "$@"; fi\n')
    python.chmod(0o755)
    for action in ("--compare", "--resume"):
        result = subprocess.run(["bash", str(runner), action, run.name], check=True, text=True, capture_output=True,
                                env=dict(os.environ, PEER_REPLAY_PYTHON=str(python), PEER_G2_WORK=str(tmp_path)),
                                timeout=8)
        assert result.stdout.splitlines()[1:] == [
            "compare-bank-ccu", *(str(run / f"{arm}.json") for arm in arms),
            "--out", str(run / "compare.json"), f"COMPARE_JSON={run}/compare.json"]


def test_bank_publisher_preserves_stripe_sdk_and_prints_bank_command():
    # Exercise argument parsing, SDK selection and rendering with no repository operations.
    publisher = GUARD.parents[4] / "scripts/publish_b20_ccu.sh"
    source = publisher.read_text()
    script = (source.split("\ngit status --short --branch", 1)[0] + "\npatches=(" +
              source.split("\npatches=(", 1)[1].split("\nfor patch in ", 1)[0] +
              '\necho "${patches[*]}"\n' + source.splitlines()[-1])

    def command(mode, card=""):
        return subprocess.run(["bash", "-c", script, str(publisher), "a" * 40, mode],
                              check=True, text=True, capture_output=True, env=dict(os.environ, B16_CARD=card),
                              timeout=8).stdout.splitlines()

    patches, line = command("--bank-ccu")
    assert patches == command("--stripe-ccu")[0]
    fast, test = command("--fast-ccu")
    assert fast.replace(" kvaf-ccu-post-prefetch", "") == patches
    assert "kvaf-ccu-post-tune kvaf-ccu-post-prefetch" in fast
    assert test.endswith('bash "$d/tests/operators/lifetch/b16_ccu.sh" --fast-ccu 1')
    official, test = command("--official-ccu")
    assert official.replace(" kvaf-ccu-post-official", "") == fast
    assert "kvaf-ccu-post-prefetch kvaf-ccu-post-official" in official
    assert test.endswith('bash "$d/tests/operators/lifetch/b16_ccu.sh" --official-ccu 1')
    pipeline, test = command("--pipeline-ccu")
    assert pipeline == official
    assert test.endswith('bash "$d/tests/operators/lifetch/b16_ccu.sh" --pipeline-ccu 1')
    hybrid, test = command("--hybrid-ccu")
    assert hybrid == official
    assert test.endswith('bash "$d/tests/operators/lifetch/b16_ccu.sh" --hybrid-ccu 1')
    tail, test = command("--tail-ccu")
    assert tail.replace(" kvaf-ccu-worker-fanin", "") == official
    assert test.endswith('bash "$d/tests/operators/lifetch/b16_ccu.sh" --tail-ccu 1')
    assert command("--hybrid-ccu", "4")[1].endswith(" --hybrid-ccu 4")
    assert "kvaf-ccu-post-stream kvaf-ccu-post-tune" in patches
    assert line.endswith('bash "$d/tests/operators/lifetch/b16_ccu.sh" --bank-ccu 1')
    assert command("--bank-ccu", "0")[1].endswith(" --bank-ccu 0")


def test_post_archive_after_seed_handshakes_restores_saved_terminal(tmp_path):
    # Keep the actual CLI, tee, peer handshakes and archive code together.
    # Substitute only the device work and its outputs.
    runner = GUARD.parent.parent / "b16_ccu.sh"
    header, body = runner.read_text().split("\nstage=setup\n", 1)
    script = header + """
touch "$run/post-ccu"
echo '{}' >"$run/compare.json"
for arm in "${post_ccu_arms[@]}"; do
    b16_run_seed_worker "$run" 2 true >"$run/$arm.log" 2>&1
    echo '{}' >"$run/$arm.json"
done
echo "COMPLETE RUN_LOG=$run/run.log"
""" + body.split('echo "COMPLETE RUN_LOG=$run/run.log"\n', 1)[1]
    result = subprocess.run(["bash", "-c", script, str(runner), "--post-ccu", "1"],
                            check=True, text=True, capture_output=True,
                            env=dict(os.environ, PEER_G2_WORK=str(tmp_path)), timeout=12)
    path, = tmp_path.glob("ccu-perf-analysis-*.tar.gz")
    assert f"RESULT_ARCHIVE={path}" in result.stdout
    assert "Bad file descriptor" not in result.stdout + result.stderr
    with tarfile.open(path) as bundle:
        assert b"COMPLETE RUN_LOG=" in bundle.extractfile("run.log").read()
        assert "trace.json" not in bundle.getnames()
        assert len(bundle.getnames()) == 19
    assert not list(tmp_path.glob(".ccu-export.*"))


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


ROLLBACK = "[KVAF_CCU] INIT_ROLLBACK op=54 teardown=ok"
TASK_KILL = "RuntimeError: RaTlvRequest(CCU_DISPATCH_CMD) failed: op=54 die=0 rc=128300 op_ret=0"


def test_ccu_driver_detail_selects_current_worker_and_numeric_fields(tmp_path):
    started = tmp_path / "post-ccu"
    started.touch()
    os.utime(started, (100, 100))
    worker = tmp_path / "worker.log"
    worker.write_text(f"{TASK_KILL}\n[ERROR] 2026-12-12-20:40:05 (PID:648190, Device:0, RankID:-1) ERR99999\n")
    plog = tmp_path / "debug/plog"
    plog.mkdir(parents=True)
    detail = "hdc message process failed ret(-1) phy_id(0)"
    (plog / "plog-648190_new.log").write_text(f"[request][ra_hdc_tlv]{detail} unrelated\n")
    (plog / "plog-648191_new.log").write_text(detail)
    old = plog / "plog-648190_old.log"
    old.write_text(detail)
    os.utime(old, (50, 50))
    result = subprocess.run(["bash", "-c", 'source "$1"; b16_ccu_driver_detail "$2" "$3"',
                             "b16", str(GUARD), str(worker), str(started)], text=True, capture_output=True,
                            env=dict(os.environ, ASCEND_PROCESS_LOG_PATH=str(tmp_path)), check=True)
    assert result.stdout.splitlines() == [f"CCU_DRIVER_DETAIL pid=648190 {detail}"]


@pytest.mark.parametrize(("arm", "second_rc"), [("historical-ccu", 0), ("ccu-post4-tail", 1)])
def test_ccu_init_retry_replaces_worker_and_peer_once(tmp_path, arm, second_rc):
    service = tmp_path / "service"
    make_service(service)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    worker = tmp_path / "worker.py"
    worker.write_text("""
import json, os, socket, sys
from pathlib import Path

with socket.create_connection(("127.0.0.1", int(sys.argv[1]))) as conn:
    peer = int(conn.makefile("rb").read())
history = Path("calls")
again = history.exists()
if again:
    for pid in json.loads(history.read_text()):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            continue
        raise AssertionError("Previous process not reaped")
with history.open("a") as stream:
    print(json.dumps([os.getpid(), peer]), file=stream)
if again and sys.argv[2] == "0":
    print("RESULT arm=ccu")
    sys.exit(0)
print("[KVAF_AIV] DIRECT_CTP_READY role=ccu_direct_get_w0", flush=True)
print(os.environ["ROLLBACK"], file=sys.stderr)
print("Traceback (most recent call last):", file=sys.stderr)
print(os.environ["TASK_KILL"], file=sys.stderr)
print("[ERROR] 2026-12-12-20:40:05 (PID:648190, Device:0, RankID:-1) ERR99999 UNKNOWN applicaiton exception",
      file=sys.stderr)
sys.exit(1)
""")
    script = """
set -Eeuo pipefail
source "$1"
mode=--post-ccu
trap b16_stop_children EXIT
b16_start_owned_peer ./service "$2" "$3.peer.log" "$3"
rc=0
b16_run_ccu_worker . 5 "$3" ./service "$2" "$4" -X faulthandler worker.py "$2" "$5" || rc=$?
[[ $rc == "$5" && -n $pid && -z $b16_worker_pid ]]
b16_finish_owned_peer "$3" "$3.peer.log"
"""
    failure = TASK_KILL.replace("die=0", f"die={second_rc}")
    result = subprocess.run(["bash", "-c", script, "b16", str(GUARD), str(port), arm, sys.executable, str(second_rc)],
                            cwd=tmp_path, env=dict(os.environ, ROLLBACK=ROLLBACK, TASK_KILL=failure),
                            timeout=12, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    first, second = [json.loads(line) for line in (tmp_path / "calls").read_text().splitlines()]
    assert len(set(first + second)) == 4
    assert result.stdout.count("CCU_INIT_RETRY ") == 1
    assert result.stdout.index(f"PEER_REAPED arm={arm} pid={first[1]}") < result.stdout.index("CCU_INIT_RETRY ")
    assert f"PEER_REAPED arm={arm} pid={second[1]}" in result.stdout
    assert failure in (tmp_path / f"{arm}.attempt1.log").read_text()
    for suffix in ("attempt1.peer.log", "peer.log"):
        assert "[KVAF_CPU] LISTEN " in (tmp_path / f"{arm}.{suffix}").read_text()
    final = (tmp_path / f"{arm}.log").read_text()
    assert (failure in final) == bool(second_rc)
    assert ("RESULT arm=ccu" in final) == (second_rc == 0)
    assert not list(tmp_path.glob("seed-*"))


@pytest.mark.parametrize("change", [
    "aiv", "other_mode", "no_peer", "dead_peer", "json", "success", "signal", "timeout", "protocol",
    "no_rollback", "duplicate", "other_op", "other_rc", "bad_die", "op_ret", "extra", "other_error", "peer_error",
    "[KVAF_CCU] READY mode=loop", "RESULT arm=ccu", "CAPTURE arm=ccu", "[KVAF_CCU] GRAPH_MIX resolver_blocks=0",
])
def test_ccu_init_retry_rejects_unsafe_or_ambiguous_failures(tmp_path, change):
    arm = "historical-aiv" if change == "aiv" else "ccu-mix4-tail"
    rc = {"success": 0, "signal": 137, "timeout": 124, "protocol": 70}.get(change, 1)
    mode = "--mix-ccu" if change == "other_mode" else "--post-ccu"
    signature = {
        "duplicate": TASK_KILL + "\n" + TASK_KILL, "other_op": TASK_KILL.replace("op=54", "op=55"),
        "other_rc": TASK_KILL.replace("128300", "128301"), "bad_die": TASK_KILL.replace("die=0", "die=2"),
        "op_ret": TASK_KILL.replace("op_ret=0", "op_ret=7"), "extra": TASK_KILL + " trailing",
        "other_error": "ValueError: unrelated failure\n" + TASK_KILL,
    }.get(change, TASK_KILL)
    log = "\n".join(["" if change == "no_rollback" else ROLLBACK, signature,
                     change if " " in change else ""])
    if change == "json":
        (tmp_path / f"{arm}.json").touch()
    if change == "peer_error":
        (tmp_path / f"{arm}.peer.log").write_text("[KVAF_CPU] cleanup failed\n")
    script = """
set -eu
source "$1"
pid=owned
if [[ $change == no_peer ]]; then pid=; fi
b16_run_seed_worker() { echo "$message" >&2; return "$expected"; }
b16_finish_owned_peer() {
    case $change in dead_peer) return 1;; peer_error) return 0;; *) exit 22;; esac
}
b16_start_owned_peer() { exit 23; }
rc=0
b16_run_ccu_worker . 0 "$arm" service 1234 ignored || rc=$?
[[ $rc == "$expected" ]]
"""
    result = subprocess.run(["bash", "-c", script, "b16", str(GUARD)], cwd=tmp_path, timeout=5,
                            env=dict(os.environ, arm=arm, change=change, expected=str(rc), mode=mode, message=log),
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "CCU_INIT_RETRY" not in result.stdout
    assert (tmp_path / f"{arm}.log").read_text() == log + "\n"
    assert not list(tmp_path.glob("*.attempt1.*"))


@pytest.mark.parametrize("scope", ["per_arm", "shared_run", "external", "targeted", "split-first", "mix-ccu", *POST_MODES])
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
scope = os.environ["TEST_SCOPE"]
choice = os.environ["TEST_SELECTION"]
if sys.argv[1] == "run":
    address = sys.argv[sys.argv.index("--peer") + 1]
    host, port = address.split(":")
    with socket.create_connection((host, int(port))) as s:
        peer_pid = int(s.makefile("rb").read())
    assert sys.argv[sys.argv.index("--physical-device")+1] == "4"
    print("ACTIVE_NPU=4 logical_device=0 free_GiB=91.01")
    output = Path(sys.argv[sys.argv.index("--out") + 1])
    if choice:
        assert "--" + scope in sys.argv
    if (choice or set(sys.argv).intersection(("--post-ccu", "--flow-ccu", "--scale-ccu"))) and output.stem == "historical-ccu" and not output.with_suffix(".attempt1.log").exists():
        print(os.environ["ROLLBACK"])
        raise RuntimeError(os.environ["TASK_KILL"].split(": ", 1)[1])
    output.write_text(json.dumps(dict(address=address, pid=peer_pid, seed="--cpu-pull-seed" in sys.argv,
                                      targeted="--targeted" in sys.argv, split="--split-first" in sys.argv,
                                      mix="--mix-ccu" in sys.argv, post="--post-ccu" in sys.argv, flow="--flow-ccu" in sys.argv,
                                      scale="--scale-ccu" in sys.argv, tuning=[arg for arg in sys.argv if arg in ("--stream-ccu", "--stripe-ccu", "--bank-ccu", "--fast-ccu")],
                                      historical="--historical" in sys.argv)))
    print("FIXTURE_DDR_READY backend=cpu_pull pages=1 source_closed=1")
    print("OPERATOR arm=aiv")
    print("RESULT arm=aiv")
    print("LIFetchV2 library=fixture")
    print("CAPTURE arm=aiv")
    if choice and output.stem == "historical-aiv" and scope != "fast-ccu":
        (output.parent / "post6-get.npz").write_text("ledger")
elif choice:
    assert sys.argv[1] == "compare-" + scope
    output = Path(sys.argv[sys.argv.index("--out") + 1])
    suite = sys.argv[1][8:].replace("-", "_")
    assert [Path(arg).stem for arg in sys.argv[2:-2]] == (output.parent / scope).read_text().splitlines()
    dest = output.parent / "confirm"
    if dest.exists():
        assert (dest / "selected").read_text().strip() == choice
        assert (dest / (choice + ".json")).exists() and (dest / "historical-aiv.json").exists()
        print("STREAM_CCU_CONFIRM arm=" + choice)
        if scope in ("stripe-ccu", "bank-ccu", "fast-ccu"):
            print("STRIPE_CCU_PHASE round=confirm arm=" + choice)
    output.write_text(json.dumps({suite: dict(tuning=dict(selected=choice))}))
""")
    script = """
set -Eeuo pipefail
source "$guard"
optimized_arms=(historical-aiv aiv)
standard_arms=(aiv ccu)
""" + suites + "\ngated_run=0\n" + source.split("\ngated_run=0\n", 1)[1].split("\nmkdir", 1)[0] + "\nstage=peer\n" + peer_and_workers
    env = dict(os.environ, guard=str(GUARD), support=str(GUARD.parent), work=str(tmp_path), src=str(tmp_path / "sdk"),
               repo=str(runner.parents[3]), run=str(run), py=sys.executable, probe=str(probe),
               snapshot="x", revision="test", card="4", cpu_pull_seed="ON" if isolated else "OFF",
               mode=f"--{scope}" if scope in FOCUSED_SUITES else ("" if scope == "shared_run" else "--optimized"),
               audit_operator="1" if scope in FOCUSED_SUITES else "0", KVAF_CPU_SERVICE_ADDR="",
               TEST_SCOPE=scope, TEST_SELECTION=TUNING_CHOICES.get(scope, ""),
               ROLLBACK=ROLLBACK, TASK_KILL=TASK_KILL)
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
        result = subprocess.run(["bash", "-c", script], env=env, timeout=30, text=True, capture_output=True)
        assert result.returncode == 0, result.stdout + result.stderr
        files = ("aiv", "ccu") if scope == "shared_run" else ("historical-aiv", "aiv")
        if scope in FOCUSED_SUITES:
            files = FOCUSED_SUITES[scope]
            assert (run / scope).is_file() and not (run / "optimized").exists()
        records = [json.loads((run / f"{name}.json").read_text()) for name in files]
        runs = len(files) + (2 if scope in TUNING_CHOICES else 0)
        if scope in TUNING_CHOICES:
            choice = TUNING_CHOICES[scope]
            assert (run / scope).read_text().splitlines() == list(files)
            assert f"STREAM_CCU_CONFIRM arm={choice}" in result.stdout
            if scope in ("stripe-ccu", "bank-ccu", "fast-ccu"):
                assert f"STRIPE_CCU_PHASE round=confirm arm={choice}" in result.stdout
            if scope == "fast-ccu":
                assert not (run / "confirm/post6-get.npz").exists()
                assert files == ("historical-aiv", "ccu-post7-bank896-c16-a15", "ccu-post7-fast896-c16-a15", "ccu-post7-fast128-c16-a15")
            else:
                assert (run / "confirm/post6-get.npz").read_text() == "ledger"
            assert [line.split()[1] for line in result.stdout.splitlines() if line.startswith("RUN arm=")] == [
                f"arm={arm}" for arm in (*files, choice, "historical-aiv")]
        assert result.stdout.count("ACTIVE_NPU=4 logical_device=0 free_GiB=91.01") == runs
        assert result.stdout.count("CCU_INIT_RETRY arm=historical-ccu ") == int(scope in POST_MODES and scope != "fast-ccu")
        assert result.stdout.count("HOST_MEMORY scope=cgroup ") == (runs if scope in POST_MODES else 0)
        first = records[0]
        assert len({r["address"] for r in records}) == 1
        pids = {r["pid"] for r in records}
        assert len(pids) == (len(files) if isolated else 1)
        assert all(r["seed"] == isolated and r["targeted"] == (scope == "targeted")
                   and r["split"] == (scope == "split-first") and r["mix"] == (scope == "mix-ccu")
                   and r["post"] == (scope == "post-ccu") and r["flow"] == (scope == "flow-ccu")
                   and r["scale"] == (scope == "scale-ccu") and r["tuning"] == ([f"--{scope}"] if scope in TUNING_CHOICES else [])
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
