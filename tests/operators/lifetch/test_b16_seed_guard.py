# SPDX-License-Identifier: Apache-2.0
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
