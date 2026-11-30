# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual Bash scheduling loop with deterministic time and no device."""
import os
from pathlib import Path
import subprocess
import sys


SUPPORT = Path(__file__).resolve().parent / "support"


def test_deadline_preserves_arm_receipts_and_reports_completed_cells(tmp_path):
    python_wrapper = tmp_path / "python"
    python_wrapper.write_text('''#!/bin/bash
set -eu
case "$2" in
    */large_batch_placement.py) if [[ $3 == get ]]; then echo '2 udma'; fi ;;
    */window_tail_factorial_report.py) echo "$4 $5" >> "$ROOT/reports";;
    *) exec "$REAL_PYTHON" "$@" ;;
esac
''')
    python_wrapper.chmod(0o755)
    driver = tmp_path / "driver.sh"
    driver.write_text('''#!/bin/bash
set -euo pipefail
exec 3>>"$ROOT/outer.log"
source "$SUPPORT/large_matrix_tail_pair.sh"
PYTHON="$ROOT/python"; workers="$SUPPORT"
matrix_archive=''; peer_physical_npu=3; out="$ROOT/archive"
groups=(7 2); batches=(28)
date() { cat "$ROOT/time"; }
matrix_prepare_group() { echo "prepare-$1" >> "$ROOT/steps"; trace=g; prepared_bank=bank; }
matrix_local_placement() { echo "basis-$1" >> "$ROOT/steps"; }
set_cpu_placement() { echo place >> "$ROOT/steps"; }
run_arm() {
    local target="$5/fused"
    mkdir -p "$target"
    printf 'receipt-%s-%s-%s' "$1" "${5##*/}" "$PEER_MATRIX_PHASE_ARM" > "$target/packed_result.json"
    printf '{}' > "$target/thp.json"
    echo "$1 ${5##*/} $PEER_MATRIX_PHASE_ARM" >> "$ROOT/runs"
    if (( $(wc -l < "$ROOT/runs") == stop_after )); then echo 100 > "$ROOT/time"; fi
}
run_large_matrix_natural_pair
''')

    def run(now, stop_after):
        marker = tmp_path / f"pause-{now}-{stop_after}"
        (tmp_path / "time").write_text(str(now))
        env = {**os.environ, "ROOT": str(tmp_path), "SUPPORT": str(SUPPORT), "REAL_PYTHON": sys.executable,
               "PEER_MATRIX_STUDY": "cq-credit-flow", "PEER_CREDIT_ARMS": "off two", "PEER_FLOW_CLOCKS": "0",
               "PEER_SHARD_END_EPOCH": "100", "PEER_SHARD_PAUSE_FILE": str(marker), "stop_after": str(stop_after)}
        subprocess.run(["bash", str(driver)], env=env, check=True)
        return marker

    first = run(100, 0)
    assert first.read_text().strip() == "PAUSE group=7 batch=28 block=1 arm=off"
    assert not (tmp_path/"steps").exists()
    second = run(99, 2)
    assert second.read_text().strip() == "PAUSE group=7 batch=28 block=2 arm=two"
    runs = tmp_path/"runs"
    assert runs.read_text().splitlines() == ["7 block1 off", "7 block1 two"]
    old = tmp_path/"archive/off/g7/bs28/block1/fused/packed_result.json"
    receipt_time = old.stat().st_mtime_ns
    third = run(99, 4)
    assert third.read_text().strip() == "PAUSE group=2 batch=28 block=1 arm=off"
    assert old.stat().st_mtime_ns == receipt_time
    assert (tmp_path/"reports").read_text().splitlines() == ["7 28"]
    assert "CELL_COMPLETE G7 BS28" in (tmp_path/"outer.log").read_text()
    assert not any("prepare-2" in s for s in (tmp_path/"steps").read_text().splitlines())
    complete = run(99, 999)
    assert not complete.exists() and len(runs.read_text().splitlines()) == 8
    assert runs.read_text().splitlines()[-4:] == ["2 block1 off", "2 block1 two", "2 block2 two", "2 block2 off"]
    # All graphs now exist. A subsequent invocation can report every cell with
    # an expired budget without touching placement or starting a worker.
    before = (tmp_path/"steps").read_bytes()
    assert not run(101, 1000).exists()
    assert (tmp_path/"steps").read_bytes() == before and len(runs.read_text().splitlines()) == 8
    assert (tmp_path/"reports").read_text().splitlines()[-2:] == ["7 28", "2 28"]
