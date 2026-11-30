# SPDX-License-Identifier: Apache-2.0
"""Run the real candidate-only shell loop and resume protocol without an NPU."""
import os
from pathlib import Path
import socket
import subprocess

import pytest


ENTRY = Path(__file__).resolve().parent
GROUPS = (7, 2, 10, 4, 17)
BATCHES = (32, 28, 24, 20)
BLOCKS = [(g, b, k) for g in GROUPS for b in BATCHES for k in (1, 2)]
LOOP = r"""
set -euo pipefail
work=$1 out="$1/out" matrix_archive="$1/archive" helpers="$1/helpers" workers="$1/support"
matrix_tool="$workers/large_q4_combined_report.py" PYTHON=dispatch
groups=(7 2 10 4 17)
batches=(32 28 24 20)
exec 3>>"$work/progress"
# Use inexpensive shell stand-ins for placement, device and reporting workers.
dispatch() {
    [[ $1 == -B ]]
    local tool=$2
    shift 2
    case "${tool##*/}:$1" in
        large_batch_placement.py:get)
            [[ -s $2 ]]
            printf '%s\n' '3 udmac0d1e2'
            ;;
        large_batch_placement.py:compare)
            cmp "$2" "$3"
            ;;
        large_q4_combined_report.py:check-block)
            [[ $2 == "$out" && $3 == "$matrix_archive" ]]
            local cell="$2/g$4/bs$5/block$6/fused"
            [[ -e $cell/placement_verified && $(<"$cell/packed_result.json") == "$4 $5 $6" ]]
            printf '%s %s %s\n' "$4" "$5" "$6" >>"$work/checked"
            ;;
        large_q4_combined_report.py:cell)
            [[ $2 == "$out" && $3 == "$matrix_archive" ]]
            printf '%s %s\n' "$4" "$5" >>"$work/reported"
            ;;
        large_q4_combined_report.py:summary)
            [[ $2 == "$out" && $3 == "$matrix_archive" ]]
            echo complete >>"$work/summary"
            ;;
        *) echo "unexpected worker or action $tool $*" >&2; exit 99 ;;
    esac
}
set_cpu_placement() {
    [[ "$*" == "3 udmac0d1e2 archived" ]]
}
run_arm() {
    local group=$1 batch=$2 trace=$3 arm=$4 pair=$5 block=${5##*block}
    [[ $arm == fused && $trace == "trace-$group" && $pair == "$out/g$group/bs$batch/block$block" ]]
    [[ $prepared_bank == "$matrix_archive/g$group/donors" ]]
    mkdir "$pair/fused"
    echo "$group $batch $block" >>"$work/starts"
    printf '%s\n' "$group $batch $block" >"$pair/fused/packed_result.json"
    if [[ "$group-$batch-$block" == "${FAIL_AT:-}" ]]; then return 17; fi
    printf '%s\n' "$group $batch $block NPU3" >"$pair/fused/thp.json"
}
source "$2"
run_large_q4_matrix
"""


def prepare(root):
    helpers = root / "helpers"
    helpers.mkdir()
    (helpers / "peer_g2_input.sh").write_text("printf 'trace-%s\\n' \"$2\"\n")
    for group in GROUPS:
        bank = root / "archive" / f"g{group}" / "donors"
        bank.mkdir(parents=True)
        (bank / "source.json").write_text("{}")
    for group, batch, block in BLOCKS:
        src = root / "archive" / f"g{group}" / f"bs{batch}" / f"block{block}" / "fused"
        src.mkdir(parents=True)
        (src / "thp.json").write_text(f"{group} {batch} {block} NPU3\n")


def run_loop(root, fail_at=""):
    return subprocess.run(
        ["bash", "-c", LOOP, "matrix-test", str(root), str(ENTRY / "support/large_q4_matrix_loop.sh")],
        env={**os.environ, "FAIL_AT": fail_at}, text=True, capture_output=True,
    )


def records(root, name):
    return [tuple(map(int, row.split())) for row in (root / name).read_text().splitlines()]


def test_matrix_runs_only_fused_and_resumes_interrupted_block(tmp_path):
    prepare(tmp_path)
    failed = (10, 32, 2)
    prefix = BLOCKS[:BLOCKS.index(failed) + 1]
    first = run_loop(tmp_path, "-".join(map(str, failed)))
    assert first.returncode == 17, first.stderr
    assert records(tmp_path, "starts") == prefix
    assert records(tmp_path, "checked") == prefix[:-1]
    assert not (tmp_path / "summary").exists()

    resumed = run_loop(tmp_path)
    assert resumed.returncode == 0, resumed.stderr
    assert records(tmp_path, "starts") == prefix + BLOCKS[len(prefix) - 1:]
    assert records(tmp_path, "checked") == prefix[:-1] + BLOCKS
    assert records(tmp_path, "reported")[-20:] == [(g, b) for g in GROUPS for b in BATCHES]
    incomplete, = (tmp_path / "out/g10/bs32/block2").glob("incomplete.*/fused")
    assert (incomplete / "packed_result.json").is_file()
    assert not (incomplete / "placement_verified").exists()
    assert (tmp_path / "summary").read_text().splitlines() == ["complete"]

    complete = run_loop(tmp_path)
    assert complete.returncode == 0, complete.stderr
    assert records(tmp_path, "starts") == prefix + BLOCKS[len(prefix) - 1:]
    assert records(tmp_path, "checked")[-40:] == BLOCKS


@pytest.mark.parametrize(("host", "physical"), [("other-node.invalid", "3"), (socket.gethostname(), "0")])
def test_launcher_rejects_foreign_archive_before_creating_worktree(tmp_path, host, physical):
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=matrix", "-c", "user.email=matrix@example.invalid",
                    "commit", "-q", "--allow-empty", "-m", "fixture"], check=True)
    rev = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    archive = tmp_path / "peer-baseline/fixed-q4-packed.IWXS7N"
    archive.mkdir(parents=True)
    (archive / "packed_summary.json").write_text("{}")
    (archive / "host.txt").write_text(host)
    (archive / "physical_npu.txt").write_text(physical)
    result = subprocess.run(["bash", str(ENTRY / "large_q4_matrix.sh"), str(repo), rev, "b24"],
                            env={**os.environ, "PEER_G2_WORK": str(tmp_path)}, text=True, capture_output=True)
    assert result.returncode == 1
    assert "Missing B24 NPU3 two-block archive" in result.stderr
    assert not (tmp_path / "fused-scan-sources").exists()
