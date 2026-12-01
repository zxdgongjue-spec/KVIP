# SPDX-License-Identifier: Apache-2.0
"""Run the real candidate-only shell loop and resume protocol without an NPU."""
import os
from pathlib import Path
import socket
import subprocess
import sys

import pytest


ENTRY = Path(__file__).resolve().parent
GROUPS = (7, 2, 10, 4, 17)
BATCHES = (32, 28, 24, 20)
BLOCKS = [(g, b, k) for g in GROUPS for b in BATCHES for k in (1, 2)]
LOOP = r"""
set -euo pipefail
work=$1 out="$1/out" matrix_archive="$1/archive" helpers="$1/helpers" workers="$1/support"
matrix_site=${MATRIX_SITE:-B24} peer_physical_npu=3 area="$1"
if [[ $matrix_site == B20 ]]; then matrix_archive="$1/reference.json"; peer_physical_npu=${MATRIX_CARD:-7}; fi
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
        large_q4_combined_report.py:placement)
            [[ $2 == "$out" && $3 == "$matrix_archive" ]]
            if [[ $4 == 2 ]]; then printf '%s\n' "$work/g2-local-thp.json"; fi
            ;;
        large_batch_input.py:trace-*)
            mkdir "$3"
            echo '{}' >"$3/source.json"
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
    [[ "$*" == "3 udmac0d1e2 archived" || "$matrix_site $*" == "B20 auto auto" ]]
    echo "$*" >>"$work/placement_log"
}
run_arm() {
    local group=$1 batch=$2 trace=$3 arm=$4 pair=$5 block=${5##*block}
    [[ $arm == fused && $trace == "trace-$group" && $pair == "$out/g$group/bs$batch/block$block" ]]
    if [[ $matrix_site == B24 ]]; then
        [[ $prepared_bank == "$matrix_archive/g$group/donors" ]]
    else
        [[ $prepared_bank == "$out/g$group/donors" && -s $prepared_bank/source.json ]]
    fi
    mkdir "$pair/fused"
    echo "$group $batch $block" >>"$work/starts"
    printf '%s\n' "$group $batch $block" >"$pair/fused/packed_result.json"
    if [[ "$group-$batch-$block" == "${FAIL_AT:-}" ]]; then return 17; fi
    if [[ $matrix_site == B24 ]]; then
        printf '%s\n' "$group $batch $block NPU3" >"$pair/fused/thp.json"
    else
        printf '%s\n' "NPU$peer_physical_npu" >"$pair/fused/thp.json"
    fi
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


def run_loop(root, fail_at="", site="B24", card=7):
    return subprocess.run(
        ["bash", "-c", LOOP, "matrix-test", str(root), str(ENTRY / "support/large_q4_matrix_loop.sh")],
        env={**os.environ, "FAIL_AT": fail_at, "MATRIX_SITE": site, "MATRIX_CARD": str(card)}, text=True, capture_output=True,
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


@pytest.mark.parametrize("card", (0, 7))
def test_b20_matrix_only_uses_same_card_receipts_and_published_reference(tmp_path, card):
    (tmp_path / "helpers").mkdir()
    (tmp_path / "helpers/peer_g2_input.sh").write_text("printf 'trace-%s\\n' \"$2\"\n")
    (tmp_path / "reference.json").write_text("{}")
    (tmp_path / "g2-local-thp.json").write_text(f"NPU{card}\n")
    prior = tmp_path / ("bs20-tail-packed-combined-B20-NPU0-41d8af3ab1137ba0cfec121ea2ce1934f914cacc-live" if card == 0
                        else "bs20-tail-packed-combined-B20-db13b33ab494fb57c5f6d63c645b9a6fcb3b0c70")
    cell = prior / "g7/natural/rolling"
    cell.mkdir(parents=True)
    (cell / "thp.json").write_text(f"NPU{card}\n")
    out = tmp_path / "out"
    out.mkdir()
    for root in (out, prior):
        (root / "host.txt").write_text("B20")
        (root / "machine_id.txt").write_text("B20-machine")
        (root / "physical_npu.txt").write_text(str(card))
    result = run_loop(tmp_path, site="B20", card=card)
    assert result.returncode == 0, result.stderr
    assert records(tmp_path, "starts") == BLOCKS
    # G7 uses the prior same-card capture; G2 uses the portable reporter's local match;
    # the other three use auto for block 1 and that measured placement for block 2.
    placement = (tmp_path / "placement_log").read_text().splitlines()
    assert placement == ["3 udmac0d1e2 archived"] * 16 + ["auto auto", "3 udmac0d1e2 archived"] * 12
    assert not (tmp_path / "archive").exists()
    assert run_loop(tmp_path, site="B20", card=card).returncode == 0
    assert records(tmp_path, "starts") == BLOCKS


@pytest.mark.parametrize(("mode", "card", "explicit"), [
    ("b12", 4, False), *(("b12", card, "cq-credit-flow") for card in (0, 7)),
    ("b16", 0, False), *(("b16", card, "window-w2-natural") for card in range(8)),
    ("auto", 0, "dedicated-post"), ("auto", 0, "dedicated-post-natural"), ("b20", 7, "dedicated-post-row-cq"), ("auto", 3, "dedicated-post-progress"), ("auto", 3, "dedicated-post-credit"), ("auto", 3, "dedicated-post-pipeline"), ("b20", 0, "dedicated-post"),
    ("b20-npu0", 0, False), ("b20", 7, False), ("b20", 6, "tail-pair"), ("b24", 1, "tail-pair"),
    *((site, card, True) for site in ("b20", "b24") for card in range(8)),
])
def test_entry_pins_the_requested_card_without_a_b24_archive(tmp_path, mode, card, explicit):
    repo = tmp_path / "repo"
    base = repo / "tests/operators/lifetch"
    (base / "support").mkdir(parents=True)
    (base / "support/b24_npu3_ten_call_reference.json").write_text("{}")
    (base / "support/large_batch_placement.py").write_text("""import os, sys
from pathlib import Path
assert sys.argv[1] == 'dedicated-site' and Path(sys.argv[2]).name == 'peer-baseline'
assert sys.argv[3] in ('AUTO', 'B20') and sys.argv[4] == os.environ["EXPECTED_CARD"]
print('B16')
""")
    (base / "support/b12_matrix_inputs.py").write_text("""import sys
from pathlib import Path
cache = Path(sys.argv[3])
assert cache == Path(sys.argv[2]) / 'b12-matrix-inputs'
cache.mkdir()
(cache/'checked').touch()
""")
    (base / "large_batch_npu4.sh").write_text("""set -euo pipefail
[[ $1 == --combined-matrix && -s $2 && ${2##*/} == b24_npu3_ten_call_reference.json ]]
if [[ $PEER_MATRIX_SITE == B12 ]]; then test -f "$PEER_B12_INPUTS/checked"; fi
[[ $PEER_PHYSICAL_NPU == "$EXPECTED_CARD" && $ASCEND_RT_VISIBLE_DEVICES == "$EXPECTED_CARD" && $PEER_LOCAL_ONLY == 1 ]]
[[ -z ${BS20_SCORE_DONOR_PHASE:-} && $FIXED_Q4_GROUPS == '7 2 10 4 17' && $FIXED_Q4_BATCHES == '32 28 24 20' ]]
[[ -z ${PEER_MATRIX_TAIL:-} && ${PEER_MATRIX_STUDY:-} == "$EXPECTED_STUDY" ]]
echo "$PEER_MATRIX_SITE-NPU$PEER_PHYSICAL_NPU-ready"
""")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "tests"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=matrix", "-c", "user.email=matrix@example.invalid",
                    "commit", "-qm", "matrix fixture"], check=True)
    rev = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    # macOS has no flock. This test owns an isolated checkout and runs serially.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    flock = bin_dir / "flock"
    flock.write_text("#!/bin/sh\nexit 0\n")
    flock.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "PEER_G2_WORK": str(tmp_path),
           "PEER_PHYSICAL_NPU": "3", "ASCEND_RT_VISIBLE_DEVICES": "3", "BS20_SCORE_DONOR_PHASE": "2", "EXPECTED_CARD": str(card)}
    args = [mode, str(card)] if explicit else [mode]
    env.update(PEER_REPLAY_PYTHON=sys.executable, PEER_MATRIX_TAIL="dynamic", PEER_MATRIX_STUDY="inherited", EXPECTED_STUDY="")
    if isinstance(explicit, str):
        args.append(explicit)
        env["EXPECTED_STUDY"] = explicit
    result = subprocess.run(["bash", str(ENTRY / "large_q4_matrix.sh"), str(repo), rev, *args],
                            env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    expected_site = "B16" if explicit in ("dedicated-post", "dedicated-post-natural", "dedicated-post-row-cq", "dedicated-post-progress", "dedicated-post-credit", "dedicated-post-pipeline") else mode[:3].upper()
    assert result.stdout.strip() == f"{expected_site}-NPU{card}-ready"


def test_dedicated_site_reads_only_placed_controls_on_this_boot_and_card(tmp_path):
    from support.large_batch_placement import dedicated_site

    def archive(site, boot, card, name, checked=True):
        root = tmp_path / f'large-q4-{name}'
        cell = root / 'off/g7/bs32/block2/fused'
        cell.mkdir(parents=True)
        for key, value in dict(host='localhost', site=site, boot_id=boot, physical_npu=card).items():
            (root / f'{key}.txt').write_text(value)
        (cell / 'packed_result.json').write_text('{}')
        if checked:
            (cell / 'placement_verified').touch()

    archive('B20', 'other-boot', '0', 'foreign')
    archive('B20', 'this-boot', '7', 'other-card')
    archive('B20', 'this-boot', '0', 'incomplete', checked=False)
    archive('B20', 'this-boot', '0', 'dedicated-post-failed')
    args = ('0', 'this-boot', 'localhost')
    with pytest.raises(ValueError, match='verified archive labels: none'):
        dedicated_site(tmp_path, 'AUTO', *args)
    assert dedicated_site(tmp_path, 'B16', *args) == 'B16'
    archive('B16', 'this-boot', '0', 'already-checked')
    for label in ('AUTO', 'B20', 'B16'):
        assert dedicated_site(tmp_path, label, *args) == 'B16'
    archive('B24', 'this-boot', '0', 'conflicting-tag')
    with pytest.raises(ValueError, match='B16,B24'):
        dedicated_site(tmp_path, 'AUTO', *args)
    assert dedicated_site(tmp_path, 'B16', *args) == 'B16'
