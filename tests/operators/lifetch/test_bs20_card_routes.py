# SPDX-License-Identifier: Apache-2.0
import json
import os
from pathlib import Path
import subprocess

import pytest

from bs20_card_archives import GROUPS, paired_roots

ENTRY = Path(__file__).with_name("bs20_pair_and_cq.sh")


@pytest.mark.parametrize(("site", "args", "expected_card"), [
    ("B20", [], 7), ("B24", [], 0), ("B20", ["0"], 0),
])
def test_public_combined_card_selection(tmp_path, site, args, expected_card):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    entry = repo / "tests/operators/lifetch/bs20_tail_pair.sh"
    entry.parent.mkdir(parents=True)
    entry.write_text("""set -eu
test "$2" = combined
printf 'checked\\n' > "$PEER_G2_WORK/$1-NPU$BS20_TAIL_TARGET_CARD-BS20-tail-combined-$(git -C "$(dirname "$0")" rev-parse --short=8 HEAD).json"
""")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                    "commit", "-qm", "fixture"], check=True)
    rev = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    result = subprocess.run(["bash", str(ENTRY), str(repo), rev, site, "combined", *args], check=True,
                            env=dict(os.environ, PEER_G2_WORK=str(tmp_path / "work")), capture_output=True, text=True)
    assert f"COMBINED_COMPLETE site={site} physical_NPU={expected_card} groups=5" in result.stdout
    assert (tmp_path / "work" / f"{site}-NPU{expected_card}-BS20-tail-combined-{rev[:8]}.json").is_file()


def test_five_trace_archives_require_local_card_and_host(tmp_path):
    data = dict(physical_npu=0, phase_base=0, donor_phase=2, guarded=[], natural=[])
    meta = dict(physical_npu="0", host="local", machine_id="m", native="native", bs20_score_donor_phase="2",
                candidate_blocks="1", selection_oracle="captured_logical_scores",
                kvaf="813f1750a50b7e6c92d5f5397f2fbc05befef6da", kvaf_tree="1de18e8315137d7a0227c3ae4c82afd45b5fe743")
    for scope in ("guarded", "natural"):
        for arm in ("fixed", "rolling"):
            root = tmp_path / (scope + arm)
            root.mkdir()
            for k,v in {**meta, "bs20_roster_arm":arm}.items():
                (root / (k + ".txt")).write_text(v)
            for group in GROUPS:
                data[scope].append(dict(group=group, arm=arm, root=str(root)))
                directory = root / f"g{group}/bs20/block1/fused"
                directory.mkdir(parents=True)
                for name in ("placement_verified", "packed_result.json", "thp.json", "bs20-journal.npz"):
                    (directory / name).touch()
    path = tmp_path / "bs20-score-helpers.test/comparison.json"
    path.parent.mkdir()
    path.write_text(json.dumps(data))
    def find(card=0, machine="m"):
        return paired_roots(tmp_path, card, "native", "local", machine, "")
    assert find() == [tmp_path/s for s in ("guardedfixed", "guardedrolling", "naturalfixed")]
    assert not find(7)
    assert not find(machine="another-host")
    (tmp_path/"naturalfixed/physical_npu.txt").write_text("7")
    assert not find()
