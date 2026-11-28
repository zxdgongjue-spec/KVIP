# SPDX-License-Identifier: Apache-2.0
"""Reuse the completed natural BS20 runs as inputs to a guarded-only replay."""
import json
import os
from pathlib import Path
import subprocess

from .bs20_roster import ROLLING_SYMBOL, SCORE_ARMS, SCORE_GROUPS
from .large_batch_placement import field, same_card


ORIGINAL_SCORER = "3185d46195e047a0f7ed0b1cfeb80c037df2be76"
NATIVE_PATHS = (
    "csrc", "python", "scripts", "patches",
    "tests/operators/lifetch/support/large_two_cold_native",
    "tests/operators/lifetch/support/four_rank_guarded_jobs.inc",
)


def _local_identity(root, card):
    if field(root, "physical_npu") != str(card) or field(root, "host") != os.uname().nodename:
        return False
    machine, boot = Path("/etc/machine-id"), Path("/proc/sys/kernel/random/boot_id")
    stored_machine = field(root, "machine_id")
    if stored_machine and machine.is_file():
        return stored_machine == machine.read_text().strip()
    return boot.is_file() and field(root, "boot_id") == boot.read_text().strip()


def recover_natural(path, card, phase, repo, load_arm, donor_phase=0):
    """Return the verified natural comparison and its fixed-owner journal root."""
    from .bs20_roster_replay import reference, sha
    from .large_batch_input import donor_rows

    data = json.loads(Path(path).read_text())
    expected_donors = donor_rows(20, donor_phase=donor_phase)
    if (data.get("physical_npu") != int(card) or data.get("phase_base") != phase
            or data.get("groups") != list(SCORE_GROUPS) or data.get("measured_arms") != list(SCORE_ARMS)
            or data.get("post_owners") != "fixed"):
        raise ValueError("Expected the natural five-trace BS20 scoring comparison on this card and phase")
    if data.get("donor_phase", 0) != donor_phase:
        raise ValueError("Natural BS20 comparison was measured with a different donor phase")
    rows = data.get("natural", [])
    expected = {(g, arm) for g in SCORE_GROUPS for arm in SCORE_ARMS}
    cells = {(row["group"], row["arm"]): row for row in rows}
    if len(rows) != len(expected) or cells.keys() != expected or any(row["mode"] != "natural" for row in rows):
        raise ValueError("Incomplete or duplicate natural BS20 cells")

    roots = {}
    for arm in SCORE_ARMS:
        candidates = {Path(cells[g, arm]["root"]).resolve() for g in SCORE_GROUPS}
        if len(candidates) != 1:
            raise ValueError(f"Natural {arm} uses multiple result roots")
        root = candidates.pop()
        if (not (root / "packed_summary.json").is_file() or field(root, "bs20_roster_arm") != arm
                or field(root, "selection_oracle") != "captured_logical_scores"
                or field(root, "candidate_blocks") != "1" or not _local_identity(root, card)):
            raise ValueError(f"Natural {arm} result is incomplete or belongs to a different host or card: {root}")
        phase_file = root / "bs20_score_donor_phase.txt"
        archive_phase = phase_file.read_text().strip() if phase_file.is_file() else "0"
        if archive_phase != str(donor_phase):
            raise ValueError(f"Natural {arm} archive has a different BS20 donor phase: {root}")
        roots[arm] = root

    fixed_root, rolling_root = (roots[arm] for arm in SCORE_ARMS)
    if (fixed_root == rolling_root or not same_card(fixed_root, rolling_root)
            or any(not field(fixed_root, key) or field(fixed_root, key) != field(rolling_root, key)
                   for key in ("native", "kvaf", "kvaf_tree"))):
        raise ValueError("Natural fixed and rolling archives have different source, card or SDK metadata")
    archived = field(fixed_root, "native")
    git = ["git", "-C", str(repo)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if archived not in (ORIGINAL_SCORER, head):
        raise ValueError(f"Unexpected natural BS20 native revision: {archived}")
    if subprocess.run([*git, "diff", "--quiet", archived, "--", *NATIVE_PATHS]).returncode:
        raise ValueError(f"Cannot verify the device sources against natural BS20 revision {archived}")

    for g in SCORE_GROUPS:
        fixed, fixed_placement = load_arm(fixed_root, g, "fixed", phase, False)
        rolling, rolling_placement = load_arm(rolling_root, g, "rolling", phase, False)
        if (fixed["identity"] != rolling["identity"] or fixed_placement != rolling_placement
                or fixed["identity"]["native"] != archived or fixed["identity"]["host"] != os.uname().nodename
                or fixed["identity"]["physical_npu"] != int(card)
                or fixed["identity"]["donor_rows"] != expected_donors):
            raise ValueError(f"Natural BS20 G{g} inputs or actual placement differ")
        for arm, record, symbol in (("fixed", fixed, "v9_li_large_four_ranks"), ("rolling", rolling, ROLLING_SYMBOL)):
            row = cells[g, arm]
            if (record["measured_cold_symbol"] != symbol or record["diagnostic_cold_symbol"] != symbol + "_trace"
                    or record["graph_mean_us"] != row["graph_mean_us"]
                    or record["mean_us"]["LI23"] != row["li23_mean_us"]):
                raise ValueError(f"Natural BS20 G{g} {arm} report does not match its underlying cell")
        reference(str(fixed_root), g)
        journal = rolling_root / f"g{g}/bs20/block1/fused/bs20-journal.npz"
        if rolling["bs20_journal_sha256"] != sha(journal):
            raise ValueError(f"Natural BS20 G{g} rolling journal digest differs")
    return {key: value for key, value in data.items() if not key.startswith("guarded")}, fixed_root
