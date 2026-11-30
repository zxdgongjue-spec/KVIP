# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import subprocess
import sys

import pytest

from fixed_q4_packed_report import REFERENCE
from test_b20_q4_matrix_report import meta, packed


SUPPORT = Path(__file__).resolve().parent / "support"
PUBLISHED = SUPPORT / "b24_npu3_ten_call_reference.json"


def placement(out):
    return subprocess.run(
        [sys.executable, "-B", str(SUPPORT / "large_q4_combined_report.py"),
         "placement", str(out), str(PUBLISHED), "7", "32", "1"],
        check=True, stdout=subprocess.PIPE, text=True,
    ).stdout


@pytest.mark.parametrize("source", ["empty", "same-card", "other-card", "other-machine"])
def test_first_placement_can_run_without_matrix_preflight(tmp_path, source):
    out = meta(tmp_path / "large-q4-first-wave-visibility-B20-NPU7-test", "diagnostic", card=7)
    (out / "site.txt").write_text("B20")
    index = out / "b20_npu7_reference_roots.json"
    expected = ""
    if source != "empty":
        ref = meta(tmp_path / "fixed-q4-packed.ref", REFERENCE,
                   card=0 if source == "other-card" else 7,
                   machine="other" if source == "other-machine" else "B20")
        cells = json.loads(PUBLISHED.read_text())["cells"]
        sha = next(c["sequence_sha256"] for c in cells if (c["group"], c["batch"]) == (7, 32))
        cell = packed(ref, 7, 32, 1, "serial", 125., sha=sha)
        if source == "same-card":
            expected = str(cell.with_name("thp.json")) + "\n"
    assert not index.exists()
    assert placement(out) == expected
    assert json.loads(index.read_text()) == ([ref.name] if source == "same-card" else [])
    before = index.stat().st_mtime_ns
    assert placement(out) == expected
    assert index.stat().st_mtime_ns == before
