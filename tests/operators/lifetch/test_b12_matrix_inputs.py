# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import subprocess

import pytest

from test_large_batch_pair import fixture
import b12_matrix_inputs as pre
from large_batch_input import FrozenRound, expand, input_digest, save_source
from workloads import ReplayPagePlan


def test_archived_donors_verified_cached_and_edited_files_rejected(tmp_path):
    work, cache = tmp_path/"work", tmp_path/"cache"
    bank = work/"peer-baseline/test/g7/donors"
    bank.parent.mkdir(parents=True)
    cache.mkdir()
    source = fixture()
    trace = tmp_path/"capture"
    save_source(bank, trace, 7, 1, source, [])
    expanded, donors = expand(source, 20)
    expected = input_digest(expanded, ReplayPagePlan(FrozenRound(expanded, [])), donors)
    def absent(g):
        return ()
    assert pre.prepare_group(work, cache, 7, expected, absent) == (trace, bank, False)
    assert pre.prepare_group(work, cache, 7, expected, absent) == (trace, bank, True)
    array = next(bank.glob("*.npy"))
    with array.open("r+b") as stream:
        stream.seek(-1,2)
        value = stream.read(1)
        stream.seek(-1,2)
        stream.write(bytes([value[0]^1]))
    with pytest.raises(ValueError, match="digest"):
        pre.prepare_group(work, cache, 7, expected, absent)


def test_imported_g_directory_is_considered_before_local_scan(tmp_path, monkeypatch):
    root = tmp_path/"b12-replay-inputs/g10"
    root.mkdir(parents=True)
    (root/"manifest.json").write_text("{}")
    assert root in set(pre.local_sources(tmp_path, 10))
    assert root not in set(pre.local_sources(tmp_path, 4))
    package = tmp_path/"five.tar"
    monkeypatch.setenv("PEER_B12_INPUT_PACKAGE", str(package))
    assert pre.local_packages(tmp_path) == [package]


def test_missing_all_reports_each_trace_without_npu(tmp_path, monkeypatch):
    def absent(work, cache, group, digest, legacy):
        raise ValueError("no local input")
    monkeypatch.setattr(pre, "prepare_group", absent)
    monkeypatch.delenv("PEER_B12_INPUT_PACKAGE", raising=False)
    with pytest.raises(SystemExit, match="B12_INPUTS_MISSING=G10,G4,G17,G7,G2"):
        pre.prepare(tmp_path, tmp_path, tmp_path/"cache")
    assert not (tmp_path/"peer-baseline").exists()


def test_b12_matrix_consumes_prechecked_inputs_directly(tmp_path):
    bank = tmp_path/"bank"
    bank.mkdir()
    (bank/"source.json").write_text("{}")
    (tmp_path/"g2.paths").write_text(f"{tmp_path}/original\n{bank}\n")
    loop = Path(pre.__file__).with_name("large_q4_matrix_loop.sh")
    env = dict(os.environ, PEER_B12_INPUTS=str(tmp_path), matrix_site="B12", out=str(tmp_path))
    script = 'source "$1"; matrix_prepare_group 2; printf "%s\\n" "$trace" "$prepared_bank"'
    r = subprocess.run(["bash", "-eu", "-c", script, "bash", loop], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == [str(tmp_path/"original"),str(bank)]


def test_one_local_scan_accepts_all_eight_ranks_and_merged(tmp_path):
    from json import dumps
    work = tmp_path/"work"
    for dp in range(8):
        p = tmp_path/f"source/dp{dp}"
        group = p/"round0051/group010"
        group.mkdir(parents=True)
        for path in (p/"series.json", group/"scores.npz", group/"manifest.json"):
            path.write_text("{}")
    merged = tmp_path/"archive/g7-input"
    merged.mkdir(parents=True)
    (merged/"manifest.json").write_text(dumps(dict(metadata=dict(group=7, merged_from=["input"]))))
    found = pre.discover(work)
    assert found[10] == [("raw",tmp_path/"source")] and found[7] == [("prepared",merged)]
    (tmp_path/"source/dp5/round0051/group010/scores.npz").unlink()
    assert pre.discover(work)[10] == []


def test_empty_b12_never_fetches_or_touches_device(tmp_path, monkeypatch):
    for var in ("PEER_B12_INPUT_PACKAGE","PEER_SUITE_ROOT"):
        monkeypatch.delenv(var, raising=False)
    work = tmp_path/"work"
    with pytest.raises(SystemExit, match="B12_INPUTS_MISSING=G10,G4,G17,G7,G2"):
        pre.prepare(tmp_path/"absent-repo", work, work/"b12-matrix-inputs")
