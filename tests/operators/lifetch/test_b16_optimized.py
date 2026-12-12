# SPDX-License-Identifier: Apache-2.0
"""Check the producer ABI, independent byte oracle and archived CLI on CPU."""
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from b16_ccu_probe import OPTIMIZED_ARMS, OPTIMIZED_GROUPS, PERSISTENT_ARMS, Probe
from test_b16_ccu_probe import audit_records
from test_b16_persistent_report import COUNTS, _records
from v2_bench import check_prepared_row, round_export_table


@pytest.mark.parametrize("arm", OPTIMIZED_GROUPS)
def test_one_mix_binds_five_rounds_to_the_expected_get_lists(arm):
    probe = Probe(arm)
    assert probe.producer_aics == 31 and probe.persistent
    assert probe.resolver_lookahead == arm.startswith(("ccu-lookahead", "ccu-prepared"))
    assert probe.prepared_addresses == arm.startswith("ccu-prepared")
    with pytest.raises(ValueError, match="BS20"):
        probe.export_ranges(19)
    parts = probe.export_ranges(20)
    plans = [SimpleNamespace(begin=b, end=e, binding=SimpleNamespace(data_ptr=lambda b=b: 4096+b*128))
             for b, e in parts]
    ready = [8192+b*128 for b, _ in parts]
    pointers = round_export_table(plans, ready, 20, 4)
    assert len(pointers) == 5
    for round_id, (gather, signal) in enumerate(pointers):
        first = next(b for b, e in parts if b <= round_id * 4 < e)
        assert (gather, signal) == (4096+first*128, 8192+first*128)
    with pytest.raises(ValueError, match="separate ready"):
        round_export_table(plans, [ready[0]] * len(ready), 20, 4)
    plans[1].begin += 1
    with pytest.raises(ValueError, match="whole score"):
        round_export_table(plans, ready, 20, 4)


@pytest.mark.parametrize("invalid", ["raw", "slot", "offset", "valid", "index", "range", "overflow"])
def test_prepared_oracle_retains_unsigned_slots_and_checks_each_column(invalid):
    pages = np.array([0x100000000, 0x8000000040000000], dtype=np.uint64)
    valid = np.ones(2, dtype=np.uint8)
    ids = np.array([1, 0, 0], dtype=np.int32)
    offsets = np.array([0, 127*656, 3*656], dtype=np.int32)
    slots = np.array([0, 2**25-1, 5], dtype=np.int32)
    raw = pages[ids].copy()
    packed = np.array([0, 0xffffffff, 5*128+3], dtype=np.uint32)
    def verify():
        check_prepared_row(raw, packed, ids, offsets, slots, pages, valid, 1 << 25)
    verify()
    if invalid == "raw":
        raw[1] = 0
    elif invalid == "slot":
        packed[2] = 3
    elif invalid == "offset":
        offsets[2] = 128*656
    elif invalid == "valid":
        valid[0] = 0
    elif invalid == "index":
        ids[0] = -1
    elif invalid == "range":
        slots[1] = 2**25
    else:
        pages[1] = raw[0] = 2**64 - 128*656
    with pytest.raises(AssertionError):
        verify()


@pytest.mark.parametrize("suite,arms", [("optimized", OPTIMIZED_ARMS), ("persistent", PERSISTENT_ARMS)])
def test_offline_compare_replays_complete_suite_and_rejects_wrong_output(tmp_path, suite, arms):
    audit, profiles = _records(arms)
    controls = {r["audit_key"]: r for r in audit_records()}
    (tmp_path / suite).touch()
    for key in arms:
        arm = key.removeprefix("historical-")
        record = deepcopy(controls.get(key, controls["ccu-overlap4-resolver2"]))
        profile = profiles[key]
        actual = profile.pop("ccu_ready")
        if actual:
            record["ccu_ready"].update(actual)
        record.update(profile, arm=arm, audit_key=key, timing=audit["timing"][key],
                      chunk_rows=Probe(arm).chunk_rows, reads=sum(COUNTS), payload_bytes=sum(COUNTS)*656)
        record["identity"]["batch"] = len(COUNTS)
        for check in record["checked"]:
            check["result_sha256"] = "a"*64
        for field in ("query_evidence", "cache_evidence"):
            record[field] = [[deepcopy(x[0]) for _ in COUNTS] for x in record[field]]
        (tmp_path / (key+".json")).write_text(json.dumps(record))
    def compare():
        return subprocess.run(["bash", str(Path(__file__).with_name("b16_ccu.sh")), "--compare", str(tmp_path)],
                              capture_output=True, text=True, env=dict(os.environ, PEER_REPLAY_PYTHON=sys.executable))
    proc = compare()
    assert proc.returncode == 0, proc.stderr
    assert "beat_both=ccu-persistent4" in proc.stdout
    report = json.loads((tmp_path / "compare.json").read_text())
    assert set(report["persistent"]["profiles"]) == set(arms)
    bad = tmp_path / (arms[-1]+".json")
    record = json.loads(bad.read_text())
    record["query_evidence"][0][0][0]["logical_kv_sha256"] = "c"*64
    bad.write_text(json.dumps(record))
    proc = compare()
    assert proc.returncode != 0 and "logical_kv_sha256 differs" in proc.stderr
