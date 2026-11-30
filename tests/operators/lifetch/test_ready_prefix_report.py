# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
import gzip
import json

import pytest

from ready_prefix import decode
from ready_prefix_report import compare, report
from test_last_window_gate_report import data


def row(on, ready, windows=(0, 17, 3, 1), cursor=15):
    depth = 16
    active = [w for w, count in enumerate(windows) if count]
    pending = len(active)
    probes = min(pending, ready+1)
    words = [0]*4
    for i in range(probes):
        old_owner = (cursor+i)//depth & 1
        words[i] = ((old_owner ^ int(i < ready)) << 2)
        if i >= ready:
            words[i] |= 3 << 16  # stale owner with error/status data from the prior generation
    retired = ready if on else 0
    retired_windows = active[:retired]
    raw = [80, 90, int(on), 1, cursor, cursor+retired, pending, pending-retired, ready, retired, probes, depth,
           *words, *windows, sum(windows[w] for w in retired_windows), 70, 70+retired, sum(1<<w for w in retired_windows)]
    return decode(raw, on)


def fixture():
    d = data()
    d["format"] = "large_q4_ready_prefix_v1"
    for b in d["gate_blocks"]:
        for label in b["order"]:
            current = row(label=="on", 2)
            b[label]["private_first"] = [dict(q_count=2, post_to_first_cq_us=[2.,5.],
                earliest_private_success_from_first_post_us=5., last_post_to_first_success_us=-.1,
                critical_team_last_private_stream_first_wait_us=None) for _ in range(10)]
            b[label]["gate_records"] = [[deepcopy(current) for _ in range(32)] for _ in range(10)]
            b[label]["prefetch_final_receipts"] = [[[21, 3, 18, 0, 0x4b5641464247444f]
                                                     for _ in range(32)] for _ in range(10)]
    return d


@pytest.mark.parametrize("ready", [0,1,2,3])
@pytest.mark.parametrize("on", [False,True])
def test_sparse_fifo_wrap_roundtrip(on, ready):
    r = row(on, ready)
    assert r["ready_windows"] == [2,3,4][:ready]
    assert r["retired_windows"] == (r["ready_windows"] if on else [])
    assert r["remaining_for_tail"] == 3-len(r["retired_windows"])


def test_empty_row_does_no_poll():
    assert row(True, 0, [0,0,0,0])["retired_windows"] == []


@pytest.mark.parametrize("field, value", [
    (3,3), (5,99), (7,3), (8,3), (9,0), (10,2), (11,2),
    (12,0), (13,4), (14,0), (15,4), (20,99), (22,70), (23,8),
])
def test_invalid_completion_or_retirement(field,value):
    receipt = row(True,2)["raw"]
    receipt[field] = value
    with pytest.raises(ValueError):
        decode(receipt, True)


def test_changed_checked_row_or_no_reclamation():
    d = fixture()
    original = d["gate_blocks"][1]["on"]["gate_records"]
    d["gate_blocks"][1]["on"]["gate_records"] = [[row(True,0)]*32 for _ in range(10)]
    result = compare(d)
    assert result["status"] == "INCONCLUSIVE"
    assert result["reasons"] == ["no_prefetch_CQEs_retired_early_in_block"]
    d["gate_blocks"][1]["on"]["gate_records"] = original
    d["gate_blocks"][1]["on"]["work"][0]["tail_by_q"] = "0"*64
    assert "changed_GET_Index_queue_or_schedule" in compare(d)["reasons"]


def test_prefix_measured_work_and_return_file(tmp_path, capsys):
    d = fixture()
    root = tmp_path / "peer-baseline" / "tmp"
    cell = root / "g7/bs32/block1/fused"
    cell.mkdir(parents=True)
    for name,value in dict(site="B20", physical_npu=7, host="server", native="rev").items():
        (root/(name+".txt")).write_text(str(value))
    (cell/"thp.json").write_text(json.dumps(dict(status="measured",page_mode="thp",coverage_min_pct=100,
                                                 ub_device="adapter",numa_pages_overlapping_vmas={"3":100})))
    (cell/"placement_verified").touch()
    (cell/"ready_prefix.json").write_text(json.dumps(d))
    report(root)
    out = tmp_path/"B20-NPU7-G7-BS32-ready-prefix.json.gz"
    receipt = json.loads(gzip.decompress(out.read_bytes()))
    assert receipt["assessment"]["status"] == "FASTER_IN_BOTH_BLOCKS"
    first = receipt["assessment"]["blocks"][1]["private_first"]["off"]
    assert first["Q_post_to_first_CQ_p50_us"] == 3.5 and first["nonempty_Q_by_call"] == [2]*10
    assert first["first_success_from_last_post_p50_us"] == -.1 and first["last_team_calls"] == 0
    on = receipt["assessment"]["blocks"][0]["gate"]["on"]
    assert on["early_retired_cqes_by_window"] == [0,320,320,0]
    assert on["per_call"][0] == dict(ready_rows=32, ready_cqes=64, early_retired_cqes=64, pending_before=96,
                                     pending_for_tail=32, early_retired_tokens=640,
                                     tail_retired_from_measured_cursor_delta=32)
    assert f"RETURN_FILE={out}" in capsys.readouterr().out


@pytest.mark.parametrize("change", ["q_count", "per_arm", "missing", "nonfinite", "invalid_global"])
def test_incomplete_private_timings(change):
    d = fixture()
    a = d["gate_blocks"][0]["on"]
    rec = a["private_first"][0]
    if change == "q_count": rec["q_count"] = 1
    if change == "per_arm":
        rec.update(q_count=1, post_to_first_cq_us=[.2])
    if change == "missing": del a["private_first"]
    if change == "nonfinite": rec["post_to_first_cq_us"][1] = float("nan")
    if change == "invalid_global": rec["last_post_to_first_success_us"] = 9.
    with pytest.raises(ValueError):
        compare(d)


@pytest.mark.parametrize("index", range(5))
def test_core_status_rejects_wrong_total_completion_or_queue(index):
    d = fixture()
    receipt = d["gate_blocks"][0]["on"]["prefetch_final_receipts"][1][15]
    receipt[index] += 1
    with pytest.raises(ValueError, match="retirement mismatch at call 1, row 15"):
        compare(d)
