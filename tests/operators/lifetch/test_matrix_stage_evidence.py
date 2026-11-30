# SPDX-License-Identifier: Apache-2.0
import json

import pytest

import matrix_stage_evidence as evidence


def archive(tmp_path, site="B20", card=0):
    boot = "1234"
    root = tmp_path / "peer-baseline" / f"large-q4-matrix-{site}-NPU{card}-{evidence.REVISION}-{boot}"
    root.mkdir(parents=True)
    for key, value in dict(native=evidence.REVISION, physical_npu=str(card), host="localhost",
                           boot_id=boot, machine_id="machine").items():
        (root / f"{key}.txt").write_text(value)
    return root


def write_block(root, batch, block):
    path = root / f"g7/bs{batch}/block{block}/fused"
    path.mkdir(parents=True)
    pairs = [[i, 16 + i] for i in range(batch - 16)]
    singles = list(range(batch - 16, 16))
    row = dict(identity=dict(group=7, batch=batch, physical_npu=0, native=evidence.REVISION, host="localhost"),
               measurement_block=block, correctness="PASS", arm="fused", calls=10, checked_queries=40 * batch,
               private_CQ_checked_queries=40 * batch, ordered_Index_checked_rows=10 * batch,
               measured_cold_symbol="v9_li_large_matrix", measured_tail_symbol=f"v9_parallel_terminal_large_bs{batch}_fine_order",
               window_ranks=[1024, 1568, 1792, 2048], flow_gate=False,
               graph_protocol=dict(captured_graphs=1, device_event_pairs=1, official_graph_submissions=1,
                                   profiled_calls=10, calls_per_graph=10, independent_states=10,
                                   profiled_official_submission=True, separate_profiler_submissions=0),
               traffic=[dict(posted_per_window=[0, 2, 1, 1], prefetch=4, final=sum(range(batch)),
                             row_query_final=[[i, 0, 0, 0] for i in range(batch)])] * 10,
               schedules=[dict(pairs=pairs, singles=singles, retired_queries=4 * batch)] * 10,
               samples=[dict(LI1=10, LI23=20, tail=30, inter_kernel_gap=4)] * 10,
               mean_us=dict(between_calls=2, event_edges=1), graph_mean_us=67,
               li_binary_sha256="l", tail_binary_sha256="t")
    (path / "placement_verified").touch()
    result = path / "packed_result.json"
    result.write_text(json.dumps(row))
    return result


def test_matching_site_card_host_and_partial_report(tmp_path, capsys):
    root = archive(tmp_path)
    archive(tmp_path, card=7)
    assert list(evidence.locate(tmp_path, "B24", 0, "machine", "")) == []
    assert list(evidence.locate(tmp_path, "B20", 0, "other", "other")) == []
    assert list(evidence.locate(tmp_path, "B20", 0, "machine", "")) == [root]
    for block in (1, 2):
        write_block(root, 20, block)
    write_block(root, 32, 1)
    (root / "g4/bs20/block1/fused").mkdir(parents=True)
    evidence.report(root, 0)
    out = capsys.readouterr().out
    assert "completed_blocks=3/40 two_block_cases=1/20" in out
    assert "G7 BS32 blocks=1/2 calls=10" in out and "BS32_minus_BS20" not in out
    assert "GET_per_row_single/pair_first/pair_second=9.50/1.50/17.50" in out
    assert "GET_per_row_single/pair_first/pair_second=NA/7.50/23.50" in out
    assert "busiest_team_final_GET_mean=46.00" in out
    write_block(root, 32, 2)
    evidence.report(root, 0)
    assert "G7 BS32_minus_BS20" in capsys.readouterr().out


def test_rejects_corrupt_closed_cell(tmp_path):
    root = archive(tmp_path)
    path = write_block(root, 20, 1)
    row = json.loads(path.read_text())
    row["traffic"][0]["row_query_final"][0][0] += 1
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Invalid measured GET totals"):
        evidence.report(root, 0)
