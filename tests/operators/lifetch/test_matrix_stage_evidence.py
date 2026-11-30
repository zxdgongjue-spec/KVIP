# SPDX-License-Identifier: Apache-2.0
import gzip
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


def write_block(root, batch, block, group=7):
    path = root / f"g{group}/bs{batch}/block{block}/fused"
    path.mkdir(parents=True)
    pairs = [[i, 16 + i] for i in range(batch - 16)]
    singles = list(range(batch - 16, 16))
    row = dict(identity=dict(group=group, batch=batch, physical_npu=0, native=evidence.REVISION, host="localhost",
                             sequence_sha256="a"*64),
               measurement_block=block, correctness="PASS", arm="fused", calls=10, checked_queries=40 * batch,
               private_CQ_checked_queries=40 * batch, ordered_Index_checked_rows=10 * batch,
               measured_cold_symbol="v9_li_large_matrix", measured_tail_symbol=f"v9_parallel_terminal_large_bs{batch}_fine_order",
               window_ranks=[1024, 1568, 1792, 2048], flow_gate=False,
               graph_protocol=dict(captured_graphs=1, device_event_pairs=1, official_graph_submissions=1,
                                   profiled_calls=10, calls_per_graph=10, independent_states=10,
                                   profiled_official_submission=True, separate_profiler_submissions=0),
               traffic=[dict(posted_per_window=[0, 2, 1, 1], prefetch=4, final=sum(range(batch)),
                             row_window_prefetch=[[0, 2, 1, 1]] + [[0]*4 for _ in range(batch-1)],
                             row_query_final=[[i, 0, 0, 0] for i in range(batch)])] * 10,
               schedules=[dict(pairs=pairs, singles=singles, retired_queries=4 * batch)] * 10,
               samples=[dict(LI1=10, LI23=20, tail=30, inter_kernel_gap=4, span=64)] * 10,
               mean_us=dict(between_calls=2, event_edges=1), graph_mean_us=67, graph_event_us=670,
               li_binary_sha256="l", tail_binary_sha256="t")
    (path / "placement_verified").touch()
    (path / "thp.json").write_text(json.dumps(dict(status="measured", page_mode="thp", coverage_min_pct=100,
                                                   ub_device="adapter-a", numa_pages_overlapping_vmas={"3": 40})))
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


def test_complete_matrix_export_with_measured_profile_and_same_card_coverage(tmp_path, capsys):
    root = archive(tmp_path)
    cells = []
    for g in evidence.GROUPS:
        for b in evidence.BATCHES:
            controls = dict(serial=None, fused=None)
            if (g, b) == (7, 20):
                controls["serial"] = dict(root="/same", blocks={"1": {"graph": 100}}, mean_us={"graph": 100})
            cells.append(dict(group=g, batch=b, sequence_sha256="a"*64, same_card_B20_NPU0=controls,
                              historical_B24_NPU3={"serial": {"mean_us": {"graph": 140}},
                                                   "fused": {"mean_us": {"graph": 120}}}))
            for n in (1, 2):
                path = write_block(root, b, n, g)
                if (g, b) == (4, 28):
                    folder = path.parent / "path/diagnose/round-1"
                    folder.mkdir(parents=True)
                    # Nine unequal gaps between calls summing to 20 us.
                    starts = [0]
                    for k in range(9):
                        starts.append(starts[-1] + 64 + (4 if k == 8 else 2))
                    intervals = dict(li=[t for x in starts for t in ([x, x+10], [x+11, x+31])],
                                     resolve_update=[[x+34, x+64] for x in starts])
                    (folder / "full_attribution.json").write_text(json.dumps(
                        dict(graph_calls=10, graph_accounting=dict(event_us=670, intervals_us=intervals))))
    (root / "large_q4_combined_summary.json").write_text(json.dumps(dict(native=evidence.REVISION,
        physical_npu=0, site="B20", historical_reference="/published", cells=cells)))
    target = evidence.export_evidence(tmp_path, root, "B20", 0)
    assert target.is_absolute() and target.parent.parent == tmp_path and target.stat().st_size < 5_000_000
    output = capsys.readouterr().out
    assert f"RETURN_FILE={target}" in output
    assert output.count("G4 BS28 block=") == 2 and "LI23_mean/P50/max_us=20.00/20.00/20.00" in output
    data = json.loads(gzip.decompress(target.read_bytes()))
    assert data["site"] == "B20" and data["physical_npu"] == 0
    assert sum(len(b["calls"]) for r in data["cells"] for b in r["blocks"]) == 400
    record = next(r for r in data["cells"] if (r["group"], r["batch"]) == (4, 28))
    assert record["same_card_at_measurement"] == {"serial": None, "fused": None}
    block = record["blocks"][1]
    assert block["calls"][0]["device_gaps_us"] == dict(LI1_to_LI23=1, LI23_to_tail=3, since_previous_tail=None)
    assert block["calls"][-1]["device_gaps_us"]["since_previous_tail"] == 4
    assert len(block["calls"][0]["team_rows"]) == 16
    initial = data["cells"][0]
    assert initial["same_card_at_measurement"]["serial"]["blocks"] == {"1": {"graph": 100}}
    assert initial["blocks"][0]["calls"][0]["device_gaps_us"] is None
    (root / "g7/bs20/block1/fused/placement_verified").unlink()
    with pytest.raises(ValueError, match="Incomplete blocks"):
        evidence.export_evidence(tmp_path, root, "B20", 0)
