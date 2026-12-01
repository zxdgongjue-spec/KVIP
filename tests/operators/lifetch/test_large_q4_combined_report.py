# SPDX-License-Identifier: Apache-2.0
import json

import pytest

import large_q4_combined_report as report
from fixed_q4_packed_archive import IDENTITY_KEYS, PACKED
from large_batch_input import donor_rows


def result(root, group, batch, block, arm, graph, candidate=False):
    folder = root / f"g{group}/bs{batch}/block{block}" / arm
    folder.mkdir(parents=True)
    identity = dict.fromkeys(IDENTITY_KEYS, "same-runtime")
    identity.update(group=group, batch=batch, native=(root/"native.txt").read_text(), physical_npu=3, host="B24",
                    protocol=PACKED, calls=10, warmup=4, token_bytes=656, donor_rows=donor_rows(batch))
    packed = dict(arm=arm, calls=10, identity=identity, correctness="PASS", checked_queries=40*batch,
                  checked_rows=10*batch, graph_mean_us=graph, graph_event_us=graph*10, mean_us=dict(LI=63., tail=22.),
                  full_KV_Index_checked_calls=10, get_workers=2 if arm=="serial" else 32, samples=[{}]*10)
    if candidate:
        packed.update(measured_cold_symbol="v9_li_large_matrix", measured_tail_symbol=f"v9_parallel_terminal_large_bs{batch}_fine_order", li_build_fingerprint="a",
                      tail_build_fingerprint="b", li_binary_sha256="a"*64, tail_binary_sha256="b"*64,
                      measurement_block=block, graph_protocol=report.PROTOCOL, private_CQ_checked_queries=40*batch,
                      ordered_Index_checked_rows=10*batch, donor_phase=0, flow_gate=False, tail_policy="fine_order",
                      window_ranks=[1024, 1568, 1792, 2048])
        (folder/"hbm.txt").write_text(f"HBM_CHECK physical_NPU=3 free_GiB=50 total_GiB=92 required_GiB=32 batch={batch}")
    (folder/"thp.json").write_text(json.dumps(dict(status="measured", page_mode="thp", ub_device="udma",
                coverage_min_pct=100, numa_pages_overlapping_vmas={"2":500})))
    (folder/"placement_verified").touch()
    path = folder/"packed_result.json"
    path.write_text(json.dumps(packed))
    return path


@pytest.fixture()
def pair(tmp_path):
    ref, fresh = tmp_path / report.ARCHIVE, tmp_path / "candidate"
    for root, native in ((ref, report.REFERENCE), (fresh, "new")):
        root.mkdir()
        for k,v in dict(native=native, physical_npu="3", host="B24", machine_id="A", kvaf="kvaf",
                        kvaf_tree="tree", packed_source="/baseline/" + report.SINGLE_INPUT).items():
            (root/(k + ".txt")).write_text(v)
    summary = {"protocol":"ten_independent_calls_one_device_event", "blocks":2, "cells":[]}
    for g in report.GROUPS:
        for b in (1,2,4,8,16,*report.BATCHES):
            summary["cells"].append(dict(group=g, batch=b, mean_us={arm:dict(graph=v, LI=63., tail=22.)
                                           for arm,v in (("serial",100.), ("fused",90.))}))
    (ref/"packed_summary.json").write_text(json.dumps(summary))
    for i in (1,2):
        for arm, nums in (("serial", [97.,103.]), ("fused", [88.,92.])):
            result(ref, 2, 28, i, arm, nums[i-1])
        result(fresh, 2, 28, i, "fused", [84.,86.][i-1], True)
    return fresh, ref


def test_two_blocks_are_weighted_equally_with_documented_baselines(pair):
    fresh, ref = pair
    summary = report.load_summary(fresh, ref)
    arms, key = report.archived_blocks(ref, 2, 28, summary[2,28])
    row = report.compare(fresh, 2, 28, arms, key)
    assert row["mean_us"]["archived_serial"]["graph"] == 100
    assert row["mean_us"]["archived_fusion"]["graph"] == 90
    assert row["mean_us"]["candidate"]["graph"] == 85
    assert row["reaches_15pct"] and row["faster_than_archived_fusion"] and not row["reaches_20pct"]
    assert row["gap_to_15_us"] == 0 and row["gap_to_20_us"] == 5
    assert row["comparisons"]["archived_fusion"]["saved_us"]["graph"] == 5


@pytest.mark.parametrize("change", ["machine", "summary", "donors", "runtime", "placement", "gate", "one_graph", "version", "block_id", "binary"])
def test_incompatible_archives_and_mixed_candidates_are_rejected(pair, change):
    fresh, ref = pair
    candidate = fresh/"g2/bs28/block2/fused"
    pack = candidate/"packed_result.json"
    data = json.loads(pack.read_bytes())
    if change == "machine":
        (fresh/"machine_id.txt").write_text("foreign")
    elif change == "summary":
        path = ref/"packed_summary.json"
        summary = json.loads(path.read_bytes())
        next(r for r in summary["cells"] if (r["group"],r["batch"]) == (2,28))["mean_us"]["serial"]["graph"] += 1
        path.write_text(json.dumps(summary))
    elif change == "donors":
        data["identity"]["donor_rows"][16] += 1
    elif change == "runtime":
        data["identity"]["kvaf_get_kernel_sha256"] = "foreign"
    elif change == "placement":
        p = candidate/"thp.json"
        thp = json.loads(p.read_bytes())
        thp["numa_pages_overlapping_vmas"] = {"3":100}
        p.write_text(json.dumps(thp))
    elif change == "gate":
        data["flow_gate"] = True
    elif change == "one_graph":
        data["graph_protocol"]["official_graph_submissions"] = 10
    elif change == "block_id":
        data["measurement_block"] = 1
    elif change == "binary":
        data["tail_binary_sha256"] = "e"*64
    else:
        data["li_build_fingerprint"] = "changed"
    pack.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        summary = report.load_summary(fresh, ref)
        args = report.archived_blocks(ref, 2, 28, summary[2,28])
        report.compare(fresh, 2, 28, *args)


def test_summary_counts_every_pair_and_rejects_per_trace_kernel_changes(pair, monkeypatch, capsys):
    fresh, ref = pair
    for g in report.GROUPS:
        for b in report.BATCHES:
            if (g, b) == (2, 28):
                continue
            for block in report.BLOCKS:
                result(ref, g, b, block, "serial", 100.)
                result(ref, g, b, block, "fused", 90.)
                result(fresh, g, b, block, "fused", 79., True)
    monkeypatch.setattr("sys.argv", ["report", "preflight", str(fresh), str(ref)])
    report.main()
    monkeypatch.setattr("sys.argv", ["report", "summary", str(fresh), str(ref)])
    report.main()
    out = json.loads((fresh/"large_q4_combined_summary.json").read_bytes())
    assert out["counts"]["reaches_15pct"] == 20 and out["counts"]["reaches_20pct"] == 19
    assert out["counts"]["meets_both_targets"] == 20
    assert len(out["cells"]) == 20
    assert "BASELINES_VERIFIED" in capsys.readouterr().out
    for block in report.BLOCKS:
        p = fresh/f"g7/bs28/block{block}/fused/packed_result.json"
        row = json.loads(p.read_bytes())
        row["li_build_fingerprint"] = "trace-specific"
        p.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="different candidate kernels across traces"):
        report.main()
