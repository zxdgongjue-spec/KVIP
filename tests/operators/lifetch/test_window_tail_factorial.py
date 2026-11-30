# SPDX-License-Identifier: Apache-2.0
import json
import pytest

from test_b20_q4_matrix_report import meta, packed, write
from test_large_q4_combined_report import pair
import window_tail_factorial_report as report


def fixture(tmp_path, batch):
    out = meta(tmp_path / "candidate", "new", card=0)
    (out/"site.txt").write_text("B16")
    published = report.portable_summary(out, report.REFERENCE_FILE)[7, batch]
    for arm in report.ARMS:
        base = meta(out/arm, "new", card=0)
        select = batch != 20 and arm in ("both", "w2")
        three = arm in ("both", "three")
        for n in report.BLOCKS:
            p = packed(base, 7, batch, n, "fused", 97, candidate=True, sha=published["sequence_sha256"])
            d = json.loads(p.read_bytes())
            d["identity"]["token_bytes"] = 656
            d["mean_us"].update(event_edges=4.)
            d.update(natural_phase_arm=arm, natural_phase_step_ticks=1998 if select else 0,
                     unprofiled_graph_us=[970, 780, 750], terminal_long_row_batches=3 if three else 4,
                     tail_binary_sha256=("c" if three else "b")*64, li_binary_sha256=("f" if select else "a")*64,
                     committed_work=[dict(windows="a"*64, tail="b"*64, tail_by_q="c"*64, ambiguous_rows=[])]*10,
                     traffic=[dict(prefetch=batch, final=0, final_cqes=0,
                                   row_window_prefetch=[[1,0,0,0]]*batch, row_query_final=[[0]*4]*batch)]*10)
            write(p,d)
    return out


@pytest.mark.parametrize("batch", [20,24,28,32])
def test_two_factor_report_uses_measured_bytes_and_independent_clocks(tmp_path, batch):
    out = fixture(tmp_path, batch)
    report.report(out,7,batch)
    data = json.loads((out/f"g7-bs{batch}-flow-factorial.json").read_bytes())
    assert data["same_card_archived_serial"] is None
    for arm in data["aggregate"].values():
        assert arm["graph"] == 78 and arm["profiled_graph"] == 97
        assert arm["prefetch_GBps"] == pytest.approx(batch * 656 / (63 * 1000))
        assert arm["final_GBps"] is None
    assert data["blocks"][0]["ordered_work_matches_vs_off"]["both"]["tail_by_q"] == 10


def test_fingerprint_rejects_noop_treatment(tmp_path):
    out = fixture(tmp_path,32)
    p = out/"both/g7/bs32/block1/fused/packed_result.json"
    d=json.loads(p.read_bytes()); d["tail_binary_sha256"]="b"*64; write(p,d)
    with pytest.raises(ValueError,match="fingerprints"):
        report.report(out,7,32)


def test_25gb_projection_changes_only_the_observed_private_get_span():
    row = dict(prefetch_final_bytes_per_call=[8000, 250000], tail=90., profiled_graph=150.)
    clock = dict(same_timed_row_counts_of_10=10,
                 final=dict(post_to_cq_mean_us=40., covered_tokens=100, total_tokens=100))
    budget = report.project_final_get(row, clock, True, 200.)
    assert budget["graph_us"] == 120. and budget["gain_pct"] == pytest.approx(40.)
    assert report.project_final_get(row, clock, False, 200.) is None
    row["prefetch_final_bytes_per_call"][1] = 0
    assert report.project_final_get(row, {}, True, 200.)["graph_us"] == 150.


@pytest.mark.parametrize("expanded", [False, True])
def test_credit_matrix_can_expand_without_changing_persisted_arm_names(tmp_path, monkeypatch, expanded):
    from cq_credit_arms import credit_arms, final_shape
    from shutil import copytree

    batch = 32
    out = fixture(tmp_path, batch)
    for name in ("PEER_CREDIT_POOLS", "PEER_FINAL_BATCHES", "PEER_CREDIT_ARMS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PEER_EXPANDED_GRID", "1" if expanded else "0")
    spec = credit_arms()
    assert len(spec) == (30 if expanded else 16)
    if expanded:
        assert spec["quarter10240"] == (10240, 3) and spec["quarter14336"] == (14336, 3)
    assert spec["two8192"] == (8192, 2) and spec["one"] == (0, 1) and spec["both16384"] == (16384, 3)
    for arm, (pool, count) in spec.items():
        base = out / arm
        if not base.exists():
            copytree(out / "w2", base)
        for block in report.BLOCKS:
            base_sample = out / f"w2/g7/bs{batch}/block{block}/fused/packed_result.json"
            data = json.loads(base_sample.read_bytes())
            data.update(natural_phase_arm=arm, natural_phase_step_ticks=0, measured_scorer="current",
                        prefetch_pool_tokens=pool, prefetch_row_credit_tokens=pool//batch,
                        terminal_long_row_batches=count, li_binary_sha256=f"{pool:064x}",
                        terminal_final_shape=final_shape(arm),
                        tail_binary_sha256=f"{count+(10 if final_shape(arm) == 'quarter' else 0):064x}")
            if pool:
                data["prefetch_credit_evidence"] = dict(calls=10,pool_tokens=pool,row_limit_tokens=pool//batch,
                        rows_restricted_by_window=[0]*4, withheld_tokens_at_this_window=[0]*4,
                        CQ_reads_by_window=[0]*4)
            write(base/f"g7/bs{batch}/block{block}/fused/packed_result.json", data)
    monkeypatch.setenv("PEER_CREDIT_ARMS", "both16384")
    assert list(credit_arms()) == ["off", "both16384"]
    report.report(out, 7, batch, credit=True)
    target = out/f"g7-bs{batch}-cq-credit-flow.json"
    short = json.loads(target.read_bytes())
    assert short["scorer"] == "current" and set(short["aggregate"]) == {"off", "both16384"}
    monkeypatch.delenv("PEER_CREDIT_ARMS")
    report.report(out, 7, batch, credit=True)
    full = json.loads(target.read_bytes())
    assert set(full["aggregate"]) == set(spec)
    for arm in short["aggregate"]:
        assert full["aggregate"][arm] == short["aggregate"][arm]
    monkeypatch.setenv("PEER_CREDIT_ARMS", "pre8192")
    report.report(out, 7, batch, credit=True)
    assert json.loads(target.read_bytes())["aggregate"] == full["aggregate"]
    bad = out/f"pre8192/g7/bs{batch}/block1/fused/packed_result.json"
    data = json.loads(bad.read_bytes())
    data["natural_phase_step_ticks"] = 1998
    write(bad, data)
    with pytest.raises(ValueError):
        report.report(out, 7, batch, credit=True)


def test_b24_npu3_uses_pinned_bs28_same_card_raw_blocks(pair):
    out, reference = pair
    (out / "reference.txt").write_text(str(reference))
    group, batch = 2, 28
    summary = report.load_summary(out, reference)[group, batch]
    _, identity = report.archived_blocks(reference, group, batch, summary)
    row = report.matching_serial(out, group, batch, summary, identity)
    assert row["root"] == str(reference) and set(row["blocks"]) == {1, 2}
    assert row["mean_us"] == summary["mean_us"]["serial"]
    wrong = dict(identity[0], sequence_sha256="0"*64)
    with pytest.raises(ValueError, match="different input"):
        report.matching_serial(out, group, batch, summary, (wrong, identity[1]))
