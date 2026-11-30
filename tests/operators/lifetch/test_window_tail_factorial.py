# SPDX-License-Identifier: Apache-2.0
import json
import pytest

from test_b20_q4_matrix_report import meta, packed, write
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
