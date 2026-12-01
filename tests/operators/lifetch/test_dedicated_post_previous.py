# SPDX-License-Identifier: Apache-2.0
import shutil

import pytest

import dedicated_natural_report as natural
import dedicated_post_previous as previous
from test_b20_q4_matrix_report import write
from test_dedicated_natural_report import natural_fixture


@pytest.fixture
def pair(tmp_path):
    out = natural_fixture(tmp_path)
    root = tmp_path / f"large-q4-dedicated-post-B20-NPU7-{previous.PREVIOUS}-testboot"
    shutil.copytree(out, root)
    (root/"native.txt").write_text(previous.PREVIOUS)
    rows = {}
    cells = {}
    for n in (1,2):
        relative = f"p8/g7/bs32/block{n}/fused"
        source = root/relative
        prior = previous.load(source/"packed_result.json")
        prior["identity"]["native"] = previous.PREVIOUS
        prior["committed_work"] = prior["fixed_work"]
        prior["guarded_li"] = True
        write(source/"packed_result.json", prior)
        target = out/relative
        data = previous.load(target/"packed_result.json")
        data["fixed_performance"] = dict(previous_cell=str(source), graph_protocol=prior["graph_protocol"],
            unprofiled_graph_us=[v - 100 for v in prior["unprofiled_graph_us"]],
            mean_us=dict(LI=prior["mean_us"]["LI"], tail=prior["mean_us"]["tail"]-8),
            traffic=prior["traffic"], tail_binary_sha256=data["tail_binary_sha256"],
            li_binary_sha256=prior["li_binary_sha256"])
        write(target/"packed_result.json", data)
        rows[n] = natural.candidate(out,7,n,8)
        cells[n] = source
    return out, root, rows, cells


def test_compares_previous_per_width_graph_using_identical_ten_call_work(pair):
    out, root, rows, cells = pair
    for b,c in cells.items():
        assert previous.find_cell(out,7,b,8,c/"thp.json") == c
    result = previous.report_fixed_delta(out,7,8,rows)
    for row in result.values():
        assert row["saved_us"] == pytest.approx(dict(graph=10.,LI=0.,tail=8.))
        assert row["same_guarded_li_elf"]


@pytest.mark.parametrize("fault", ["foreign_boot_and_machine", "corrupt_plan", "changed_get",
                                   "wrong_queue_cuts", "wrong_protocol", "wrong_tail_elf"])
def test_refuses_unmatched_hardware_code_and_work(pair, fault):
    out, root, rows, cells = pair
    source = cells[2]
    cell = out / "p8/g7/bs32/block2/fused/packed_result.json"
    rec = previous.load(cell)
    perf = rec["fixed_performance"]
    if fault == "foreign_boot_and_machine":
        (root/"machine_id.txt").write_text("another-server")
        (root/"boot_id.txt").write_text("another-boot")
        assert previous.find_cell(out,7,2,8) is None
    elif fault == "corrupt_plan":
        (root/"g7/frozen-plan.npz").write_bytes(b"new content")
        assert previous.find_cell(out,7,2,8) is None
    elif fault == "changed_get":
        rows[2]["fixed_work"][3]["windows"] = "f"*64
    elif fault == "wrong_queue_cuts":
        t = perf["traffic"][1]
        t["row_query_final"][0] = [0,256,0,0]
        t["row_query_final_cqes"][0] = [0,4,0,0]
    elif fault == "wrong_protocol":
        perf["graph_protocol"]["official_graph_submissions"] = 10
    else:
        perf["tail_binary_sha256"] = "f"*64
    write(cell,rec)
    with pytest.raises(ValueError):
        previous.report_fixed_delta(out,7,8,rows)


@pytest.fixture
def row_pair(tmp_path):
    out = natural_fixture(tmp_path)
    root = tmp_path / f"large-q4-dedicated-post-natural-B20-NPU7-{previous.NATURAL}-boot"
    shutil.copytree(out, root)
    (root/"native.txt").write_text(previous.NATURAL)
    rows, cells = {}, {}
    for block in previous.BLOCKS:
        relative = f"p8/g7/bs32/block{block}/fused"
        oldfile = root / relative / "packed_result.json"
        newfile = out / relative / "packed_result.json"
        old = previous.load(oldfile)
        old["identity"]["native"] = previous.NATURAL
        # Make the natural timing deliberately different from the guarded one.
        old["unprofiled_graph_us"] = [3000.] * 3
        old["fixed_performance"] = dict(graph_protocol=old["graph_protocol"], unprofiled_graph_us=[5000.] * 3,
            mean_us=dict(LI=200.,tail=250.), traffic=old["traffic"], li_binary_sha256="d"*64,
            tail_binary_sha256=old["tail_binary_sha256"])
        write(oldfile, old)
        new = previous.load(newfile)
        new["row_owned_prefetch"] = True
        new["unprofiled_graph_us"] = [2900.] * 3
        new["fixed_performance"] = dict(old["fixed_performance"], previous_cell=str(oldfile.parent),
                                        unprofiled_graph_us=[4790.]*3, mean_us=dict(LI=199.,tail=230.),
                                        row_owned_prefetch=True)
        new["row_prefetch_diagnostics"] = [dict(drained_rows=32, owners=list(range(8,40)),
            last_prefetch_observed_from_entry_us=300., max_owner_drain_span_us=7.)]*10
        write(newfile, new)
        rows[block] = natural.candidate(out,7,block,8,row_cq=True)
        cells[block] = oldfile.parent
    return out, root, rows, cells


def test_new_report_pairs_natural_and_fixed_independently(row_pair):
    out, _, _, cells = row_pair
    assert previous.find_cell(out,7,1,8,cells[1]/"thp.json",row_cq=True) == cells[1]
    natural.report(out,7,row_cq=True)
    row = previous.load(out/"g7-bs32-dedicated-post-row-cq.json")["candidates"]["8"]
    assert row["vs_previous_fixed"]["1"]["saved_us"] == dict(graph=21., LI=1., tail=20.)
    assert row["vs_previous_natural"]["1"]["saved_us"]["graph"] == 10.
    assert row["row_prefetch_clock_graph"]["means_us"]["max_owner_drain_span_us"] == 7.


@pytest.mark.parametrize("fault", ["no_perf", "wrong_guard", "foreign_machine", "wrong_previous_tail", "ordered_tail"])
def test_row_drain_refuses_to_substitute_another_measurement(row_pair, fault):
    out, root, rows, cells = row_pair
    path = cells[1]/"packed_result.json"
    old = previous.load(path)
    if fault == "no_perf":
        del old["fixed_performance"]
    elif fault == "wrong_guard":
        old["fixed_performance"]["li_binary_sha256"] = "e"*64
    elif fault == "foreign_machine":
        (root/"machine_id.txt").write_text("foreign")
    elif fault == "wrong_previous_tail":
        old["fixed_performance"]["tail_binary_sha256"] = "e"*64
    else:
        old["fixed_work"][3]["tail_by_q"] = "e"*64
    write(path,old)
    if fault == "no_perf":
        assert previous.find_cell(out,7,1,8,row_cq=True) is None
        assert previous.find_cell(out,7,1,8,row_cq=True,need_fixed=False) == cells[1]
    else:
        with pytest.raises(ValueError):
            previous.report_fixed_delta(out,7,8,rows,row_cq=True)


def test_row_owned_plan_prefers_previous_natural_and_survives_relabeling(row_pair):
    from dedicated_post_report import reuse_plan
    out, _, _, _ = row_pair
    path = out / "g7/frozen-plan.npz"
    expected = path.read_bytes()
    path.unlink()
    reuse_plan(out,7,row_cq=True)
    assert path.read_bytes() == expected


def test_row_clocks_only_aggregate_count_matched_graphs(row_pair):
    _, _, rows, _ = row_pair
    rows[2]["clock_counts"] = 9
    rows[2]["prefetch_clocks"][0]["last_prefetch_observed_from_entry_us"] = 9999.
    isolated = natural.row_clock_report("G7 BS32", rows)
    assert isolated["count_matched_calls"] == 10
    assert isolated["means_us"]["last_prefetch_observed_from_entry_us"] == 300.
