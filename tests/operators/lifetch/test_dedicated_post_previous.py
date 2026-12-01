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
