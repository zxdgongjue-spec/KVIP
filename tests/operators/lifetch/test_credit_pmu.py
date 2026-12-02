# SPDX-License-Identifier: Apache-2.0
import csv

import pytest

from support.credit_pmu import KERNELS, read_graph_pmu


FIELDS = (
    "Device_id", "Model ID", "Task ID", "Stream ID", "Op Name",
    "Task Start Time(us)", "Task Duration(us)", "Block Num", "Mix Block Num",
    "aic_mac_ratio", "aic_mte1_ratio", "aic_mte2_ratio", "aic_fixpipe_ratio",
    "cube_utilization(%)",
)


def tasks(model=63, device=5, stream=27, *, mac="0.323"):
    return [
        (device, model, 1267, stream, KERNELS["hot"], "1796217513306883.628",
         "62.369", 32, 64, ".416", ".206", ".703", ".427", "91.203"),
        (device, model, 1268, stream, KERNELS["li23"] + "_mix_aic_0", "1796217513306946.019",
         "555.053", 32, 64, mac, ".156", ".610", ".334", "91.433"),
        (device, model, 1269, stream, KERNELS["terminal"], "1796217513307503.019",
         "152.125", 64, "N/A", "N/A", "N/A", "N/A", "N/A", "N/A"),
    ]


def write(case, name, rows):
    file = case / "msprof" / name / "op_summary_0001.csv"
    file.parent.mkdir(parents=True)
    with file.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows(rows)


def test_graph_pmu_identifies_triplet_and_preserves_ratio_denominators(tmp_path):
    write(tmp_path, "PROF_primary", tasks(4294967295) + tasks())
    write(tmp_path, "PROF_duplicate", tasks())
    result = read_graph_pmu(tmp_path)
    assert result["status"] == "ok"
    assert (result["device_id"], result["model_id"], result["stream_id"]) == (5, 63, 27)
    assert result["graph_kernel_span_us"] == pytest.approx(771.516)
    assert result["pmu_available"]
    assert set(result["kernels"]) == {"hot", "li23", "terminal"}
    assert result["kernels"]["hot"]["duration_us"] == 62.369
    li23 = result["kernels"]["li23"]
    assert li23["task_id"] == 1268 and li23["block_num"] == 32 and li23["mix_block_num"] == 64
    assert li23["aic_mac_ratio"] == 0.323
    assert li23["cube_utilization_pct"] == 91.433
    assert li23["nominal_wall_mac_pct"] == pytest.approx(29.532859)
    assert li23["aic_mte1_ratio"] == 0.156
    assert li23["aic_mte2_ratio"] == 0.610
    assert li23["aic_fixpipe_ratio"] == 0.334
    assert result["kernels"]["terminal"]["nominal_wall_mac_pct"] is None


def test_missing_pmu_keeps_graph_task_time_without_making_up_utilization(tmp_path):
    write(tmp_path, "PROF_no_mac", tasks(mac="N/A"))
    result = read_graph_pmu(tmp_path)
    assert result["status"] == "ok" and not result["pmu_available"]
    assert result["kernels"]["li23"]["duration_us"] == 555.053
    assert result["kernels"]["li23"]["aic_mac_ratio"] is None
    assert result["kernels"]["li23"]["nominal_wall_mac_pct"] is None


def test_eager_tasks_cannot_stand_in_for_graph(tmp_path):
    assert read_graph_pmu(tmp_path)["status"] == "missing_csv"
    write(tmp_path, "PROF_eager", tasks(4294967295))
    assert read_graph_pmu(tmp_path)["status"] == "missing_graph"


def test_graph_cannot_be_assembled_from_partial_exports_or_multiple_streams(tmp_path):
    group = tasks()
    write(tmp_path, "PROF_partial1", group[:2])
    write(tmp_path, "PROF_partial2", group[2:] + tasks(stream=28)[:1])
    result = read_graph_pmu(tmp_path)
    assert result["status"] == "incomplete_graph" and not result["kernels"]


def test_multiple_graphs_with_same_kernels_are_ambiguous(tmp_path):
    write(tmp_path, "PROF_one", tasks() + tasks(model=64))
    result = read_graph_pmu(tmp_path)
    assert result["status"] == "ambiguous_graph" and not result["kernels"]


def test_duplicate_unequal_task_in_graph_is_ambiguous(tmp_path):
    write(tmp_path, "PROF_one", tasks() + tasks(mac=".451")[1:2])
    assert read_graph_pmu(tmp_path)["status"] == "ambiguous_graph"
