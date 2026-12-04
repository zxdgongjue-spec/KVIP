# SPDX-License-Identifier: Apache-2.0
import json
import sys
from types import SimpleNamespace

import pytest

from v2_bench import W8_POST_OWNERS, W8_SCORE_AICS, run_v2_bench, select_v2_schedule, v2_timeline
from workloads import configuration


A5_RESOURCES = dict(aic=32, aiv=64, effective_aic=32)


def test_bs32_w8_full_matrix_reports_effective_route(monkeypatch, tmp_path):
    import kvip.runtime.build
    import kvip.runtime.device
    import v2_bench

    class FakeNpu:
        @staticmethod
        def set_device(device):
            assert device == 0

    monkeypatch.setitem(sys.modules, "acl", SimpleNamespace(get_soc_name=lambda: "Ascend950"))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(npu=FakeNpu()))
    monkeypatch.setitem(sys.modules, "execution", SimpleNamespace(progress=lambda *_: None))
    monkeypatch.setattr(kvip.runtime.device, "query_device_resources", lambda *_: A5_RESOURCES)
    monkeypatch.setattr(kvip.runtime.build, "kvaf_build_paths", lambda *_: (tmp_path, None))
    monkeypatch.setattr(kvip.runtime.build, "build_libraries", lambda **_: (tmp_path / "kernel.so",))

    def measure(case, publish, **_):
        counts = [1] * case.batch
        publish(dict(p50=100), counts, {})
        return None, None

    monkeypatch.setattr(v2_bench, "measure_v2_case", measure)
    config = configuration(["bench", "--operator", "lifetchv2", "--v2-schedule", "bs32-w8",
                            "--batches", "1,2,4,8,16,24,32", "--miss-percent", "3,5,10,15,20,50"])
    # The public runner serializes the config to JSON before loading the worker.
    config.miss_percent = list(config.miss_percent)
    assert run_v2_bench(config, tmp_path) == 0
    reports = [json.loads(path.read_text()) for path in tmp_path.glob("miss*/case-b*/report.json")]
    assert len(reports) == 42
    assert sum(report["v2_schedule"] == "bs32-w8" for report in reports) == 6
    for report in reports:
        batch = report["batch"]
        assert report["v2_schedule_requested"] == "bs32-w8"
        assert report["batch_per_round"] == 4
        assert report["v2_misses"] == [1] * batch
        if batch == 32:
            assert report["post_aiv_count"] == 28
            assert report["wave_score_aics"] == list(W8_SCORE_AICS)
            assert report["v2_post_owner_groups"] == list(W8_POST_OWNERS)
        else:
            assert report["post_aiv_count"] == 16
            assert report["wave_score_aics"] == [32] + [24] * ((batch - 1) // 4)


@pytest.mark.parametrize("override", [
    {"v2_schedule": "stock"},
    {"input": "real"},
    {"history": 65536},
    {"resident": 32768},
    {"queries": 1},
    {"index_heads": 64},
    {"slot_case": "owner_stride"},
    {"follower_gather": True},
    {"service_output": True},
])
def test_w8_ineligible_case_uses_stock(override):
    config = configuration(["diagnose", "--operator", "lifetchv2", "--v2-schedule", "bs32-w8"])
    case = SimpleNamespace(**(vars(config) | dict(batch=32) | override))
    assert select_v2_schedule(case, A5_RESOURCES) == "stock"


def test_w8_requires_device_geometry():
    args = configuration(["diagnose", "--operator", "lifetchv2", "--v2-schedule", "bs32-w8"])
    args.batch = 32
    assert select_v2_schedule(args, dict(A5_RESOURCES, aiv=56, effective_aic=28)) == "stock"
    assert select_v2_schedule(args, A5_RESOURCES) == "bs32-w8"
    with pytest.raises(SystemExit):
        configuration(["bench", "--v2-schedule", "bs32-w8"])


def test_w8_timeline_uses_the_bound_post_owner_and_lane():
    trace = []
    for index, group in enumerate(W8_POST_OWNERS):
        tick = 10 + index * 30
        trace.append([
            [tick, tick + 1, tick + 2, tick + 3, tick + 4, tick + 5, tick + 6, tick - 1, tick,
             0, 0, 0, 0, tick + 3, 61 - 4 * group + query, 0]
            for query in range(4)
        ])
    visible = [[131072] * 4] * 32
    detail = v2_timeline(trace, visible, [266] * 32, 4, 7, W8_POST_OWNERS)
    assert len(detail["rounds"]) == 8
    assert detail["rows"][22]["service"] == 7
    assert detail["rows"][22]["post_aivs"] == [36, 37, 38, 39]
    trace[22][0][14] = 0
    with pytest.raises(ValueError, match=r"request 23 Post group 7 ran on AIVs"):
        v2_timeline(trace, visible, [266] * 32, 4, 7, W8_POST_OWNERS)
