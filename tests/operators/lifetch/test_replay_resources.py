# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import execution
from execution import create_kvaf_runtime
from reporting import atomic_json
from workloads import configuration


@pytest.mark.parametrize(
    "transport,workers,get_jettys,expected_put",
    [("urma", 2, 2, 2), ("urma", 40, 2, 2), ("urma", 32, 4, 2),
     ("urma", 32, 5, 2), ("ubmem", 2, None, None)],
)
def test_replay_put_and_get_have_separate_jetty_budgets(transport, workers, get_jettys, expected_put):
    sdk = SimpleNamespace(
        PutExecutionConfig=lambda *args: args, GetExecutionConfig=lambda *args: args,
        ExecutionResources=dict, NpuRuntime=dict,
    )
    extra = {"get_jettys": get_jettys} if get_jettys in (4, 5) else {}
    runtime = create_kvaf_runtime(sdk, "get.o", "put.o", 656, 128, 0, workers, transport, **extra)
    for path, budget in (("put", expected_put), ("get", get_jettys)):
        (entry,) = runtime[path + "_resources"]
        config, resources = entry
        assert config == runtime["default_" + path]
        expected = {"cores": workers, "kernel_path": path + ".o"}
        if budget is not None:
            expected["jettys"] = budget
        assert resources == expected


@pytest.mark.parametrize("extra", [("--transport", "ubmem"), ("--index-heads", "64")])
def test_wide_synthetic_bench_rejects_unsupported_transport_and_heads(extra):
    with pytest.raises(SystemExit, match="2"):
        configuration(["bench", "--batches", "20,24,28,32", *extra])


def test_wide_synthetic_bench_splits_misses_and_preserves_put_payload(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "kvaf", SimpleNamespace(
        __file__=str(tmp_path / "build-npu/python/kvaf/__init__.py"),
    ))
    config = configuration([
        "bench", "--batches", "1,2,4,8,16,20,24,28,32", "--miss-percent", "5,10",
        "--history", "8192", "--resident", "4096", "--kvaf-root", str(tmp_path),
    ])
    calls = []

    def fail_worker(code):
        raise AssertionError(f"Synthetic worker exited with {code}")

    def check_path(config, directory, sequence, pages, *, fused, shared_pool):
        assert shared_pool is None
        batch = next(iter(sequence)).geometry["batch"]
        row = batch - 1
        put_payload = pages.page_payload([pages.page_indices[row, 0]])
        np.testing.assert_array_equal(pages.token_payload(row, [0, 127]), put_payload[[0, 127]])
        calls.append((config.miss_percent, batch, fused))
        return dict(correctness="PASS", all_rounds={})

    monkeypatch.setattr(execution, "run_path", check_path)
    monkeypatch.setattr(execution.os, "_exit", fail_worker)
    source = tmp_path / "config.json"
    atomic_json(source, {name: str(value) if isinstance(value, Path) else value
                         for name, value in vars(config).items()})
    assert execution.run_config(source) == 0
    assert calls == [(miss, batch, fused) for miss in (5, 10)
                     for batch in config.batches for fused in (False, True)]
