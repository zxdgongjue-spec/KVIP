"""Package boundaries, shared workspace ABI and current-source build contracts."""

import importlib
from pathlib import Path
import ctypes
import shutil
import struct
import subprocess
from types import SimpleNamespace

import pytest

from kvip.operators.lifetch.terminal import TerminalLeaseBinding
from kvip.operators.lifetch.tiling import RuntimeShape

ROOT = Path(__file__).resolve().parents[2]


def test_diagnostic_forward_uses_zero_window_binding_budget(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tests/operators/lifetch/support"))
    from execution import StreamingForward
    from kvip.operators.lifetch.forward import LIFetchForward

    def init(self, binding, update, *, q_workers):
        self.prefetch_limit = binding.prefetch_limit
        self.q_workers = q_workers

    monkeypatch.setattr(LIFetchForward, "__init__", init)
    forward = StreamingForward(SimpleNamespace(rounds=0, prefetch_limit=0), object(), q_workers=2)
    assert forward.prefetch_limit == 0
    assert forward.q_workers == 2


def test_public_and_legacy_imports_share_implementation():
    import kvip
    from kvip.operators.lifetch.forward import LIFetchForward
    from kvip.operators.lifetch.workspace import LIFetchWorkspace
    from kvip.adapters.vllm.inputs import QueryInputs

    assert kvip.LIFetch is LIFetchForward
    assert kvip.FusedWorkspace is kvip.LIFetchWorkspace is LIFetchWorkspace
    assert kvip.FusedQueryInputs is kvip.QueryInputs is QueryInputs
    for old, new, symbol in (
        ("fused_inputs", "adapters.vllm.inputs", "FusedQueryInputs"),
        ("fused_workspace", "operators.lifetch.workspace", "FusedWorkspace"),
        ("pipeline", "operators.lifetch.forward", "FusedForward"),
        ("_lifetch.launch", "operators.lifetch.binding", "RotatingLaunch"),
    ):
        legacy = importlib.import_module("kvip." + old)
        current = importlib.import_module("kvip." + new)
        assert legacy is current
        assert getattr(legacy, symbol) is not None
    assert not (ROOT / "python/kvop").exists()


def test_workspace_spec_matches_all_reserved_buffers():
    import torch
    from kvip.operators.lifetch.workspace import LIFetchWorkspace, rotation_spec
    from kvip.operators.lifetch.geometry import li_geometry, final_aivs

    for batch in (1, 8, 16):
        workspace = LIFetchWorkspace(
            torch,
            batch=batch,
            history=4096,
            aics=32,
            windows=8,
            device=torch.device("cpu"),
            pin_memory=False,
            index_heads=32,
        )
        workspace.allocate_rotation(torch, batch=batch, history=4096, resident=2048, aics=32, windows=8)
        geo = li_geometry(batch, intermediate_fetches=8)
        spec = rotation_spec(
            batch, 4096, 2048, final_aivs(batch), geo["intermediate_fetches"], geo["service_aivs_per_window"], 1216
        )
        spec["events"] = ((1, 2 * geo["rotating_aic"], 128), "uint8")
        assert workspace.scratch.keys() == spec.keys()
        for name, (shape, dtype) in spec.items():
            assert tuple(workspace.scratch[name].shape) == shape
            assert workspace.scratch[name].dtype == getattr(torch, dtype)


def test_build_cache_reuses_and_rebuilds_current_sources(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from kvip.runtime import build

    source = tmp_path / "csrc/operators/lightning_indexer_with_fetch"
    source.mkdir(parents=True)
    selector = source.parent / "lidu/op_kernel/hot_slot_selection.h"
    selector.parent.mkdir(parents=True)
    selector.write_text("// shared LIDU selector\n")
    kernel = source / "prefetch.h"
    kernel.write_text("// baseline kernel\n", encoding="utf-8")
    headers = tmp_path / "kvaf-headers"
    headers.mkdir()
    header = headers / "kvaf_batch_get_device.h"
    header.write_text("// baseline interface\n", encoding="utf-8")
    monkeypatch.setattr(build, "__file__", str(tmp_path / "python/kvip/runtime/build.py"))
    commands = []

    def compile_libraries(command, **kwargs):
        commands.append(command)
        if command[1] == "--build":
            directory = Path(command[2])
            for name in ("libv9_bridge.so",):
                (directory / name).write_bytes(b"test library")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(build.subprocess, "run", compile_libraries)
    options = dict(cache_dir=tmp_path / "cache", cann=tmp_path / "cann", headers=headers, soc="Ascend950PR_9599")
    original = build.build_libraries(**options)
    assert build.build_libraries(**options) == original
    assert len(commands) == 2

    kernel.write_text("// optimized kernel\n", encoding="utf-8")
    optimized = build.build_libraries(**options)
    assert optimized != original
    assert all(path.is_file() for path in optimized)

    header.write_text("// updated interface\n", encoding="utf-8")
    updated = build.build_libraries(**options)
    assert updated != optimized
    assert all(path.is_file() for path in updated)
    assert len(commands) == 6

    selector.write_text("// updated shared LIDU selector\n")
    assert build.build_libraries(**options) != updated
    assert len(commands) == 8


def test_actual_operator_cmake_resolves_relocated_sources(tmp_path):
    import subprocess

    cann = tmp_path / "cann"
    module = cann / "compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
    module.parent.mkdir(parents=True)
    module.write_text(
        "function(ascendc_library)\n add_library(${ARGV})\nendfunction()\n"
        "function(ascendc_include_directories)\n target_include_directories(${ARGV})\nendfunction()\n"
        "function(ascendc_compile_options)\nendfunction()\n"
        "add_library(host_intf_pub INTERFACE)\nadd_library(ascendcl INTERFACE)\n"
    )
    headers = tmp_path / "headers"
    headers.mkdir()
    (headers / "kvaf_batch_get_device.h").touch()
    source = ROOT / "csrc/operators/lightning_indexer_with_fetch"
    subprocess.run(
        [
            "cmake",
            "-S",
            str(source),
            "-B",
            str(tmp_path / "build"),
            f"-DASCEND_CANN_PACKAGE_PATH={cann}",
            f"-DKVAF_INCLUDE={headers}",
        ],
        check=True,
        capture_output=True,
    )
    includes = [
        source / "include",
        source / "op_kernel",
        source / "op_kernel/indexer",
        ROOT / "tests/operators/lifetch",
    ]
    import re

    for cpp in source.rglob("*"):
        if cpp.suffix not in (".cpp", ".h"):
            continue
        for include in re.findall(r'^#include "([^"]+)"', cpp.read_text(), re.M):
            if include in (
                "api.h",
                "context.h",
                "runtime_shape.h",
                "prefetch.h",
                "resolver.h",
                "index_cache_update.h",
            ):
                assert any((folder / include).is_file() for folder in [cpp.parent, *includes]), (cpp, include)


def test_ubmem_previous_import_paths_resolve_to_merged_modules():
    from kvip.adapters.ubmem import UbmemLease as old_lease
    from kvip.adapters.kvaf import UbmemLease
    from kvip.adapters.vllm.ubmem_binding import bind_selectors as old_bind, prepare_workspace as old_prepare
    from kvip.adapters.vllm.binding import bind_selectors, prepare_workspace

    assert old_lease is UbmemLease
    assert old_bind is bind_selectors
    assert old_prepare is prepare_workspace


def test_terminal_aivs_own_queues_and_rebind_output():
    import struct
    import pytest
    from kvip.operators.lifetch.terminal_queues import bind_queues, terminal_queue_count, wqe_template

    def view(i):
        words = [0] * 48
        words[6:8] = [0xABCDEF, 0x98765432]
        words[12] = 0xDEADBEEF
        words[14:18] = [0x100000 + i * 4096, 0x12, 0x200000 + i * 128, 0x3F]
        words[19:22] = [8192, 0xF1234567, 64]
        words[22:26] = [1, 2, 3, 4]
        words[26:30] = [0x300000 + i * 4096, 0x3F, 0x400000 + i * 128, 0x3F]
        return dict(
            entity_address=0x120000100000 + i * 192,
            queue_address=0x120000200000 + i * 64,
            output_address=0x123456789ABC,
            entity_bytes=struct.pack("<48I", *words),
        )

    for batch in range(1, 33):
        count = terminal_queue_count(batch)
        bindings = bind_queues(batch, [view(i) for i in range(count)], 656)
        assert {b.view for b in bindings} == set(range(count))
        assert count <= 64
        for row in range(batch):
            q1, q2, q3, q4 = (item.view for item in bindings[row * 4 : row * 4 + 4])
            assert q1 == row * 2
            if batch > 16:
                assert q1 == q3 and q2 == q4 and q1 != q2
            else:
                assert len({q1, q2, q3, q4}) == 4
    v = view(0)
    a = wqe_template(v["entity_bytes"], v["output_address"], 656)
    assert a[12:18] == (656, 0xDEADBEEF, 0x56789ABC, 0x1234, 0, 8192)
    assert a[18:20] == (0, 0)  # Live queue heads must not be captured.
    b = wqe_template(v["entity_bytes"], 0x130012345678, 656)
    assert a[14:16] != b[14:16] and a[:14] + a[16:] == b[:14] + b[16:]
    for offset in (7, 8, 13, 14):
        views = [view(i) for i in range(5)]
        words = list(struct.unpack("<24Q", views[1]["entity_bytes"]))
        words[offset] = struct.unpack("<24Q", views[0]["entity_bytes"])[offset]
        views[1]["entity_bytes"] = struct.pack("<24Q", *words)
        with pytest.raises(ValueError, match="exclusive"):
            bind_queues(1, views, 656)


@pytest.mark.parametrize("waves", [1, 2])
def test_parallel_terminal_same_graph_accounting(waves):
    from diagnostics import account, decode_terminal_timeline
    from performance import split_graph_invocations

    events = [dict(name="replay", ph="X", ts=0, dur=100)]
    for origin in (1, 41):
        for index, (name, duration) in enumerate(
            (("v9_li_kernel_0", 5), ("v9_li_kernel_1_1", 5), ("v9_li_kernel_2_2", 5), ("v9_parallel_terminal_0", 15))
        ):
            events.append(dict(name=name, ph="X", cat="kernel", ts=origin + index * 5, dur=duration))
        if waves == 2:
            events.append(dict(name="v9_parallel_terminal_0", ph="X", cat="kernel", ts=origin + 32, dur=5))
    terminal_us = 15 + (5 if waves == 2 else 0)
    accounting = account(events, "replay", 100, full=True, fused_final=True)
    assert accounting["stages_us"] == {"li": 30, "topk_resolve_update": 2 * terminal_us}
    result = split_graph_invocations(accounting, 2)
    assert len(result["samples"]) == 2
    for sample in result["samples"]:
        assert sample["stages_us"]["topk_resolve_update"] == terminal_us
        assert sample["inter_kernel_gap_us"] == (2 if waves == 2 else 0)
    t = [0] * 32
    for index, slot in enumerate((0, 1, 2, 3, 11, 7, 4, 5, 8, 26, 16, 24, 17, 10), 1):
        t[slot] = index * 1000
    timeline = decode_terminal_timeline([[t, t, t, t]], 1000)
    assert len(timeline["cores"]) == 4
    assert timeline["observed_span_us"] == 13
    for core in timeline["cores"]:
        assert sum(s["duration_us"] for s in core["stages"]) == core["duration_us"]
    t[25] = (t[16] + t[24]) // 2
    stages = decode_terminal_timeline([[t, t, t, t]], 1000)["cores"][0]["stages"]
    joins = [(s["name"], s["duration_us"]) for s in stages if s["name"].endswith("CQ_join")]
    assert joins == [("prefetch_CQ_join", 0.5), ("final_CQ_join", 0.5)]


def test_parallel_forward_uses_live_stream_without_rebinding(monkeypatch):
    from types import SimpleNamespace
    from kvip.operators.lifetch.forward import LIFetchForward
    from kvip.operators.lifetch.streaming import StreamingLIFetchForward

    calls = []
    forward = LIFetchForward.__new__(LIFetchForward)
    forward.bindings = SimpleNamespace(data_ptr=lambda: 101)
    forward.terminal = SimpleNamespace(workspace=SimpleNamespace(data_ptr=lambda: 202))
    forward.shape_pointer = 303
    stream = SimpleNamespace(npu_stream=404)
    forward.rotating = SimpleNamespace(owner=SimpleNamespace(lease=SimpleNamespace(check_stream=lambda: stream)))
    forward.terminal_function = lambda *args: calls.append(args) or 0
    forward()
    stream.npu_stream = 405
    forward()
    assert calls == [(101, 202, 404, 303), (101, 202, 405, 303)]
    forward.terminal = None
    monkeypatch.setattr(StreamingLIFetchForward, "__call__", lambda self: calls.append("legacy"))
    forward()
    assert calls[-1] == "legacy"


def test_terminal_counts_do_not_invent_retired_admission_identities():
    import numpy as np
    from diagnostics import algorithm_counts
    from correctness import transfer_coverage

    mapping = np.full((1, 4096), -1, dtype=np.int32)
    selected = np.tile(np.arange(2048), (1, 4, 1))
    rows = np.zeros((1, 256), dtype=np.uint32)
    rows[0, 9] = rows[0, 16] = 2
    rows[0, 247] = 3
    posts = np.zeros((1, 4, 32), dtype=np.int32)
    posts[0, 0, 0] = 3
    result = algorithm_counts(mapping, selected, rows, posts, 2048, 4, admission_records=False)
    assert result["totals"]["prefetch"] == 2 and result["totals"]["final"] == 3
    assert result["totals"]["unused_prefetch"] is None
    assert result["requests"][0]["windows"][0]["unused"] is None
    slots = np.array([[1, 2, 2048, 2049, 2050]])
    coverage = transfer_coverage(posts, [], np.arange(2048)[None], 8192, 4096, allocated_slots=slots, prior_counts=[2])
    assert coverage[0]["final"] == 3 and coverage[0]["fallback_slots"] == 3


def test_terminal_admission_snapshot_restores_unused_without_stale_entries():
    from types import SimpleNamespace
    import numpy as np
    import torch
    from diagnostics import algorithm_after

    rows = torch.zeros((1, 256), dtype=torch.int32)
    rows[0, 9] = 2
    rows[0, 16:18] = 1
    rotating = SimpleNamespace(
        runtime_shape=SimpleNamespace(batch=1, history=4096, resident=2048, tokenBytes=656),
        mapping=torch.full((1, 4096), -1, dtype=torch.int32),
        rows=rows,
        final_posts=torch.zeros((1, 4, 32), dtype=torch.int32),
        rounds=4,
        arguments=[None] * 9 + [torch.arange(2048, dtype=torch.int32).repeat(1, 4, 1)],
        parallel_terminal=True,
    )
    before = dict(
        hot_valid=np.ones((1, 2048), dtype=np.int32),
        reserved_hot=np.full((1, 2048), -1),
        lru_slots=np.arange(2048)[None],
    )
    admissions = np.array([[1, 3000]], dtype=np.int32)
    result = algorithm_after(rotating, before, admissions=admissions)
    assert result["totals"]["unused_prefetch"] == 1
    assert [w["unused"] for w in result["requests"][0]["windows"]][:2] == [0, 1]
    rows[0, 9] = 1
    rows[0, 17] = 0
    assert algorithm_after(rotating, before, admissions=admissions)["totals"]["unused_prefetch"] == 0
    rows[0, 9] = 2
    assert "error" in algorithm_after(rotating, before, admissions=np.array([[1, 1]]))


@pytest.mark.parametrize("paired", [False, True])
def test_terminal_transfer_scopes_use_separate_final_and_prefetch_completion(paired):
    import pytest
    import numpy as np
    from diagnostics import terminal_diagnostics

    t = [0] * 32
    order = ((0, 1, 2, 3, 6, 11, 15, 4, 12, 7, 26, 16, 8, 24, 17, 10) if paired
             else (0, 1, 2, 3, 11, 7, 15, 4, 5, 8, 26, 16, 24, 17, 10))
    t[31] = int(paired)
    for index, slot in enumerate(order, 10):
        t[slot] = index * 1000
    stamps = [[t.copy() for _ in range(4)]]
    stamps[0][0][20] = 2
    stamps[0][0][22] = 2
    rows = np.zeros((1, 256), dtype=np.int32)
    rows[0, 8:10] = [4, 2]
    posts = np.zeros((1, 4, 32), dtype=np.int32)
    posts[0, 0, 0] = 2
    event = np.zeros((1, 16), dtype=np.uint64)
    event[0, 0:2] = [1000, 2000]
    event[0, 10:12] = [2, 1500]
    dest = np.array([[10, 11, 12, 13]])
    result = terminal_diagnostics(stamps, rows, posts, event.view(np.uint8), dest, 1, 656, 1000)[0]
    assert result["final_get_bandwidth"]["bytes"] == 1312
    assert result["final_get_bandwidth"]["span_us"] == (t[24] - t[15]) / 1000
    assert result["prefetch_bandwidth"]["last_cycles"] == t[17]
    assert result["prefetch_services"][0]["posted_count"] == 2
    assert result["final_counts"][0]["conflict"] == 0
    trace = result["terminal_timeline"]["cores"]
    assert [core["aiv"] for core in trace] == ([0, 1, 0, 1] if paired else [0, 1, 2, 3])
    phases = [stage["name"] for stage in trace[0]["stages"]]
    assert (phases.index("WQE_and_publish") < phases.index("output")) == paired
    dest[0, 2] = 10
    with pytest.raises(ValueError, match="overlap"):
        terminal_diagnostics(stamps, rows, posts, event.view(np.uint8), dest, 1, 656, 1000)

    rows.fill(0)
    posts.fill(0)
    stamps[0][0][20] = 0
    event.fill(0)
    empty = terminal_diagnostics(stamps, rows, posts, event.view(np.uint8), dest, 1, 656, 1000)[0]
    for scope in ("prefetch_bandwidth", "final_get_bandwidth", "combined_observed_bandwidth"):
        assert empty[scope]["bytes"] == 0 and empty[scope]["GBps"] is None


def test_diagnostic_levels_share_order_statistics_and_keep_raw_records():
    import copy
    from diagnostics import level_one_tables, level_two_tables, metric_distribution

    assert metric_distribution([1, None, 3]) == [2, 2, 2.8, 2.98, 1, 3, 2, 3]
    assert metric_distribution([None]) == [None] * 6 + [0, 1]
    assert metric_distribution([5])[1:4] == [None] * 3
    accounting = dict(
        stages_us={"li": 10, "topk_resolve_update": 20},
        inter_kernel_gap_us=1,
        boundary_residual_us=2,
        overlap_us=0,
        kernel_span_us=31,
        event_us=33,
    )
    request = dict(
        request=0,
        initial_hot_valid=100,
        selected_unique=2048,
        initial_cold=5,
        prefetch=4,
        final=2,
        KV_read_bytes=3936,
        unused_prefetch=None,
        windows=[dict(window=1, posted=4, bytes=2624, unused=None, cumulative_posted=4, cumulative_unused=None)],
        queries=[dict(query=1, unique=2048, cross_q_duplicate=0, new_unique=2048, initial_local=2043, final_posted=2)],
    )
    samples = []
    for i, duration in enumerate((10, 30)):
        phase = dict(
            name="TopK",
            start_us=0,
            end_us=duration,
            duration_us=duration,
            start_cycles=1000,
            end_cycles=1000 + duration * 1000,
        )
        samples.append(
            dict(
                repeat=i,
                accounting=copy.deepcopy(accounting),
                algorithm=dict(requests=[copy.deepcopy(request)]),
                timeline=dict(
                    last_block=0,
                    observed_span_us=duration,
                    clock_mhz=1000,
                    cores=[
                        dict(
                            block=0,
                            role="terminal b0 Q1",
                            start_us=0,
                            end_us=duration,
                            duration_us=duration,
                            stages=[phase],
                        )
                    ],
                ),
                rank_progress=[[0, 1, 1, 50, 80, 1024]],
                final_get_bandwidth=dict(bytes=656, span_us=duration, GBps=656 / duration / 1000),
            )
        )
    result = dict(
        level=3,
        transport="urma",
        trace="COMPLETE",
        captures=[
            dict(path="fused", source="fixture.json", samples=samples, graph_accounting=accounting, graph_calls=2)
        ],
        unavailable=[],
        missing=[],
    )
    original = copy.deepcopy(result)
    outputs = [level_two_tables(dict(result, level=level)) for level in (1, 2, 3)]
    assert level_one_tables(result) == outputs[0]
    assert result == original
    for output in outputs:
        assert output.count("\nDemand and actual reads\n") == 1
        assert "Per-request counts" not in output and "repeat=" not in output
        assert "p90" in output and "p99" in output
        assert (
            output.index("Demand and actual reads")
            < output.index("\nStage distribution\n")
            < output.index("\nEffective bandwidth\n")
        )
        unused = next(line for line in output.splitlines() if "| Unused " in line)
        assert "| -" in unused and unused.rstrip().endswith("2")
    for output in outputs[1:]:
        assert (
            output.index("Demand and actual reads")
            < output.index("Window prefetch / unused")
            < output.index("Per-Q demand / repair")
        )
        assert "\nResolver phase breakdown\n" not in output
        assert "\nTerminal phase breakdown\n" in output
        assert "empty phase" in output
    assert "\nCore work / wait intervals\n" not in outputs[1]
    assert outputs[2].count("\nCore work / wait intervals\n") == 1
    assert outputs[2].index("Per-Q demand / repair") < outputs[2].index("Per-Q prefetch rank / progress")


def test_common_performance_report_keeps_event_and_profiler_separate(tmp_path):
    from reporting import timing_summary, comparison_row, save_summary

    timing = timing_summary([10, 30])
    timing.update(
        mean_us=25,
        profiler_mean_us=20,
        timing_protocol="one_profiled_graph",
        stage_mean_us={"li": 20},
        stage_samples_us={"li": [10, 30]},
        outside_invocations_mean_us=5,
    )
    row = comparison_row("bench/.", timing, timing, "PASS")
    save_summary(tmp_path, [row])
    text = (tmp_path / "summary.log").read_text()
    assert "Serial event mean" in text and "25.00" in text
    assert "Profiler invocation distribution" in text and "p90" in text and "28.00" in text
    assert "Profiler stages" in text and "between calls + event edges (graph average)" in text
    assert row["serial_p90_us"] == 28


def test_diagnostic_legacy_tables_and_source_rounds_remain_separate():
    from diagnostics import level_two_tables

    samples = []
    for source_round, duration in ((1, 10), (2, 90)):
        phase = dict(name="Q1.resolve", start_us=0, end_us=duration, duration_us=duration)
        samples.append(
            dict(
                source_round=source_round,
                accounting={},
                timeline=dict(
                    last_block=0,
                    observed_span_us=duration,
                    clock_mhz=1000,
                    cores=[
                        dict(
                            block=0,
                            role="resolver b0",
                            start_us=0,
                            end_us=duration,
                            duration_us=duration,
                            stages=[phase],
                        )
                    ],
                ),
                requests=[
                    dict(
                        batch=0,
                        producer=[dict(resolve=duration * 1000)],
                        core_timeline_raw=dict(clock_mhz=1000),
                        update=[0, 2000],
                        update_wait=[0, 0],
                    )
                ],
            )
        )
    result = dict(
        level=3,
        transport="urma",
        trace="COMPLETE",
        captures=[dict(path="fused", source="legacy.json", samples=samples)],
    )
    text = level_two_tables(result)
    assert text.count("\nResolver phase breakdown\n") == 1
    assert text.count("\nPer-Q resolver / update\n") == 1
    assert "\nLI TopK classification\n" not in text
    rows = [r for r in text.splitlines() if "| Q1-Q4 resolve us " in r]
    assert len(rows) == 2
    assert "10.00" in rows[0] and "90.00" in rows[1]
    assert all("| -" in r for r in rows)  # One sample per source round; no fabricated quantiles.


def test_lifetch_sequence_capacity_is_independent_of_resident_slots():
    import pytest
    from kvip.operators.lifetch.binding import LIFetchBinding
    from kvip.operators.lifetch.geometry import trigger_tokens
    from kvip.operators.lifetch_ubmem.build import UbmemGeometry

    for history in (211200, 524288, 524544):
        shape = UbmemGeometry(16, history, 131072, 32, 656, 32, 4, "Ascend950DT_9582")
        assert trigger_tokens(shape.batch, history, shape.resident, intermediate_fetches=4)[-1] == history
    with pytest.raises(ValueError, match="query_ends"):
        LIFetchBinding(None, None, [], None, batch=16, history=524544, resident=16384)
    for history, resident in ((524287, 16384), (524289, 16384), (524800, 16384), (524288, 131328)):
        # Bad dimensions must fail before any library or NPU allocation is needed.
        with pytest.raises(ValueError):
            LIFetchBinding(None, None, [], None, batch=16, history=history, resident=resident)
        with pytest.raises(ValueError):
            UbmemGeometry(16, history, resident, 32, 656, 32, 4, "Ascend950DT_9582")


def test_large_index_snapshot_workspace_is_sized_and_bound_per_request(monkeypatch):
    from types import SimpleNamespace

    import torch

    from kvip.operators.lifetch.streaming import StreamingLIFetchForward
    from kvip.operators.lifetch.tiling import RuntimeShape

    # Older CPU-only PyTorch lacks uint64; host pointers fit signed int64 here.
    if not hasattr(torch, "uint64"):
        monkeypatch.setattr(torch, "uint64", torch.int64, raising=False)

    library = SimpleNamespace(
        kvip_streaming_resolver_cores=lambda: 3,
        kvip_streaming_flag_count=lambda: 16,
        kvip_lifetch_streaming_forward=lambda *args: 0,
    )
    # Short histories previously reserved too little space for a full snapshot;
    # Long histories must reuse the already larger allocation without growing it.
    for history, resident in ((8192, 4096), (131328, 16384), (524544, 16384)):
        device = torch.device("cpu")
        dummy = torch.zeros(1, dtype=torch.int64)
        rotating = SimpleNamespace(
            device=device,
            runtime_shape=RuntimeShape(
                batch=2, history=history, resident=resident, indexHeads=32, aicCount=32, finalWorkers=4
            ),
            library=library,
            context=torch.zeros(352, dtype=torch.uint8),
            hot_valid=torch.zeros((2, resident), dtype=torch.int32),
            arguments=[dummy] * 15,
            lease=object(),
        )
        update = SimpleNamespace(device=device, bindings=torch.zeros(28, dtype=torch.int64), storage=[dummy] * 4)
        forward = StreamingLIFetchForward(rotating, update, torch, 1024, fused_final=True, q_workers=1)
        scratch = forward.dense_shadow
        assert scratch.shape == (2, max(history * 3, min(resident, 10240) * 2 * 19))
        assert scratch.stride(0) >= min(resident, 10240) * 2 * 19
        assert forward.workspace.view(torch.int64)[16].item() == scratch.data_ptr()
        scratch[0].fill_(11)
        scratch[1].fill_(22)
        assert scratch[0, -1].item() == 11
        assert scratch[1, 0].item() == 22


def test_fixed_score_geometry_and_binding(tmp_path):
    operator = ROOT / "csrc/operators/lightning_indexer_with_fetch"
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler required for fixed Q4 scheduling")
    source = tmp_path / "policy.cpp"
    source.write_text(
        """
#include "runtime_shape.h"
#include "../op_kernel/terminal/terminal_runtime_abi.h"
static_assert(terminal_runtime::WorkersPerRequest(1) == 4);
static_assert(terminal_runtime::WorkersPerRequest(16) == 4);
static_assert(terminal_runtime::WorkersPerRequest(17) == 2);
static_assert(terminal_runtime::WorkersPerRequest(32) == 2);
#include <cassert>
#include <initializer_list>
extern "C" uint32_t kvip_fixed_q4_reassign_cold_groups(const rotating::RuntimeShape* s) {
    return fixed_score_reassign::ColdGroups(*s);
}
extern "C" void prove_tiles() {
    for (uint32_t history : {65536u, 131072u, 131328u}) for (uint32_t batch : {1u, 2u}) {
        rotating::RuntimeShape shape{};
        shape.batch=batch; shape.history=history; shape.resident=16384;
        shape.indexHeads=32; shape.aicCount=32; shape.splitQ=1; shape.tokenBytes=656;
        shape.rounds=rotating::kAutoWindows;
        assert(!rotating::PrepareShape(&shape));
        assert(fixed_score_reassign::ColdGroups(shape) == batch * 16);
        assert(shape.rounds == 0);
    }
    for (uint32_t batch : {1u, 2u, 4u, 8u}) {
        const uint32_t parts = fixed_score::GroupsPerRow(batch) / 2;
        for (uint32_t n = 0; n <= 1025; ++n) {
            uint32_t next = 128;
            for (uint32_t p = 0; p < parts; ++p) {
                auto range = fixed_score::Split(128, 128+n, p, parts);
                assert(range.begin == next && range.end >= range.begin);
                assert(range.end - range.begin >= n / parts);
                assert(range.end - range.begin <= (n + parts-1) / parts);
                next = range.end;
            }
            assert(next == 128+n);
        }
    }
}
"""
    )
    lib = tmp_path / "policy.so"
    subprocess.run([compiler, "-std=c++17", "-shared", "-fPIC", "-I", str(operator / "include"),
                    "-I", str(operator / "op_kernel/indexer"), str(source), "-o", str(lib)], check=True)
    library = ctypes.CDLL(str(lib))
    library.prove_tiles()

    class Tensor:
        def __init__(self, dims=None, data=None):
            self.dims, self.data = dims, data

        def data_ptr(self):
            return id(self)

    torch = SimpleNamespace(
        zeros=lambda dims, **kw: Tensor(dims),
        empty=lambda dims, **kw: Tensor(dims),
        tensor=lambda data, **kw: Tensor(data=data),
        int32=None, int64=None, uint8=None,
    )
    shapes = [
        (1, 131072, 16), (2, 131072, 32), (4, 131072, 32), (8, 131072, 32),
        (16, 131072, 0), (4, 131328, 32), (1, 65536, 16), (2, 65536, 32),
    ]
    for batch, history, expected in shapes:
        shape = RuntimeShape()
        for key, value in dict(batch=batch, history=history, resident=16384, aicCount=32,
                               indexHeads=32, splitQ=1, rounds=min(4, batch*2),
                               liCores=batch*2, finalWorkers=4, tokenBytes=656,
                               serviceAics=(batch+1)//2, serviceLanes=2*((batch+1)//2)).items():
            setattr(shape, key, value)
        lease = object.__new__(TerminalLeaseBinding)
        lease.rotating = SimpleNamespace(runtime_shape=shape, torch=torch, device=None, library=library)
        lease.args, lease.templates = Tensor(), Tensor()
        lease.attach_workspace(SimpleNamespace(rotating=lease.rotating, workspace=Tensor()))
        fields = struct.unpack("<6Q2I9Q", bytes(lease.workspace.data))
        if expected:
            assert lease.fixed_score_ready.dims == (2 * expected, 32)
            assert fields[11] == lease.fixed_score_ready.data_ptr()
            assert fields[13] == lease.window_q1_scratch.data_ptr()
        else:
            assert lease.fixed_score_ready is None
            assert fields[11] == fields[13] == 0


def test_disjoint_windows_return_key_bank_and_keep_query(tmp_path):
    """Run the production range loop against a model of the cube's two-tile K loads."""
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler required for native LI scheduling")
    operators = ROOT / "csrc/operators"
    indexer = operators / "lightning_indexer_with_fetch/op_kernel/indexer/indexer.h"
    native = indexer.read_text()
    start = native.index("template <typename QLIT>\n__aicore__ inline void QuantLightningIndexerKernel<QLIT>::ScanSequenceHalf(")
    end = native.index("\n#if !V9_UBMEM\n}\n\n// Score the recent range", start)
    source = tmp_path / "bank.cpp"
    source.write_text(
        r"""
#include <algorithm>
#include <cassert>
#include <initializer_list>
#include "runtime_shape.h"
#include "coverage_rank.h"
namespace rotating {
#include "sequence_schedule.h"
}
#define __aicore__
#define V9_UBMEM 0
#define KVIP_FIXED_SCORE_SHARDS 1
#define ASCEND_IS_AIC (true)
namespace QLICommon {

struct ConstInfo { static constexpr unsigned BUFFER_SIZE_BYTE_32B=32; };
inline unsigned Align(unsigned size, unsigned quantum) { return (size + quantum - 1) / quantum * quantum; }
struct RunInfo {
    unsigned loop, s2Idx, kScaleLoop, bN2Idx, gS1Idx;
    uint64_t tensorKeyOffset, tensorKeyScaleOffset;
    unsigned actualSingleProcessSInnerSize, actualSingleProcessSInnerSizeAlign;
    bool isAllLoopEnd;
    bool isFirstS2InnerLoop, isLastS2InnerLoop, reuseQuery=false, retainQuery=false;
};
}
struct Cube {
    unsigned history, begin=0, end=0, loads=0, releases=0;
    bool occupied=false;
    unsigned partialTile=0, partialSize=128;
    void ComputeMm1(const QLICommon::RunInfo& i) {
        assert(i.tensorKeyOffset == uint64_t(i.s2Idx) * 128 * 64);
        assert(i.tensorKeyScaleOffset == i.s2Idx * 128);
        const unsigned size = i.s2Idx == partialTile ? partialSize : 128;
        assert(i.actualSingleProcessSInnerSize == size);
        assert(i.actualSingleProcessSInnerSizeAlign == QLICommon::Align(size, 32));
        if (!occupied || i.s2Idx < begin || i.s2Idx >= end) {
            // A cache miss needs the current KEY_MTE1_MTE2 credit.
            assert(!occupied);
            begin=i.s2Idx;
            end=std::min(history, begin+2);
            occupied=true;
        }
        if (i.s2Idx+1 == end || i.isLastS2InnerLoop) occupied=false;
        if (i.isFirstS2InnerLoop && !i.reuseQuery) ++loads;
        if (i.isLastS2InnerLoop && !i.retainQuery) ++releases;
    }
};
constexpr unsigned BalancedKScaleTiles = 32;
struct ScoreConfig { static constexpr unsigned kScaleTiles=4; };
template<class QLIT> struct QuantLightningIndexerKernel {
    struct { unsigned s2Start, bN2End=0, gS1End=0, s2End=0; } splitCoreInfo;
    struct { unsigned s2LoopEnd, validS2Len, actS2Size=8192, s2BasicSizeTail=128; } tempLoopInfo;
    struct { unsigned kHeadNum=1, headDim=64; } constInfo;
    Cube matmulService{};
    bool fixedReady_ = true;
    bool tuneHotScore_ = false;
    rotating::RuntimeShape runtimeShape_{};
    struct { void ProcessVec1(QLICommon::RunInfo, unsigned, bool, bool) {} } vectorService;
    static constexpr unsigned S2_BASE_SIZE=128;
    void CalcRunInfo(unsigned, unsigned tile, QLICommon::RunInfo& out, unsigned, unsigned) {
        out = {};
        out.tensorKeyOffset = uint64_t(tile) * S2_BASE_SIZE * constInfo.headDim;
        out.tensorKeyScaleOffset = tile * S2_BASE_SIZE;
    }
    void ScanSequenceHalf(unsigned,unsigned,unsigned,unsigned&,unsigned&,bool,bool=false,bool=false);
};
"""
        + native[start:end] + "\n}\n"
        + r"""
int main() {
    // A disjoint recent range can reuse the same Q after the hot range.
    QuantLightningIndexerKernel<ScoreConfig> recent;
    recent.matmulService.history = 32;
    unsigned loop = 0, scale = 0;
    recent.ScanSequenceHalf(0, 3, 0, loop, scale, false);
    assert(!recent.matmulService.occupied && !recent.matmulService.releases);
    recent.tempLoopInfo.actS2Size = 20 * 128 + 37;
    recent.tempLoopInfo.s2BasicSizeTail = 37;
    recent.matmulService.partialTile = 20;
    recent.matmulService.partialSize = 37;
    recent.ScanSequenceHalf(20, 21, 0, loop, scale, true);
    assert(!recent.matmulService.occupied && recent.matmulService.loads == 1 && recent.matmulService.releases == 1);
    QuantLightningIndexerKernel<ScoreConfig> tunedHot;
    tunedHot.tuneHotScore_ = true;
    tunedHot.matmulService.history = 64;
    loop = scale = 0;
    tunedHot.ScanSequenceHalf(3, 36, 0, loop, scale, false);
    assert(loop == 33 && scale == 2 && !tunedHot.matmulService.occupied);
    tunedHot.ScanSequenceHalf(45, 48, 0, loop, scale, true);
    assert(scale == 3 && tunedHot.matmulService.loads == 1 && tunedHot.matmulService.releases == 1);
    for (unsigned batch : {1u,4u,8u,14u,15u,16u,23u,26u,32u}) {
        rotating::RuntimeShape shape{};
        shape.batch=batch; shape.history=131072; shape.resident=16384;
        shape.indexHeads=32; shape.aicCount=32; shape.splitQ=1; shape.tokenBytes=656;
        assert(!rotating::PrepareShape(&shape) && rotating::UseBalancedScore(shape));
        for (bool varied : {false,true}) {
            unsigned total = 0, tiles[32]{}, load[32]{};
            for (unsigned row = 0; row < batch; ++row) {
                tiles[row] = varied ? 7 + row * 29 : 896;
                total += tiles[row];
            }
            unsigned start = 0;
            for (unsigned row = 0; row < batch; ++row) {
                unsigned previous = 0;
                for (unsigned core = 0; core < 32; ++core) {
                    const auto begin = rotating::ScoreBoundary(total, 32, core, start, tiles[row]);
                    const auto end = rotating::ScoreBoundary(total, 32, core + 1, start, tiles[row]);
                    assert(begin == previous && end >= begin && end <= tiles[row]);
                    assert(end == tiles[row] || end % 16 == 0);
                    load[core] += end - begin;
                    previous = end;
                }
                assert(previous == tiles[row]);
                start += previous;
            }
            for (auto work : load) assert(work <= (total + 31) / 32 + 16);
        }
    }
    for (unsigned batch : {16u,32u}) {
        rotating::RuntimeShape shape{};
        shape.batch=batch; shape.history=131072; shape.resident=16384;
        shape.indexHeads=32; shape.aicCount=32; shape.splitQ=1; shape.tokenBytes=656;
        shape.rounds=rotating::kAutoWindows;
        assert(!rotating::PrepareShape(&shape));
        assert(shape.rounds == (batch == 16 ? 3 : 4));
        assert(shape.serviceLanes == (batch == 16 ? 20 : 16));
        assert(shape.batchedRows == 1 && shape.scanTokens == 23808);
        assert(shape.postGroups == (batch == 16 ? 1 : 2));
        shape.rounds = 16;
        shape.serviceAics = 0;
        assert(!rotating::PrepareShape(&shape));
        assert(shape.serviceLanes == 4 && shape.postGroups == 4);
        assert(shape.postThreads == 128 && shape.postBank == 120);
    }
    // A later producer can publish while the preceding producer is still
    // writing. Re-reading the same frontier must consume zero tiles.
    const rotating::BalancedScoreSlice first{0, 16}, second{16, 32};
    auto range = rotating::PublishedBalancedSlice(first, 8, 8, 8);
    assert(range.begin == 0 && range.end == 0);
    range = rotating::PublishedBalancedSlice(second, 0, 10, 0);
    assert(range.begin == 16 && range.end == 26);
    range = rotating::PublishedBalancedSlice(second, 0, 10, 10);
    assert(range.begin == 26 && range.end == 26);
    range = rotating::PublishedBalancedSlice(second, 0, 16, 10);
    assert(range.begin == 26 && range.end == 32);
    assert(rotating::BalancedWindowTiles(701, 4, 0) == 0);
    assert(rotating::BalancedWindowTiles(701, 4, 1) == 233);
    assert(rotating::BalancedWindowTiles(701, 4, 2) == 467);
    assert(rotating::BalancedWindowTiles(701, 4, 3) == 701);
    // Producer 1 can finish while producer 0 has not published. The next
    // sample consumes only new tiles, and the final sample fills the gap.
    const unsigned frontiers[][2] = {{0, 29}, {11, 32}, {16, 32}};
    unsigned consumed[2]{}, visits[32]{};
    for (const auto& frontier : frontiers) {
        for (unsigned core = 0; core < 2; ++core) {
            const auto slice = core ? second : first;
            const auto delta = rotating::PublishedBalancedSlice(slice, slice.begin, frontier[core], consumed[core]);
            for (unsigned tile = delta.begin; tile < delta.end; ++tile) {
                assert(tile < frontier[core] && ++visits[tile] == 1);
            }
            consumed[core] = frontier[core];
        }
    }
    for (unsigned visit : visits) assert(visit == 1);
    for (unsigned batch : {17u,20u,24u,28u,32u}) {
        for (unsigned windows : {0u,1u,2u,4u,7u,rotating::kAutoWindows}) {
            rotating::RuntimeShape shape{};
            shape.batch=batch; shape.history=131072; shape.resident=16384;
            shape.indexHeads=32; shape.aicCount=32; shape.splitQ=1; shape.tokenBytes=656;
            shape.rounds=windows;
            assert(!rotating::PrepareShape(&shape) && rotating::UseBalancedScore(shape));
            assert(shape.rounds == (windows == rotating::kAutoWindows ? 4 : windows));
            windows = shape.rounds;
            assert(!shape.splitQ && shape.liCores == batch && shape.finalWorkers == 4);
            unsigned begin = shape.resident / 128;
            for (unsigned epoch = 1; epoch <= rotating::SequenceSegments(shape); ++epoch) {
                const unsigned end = rotating::SingleShardColdEnd(shape, epoch);
                assert(end > begin && end <= shape.history / 128);
                if (epoch < windows)
                    assert(end == shape.resident/128 + 896 * epoch / (windows - 1));
                begin = end;
            }
            assert(begin == shape.history/128);
        }
    }
    const unsigned expectedRounds[] = {0, 0, 0, 1, 3};
    const unsigned expectedGroupsPerRow[] = {16, 16, 8, 4, 2};
    const unsigned expectedTriggers[][3] = {{}, {}, {}, {0}, {0,57344,114688}};
    unsigned batchIndex = 0;
    for (unsigned batch : {1u,2u,4u,8u,16u}) {
        constexpr unsigned history = 131072;
        rotating::RuntimeShape s{};
        s.batch=batch; s.history=history; s.resident=16384; s.indexHeads=32; s.aicCount=32;
        s.rounds=rotating::kAutoWindows; s.splitQ=1; s.tokenBytes=656;
        assert(!rotating::PrepareShape(&s));
        assert(s.rounds == expectedRounds[batchIndex]);
        assert(rotating::UseSequenceSplit(s));
        const auto groups = fixed_score_reassign::ColdGroups(s);
        const auto parts = groups ? groups / (2 * batch) : 1;
        assert(2 * parts == expectedGroupsPerRow[batchIndex]);
        unsigned visits[history / 128]{};
        const auto half = rotating::SequenceHalfWindow(s) / 128;
        const auto segments = rotating::SequenceSegments(s);
        assert(segments == (s.rounds > 1 ? s.rounds - 1 : 1));
        for (unsigned epoch = 0; epoch < s.rounds; ++epoch)
            assert(rotating::SequenceWindowEnd(s.history, s.resident, half * 128, epoch) == s.resident + expectedTriggers[batchIndex][epoch]);
        ++batchIndex;
        for (unsigned side=0; side<2; ++side) for (unsigned p=0; p<parts; ++p) {
            QuantLightningIndexerKernel<ScoreConfig> op;
            op.matmulService.history=history/128;
            unsigned loop=0, scale=0;
            for (unsigned span=0; span<segments; ++span) {
                auto begin=s.resident / 128 + (2 * span + side) * half;
                auto slice=fixed_score::Split(begin,std::min(begin+half,history/128),p,parts);
                for (auto tile = slice.begin; tile < slice.end; ++tile) {
                    ++visits[tile];
                    const auto readSlice = rotating::SequenceSliceAt(tile * 128, s.resident, half * 128);
                    assert(readSlice.shard == side && readSlice.end >= (tile + 1) * 128);
                }
                bool last=span+1==segments;
                op.ScanSequenceHalf(slice.begin,slice.end,side,loop,scale,last);
                assert(!op.matmulService.occupied);
                assert(op.matmulService.loads==1 && op.matmulService.releases==unsigned(last));
            }
        }
        for (unsigned tile = s.resident / 128; tile < history / 128; ++tile) assert(visits[tile] == 1);
        // A window can observe different completed cursors for the two shards.
        const unsigned tailBegin = history - 1152, tailEnd = history - 256;
        for (unsigned cursor = s.resident; cursor < history; cursor += 1664) {
            const unsigned next = std::min(history, cursor + 1024);
            unsigned covered = s.resident;
            for (unsigned tile = s.resident; tile < history; tile += 128) {
                const auto side = rotating::SequenceSliceAt(tile, s.resident, half * 128).shard;
                if (tile < (side ? next : cursor) || (tile >= tailBegin && tile < tailEnd))
                    covered += 128;
            }
            assert(covered == kvip_coverage::Covered(cursor, next, s.resident, history, half * 128,
                tailBegin, tailEnd));
            const unsigned shared = cursor + tailEnd - std::clamp(cursor, tailBegin, tailEnd);
            assert(shared == kvip_coverage::Covered(cursor, cursor, s.resident, history, half * 128,
                tailBegin, tailEnd));
        }
    }
}
"""
    )
    exe = tmp_path / "bank"
    subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(operators / "lightning_indexer_with_fetch/include"),
                    "-I", str(operators / "common/lifetch"), "-I",
                    str(indexer.parent), str(source), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True, timeout=5)


@pytest.mark.parametrize(("history", "visible"), [(524288, 524288), (524544, 524291)])
def test_max_history_oracle_and_last_page(tmp_path, monkeypatch, history, visible):
    import numpy as np

    monkeypatch.syspath_prepend(str(ROOT / "tests/operators/lifetch/support"))
    from workloads import ReplayPagePlan, max_history_sequence

    seq = max_history_sequence(tmp_path, history)
    row = next(iter(seq))
    assert np.array_equal(row.query_ends[0], np.arange(visible - 3, visible + 1))
    outputs = []
    for q, end in enumerate(row.query_ends[0]):
        # A unit query/scale/weight on every head reads exactly this one FP8 column.
        encoded = row.logical_keys[0, :, q]
        assert (encoded[end:] == 0x48).all()
        winners = np.flatnonzero(encoded[:end])
        assert len(winners) == 2048 and sum(winners >= row.geometry["resident"]) == 512
        assert winners[-1] == end - 1
        for boundary in (65536, 131072, 262144):
            assert np.isin([boundary - 1, boundary], winners).all()
        assert np.count_nonzero(encoded[:end] == 0x40) >= 64
        outputs.append(winners)
    selected = np.broadcast_to(outputs, (16, 4, 2048)).copy()
    row.validate_topk(selected)
    selected[0, 0, -1] = row.query_ends[0, 0]  # Has a higher score but is masked.
    with pytest.raises(AssertionError, match="causal prefix"):
        row.validate_topk(selected)
    pages = ReplayPagePlan(seq)
    assert pages.page_count == history // 128 + 15
    assert len(np.unique(pages.page_indices[:, (visible - 1) // 128])) == 16
