# SPDX-License-Identifier: Apache-2.0
import csv
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "support"))
import fixed_q4_a5_12 as runner
from fixed_q4_a5_12 import plan, summarize_cell, write_summary


@pytest.mark.parametrize("options, kind, group", [((), "real", 2), (("--synthetic",), "synthetic", 0)])
def test_dry_run_needs_no_a5_dependencies(options, kind, group):
    script = Path(__file__).resolve().parent / "support/fixed_q4_a5_12.py"
    result = subprocess.check_output([sys.executable, "-B", script, "--dry-run", *options], text=True)
    data = json.loads(result)
    assert data["production_revision"] == subprocess.check_output(["git", "-C", runner.REPO, "rev-parse", "HEAD"],
                                                                  text=True).strip()
    assert data["batch_sizes"] == [1, 2, 4, 8, 16, 20, 24, 28, 32]
    assert data["group"] == group
    assert data["input_kind"] == kind
    assert data["cohort"] == 0
    assert data["blocks"] == [["serial", "fused"], ["fused", "serial"]]
    assert data["oracles"] == 9
    assert data["measured_graphs"] == 36
    assert data["calls_per_graph"] == 10
    assert data["graph_warmups"] == 4
    assert data["prefetch"] == {"tokens": 1024, "windows_requested": 4, "rank_start": 1024}
    if kind == "synthetic":
        assert data["synthetic_fixture_config"] == {
            "history": 131072, "resident": 16384, "miss_percent": 10, "index_heads": 32, "seed": 43,
        }


def test_synthetic_and_trace_are_exclusive():
    script = Path(__file__).resolve().parent / "support/fixed_q4_a5_12.py"
    result = subprocess.run(
        [sys.executable, "-B", script, "--synthetic", "--trace", "/unused", "--dry-run"],
        capture_output=True, text=True,
    )
    assert result.returncode == 2 and "not allowed with argument" in result.stderr


@pytest.mark.parametrize("batches", [None, (1, 2, 4, 8, 16)])
def test_synthetic_prepares_once_and_uses_fresh_oracles(tmp_path, monkeypatch, batches):
    kvaf = tmp_path / "kvaf"
    cpu = kvaf / "build-cpu/runtime/kvaf_cpu_service"
    cpu.parent.mkdir(parents=True)
    cpu.touch()
    cpu.chmod(0o700)
    out = tmp_path / "out"
    args = SimpleNamespace(kvaf_root=kvaf, cpu_numa=None, cpu_ub_device=None, device=2, physical_npu=2,
                           synthetic=True, trace=None, output=out, window_q1_pair=False,
                           window_q1_switch=False, large_window_q1_pair=False,
                           large_window_q_policy=False, batch=batches)

    def git_output(command, **_kwargs):
        if command[3] == "status":
            return ""
        return runner.KVAF_REVISION if command[2] == kvaf else runner.Q1_BASE

    monkeypatch.setattr(runner.subprocess, "check_output", git_output)
    monkeypatch.setattr(runner, "verify_q1_production", lambda *_args: None)
    monkeypatch.setattr(runner.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(runner, "cpu_affinity", lambda _node: ("0", "0"))
    prepared, calls, cells, summaries = [], [], [], []
    fixture_info = {"actual_miss_percent_per_query": [9.96, 10.01, 9.99, 10.04]}

    def prepare(fixture, **config):
        prepared.append((fixture, config))
        return fixture_info

    def arm(_args, directory, batch, route, source_options, group, node, cpus, *, oracle=None, adapter=None):
        assert source_options == ["--synthetic-fixture", str(out / "fixture")]
        assert group == 0 and (node, cpus) == ("0", "0")
        assert directory.is_relative_to(out / f"synthetic/bs{batch}/cohort0")
        assert adapter == ("adapter" if calls else None)
        calls.append((batch, route, directory, oracle))
        return "adapter"

    def cell(_out, directory, batch, group):
        assert group == 0 and directory == out / f"synthetic/bs{batch}/cohort0"
        result = {"batch": batch}
        cells.append(result)
        return result

    monkeypatch.setattr(runner, "prepare_compact_fixture", prepare)
    monkeypatch.setattr(runner, "run_arm", arm)
    monkeypatch.setattr(runner, "summarize_cell", cell)
    monkeypatch.setattr(runner, "report_cell", lambda _row: None)
    monkeypatch.setattr(runner, "write_summary", lambda _out, rows, metadata: summaries.append((len(rows), metadata)))
    runner.run(args)
    assert prepared == [(out / "fixture", runner.SYNTHETIC_FIXTURE)]
    expected_batches = batches or runner.FIXED_BATCHES
    batch_count = len(expected_batches)
    assert calls[:batch_count] == [
        (batch, "serial", out / f"synthetic/bs{batch}/cohort0/oracle/serial", None)
        for batch in expected_batches
    ]
    expected = []
    for batch in expected_batches:
        case = out / f"synthetic/bs{batch}/cohort0"
        for block, order in enumerate(runner.BLOCKS, 1):
            expected.extend((batch, route, case / f"block{block}" / route, case / "oracle/serial") for route in order)
    assert calls[batch_count:] == expected
    assert len(cells) == batch_count
    count, metadata = summaries[-1]
    assert count == batch_count and metadata["input_kind"] == "synthetic" and metadata["group"] == 0
    assert tuple(metadata["batch_sizes"]) == expected_batches
    assert metadata["synthetic_fixture"] == fixture_info and "trace" not in metadata


def test_one_cohort_summary_reuses_pair_evidence(tmp_path):
    for key, value in [("native", "test-sha"), ("host", "a5-12"), ("physical_npu", "2")]:
        (tmp_path / f"{key}.txt").write_text(value)
    cell = tmp_path / "g2/bs8/cohort0"

    def write_arm(block, arm, graph):
        out = cell / f"block{block}" / arm
        out.mkdir(parents=True)
        (out / "placement_verified").touch()
        (out / "thp.json").write_text(json.dumps(dict(
            status="measured", page_mode="thp", coverage_min_pct=100, ub_device="adapter",
            numa_pages_overlapping_vmas={"0": 100},
        )))
        result = dict(
            identity=dict(group=2, batch=8, host="a5-12", native="test-sha", physical_npu=2,
                          donor_rows=list(range(0, 16, 2)), sequence_sha256="same"),
            arm=arm, calls=10, checked_queries=320, checked_rows=80, correctness="PASS",
            get_workers=2 if arm == "serial" else 40, graph_event_us=graph * 10,
            graph_mean_us=graph, mean_us=dict(LI=0.6 * graph, tail=0.3 * graph),
        )
        if block == 2 and arm == "fused":
            result["identity"]["sequence_sha256"] = "different"
        (out / "packed_result.json").write_text(json.dumps(result))
        return out / "packed_result.json"

    first_serial = write_arm(1, "serial", 100)
    write_arm(1, "fused", 80)
    write_arm(2, "serial", 110)
    last_fused = write_arm(2, "fused", 90)
    with pytest.raises(ValueError, match="inputs, runtime or memory placement"):
        summarize_cell(tmp_path, cell, 8)
    data = json.loads(last_fused.read_text())
    data["identity"] = json.loads(first_serial.read_text())["identity"]
    last_fused.write_text(json.dumps(data))

    row = summarize_cell(tmp_path, cell, 8)
    assert row["input_kind"] == "real"
    assert row["cohorts"] == 1 and row["cohort"] == 0
    assert row["mean_us"]["serial"]["graph"] == 105
    assert row["mean_us"]["fused"]["graph"] == 85
    assert row["graph_gain_pct"] == pytest.approx(100 * 20 / 105)
    write_summary(tmp_path, [row], plan())
    report = json.loads((tmp_path / "packed_summary.json").read_text())
    assert report["cells"][0]["observations"][1]["order"] == ["fused", "serial"]
    assert not report["complete"]
    write_summary(tmp_path, [row], plan(batch_filter=[8]))
    selected = json.loads((tmp_path / "packed_summary.json").read_text())
    assert selected["complete"] and selected["completed_graphs"] == 4
    with (tmp_path / "summary.csv").open(newline="") as handle:
        data = list(csv.DictReader(handle))[0]
    assert data["fused_graph_us"] == "85" and data["input_kind"] == "real"


def test_window_q1_switch_dry_run_and_batch_filter():
    script = Path(__file__).resolve().parent / "support/fixed_q4_a5_12.py"
    command = [sys.executable, "-B", script, "--synthetic", "--window-q1-switch", "--dry-run"]
    data = json.loads(subprocess.check_output(command, text=True))
    assert data["batch_sizes"] == [1, 2, 4, 8, 16, 32]
    assert data["oracles"] == 6 and data["measured_graphs"] == 24
    assert data["blocks"] == [["off", "on"], ["on", "off"]]
    assert data["window_q1_switch"]["native_modes"] == {"native": None, "deferred_q1": 1}
    selected = json.loads(subprocess.check_output([*command, "--batch", "32", "--batch", "2"], text=True))
    assert selected["batch_sizes"] == [2, 32] and selected["measured_graphs"] == 8
    with_q2 = json.loads(subprocess.check_output([*command, "--batch", "16", "--with-bs16-q2"], text=True))
    assert with_q2["measured_graphs"] == 6
    assert with_q2["window_q1_switch"]["bs16_blocks"] == [["off", "on", "q2"], ["q2", "on", "off"]]
    with_reassign = json.loads(subprocess.check_output(
        [*command, "--with-small-reassign", "--with-bs16-q2",
         "--batch", "1", "--batch", "2", "--batch", "4", "--batch", "8", "--batch", "16"], text=True
    ))
    assert with_reassign["oracles"] == 5 and with_reassign["measured_graphs"] == 30
    assert with_reassign["window_q1_switch"]["score_reassign"] == {
        "batches": [1, 2, 4, 8], "blocks": [["off", "on", "reassign"], ["reassign", "on", "off"]]
    }
    invalid = subprocess.run([*command, "--batch", "24"], capture_output=True, text=True)
    assert invalid.returncode == 2 and "supports batch 1, 2, 4, 8, 16 or 32" in invalid.stderr


def test_early_q1_dry_run():
    script = Path(__file__).resolve().parent / "support/fixed_q4_a5_12.py"
    command = [sys.executable, "-B", script, "--synthetic", "--early-q1-study", "--dry-run"]
    plan = json.loads(subprocess.check_output(command, text=True))
    assert plan["batch_sizes"] == [1, 2]
    assert plan["oracles"] == 2 and plan["measured_graphs"] == 10
    study = plan["early_q1_study"]
    assert study["untimed_diagnostic_replays"] == 2
    assert study["blocks_by_batch"] == {
        "1": [["on", "early_w0"], ["early_w0", "on"]],
        "2": [["on", "early_w1", "early_w2"], ["early_w2", "early_w1", "on"]],
    }
    invalid = subprocess.run([*command, "--batch", "4"], capture_output=True, text=True)
    assert invalid.returncode == 2 and "BS1 and BS2" in invalid.stderr


def test_early_q1_selects_longest_middle_window_from_baseline(tmp_path, monkeypatch):
    launched = []

    def run_arm(_args, destination, batch, arm, *_rest, **kwargs):
        assert batch == 2 and arm == "fused"
        launched.append((destination.name, kwargs["early_window_q1_epoch"], kwargs["measure_middle_windows"]))

    def read_q1_arms(block, _group, _batch, _cohort, _out, widths, *, early_epochs):
        assert widths == {"on": 1, "early_w1": 1, "early_w2": 1}
        assert early_epochs == {"early_w1": 1, "early_w2": 2}
        traffic = dict(prefetch=5, final=10, prefetch_by_request=[3, 2], final_by_request=[6, 4])
        arms = {
            arm: dict(mean_us={stage: graph for stage in runner.Q1_STAGES}, traffic=[traffic] * 10)
            for arm, graph in (("on", 300), ("early_w1", 280), ("early_w2", 290))
        }
        stamps = {"w1": 250, "w2": 100} if block.name == "block1" else {"w1": 100, "w2": 300}
        arms["on"]["baseline_incremental_cycles_by_window"] = stamps
        return dict(context=("context",), fused_bridge_sha256="bridge", arms=arms)

    monkeypatch.setattr(runner, "run_arm", run_arm)
    monkeypatch.setattr(runner, "read_q1_arms", read_q1_arms)
    row = runner.early_q1_cell(None, tmp_path, tmp_path, 2, None, [], 0, None, None, None)
    assert launched == [("on", None, True), ("early_w1", 1, False), ("early_w2", 2, False),
                        ("early_w2", 2, False), ("early_w1", 1, False), ("on", None, True)]
    assert row["selected_early_window"] == 2
    assert row["baseline_incremental_cycles_by_window"] == {"w1": 175, "w2": 200}
    assert row["comparisons"]["early_w2"]["graph_saved_us"] == 10
    assert row["comparisons"]["early_w2"]["changed_request_records"] == 0

    runner.write_early_q1_summary(tmp_path, [row], runner.plan(synthetic=True, early_q1_study=True, batch_filter=[2]))
    assert json.loads((tmp_path / "packed_summary.json").read_text())["complete"]
    with (tmp_path / "summary.csv").open(newline="") as stream:
        results = {result["candidate"]: result for result in csv.DictReader(stream)}
    assert results["early_w1"]["selected"] == "False" and results["early_w2"]["selected"] == "True"


def test_window_q1_switch_uses_current_oracle_and_matched_routes(tmp_path, monkeypatch):
    kvaf = tmp_path / "kvaf"
    cpu = kvaf / "build-cpu/runtime/kvaf_cpu_service"
    cpu.parent.mkdir(parents=True)
    cpu.touch()
    cpu.chmod(0o700)
    out = tmp_path / "out"
    args = SimpleNamespace(kvaf_root=kvaf, cpu_numa=None, cpu_ub_device=None, device=2, physical_npu=2,
                           synthetic=True, trace=None, output=out, window_q1_pair=False, window_q1_switch=True,
                           large_window_q1_pair=False, large_window_q_policy=False, batch=None)

    def git_output(command, **_kwargs):
        if command[3] == "status":
            return ""
        return runner.KVAF_REVISION if command[2] == kvaf else runner.Q1_BASE

    monkeypatch.setattr(runner.subprocess, "check_output", git_output)
    monkeypatch.setattr(runner, "verify_q1_production", lambda *_args: None)
    monkeypatch.setattr(runner.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(runner, "cpu_affinity", lambda _node: ("0", "0"))
    monkeypatch.setattr(runner, "prepare_compact_fixture", lambda *_args, **_kwargs: {})
    calls = []

    def arm(_args, directory, batch, route, source_options, group, node, cpus, *, oracle=None, adapter=None,
            window_q1=False, large_window_queries_per_worker=None):
        assert source_options == ["--synthetic-fixture", str(out / "fixture")]
        assert group == 0 and (node, cpus) == ("0", "0")
        assert adapter == ("adapter" if calls else None)
        calls.append((batch, route, directory, oracle, window_q1, large_window_queries_per_worker))
        return "adapter"

    def result(batch, enabled, stages):
        prefetch = 3 if enabled else 2
        return dict(mean_us={stage: 90 if enabled else 100 for stage in stages}, traffic=[
            dict(prefetch_by_request=[prefetch] * batch, final_by_request=[5 - prefetch] * batch,
                 prefetch=prefetch * batch, final=(5 - prefetch) * batch,
                 window_q_rows_by_width={"1": batch, "2": 0, "4": 0})
            for _ in range(runner.CALLS)
        ])

    def pair(_directory, _group, batch, _cohort, _root):
        return dict(arms={arm: result(batch, arm == "on", runner.Q1_STAGES) for arm in ("off", "on")},
                    context="same", fused_bridge_sha256="same")

    def large(_directory, _group, batch, _cohort, _root, *, modes, require_widths):
        assert batch == 32 and modes == {"native": None, "deferred_q1": 1} and require_widths
        return dict(arms={arm: result(batch, arm == "deferred_q1", runner.LARGE_WINDOW_STAGES) for arm in modes},
                    context="same", fused_bridge_sha256="same")

    monkeypatch.setattr(runner, "run_arm", arm)
    monkeypatch.setattr(runner, "read_q1_pair", pair)
    monkeypatch.setattr(runner, "read_large_q1_block", large)
    runner.run(args)
    expected = []
    for batch in (1, 2, 4, 8, 16, 32):
        cell = out / f"synthetic/bs{batch}/cohort0"
        oracle = cell / "oracle/serial"
        expected.append((batch, "serial", oracle, None, False, None))
        for block, order in enumerate(runner.Q1_BLOCKS, 1):
            for mode in order:
                if batch == 32:
                    route = {"off": "native", "on": "deferred_q1"}[mode]
                    expected.append((batch, "fused", cell / f"large_window/block{block}/{route}",
                                     oracle, False, 1 if mode == "on" else None))
                else:
                    expected.append((batch, "fused", cell / f"q1/block{block}/{mode}", oracle, mode == "on", None))
    assert calls == expected
    data = json.loads((out / "packed_summary.json").read_text())
    assert data["complete"] and data["completed_graphs"] == 24
    with (out / "summary.csv").open(newline="") as handle:
        small, *_, native = csv.DictReader(handle)
    assert small["batch"] == "1" and small["on_route"] == "fixed_window_q1" and small["on_last_window_us"] == ""
    assert native["batch"] == "32" and native["on_route"] == "deferred_q1"
    assert native["on_mean_rows_q1"] == "32" and native["on_last_window_us"] == "90"
    assert native["graph_gain_pct"] == "10.0" and native["changed_total_records"] == "0"


def test_bs32_topk_failure_repeats_only_failed_arm_outside_measurements(tmp_path, monkeypatch):
    calls = []

    def arm(_args, directory, batch, route, *context, large_window_queries_per_worker, topk_snapshots=False, **kwargs):
        assert (batch, route) == (32, "fused")
        calls.append((directory.relative_to(tmp_path).as_posix(), large_window_queries_per_worker, topk_snapshots))
        if large_window_queries_per_worker == 1 and not topk_snapshots:
            directory.mkdir(parents=True)
            (directory / "topk_failure.json").write_text("{}")
            raise RuntimeError("original TopK failure")

    def reject(*_args, **_kwargs):
        pytest.fail("A diagnostic replay cannot validate the failed comparison block")

    monkeypatch.setattr(runner, "run_arm", arm)
    monkeypatch.setattr(runner, "read_large_q1_block", reject)
    with pytest.raises(RuntimeError, match="original TopK failure"):
        runner.large_q1_cell(SimpleNamespace(window_q1_switch=True), tmp_path, tmp_path, 32,
                             tmp_path / "oracle", [], 0, 0, "0", "test-adapter",
                             policy_modes=runner.large_policy_modes(("q1",)))
    assert calls == [
        ("large_window/block1/native", None, False),
        ("large_window/block1/deferred_q1", 1, False),
        ("large_window/block1/deferred_q1/topk-diagnostic", 1, True),
    ]
