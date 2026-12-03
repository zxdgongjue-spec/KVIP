# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace

import pytest

from support.credit_ab import NO_TILE, compare, compare_windows, replay_traffic, trace_rows, w3_handoff


def test_replay_traffic_uses_native_binding_runtime_shape():
    row = [0] * 256
    row[9], row[247] = 18, 128
    row[16:20] = [0, 5, 6, 7]
    rows = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: [row, []]))
    binding = SimpleNamespace(runtime_shape=SimpleNamespace(batch=1, rounds=4), rows=rows)

    assert replay_traffic(binding) == [dict(windows=[0, 5, 6, 7], prefetch=18, final=128)]


@pytest.mark.parametrize("rotate_w2", [False, True])
def test_cross_window_matches_actual_poster_and_ignores_drain_as_tile(rotate_w2):
    events = []

    def record(row, lane, window, phase, detail, ts):
        block = row if lane == -1 else 2 * row + lane
        events.append({
            "ph": "X", "pid": 1 if lane == -1 else 2, "ts": ts, "dur": 1,
            "name": "AIC QK matmul scan" if phase == 21 else "",
            "args": dict(kernel_entry="v9_li_large_threshold_cold", block=block, window=window,
                         phase_id=phase, detail=(row << 24) | detail),
        })

    for row in range(32):
        for window in (1, 2, 3):
            ts = row * 100 + window * 10
            record(row, -1, window, 21, 0, ts)
            record(row, -1, window, 180, 40, ts)
            record(row, -1, window, 180, 42, ts + 2)
            record(row, -1, window, 180, NO_TILE, ts + 9)
            post_lane = int(rotate_w2 and window == 3)
            record(row, post_lane, window - 1, 150, 0, ts + 1)
            record(row, 0, window, 191, 40, ts + 3)
            record(row, 1, window, 191, 40, ts + 2)
        record(row, 0, 3, 150, 0, row * 100 + 39)
    trace = {"traceEvents": events}
    rows = list(trace_rows(trace, rotate_w2=rotate_w2))
    assert len(rows) == 96
    tail = rows[-1]
    assert (tail["request"], tail["window"], tail["first_tile"]) == (31, 3, 40)
    assert (tail["previous_post_lane"], tail["post_lane"]) == (int(rotate_w2), 0)
    assert tail["third_tile_credit_scope_start_us"] == tail["previous_post_end_us"] == 3132
    assert (tail["lane0_first_vf_us"], tail["lane1_first_vf_us"]) == (3133, 3132)
    assert tail["current_credit_drain_scope_us"] == 1
    assert tail["previous_doorbell_end_us"] is None
    assert w3_handoff(rows)["w2_post_lanes"] == {int(rotate_w2): 32}
    with pytest.raises(ValueError, match="Post lanes"):
        list(trace_rows(trace, rotate_w2=not rotate_w2))


@pytest.mark.parametrize("candidate", ["early", "rotate_w2"])
def test_ab_timing_refuses_changed_per_request_traffic(tmp_path, candidate):
    def write(path, obj):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj))

    cases = []
    for index, arm in enumerate(("native", candidate, candidate, "native")):
        case = tmp_path / str(index)
        calls = [[dict(windows=[0, 5, 6, 7], prefetch=18, final=128) for _ in range(32)]]
        write(case / "worker-result.json", {"exit_code": 0})
        write(case / "config.json", dict(
            credit_ab_arm=arm, external_msprof=False, device=0, history=131072, resident=16384,
            queries=4, miss_percent=10, index_heads=32, intermediate_fetches=4,
            prefetch_tokens=1024, prefetch_rank_start=1024, seed=43,
        ))
        timing = dict(credit_ab_arm=arm, timing_protocol="event_only", graph_calls=1, measured_graphs=1,
                      traffic=[calls], p50_us=100 if arm == "native" else 95)
        report = dict(correctness="PASS", execution="COMPLETED", timing={"prototype_with_update": timing})
        write(case / "miss10/case-b32/report.json", report)
        cases.append(case)
    output = tmp_path / "summary.json"
    compare(output, cases)
    key = f"{candidate}_over_native_p50_ratios"
    assert json.loads(output.read_text())[key] == [0.95, 0.95]
    calls[0][0]["final"] += 1
    write(cases[-1] / "miss10/case-b32/report.json", report)
    with pytest.raises(ValueError, match="counts differ"):
        compare(output, cases)
    assert json.loads(output.read_text())[key] == []


def test_window_sweep_reports_changed_traffic_without_matched_ratio(tmp_path):
    cases = []
    for w in (3, 4, 8):
        case = tmp_path / f"w{w}"
        report_path = case / "miss10/case-b32/report.json"
        report_path.parent.mkdir(parents=True)
        (case / "worker-result.json").write_text('{"exit_code": 0}')
        config = dict(
            credit_ab_arm="native", external_msprof=True, device=0, history=131072,
            resident=16384, queries=4, miss_percent=[10.0], index_heads=32,
            intermediate_fetches=w, prefetch_tokens=1024, prefetch_rank_start=1024, seed=43,
        )
        (case / "config.json").write_text(json.dumps(config))
        traffic = [dict(windows=[2] * w, prefetch=2 * w, final=128 - w) for _ in range(32)]
        timing = dict(credit_ab_arm="native", timing_protocol="external_msprof",
                      graph_calls=1, traffic=[traffic])
        report_path.write_text(json.dumps(dict(correctness="PASS", execution="COMPLETED",
                                               timing={"prototype_with_update": timing})))
        cases.append(case)
    output = tmp_path / "summary.json"
    compare_windows(output, cases)
    result = json.loads(output.read_text())
    assert [arm["windows"] for arm in result["arms"]] == [3, 4, 8]
    assert [arm["prefetch"] for arm in result["arms"]] == [192, 256, 512]
    assert result["arms"][1]["prefetch_per_window"] == [64] * 4
    assert "traffic_match" not in result
    assert result["arms"][1]["graph_pmu"]["status"] == "missing_csv"


@pytest.mark.parametrize('windows,per_window', [(3, 341), (4, 256), (8, 128)])
def test_window_sweep_parses_fixed_total_budget(windows, per_window):
    from kvip.operators.lifetch.geometry import prefetch_budget
    from support.workloads import configuration

    options = configuration(['bench', '--batches', '32', '--transport', 'urma',
                             '--intermediate-fetches', str(windows), '--prefetch-tokens', '1024'])
    assert options.prefetch_tokens == 1024
    assert prefetch_budget(options.prefetch_tokens, intermediate_fetches=windows) == (1024, per_window)


def test_narrow_bench_retains_even_window_budget_check():
    from support.workloads import configuration

    with pytest.raises(SystemExit) as error:
        configuration(['bench', '--batches', '16', '--intermediate-fetches', '3', '--prefetch-tokens', '1024'])
    assert error.value.code == 2
