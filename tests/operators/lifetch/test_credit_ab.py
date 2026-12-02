# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace

import pytest

from support.credit_ab import NO_TILE, compare, replay_traffic, trace_rows


def test_replay_traffic_uses_native_binding_runtime_shape():
    row = [0] * 256
    row[9], row[247] = 18, 128
    row[16:20] = [0, 5, 6, 7]
    rows = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: [row, []]))
    binding = SimpleNamespace(runtime_shape=SimpleNamespace(batch=1, rounds=4), rows=rows)

    assert replay_traffic(binding) == [dict(windows=[0, 5, 6, 7], prefetch=18, final=128)]


def test_cross_window_matches_row_and_ignores_drain_as_tile():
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
            record(row, 0, window - 1, 150, 0, ts + 1)
            record(row, 0, window, 191, 40, ts + 3)
            record(row, 1, window, 191, 40, ts + 2)
    rows = list(trace_rows({"traceEvents": events}))
    assert len(rows) == 96
    tail = rows[-1]
    assert (tail["request"], tail["window"], tail["first_tile"]) == (31, 3, 40)
    assert tail["third_tile_credit_scope_start_us"] == tail["previous_post_end_us"] == 3132
    assert (tail["lane0_first_vf_us"], tail["lane1_first_vf_us"]) == (3133, 3132)
    assert tail["current_credit_drain_scope_us"] == 1
    assert tail["previous_doorbell_end_us"] is None


def test_ab_timing_refuses_changed_per_request_traffic(tmp_path):
    def write(path, obj):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj))

    cases = []
    for index, arm in enumerate(("native", "early", "early", "native")):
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
    assert json.loads(output.read_text())["early_over_native_p50_ratios"] == [0.95, 0.95]
    calls[0][0]["final"] += 1
    write(cases[-1] / "miss10/case-b32/report.json", report)
    with pytest.raises(ValueError, match="counts differ"):
        compare(output, cases)
    assert json.loads(output.read_text())["early_over_native_p50_ratios"] == []
