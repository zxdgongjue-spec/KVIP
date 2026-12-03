# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from support.mr55_business_trace import DIAGNOSTIC_MARKER, GEOMETRY, REVISIONS, export, write_json


def arm_fixture(root, arm):
    path = root / arm
    prof = path / "msprof" / "PROF_mock" / "mindstudio_profiler_output"
    prof.mkdir(parents=True)
    case = path / "miss10/case-b32"
    case.mkdir(parents=True)
    (path / "revision.txt").write_text(REVISIONS[arm] + "\n")
    write_json(path / "fixture.json", GEOMETRY | {"seed": 43, "input_sha256": "f" * 64})
    # The real runner can export the host MSTX marker and the device slice separately.
    write_json(prof / "msprof_host.json", [dict(name=DIAGNOSTIC_MARKER, ph="b")])
    write_json(prof / "msprof_device.json", dict(traceEvents=[
        dict(name="lifetch_v2_mix_aic", ph="X", ts=1, dur=4),
    ]))
    (prof / "op_summary_test.csv").write_text("Op Name,Task Duration(us)\nlifetch_v2,10\n")
    tick = 521_000 if arm == "before" else 832_000
    raw, producers, rows = [], [], []
    last_post = [0] * 4
    for row in range(32):
        start = tick + row * 1000
        q = [start + 100, start + 200, start + 300, start + 400, start + 500,
             start + 600, start + 700, start, start + 100, 0, 0, 0, 0, 0, 0, 0]
        if row == 0:
            q[4:7] = [start + 4200, start + 4300, start + 4400]
        raw.append([q.copy() for _ in range(4)])
        if arm == "after":
            raw[-1][0][13] = start + 420
        producers.append(dict(request=row + 1, aiv=row % 16,
                              start_at=row * 1000, published_at=row * 1000 + 100))
        round_index, service = divmod(row, 4)
        ready, begin, published = (q[i] - tick for i in (0, 1, 4))
        available = max(ready, last_post[service])
        rows.append(dict(request=row + 1, round=round_index + 1, service=service + 1, ready_at=ready,
                         start_at=begin, queue=available - ready, dispatch=begin - available,
                         published_at=published))
        last_post[service] = published
    write_json(case / "v2_timeline.json", dict(unit="ticks", raw=raw, score_producers=producers,
               score_aics=32, last_commit=31700, rows=rows,
               rounds=[dict(start_at=i * 4000, ready_at=i * 4000 + 3100) for i in range(8)]))
    write_json(case / "report.json", GEOMETRY | dict(execution="COMPLETED", correctness="PASS", input="synthetic",
               timing=dict(prototype_with_update=dict(p50_us=69), native_chain=dict(p50_us=81)),
               v2_misses=[2 if arm == "before" else 3] * 32, serial_misses=[4] * 32))
    return case


def test_mr55_trace_aligns_by_score_origin_and_preserves_activity_scope(tmp_path):
    for arm in REVISIONS:
        arm_fixture(tmp_path, arm)
    summary = export(tmp_path, ticks_per_us=1000)
    before, after = summary["arms"]
    assert before["first_wqe_observed_us"] is None
    assert after["first_wqe_observed_us"] == 0.42
    assert before["diagnostic_span_us"] == after["diagnostic_span_us"] == 31.7
    assert summary["v2_get_delta_per_request"] == [1] * 32
    combined = json.loads((tmp_path / "lifetch_business_comparison.json").read_text())["traceEvents"]
    phase = [e for e in combined if e["name"] == "Score start to last status commit"]
    assert [(e["pid"], e["ts"], e["dur"]) for e in phase] == [(1, 0.0, 31.7), (2, 0.0, 31.7)]
    assert [(e["pid"], e["ts"], e["dur"], e["args"]["request"])
            for e in combined if e["name"] == "Queue"] == [(1, 4.1, 0.1, 5), (2, 4.1, 0.1, 5)]
    assert all("paired_aic_inferred" in e["args"] for e in combined if e["name"] == "Score shard to publication")
    for arm in REVISIONS:
        assert (tmp_path / arm / "lifetch_business_trace.json").is_file()


@pytest.mark.parametrize("broken", ["fixture", "sha", "marker", "kernel", "report", "query", "producer", "queue"])
def test_mr55_trace_rejects_incomplete_or_mismatched_runs(tmp_path, broken):
    arm_fixture(tmp_path, "before")
    case = arm_fixture(tmp_path, "after")
    arm = tmp_path / "after"
    if broken == "fixture":
        write_json(arm / "fixture.json", GEOMETRY | {"seed": 43, "input_sha256": "a" * 64})
    elif broken == "sha":
        write_json(arm / "fixture.json", GEOMETRY | {"seed": 43})
    elif broken == "marker":
        next(arm.rglob("msprof_host.json")).unlink()
    elif broken == "kernel":
        next(arm.rglob("op_summary_test.csv")).write_text("Op Name,Task Duration(us)\nBatchPut,10\n")
    elif broken == "report":
        file = case / "report.json"
        report = json.loads(file.read_text())
        write_json(file, report | {"correctness": "FAIL"})
    elif broken == "query":
        file = case / "v2_timeline.json"
        detail = json.loads(file.read_text())
        detail["raw"][0][0][2] = 0
        write_json(file, detail)
    elif broken == "producer":
        file = case / "v2_timeline.json"
        detail = json.loads(file.read_text())
        detail["score_producers"].pop()
        write_json(file, detail)
    else:
        file = case / "v2_timeline.json"
        detail = json.loads(file.read_text())
        detail["rows"][4]["queue"] -= 1
        write_json(file, detail)
    with pytest.raises(ValueError):
        export(tmp_path, ticks_per_us=1000)
    assert not (tmp_path / "summary.json").exists()
