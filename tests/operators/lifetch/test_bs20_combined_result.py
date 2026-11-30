# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import bs20_combined_result as report


def test_combined_report_compares_every_trace_to_its_own_control(tmp_path, monkeypatch):
    root = tmp_path / "combined"
    rev = "c" * 40
    monkeypatch.setenv("BS20_TAIL_CONTROLLER_REV", rev)
    monkeypatch.setattr(report, "read_result", lambda path: json.loads(path.read_bytes()))
    protocol = dict(calls_per_graph=10, captured_graphs=1, independent_states=10,
                    warmup_graph_submissions=4, official_graph_submissions=1, device_event_pairs=1)
    placement = dict(status="measured", page_mode="thp", ub_device="udma0", coverage_min_pct=100,
                     numa_pages_overlapping_vmas={"N2": 100})
    for group in report.GROUPS:
        arm = dict(mean_us=dict(graph=100., LI=70., tail=20.), p50_us={}, graph_protocol=protocol)
        refs = dict(arms={a: dict(archive=f"/origin/{a}", mean_us={**arm["mean_us"], "graph": 102.})
                          for a in ("fixed", "rolling")}, serial=None)
        identity = dict(physical_npu=7, batch=20, group=group)
        common = dict(correctness="PASS", group=group, checked_rows=200, checked_queries=800,
                      private_CQ_checked_queries=800, graph_protocol=protocol, identity=identity,
                      stage_arm="fine_order", mean_us=arm["mean_us"], p50_us={})
        for scope, folder in (("guarded", root/f"g{group}/rolling"), ("natural", root/f"g{group}/natural/rolling")):
            folder.mkdir(parents=True)
            (folder/"placement_verified").touch()
            (folder/"thp.json").write_text(json.dumps(placement))
            current = dict(**common, scope=scope, combined_pair=True, flow_on=arm, flow_off=arm, flow_diagnostics={}, flow_same_work_calls=10,
                           get_control={}, control_root="/origin/rolling", natural_control=refs)
            (folder/"candidate.json").write_text(json.dumps(current))
        if group == 4:
            historical = dict(**common, scope="natural", controller=report.PRIOR_STRICT, control_root="/origin/rolling")
            prev = tmp_path/f"bs20-tail-packed-strict-B20-{report.PRIOR_STRICT}/g4/natural/rolling"
            prev.mkdir(parents=True)
            (prev/"placement_verified").touch()
            (prev/"thp.json").write_text(json.dumps(placement))
            (prev/"candidate.json").write_text(json.dumps(historical))
    target = tmp_path/"complete.json"
    report.publish(root, target, "B20")
    out = json.loads(target.read_bytes())
    assert out["groups"] == [4, 7, 10, 17, 2]
    assert out["cases"][0]["strict_archive"] is not None
    assert out["cases"][1]["strict_archive"] is None
    assert all(c["saved_mean_us"]["fixed_natural_archive"]["graph"] == 2 for c in out["cases"])
    assert all("same_card_serial_archive" not in c["saved_mean_us"] for c in out["cases"])
    with pytest.raises(ValueError, match="combined graph or placement"):
        report.publish(root, tmp_path/"wrong-card.json", "B24")


def test_relocated_live_report_requires_local_timings(tmp_path, monkeypatch):
    root = tmp_path / "card0"
    root.mkdir()
    for name, value in dict(physical_npu="0", host="machine-B20", native="native", boot_id="boot").items():
        (root / (name + ".txt")).write_text(value)
    monkeypatch.setenv("BS20_TAIL_CONTROLLER_REV", "c" * 40)
    monkeypatch.setenv("BS20_TAIL_TARGET_CARD", "0")
    monkeypatch.setenv("BS20_TAIL_LIVE", "1")
    monkeypatch.setattr(report, "read_result", lambda path: json.loads(path.read_bytes()))
    protocol = dict(calls_per_graph=10, captured_graphs=1, independent_states=10,
                    warmup_graph_submissions=4, official_graph_submissions=1, device_event_pairs=1)
    measured = dict(mean_us=dict(graph=100., LI=70., tail=24.), p50_us={}, graph_protocol=protocol)
    for group in report.GROUPS:
        natural = root / f"g{group}/natural/rolling"
        natural.mkdir(parents=True)
        (natural/"placement_verified").touch()
        (natural/"thp.json").write_text(json.dumps(dict(status="measured", page_mode="thp", ub_device="ub0",
                    coverage_min_pct=100, numa_pages_overlapping_vmas={"N2":10})))
        identity = dict.fromkeys(report.IDENTITY_KEYS, "value")
        identity.update(batch=20, group=group, host="machine-B20", native="native", physical_npu=0)
        guard = dict(status="pass", correctness="PASS", flow_same_work_calls=10, physical_npu=0, graph_protocol=protocol,
                     source_card=7, get_control=dict(exact_window_calls=10))
        common = dict(group=group, host_boot_id="boot", scope="natural", flow_on=measured, flow_off=measured,
                      flow_same_work_calls=8, combined_pair=True, live_guarded=guard, graph_protocol=protocol,
                      flow_diagnostics={}, checked_queries=800, checked_rows=200, private_CQ_checked_queries=800)
        (natural/"candidate.json").write_text(json.dumps(dict(identity=identity, **common)))
    target = tmp_path / "B20-NPU0.json"
    report.publish(root, target, "B20")
    output = json.loads(target.read_bytes())
    assert output["physical_npu"] == 0 and len(output["cases"]) == 5
    for case in output["cases"]:
        assert case["guarded_same_work_calls"] == 10 and case["natural_same_work_calls"] == 8
        assert case["references"] == {"arms": {}, "serial": None}
        assert set(case["saved_mean_us"]) == {"flow_off_same_session"}
    path = root / "g2/natural/rolling/candidate.json"
    rec = json.loads(path.read_bytes())
    rec["live_guarded"]["physical_npu"] = 7
    path.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="local guarded result is incomplete"):
        report.publish(root, tmp_path / "invalid.json", "B20")
