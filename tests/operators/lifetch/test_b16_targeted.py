# SPDX-License-Identifier: Apache-2.0
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from b16_ccu_probe import Probe, TARGETED_ARMS, read_graph_order
from reporting import timing_summary
from test_b16_ccu_probe import audit_records
import test_b16_persistent_report as stages


def test_sdk_orders_and_ready_wait_require_actual_lease_records(tmp_path):
    log = tmp_path / "ccu.log"
    order = "[KVAF_CCU] GRAPH_ORDER disjoint_worker_lookahead=1 workers=4\n"
    ready = "[KVAF_CCU] GRAPH_READY_WAIT enabled=1\n"
    log.write_text(order + ready + order)
    assert read_graph_order(log, "ccu-early-worker4", Probe("ccu-early-worker4")) == {
        "disjoint_worker_lookahead": 1, "workers": 4, "ready_wait": True}
    with pytest.raises(ValueError, match="GRAPH_READY_WAIT"):
        read_graph_order(log, "ccu-worker4", Probe("ccu-worker4"))
    log.write_text(order + ready + order.replace("lookahead=1", "lookahead=0"))
    with pytest.raises(ValueError, match="GRAPH_ORDER"):
        read_graph_order(log, "ccu-early-worker4", Probe("ccu-early-worker4"))
    log.write_text("")
    assert read_graph_order(log, "historical-aiv", Probe("aiv")) is None
    with pytest.raises(ValueError, match="GRAPH_ORDER"):
        read_graph_order(log, "historical-ccu", Probe("ccu"))


def targeted_records(monkeypatch):
    counts = [2000] * 7 + [499] + [0] * 12
    monkeypatch.setattr(stages, "COUNTS", counts)
    controls = {r["audit_key"]: r for r in audit_records()}
    template = controls["ccu-overlap4-resolver2"]
    records = {}
    for i, key in enumerate(TARGETED_ARMS):
        arm = key.removeprefix("historical-")
        p = Probe(arm)
        r = deepcopy(controls.get(key, template))
        r["identity"].update(group=7, batch=20, donors=list(range(16)) + [2, 6, 10, 14],
                             targeted_sdk_patches_sha256={name: "a"*64 for name in
                                                         ("kvaf-ccu-ready-wait", "kvaf-ccu-worker-lookahead")})
        for checked in r["checked"]:
            checked.update(counts=counts, result_sha256="e"*64)
        for field in ("query_evidence", "cache_evidence"):
            r[field] = [[deepcopy(rows[0]) for _ in counts] for rows in r[field]]
        get_ranges = [list(x) for x in p.export_ranges(20)] if p.uses_ccu else []
        r.update(arm=arm, audit_key=key, timing=timing_summary([200-i*10 + n/10 for n in range(10)]),
                 captured_launches=dict(mix=[[0, 20]], ccu_get=get_ranges), reads=sum(counts),
                 payload_bytes=sum(counts)*656, producer_aics=p.producer_aics, chunk_rows=p.chunk_rows,
                 resolver_lookahead=p.resolver_lookahead, worker_lookahead=p.worker_lookahead,
                 early_resolver_wait=p.early_resolver_wait, prepared_addresses=False,
                 graph_order=(dict(disjoint_worker_lookahead=int(p.worker_lookahead), workers=p.ccu_workers,
                                   ready_wait=p.early_resolver_wait) if p.uses_ccu else None))
        r["diagnostic_samples"] = [stages.stage_sample("ccu-lookahead4" if p.persistent else key,
            50000*j+i*5000, worker_lookahead=p.worker_lookahead, early_resolver_wait=p.early_resolver_wait,
            wide=key.endswith("-wide")) for j in range(5)]
        if key.endswith("-wide"):
            r["ccu_ready"].update(workers=3, wave_reads=128, sq_wqe_blocks=1024, sq_depth=256, cq_depth=512)
        records[key] = r
    return records


def test_targeted_archive_reports_all_arms_and_rejects_damage(tmp_path, monkeypatch):
    runner = Path(__file__).with_name("b16_ccu.sh")
    (tmp_path / "targeted").touch()
    records = targeted_records(monkeypatch)
    for key, record in records.items():
        (tmp_path / f"{key}.json").write_text(json.dumps(record))
    def compare(command):
        return subprocess.run(["bash", str(runner), command, str(tmp_path)], capture_output=True, text=True,
                              env=dict(os.environ, PEER_REPLAY_PYTHON=sys.executable))
    for command in ("--compare", "--resume"):
        result = compare(command)
        assert result.returncode == 0, result.stderr
        assert "beat_all=ccu-early4,ccu-worker4,ccu-early-worker4,ccu-early-worker4-wide" in result.stdout
        assert result.stdout.count("TARGETED_TRACE arm=") == 7
        assert "TARGETED_TRACE arm=ccu-early-worker4-wide samples=5 unit=device_ticks origin=first_score_start workers=3 wave_reads=128" in result.stdout
        assert "TARGETED_PRODUCER arm=ccu-worker4 reference=historical-aiv scope=queries matched=80" in result.stdout
    report = json.loads((tmp_path / "compare.json").read_text())["targeted"]
    assert report["comparisons"]["ccu-early-worker4-wide"]["ccu-early-worker4"]["delta_mean_us"] == pytest.approx(-10)
    item = report["diagnostic_samples"]["ccu-early-worker4"][1]
    node = item["nodes"][0]
    assert item["origin_cycle"] < node["producer_publication_bound_cycle"] <= node["ready_observation_bound_cycle"]
    assert node["ready_observation_bound_cycle"] == node["stage1_start_cycle"] < node["stage1_end_cycle"]
    assert node["stage1_end_cycle"] < node["done_bound_cycle"] <= item["final_done_bound_cycle"]
    assert node["core0_entry_cycle"] < item["origin_cycle"] < node["stage1_start_cycle"] < node["core0_acquired_cycle"]
    assert report["timelines"]["ccu-early-worker4"]["first_core0_entered_before_publication"] == [1]*5
    worker = records["ccu-worker4"]["diagnostic_samples"][0]["get_nodes"][1]
    assert "consumer_eligible_tick" not in worker and all(
        "eligible_to_join_with_post_ticks" not in stage for stage in worker["producer_overlap"])
    wide = records["ccu-early-worker4-wide"]
    wide["ccu_ready"]["sq_depth"] = 128
    (tmp_path / "ccu-early-worker4-wide.json").write_text(json.dumps(wide))
    result = compare("--compare")
    assert result.returncode != 0 and "READY.sq_depth" in result.stderr
    wide["ccu_ready"]["sq_depth"] = 256
    wide["cache_evidence"][-1][-1] = "7"*64
    (tmp_path / "ccu-early-worker4-wide.json").write_text(json.dumps(wide))
    result = compare("--resume")
    assert result.returncode != 0 and "live cache token/KV" in result.stderr
