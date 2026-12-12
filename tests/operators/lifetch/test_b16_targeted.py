# SPDX-License-Identifier: Apache-2.0
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from b16_ccu_probe import MIX_CCU_ARMS, MIX_CCU_PATCHES, Probe, SPLIT_FIRST_ARMS, TARGETED_ARMS, read_ccu_ready, read_graph_order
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


def targeted_records(monkeypatch, arms=TARGETED_ARMS):
    counts = [2000] * 7 + [499] + [0] * 12
    monkeypatch.setattr(stages, "COUNTS", counts)
    controls = {r["audit_key"]: r for r in audit_records()}
    template = controls["ccu-overlap4-resolver2"]
    records = {}
    for i, key in enumerate(arms):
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
        if arms in (SPLIT_FIRST_ARMS, MIX_CCU_ARMS):
            r.update(split_first=p.split_first, rolling_cke=p.rolling_cke)
            r["identity"]["targeted_sdk_patches_sha256"]["kvaf-ccu-rolling-cke"] = "f"*64
            if p.split_first:
                r["captured_launches"]["mix"] = [[0, 4], [4, 20]]
            if p.uses_ccu:
                r["ccu_ready"]["rolling_cke"] = int(p.rolling_cke)
                r["producer_only"] = dict(timing=timing_summary([95+i]*10))
            if arms == MIX_CCU_ARMS:
                r.update(mix_ccu=p.mix_ccu, fused_tail=p.fused_tail,
                         fetch_aiv_count=p.fetch_aiv_count, post_aiv_count=16)
                r["identity"].update(physical_npu="0", device=0)
                r["identity"]["targeted_sdk_patches_sha256"].update({name: "b"*64 for name in MIX_CCU_PATCHES})
                if p.uses_ccu:
                    r["ccu_ready"].update(mix_gate=int(p.mix_ccu), fused_tail=int(p.fused_tail))
                else:
                    for sample in r["diagnostic_samples"]:
                        workers = sample["get_nodes"][0]["workers"]
                        for worker in range(1, 4):
                            workers.append(dict(workers[0], worker=worker, reads=0))
                if p.mix_ccu:
                    r["graph_order"].update(mix_leases=10, resolver_blocks=2)
                    for report in r["diagnostic_samples"]:
                        for node in report["get_nodes"]:
                            node["resolver_scope"] = "mix_full_leader"
            elif key in ("ccu-lookahead4", "ccu-rolling4"):
                chunks = [dict(begin_row=b, end_row=b+4, reads=sum(counts[b:b+4])) for b in range(0, 20, 4)]
                r["transport_probe"] = dict(ledger_mode="reused" if p.rolling_cke else "captured", same_order=True,
                    ledger_sha256="3"*64, oracle_sha256="4"*64, row_counts=counts, reads=sum(counts),
                    payload_bytes=sum(counts)*656, measurements={"ccu_rows4": dict(
                        correctness="PASS", chunks=chunks, **timing_summary([135-i]*10))})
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


def test_split_first_archive_requires_two_real_mix_launches_and_native_microcode(tmp_path, monkeypatch):
    runner = Path(__file__).with_name("b16_ccu.sh")
    (tmp_path / "split-first").touch()
    records = targeted_records(monkeypatch, SPLIT_FIRST_ARMS)
    for key, record in records.items():
        (tmp_path / f"{key}.json").write_text(json.dumps(record))

    def compare(command):
        return subprocess.run(["bash", str(runner), command, str(tmp_path)], capture_output=True, text=True,
                              env=dict(os.environ, PEER_REPLAY_PYTHON=sys.executable))

    for command in ("--compare", "--resume"):
        proc = compare(command)
        assert proc.returncode == 0, proc.stderr
        assert "SPLIT_FIRST_WINDOW arm=ccu-split-first4-rolling reference=ccu-split-first4" in proc.stdout
        assert "SPLIT_FIRST_TIMELINE arm=ccu-split-first4-rolling reference=ccu-rolling4" in proc.stdout
        assert "GET_ONLY_DELTA arm=ccu-rolling4 reference=ccu-lookahead4" in proc.stdout
    report = json.loads((tmp_path / "compare.json").read_text())["split_first"]
    combo = report["first_get_contrasts"]["ccu-split-first4-rolling"]
    assert set(combo) == {"ccu-lookahead4", "ccu-split-first4", "ccu-rolling4"}
    assert report["configured_gates"]["ccu-split-first4-rolling"] == ["first_mix_complete_event"] + ["producer_value_wait"]*4
    assert report["isolated_producer_timing"]["ccu-split-first4"]["samples"] == 10
    assert len(combo["ccu-split-first4"]["tail_after_first_stage1_end"]["candidate_ticks"]) == 5
    isolated = tmp_path / "ccu-rolling4.json"
    bad_ledger = json.loads(isolated.read_text())
    bad_ledger["transport_probe"]["oracle_sha256"] = "9"*64
    isolated.write_text(json.dumps(bad_ledger))
    assert "GET-only oracle_sha256" in compare("--compare").stderr
    isolated.write_text(json.dumps(records["ccu-rolling4"]))
    path = tmp_path / "ccu-split-first4-rolling.json"
    bad = json.loads(path.read_text())
    bad["captured_launches"]["mix"] = [[0, 20]]
    path.write_text(json.dumps(bad))
    assert "clean capture" in compare("--compare").stderr
    bad["captured_launches"]["mix"] = [[0, 4], [4, 20]]
    bad["ccu_ready"]["rolling_cke"] = 0
    path.write_text(json.dumps(bad))
    assert "READY.rolling_cke" in compare("--resume").stderr


def test_rolling_microcode_log_is_required_only_for_new_suite(tmp_path):
    log = tmp_path / "arm.log"
    ready = ("[KVAF_CCU] READY mode=loop resolver=aiv workers=4 aiv_cores=2 wave_reads=64 "
             "prime_waves=8 pipeline=1 sq_wqe_blocks=512 sq_depth=128 cq_depth=256")
    log.write_text(ready + "\n")
    assert "rolling_cke" not in read_ccu_ready(log, "ccu-lookahead4", uses_ccu=True)
    with pytest.raises(ValueError, match="READY.rolling_cke"):
        read_ccu_ready(log, "ccu-lookahead4", uses_ccu=True, rolling_cke=False)
    log.write_text(ready + " rolling_cke=1\n")
    assert read_ccu_ready(log, "ccu-rolling4", uses_ccu=True, rolling_cke=True)["rolling_cke"] == 1
    with pytest.raises(ValueError, match="READY.rolling_cke"):
        read_ccu_ready(log, "ccu-lookahead4", uses_ccu=True, rolling_cke=False)


def test_head_and_tail_use_each_replay_clock_and_include_empty_joins():
    from b16_targeted_report import _first_get_contrast
    def sample(origin, start, end, payload_end, final):
        first = dict(reads=2, producer_publication_bound_cycle=origin+40, stage1_start_cycle=origin+start,
                     stage1_end_cycle=origin+end, done_bound_cycle=origin+payload_end)
        empty = dict(reads=0, done_bound_cycle=origin+final)
        return dict(origin_cycle=origin, nodes=[first, empty], final_done_bound_cycle=origin+final)

    ref = [sample(i*100_000, 70, 80, 180, 190) for i in range(1, 6)]
    cand = [sample(i*40_000, 50, 60, 200, 216) for i in range(7, 12)]
    result = _first_get_contrast(ref, cand)
    assert result["first_stage1_start"]["median_delta_ticks"] == -20
    assert result["first_release_to_stage1"]["median_delta_ticks"] == -20
    assert result["tail_after_first_stage1_end"]["median_delta_ticks"] == 46
    assert result["last_payload_join"]["median_delta_ticks"] == 20
    assert result["tail_after_last_payload_join"]["median_delta_ticks"] == 6
    assert result["final_join"]["median_delta_ticks"] == 26


def test_mix_ccu_archive_and_implementation_evidence(tmp_path, monkeypatch):
    runner = Path(__file__).with_name("b16_ccu.sh")
    (tmp_path / "mix-ccu").touch()
    records = targeted_records(monkeypatch, MIX_CCU_ARMS)
    for key, record in records.items():
        (tmp_path / f"{key}.json").write_text(json.dumps(record))

    def compare(command):
        return subprocess.run(["bash", str(runner), command, str(tmp_path)], capture_output=True, text=True,
                              env=dict(os.environ, PEER_REPLAY_PYTHON=sys.executable))

    for command in ("--compare", "--resume"):
        proc = compare(command)
        assert proc.returncode == 0, proc.stderr
        assert "MIX_CCU_PLAN arm=ccu-mix4 first_score_aivs=64 later_score_aivs=46 post_aivs=16 mix_resolver_aivs=2" in proc.stdout
        assert "MIX_CCU_WINDOW arm=ccu-mix4 reference=ccu-split-first4" in proc.stdout
        assert "MIX_CCU_TIMELINE arm=ccu-mix4-tail-rolling reference=ccu-mix4-tail " in proc.stdout
        assert "beat_all=ccu-split-first4,ccu-mix4,ccu-mix4-tail,ccu-mix4-tail-rolling" in proc.stdout
        assert "reads=14499 logical_output_match=MATCH correctness=PASS" in proc.stdout
    report = json.loads((tmp_path / "compare.json").read_text())["mix_ccu"]
    assert report["configured_gates"]["ccu-mix4"] == ["mix_resolver_to_ccu"] * 5
    assert report["geometry"]["historical-aiv"]["later_score_aivs"] == 44
    assert report["geometry"]["ccu-lookahead4"]["first_score_aivs"] == 62
    assert report["geometry"]["ccu-lookahead4"]["later_score_aivs"] == 46
    assert report["comparisons"]["ccu-mix4-tail"]["ccu-mix4"]["delta_p50_us"] == pytest.approx(-10)

    path = tmp_path / "ccu-mix4-tail-rolling.json"
    for section, key, value, expected in [
            ("graph_order", "mix_leases", 9, "GRAPH_MIX"),
            ("ccu_ready", "mix_gate", 0, "READY.mix_gate"),
            ("ccu_ready", "fused_tail", 0, "READY.fused_tail"),
            ("identity", "physical_npu", "4", "identity.physical_npu")]:
        bad = deepcopy(records["ccu-mix4-tail-rolling"])
        bad[section][key] = value
        path.write_text(json.dumps(bad))
        assert expected in compare("--compare").stderr
    bad = deepcopy(records["ccu-mix4-tail-rolling"])
    bad["diagnostic_samples"][0]["producer_stages"]["score_shards"][4]["aiv"] = 46
    path.write_text(json.dumps(bad))
    assert "score shard outside" in compare("--resume").stderr


def test_mix_ccu_requires_five_native_leases_per_capture_and_transport_flags(tmp_path):
    log = tmp_path / "arm.log"
    key = "ccu-mix4-tail"
    order = "[KVAF_CCU] GRAPH_ORDER disjoint_worker_lookahead=0 workers=4\n"
    lease = "[KVAF_CCU] GRAPH_MIX resolver_blocks=2 workers=4 wave_reads=64\n"
    ready = ("[KVAF_CCU] READY mode=loop resolver=aiv workers=4 aiv_cores=2 wave_reads=64 "
             "prime_waves=8 pipeline=1 sq_wqe_blocks=512 sq_depth=128 cq_depth=256 "
             "mix_gate=1 fused_tail=1 rolling_cke=0\n")
    log.write_text(ready + (order + lease) * 10)
    observed = read_graph_order(log, key, Probe(key))
    assert observed["mix_leases"] == 10 and observed["resolver_blocks"] == 2
    flags = Probe(key).microcode_flags(False, True)
    assert flags == dict(mix_gate=True, fused_tail=True, rolling_cke=False)
    assert Probe("ccu-mix4").microcode_flags(False, True) == dict(mix_gate=True, fused_tail=False, rolling_cke=False)
    assert all(Probe("ccu-mix4-tail-rolling").microcode_flags(False, True).values())
    assert all(not any(Probe(k).microcode_flags(False, True).values()) for k in MIX_CCU_ARMS[:4])
    assert read_ccu_ready(log, key, uses_ccu=True, **flags)["mix_gate"] == 1
    with pytest.raises(ValueError, match="GRAPH_MIX"):
        read_graph_order(log, "ccu-split-first4", Probe("ccu-split-first4"))
    log.write_text(ready + ready.replace("fused_tail=1", "fused_tail=0"))
    with pytest.raises(ValueError, match="READY.fused_tail"):
        read_ccu_ready(log, key, uses_ccu=True, **flags)
    for broken in [(order+lease)*9, (order+lease)*10 + lease, (order+lease.replace("blocks=2", "blocks=4"))*10]:
        log.write_text(broken)
        with pytest.raises(ValueError, match="GRAPH_MIX"):
            read_graph_order(log, key, Probe(key))
