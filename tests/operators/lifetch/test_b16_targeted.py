# SPDX-License-Identifier: Apache-2.0
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from b16_ccu_probe import (MIX_CCU_ARMS, MIX_CCU_PATCHES, POST_CCU_ARMS, POST_CCU_LEGACY_ARMS,
                           POST_CCU_PAIRS, POST_CCU_STRIPED,
                           Probe, SPLIT_FIRST_ARMS, TARGETED_ARMS, compare_audit, read_ccu_ready, read_graph_order,
                           post_partitions)
from b16_targeted_report import targeted_report
from b16_stage_diagnostics import striped_worker_reads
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
    if arms == POST_CCU_ARMS:
        counts[7], counts[8] = counts[8], counts[7]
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
        if arms in (SPLIT_FIRST_ARMS, MIX_CCU_ARMS, POST_CCU_ARMS):
            r.update(split_first=p.split_first, rolling_cke=p.rolling_cke)
            r["identity"]["targeted_sdk_patches_sha256"]["kvaf-ccu-rolling-cke"] = "f"*64
            if p.split_first:
                r["captured_launches"]["mix"] = [[0, 4], [4, 20]]
            if p.uses_ccu:
                r["ccu_ready"]["rolling_cke"] = int(p.rolling_cke)
                r["producer_only"] = dict(timing=timing_summary([95+i]*10))
            if arms == POST_CCU_ARMS:
                r["post_ccu"] = p.post_ccu
                r["post_stripe"] = p.post_stripe
                r.update(post_chain=p.post_chain, post_rotate=p.post_rotate, combined_reset=p.combined_reset,
                         fast_publish=p.fast_publish, post_aligned=p.post_aligned)
                if p.prefilled or key == "historical-aiv":
                    lengths = post_partitions(counts)
                    r["transport_probe"] = dict(checked=10, gates_open=5, correctness="PASS",
                        row_counts=counts, reads=sum(counts), payload_bytes=656*sum(counts),
                        group_reads=lengths["rows"], ledger_mode="reused",
                        ledger_sha256="3"*64, source_sha256="4"*64, oracle_sha256="5"*64,
                        timing=timing_summary([150-i]*10))
                    probe = r["transport_probe"]
                    aligned = dict(probe, group_reads=lengths["aligned"], ledger_mode="reused")
                    if p.prefill_whole:
                        probe["whole"] = dict(probe, group_reads=lengths["whole"], gates_open=1, ledger_mode="reused")
                    if p.prefilled:
                        probe["aligned"] = aligned
                    else:
                        probe.update(gates_open=0, group_reads=lengths["whole"], ledger_mode="captured")
                for sample in r["diagnostic_samples"]:
                    shards = sample["producer_stages"]["score_shards"]
                    for row in range(0, 20, 4):
                        available = 2 * p.producer_aics - (16 + p.fetch_aiv_count if row else 0)
                        shards.extend(dict(shards[row], aiv=i) for i in range(1, available))
                if p.uses_ccu:
                    r["ccu_ready"].update(device=0, physical=0)
                    r["producer_only"]["embedded_descriptors"] = p.mix_ccu
            if arms in (MIX_CCU_ARMS, POST_CCU_ARMS):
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
                    count = 972 if p.rolling_cke else (956 if p.fused_tail else 607)
                    r["ccu_ready"].update(workers=p.ccu_workers, ordinary_count=600,
                                           mix_start=600 * p.ccu_workers, mix_count=count)
                    r["graph_order"].update(mix_leases=21 if p.prefill_whole else (20 if p.prefilled else 10),
                                            resolver_blocks=p.fetch_aiv_count)
                    if p.post_chain:
                        r["ccu_ready"].update(post_chain=1, post_rotate=int(p.post_rotate),
                                              mix_count=980 if p.post_rotate else 970)
                        r["graph_order"].update(missions_per_graph=6, joins_per_graph=1,
                                                chain_captures=4 if p.prefilled else 2)
                        if p.fast_publish:
                            lengths = post_partitions(counts)["aligned" if p.post_aligned else "rows"]
                            r["post_headers"] = [
                                [dict(sequence=step + 3, reads=n, active_workers=min(6, (n + 63) // 64),
                                      worker_reads=striped_worker_reads(n, 6))
                                 for n in (lengths if step < 10 else [0] * 5)] for step in range(11)]
                    if p.post_stripe:
                        r["graph_order"]["post_stripe"] = 1
                    for report in r["diagnostic_samples"]:
                        for node in report["get_nodes"]:
                            node["resolver_scope"] = "post_finalize" if p.post_ccu else "mix_full_leader"
                            if p.post_chain:
                                done = report["all_get_done_bound_tick"]
                                node.update(join_scope="chain", get_done_tick=done,
                                            stage1_end_to_join_stamp_ticks=done-node["resolver_stage1_end_tick"])
                            if p.post_ccu:
                                group = counts[node["row_begin"]:node["row_end"]]
                                node["active_ccu_workers"] = sum(n > 0 for n in group)
                                node["post_descriptor_ticks"] = [1, 3, 5, 2]
                                if p.post_stripe:
                                    if p.post_aligned:
                                        lengths = post_partitions(counts)["aligned"]
                                        part = node["row_begin"] // 4
                                        offset = sum(lengths[:part])
                                        node.update(reads=lengths[part], gathered_reads=sum(group),
                                                    request_begin=offset, request_end=offset + lengths[part])
                                    node["active_ccu_workers"] = min(p.ccu_workers, (node["reads"] + 63) // 64)
                                    node["post_descriptor_q_ticks"] = [[1, 1, 1, 1], [3, 2, 1, 1],
                                                                        [1, 1, 1, 5], [1, 2, 1, 1]]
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
             "mix_gate=1 fused_tail=1 rolling_cke=0 ordinary_count=600 mix_start=2400 mix_count=956\n")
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
    for field in ("ordinary_count=600", "mix_start=2400", "mix_count=956"):
        log.write_text(ready.replace(field, field.split("=")[0] + "=0"))
        with pytest.raises(ValueError, match="READY." + field.split("=")[0]):
            read_ccu_ready(log, key, uses_ccu=True, **flags)
    log.write_text(ready + ready.replace("fused_tail=1", "fused_tail=0"))
    with pytest.raises(ValueError, match="READY.fused_tail"):
        read_ccu_ready(log, key, uses_ccu=True, **flags)
    for broken in [(order+lease)*9, (order+lease)*10 + lease, (order+lease.replace("blocks=2", "blocks=4"))*10]:
        log.write_text(broken)
        with pytest.raises(ValueError, match="GRAPH_MIX"):
            read_graph_order(log, key, Probe(key))


def test_post_ccu_archive_and_strict_same_microcode_pair(tmp_path, monkeypatch):
    runner = Path(__file__).with_name("b16_ccu.sh")
    (tmp_path / "post-ccu").touch()
    records = targeted_records(monkeypatch, POST_CCU_ARMS)
    # This candidate beats all three historical controls but only wins the
    # median against its same-microcode two-resolver control.
    records["ccu-post4-tail-rolling"]["timing"] = timing_summary([150] * 9 + [320])
    # Median wins alone must also fail the comparison to the same-card AIV.
    records["ccu-post6-stream"]["timing"] = timing_summary([190] * 9 + [310])
    for key, record in records.items():
        (tmp_path / f"{key}.json").write_text(json.dumps(record))
    for command in ("--compare", "--resume"):
        proc = subprocess.run(["bash", str(runner), command, str(tmp_path)], capture_output=True, text=True,
                              env=dict(os.environ, PEER_REPLAY_PYTHON=sys.executable))
        assert proc.returncode == 0, proc.stderr
        assert "POST_CCU_PLAN arm=ccu-post4-tail first_score_aivs=64 later_score_aivs=48 post_aivs=16 mix_resolver_aivs=0" in proc.stdout
        assert "min_observed_score_aivs_per_round=64,48,48,48,48" in proc.stdout
        assert "POST_CCU_PLAN arm=ccu-mix4-tail first_score_aivs=64 later_score_aivs=46 post_aivs=16 mix_resolver_aivs=2" in proc.stdout
        assert "POST_CCU_PLAN arm=historical-aiv first_score_aivs=64 later_score_aivs=44 post_aivs=16" in proc.stdout
        pairs = [line for line in proc.stdout.splitlines() if line.startswith("POST_CCU_PAIR ")]
        assert len(pairs) == 2
        assert "beat_same_config=YES beat_pair_and_controls=YES" in pairs[0]
        assert "beat_same_config=NO beat_pair_and_controls=NO" in pairs[1]
        steps = [line for line in proc.stdout.splitlines() if line.startswith("POST_CCU_STEP ")]
        assert len(steps) == 9
        assert "arm=ccu-post6-publish reference=ccu-post6-stream" in steps[6]
        assert "arm=ccu-post6-fastchain reference=ccu-post6-reset" in steps[7]
        assert "arm=ccu-post6-align reference=ccu-post6-fastchain" in steps[8]
        assert "TARGETED_DELTA arm=ccu-post6-align reference=ccu-post6-publish " in proc.stdout
        assert "arm=ccu-post6-whole producer=off gates_open=1 checked=10/10" in proc.stdout
        assert "POST_CCU_WHOLE same_ledger=1 ccu_prefilled_minus_aiv_direct_mean_us=-9.00" in proc.stdout
        assert proc.stdout.count("reference=ccu-post6-whole same_worker_order=1") == 2
        assert "arm=ccu-post6-chain reference=ccu-post6-stream" in steps[3]
        assert "arm=ccu-post6-reset reference=ccu-post6-chain" in steps[4]
        assert "arm=ccu-post6-rotate reference=ccu-post6-reset" in steps[5]
        assert "POST_CCU_FLOW same_source=1 same_ledger=1 chain_minus_stream_mean_us=-1.00" in proc.stdout
        assert proc.stdout.count("POST_CCU_ALIGNMENT reference=") == 2
        assert "POST_CCU_ALIGNMENT reference=ccu-post6-chain producer=off same_ledger=1" in proc.stdout
        assert "POST_CCU_LANES arm=historical-aiv origin=first_score_start" in proc.stdout
        assert "POST_CCU_LANES arm=ccu-post6-rotate origin=first_score_start" in proc.stdout
        assert "arm=ccu-post4-stripe reference=ccu-post4-tail" in steps[0]
        assert "arm=ccu-post4-stream reference=ccu-post4-stripe" in steps[1]
        assert "arm=ccu-post6-stream reference=ccu-post4-stream" in steps[2]
        assert "beat_aiv=YES beat_all=YES" in steps[1]
        assert "beat_aiv=NO beat_all=NO" in steps[2]
        assert "reads=14499 logical_output_match=MATCH correctness=PASS" in proc.stdout
    report = json.loads((tmp_path / "compare.json").read_text())["post_ccu"]
    assert report["producer_swimlanes"]["ccu-post6-chain"]["score_start_tick"] == [0, 40, 80, 120, 160]
    for key, reference in POST_CCU_PAIRS.items():
        assert key in report["beats_three_controls"]
        assert report["post_pairs"][key]["reference"] == reference
        assert report["configured_gates"][key] == ["post_finalize_to_ccu"] * 5
        assert report["timelines"][key]["resolver_scope"] == "post_finalize"
        assert report["timelines"][key]["active_workers_per_group"] == [4, 3, 1, 0, 0]
        assert report["timelines"][key]["median_max_row_pack_ticks_per_group"] == [5] * 5
        assert sum(report["timelines"][key]["total_reads_per_group"]) == 14499
        assert report["post_pairs"][key]["producer_delta"]["delta_mean_us"] == 2
        assert report["timelines"][reference]["active_workers_per_group"] == [4, 4, 4, 0, 0]
        assert report["producer_stages"][key][reference]["status"] == "COMPARED"
        assert report["isolated_producer_timing"][key]["embedded_descriptors"] is True
        assert report["isolated_producer_timing"][reference]["embedded_descriptors"] is True
        assert report["timelines"][reference]["resolver_scope"] == "mix_full_leader"
    assert report["post_pairs"]["ccu-post4-tail"]["delta_p50_us"] == pytest.approx(-20)
    assert report["post_pairs"]["ccu-post4-tail-rolling"]["direction"] == "mean_p50_disagree"
    for key, reference in zip(POST_CCU_STRIPED, ("ccu-post4-tail", "ccu-post4-stripe", "ccu-post4-stream")):
        step = report["post_steps"][key]
        assert step["reference"] == reference
        assert step["producer_delta"]["delta_mean_us"] == (2 if key == "ccu-post4-stripe" else 1)
        assert step["aiv_delta"] == report["comparisons"][key]["historical-aiv"]
        assert report["producer_stages"][key][reference]["status"] == "COMPARED"
        assert reference in report["first_get_contrasts"][key]
        timeline = report["timelines"][key]
        workers = 6 if key == "ccu-post6-stream" else 4
        assert timeline["workers"] == workers
        assert len(timeline["median_header_ticks"]) == len(timeline["median_join_bound_ticks"]) == 5
        assert len(timeline["median_header_minus_prev_join_ticks"]) == 4
        assert all(a < b for a, b in zip(timeline["median_header_ticks"], timeline["median_join_bound_ticks"]))
        assert timeline["active_workers_per_group"] == [workers] * 3 + [0, 0]
        assert timeline["median_max_row_pack_ticks_per_group"] == [5] * 5
        groups = timeline["planned_worker_reads_per_group"]
        assert groups[2] == ([128, 115, 64, 64, 64, 64] if workers == 6 else [128, 128, 128, 115])
        assert list(map(max, groups)) == timeline["max_worker_reads_per_group"]
        assert list(map(sum, groups)) == timeline["total_reads_per_group"]
    assert report["post_steps"]["ccu-post6-stream"]["aiv_delta"]["direction"] == "mean_p50_disagree"
    assert "ccu-post6-stream" not in report["beats_three_controls"]
    for key in ("ccu-post6-chain", "ccu-post6-reset", "ccu-post6-rotate", "ccu-post6-fastchain"):
        timeline = report["timelines"][key]
        assert "median_join_bound_ticks" not in timeline and "median_header_minus_prev_join_ticks" not in timeline
        assert (timeline["missions"], timeline["joins"], timeline["join_scope"]) == (6, 1, "chain")
        assert timeline["combined_reset"] == int(not key.endswith("-chain"))
        assert timeline["post_rotate"] == int(key.endswith("-rotate"))
        assert sum(timeline["planned_reads_per_worker"]) == 14499
        baseline = report["timelines"]["ccu-post6-stream"]["planned_worker_reads_per_group"]
        expected = [row[i:] + row[:i] for i, row in enumerate(baseline)] if key.endswith("-rotate") else baseline
        assert timeline["planned_worker_reads_per_group"] == expected
        assert len(timeline["median_header_ticks"]) == 5

    fast, aligned = "ccu-post6-fastchain", "ccu-post6-align"
    for key, ref in ((fast, "ccu-post6-reset"), (aligned, fast), (aligned, "ccu-post6-publish")):
        assert report["comparisons"][key][ref]["direction"] == "faster"
        assert report["producer_stages"][key][ref]["status"] == "COMPARED"
        assert ref in report["first_get_contrasts"][key]
    assert report["post_steps"][fast]["producer_delta"]["delta_mean_us"] == 3
    assert report["post_steps"][aligned]["producer_delta"]["delta_mean_us"] == 1
    timeline = report["timelines"][aligned]
    assert (timeline["missions"], timeline["joins"], timeline["join_scope"]) == (6, 1, "chain")
    assert "median_join_bound_ticks" not in timeline
    assert timeline["post_aligned"] == 1
    assert timeline["gathered_reads_per_group"] == [8000, 6000, 499, 0, 0]
    assert timeline["request_offsets"] == [0, 7680, 13824, 14208, 14208, 14499]
    assert timeline["total_reads_per_group"] == [7680, 6144, 384, 0, 291]
    assert timeline["active_workers_per_group"] == [6, 6, 6, 0, 5]
    assert timeline["planned_worker_reads_per_group"][-1] == [64, 64, 64, 64, 35, 0]
    assert timeline["planned_reads_per_worker"] == [2432, 2432, 2432, 2432, 2403, 2368]
    for sample in report["diagnostic_samples"][aligned]:
        tail = sample["nodes"][-1]
        assert (tail["gathered_reads"], tail["reads"], tail["request_begin"], tail["request_end"]) == (
            0, 291, 14208, 14499)


def test_post_aligned_checks_every_replay_and_exact_interval(monkeypatch):
    records = targeted_records(monkeypatch, POST_CCU_ARMS)
    audit = compare_audit(list(records.values()), POST_CCU_ARMS)
    candidate = records["ccu-post6-align"]
    headers = candidate["post_headers"]
    for step, field, bad in ((0, "reads", 0), (6, "sequence", 8), (9, "active_workers", 0),
                             (10, "worker_reads", [1, 0, 0, 0, 0, 0])):
        orig = headers[step][-1][field]
        headers[step][-1][field] = bad
        with pytest.raises(ValueError, match="publication"):
            targeted_report(audit, records, post_ccu=True)
        headers[step][-1][field] = orig
    last = headers.pop()
    with pytest.raises(ValueError, match="retained Post CCU headers"):
        targeted_report(audit, records, post_ccu=True)
    headers.append(last)
    node = candidate["diagnostic_samples"][-1]["get_nodes"][-1]
    for field in ("gathered_reads", "request_begin", "request_end", "reads"):
        expected = node.pop(field)
        for value in (None, expected + 1, float(expected)):
            if value is not None:
                node[field] = value
            with pytest.raises(ValueError, match="GET count" if field == "reads" else field):
                targeted_report(audit, records, post_ccu=True)
        node[field] = expected
    node["active_ccu_workers"] = 0  # No rows gathered here, but 291 reads were carried forward.
    with pytest.raises(ValueError, match="worker evidence"):
        targeted_report(audit, records, post_ccu=True)
    node["active_ccu_workers"] = 5
    for key, field in (("historical-aiv", "post_aligned"), ("ccu-post6-align", "post_aligned"),
                       ("ccu-post6-fastchain", "fast_publish"), ("ccu-post6-align", "combined_reset")):
        expected = records[key].pop(field)
        with pytest.raises(ValueError, match=field):
            targeted_report(audit, records, post_ccu=True)
        records[key][field] = expected


def test_post_ccu_accepts_only_complete_archives(monkeypatch):
    records = targeted_records(monkeypatch, POST_CCU_ARMS)
    audit = compare_audit(list(records.values()), POST_CCU_ARMS)
    assert len(POST_CCU_LEGACY_ARMS) == 14
    assert POST_CCU_ARMS == (*POST_CCU_LEGACY_ARMS, "ccu-post6-fastchain", "ccu-post6-align")
    for missing in ("ccu-post6-fastchain", "ccu-post6-align", "ccu-post6-publish"):
        partial = {key: r for key, r in records.items() if key != missing}
        with pytest.raises(ValueError, match="complete"):
            targeted_report(audit, partial, post_ccu=True)
    with pytest.raises(ValueError, match="complete"):
        targeted_report(audit, dict(records, unexpected={}), post_ccu=True)
    legacy = {key: records[key] for key in POST_CCU_LEGACY_ARMS}
    with pytest.raises(ValueError, match="post_aligned"):
        targeted_report(audit, legacy, post_ccu=True)
    for record in legacy.values():
        del record["post_aligned"]
    audit = compare_audit(list(legacy.values()), POST_CCU_LEGACY_ARMS)
    report = targeted_report(audit, legacy, post_ccu=True)
    assert tuple(report["timing"]) == POST_CCU_LEGACY_ARMS
    assert len(report["post_steps"]) == 7
    assert report["post_steps"]["ccu-post6-publish"]["reference"] == "ccu-post6-stream"
    assert "post_aligned" not in json.dumps(report)


def test_prefilled_get_requires_paired_byte_evidence(monkeypatch):
    records = targeted_records(monkeypatch, POST_CCU_ARMS)
    def report():
        return targeted_report(compare_audit(list(records.values()), POST_CCU_ARMS), records, post_ccu=True)
    candidate = records["ccu-post6-chain"]
    prefilled = candidate["transport_probe"]
    assert report()["prefilled_get"]["same_ledger"]
    stream = records["ccu-post6-stream"]["transport_probe"]
    for item in (prefilled, stream["whole"], stream["aligned"], prefilled["aligned"]):
        for field in ("ledger_sha256", "oracle_sha256", "source_sha256"):
            original, item[field] = item[field], "a"*64
            with pytest.raises(ValueError, match=field):
                report()
            item[field] = original
    stream["aligned"]["group_reads"][0] += 1
    with pytest.raises(ValueError, match="incomplete prefilled"):
        report()
    stream["aligned"]["group_reads"][0] -= 1
    prefilled["checked"] = 9
    with pytest.raises(ValueError, match="incomplete prefilled"):
        report()
    prefilled["checked"] = 10
    candidate["diagnostic_samples"][0]["get_nodes"][0]["get_done_tick"] -= 1
    with pytest.raises(ValueError, match="shared Post chain join"):
        report()


def test_post_stripe_rejects_wrong_fork_and_descriptor_evidence(monkeypatch):
    records = targeted_records(monkeypatch, POST_CCU_ARMS)
    key = "ccu-post6-stream"
    source = records[key]

    def compare():
        return targeted_report(compare_audit(list(records.values()), POST_CCU_ARMS), records, post_ccu=True)

    for field, value, error in (
            ("post_stripe", False, "post_stripe"),
            ("graph_order", dict(source["graph_order"], post_stripe=0), "GRAPH_MIX"),
            ("graph_order", dict(source["graph_order"], disjoint_worker_lookahead=0), "GRAPH_ORDER"),
            ("ccu_ready", dict(source["ccu_ready"], mix_start=2400), "READY.mix_start"),
            ("ccu_ready", dict(source["ccu_ready"], workers=4), "READY.workers")):
        records[key] = dict(source, **{field: value})
        with pytest.raises(ValueError, match=error):
            compare()
    records[key] = source
    nodes = source["diagnostic_samples"][0]["get_nodes"]
    original = nodes[2]
    for field, value, error in (
            ("worker_lookahead", False, "worker evidence"),
            ("consumer_eligible_tick", nodes[1]["get_done_tick"], "worker evidence"),
            ("active_ccu_workers", 1, "worker evidence"),
            ("post_descriptor_ticks", [1, 3, 4, 2], "descriptor times"),
            ("post_descriptor_q_ticks", [[1, 2, 3]] * 4, "descriptor times"),
            ("post_descriptor_q_ticks", [[1, 1, -1, 1]] * 4, "descriptor times")):
        nodes[2] = dict(original, **{field: value})
        with pytest.raises(ValueError, match=error):
            compare()


def test_post_ccu_rejects_mislabelled_outputs_and_geometry(monkeypatch):
    records = targeted_records(monkeypatch, POST_CCU_ARMS)

    def compare():
        return targeted_report(compare_audit(list(records.values()), POST_CCU_ARMS), records, post_ccu=True)

    for name in ("kvaf-ccu-die-init", "kvaf-ccu-split-entry"):
        for record in records.values():
            del record["identity"]["targeted_sdk_patches_sha256"][name]
        with pytest.raises(ValueError, match="SDK patch digests"):
            compare()
        for record in records.values():
            record["identity"]["targeted_sdk_patches_sha256"][name] = "b"*64

    key = "ccu-post4-tail-rolling"
    source = records[key]
    for field, value, error in (
            ("post_ccu", False, "post_ccu"),
            ("fetch_aiv_count", 2, "lane allocation"),
            ("post_aiv_count", 14, "lane allocation"),
            ("producer_aics", 31, "expected producer_aics"),
            ("graph_order", dict(source["graph_order"], resolver_blocks=2), "GRAPH_MIX"),
            ("identity", dict(source["identity"], physical_npu="4"), "identity.physical_npu"),
            ("ccu_ready", dict(source["ccu_ready"], physical=4), "READY device"),
            ("ccu_ready", dict(source["ccu_ready"], rolling_cke=0), "READY.rolling_cke"),
            ("ccu_ready", dict(source["ccu_ready"], mix_count=956), "READY.mix_count"),
            ("ccu_ready", dict(source["ccu_ready"], ordinary_count=972), "READY.ordinary_count"),
            ("ccu_ready", dict(source["ccu_ready"], mix_start=0), "READY.mix_start"),
            ("producer_only", dict(source["producer_only"], embedded_descriptors=False), "producer-only capture"),
            ("checked", source["checked"][:-1], "10 checked replays")):
        records[key] = dict(source, **{field: value})
        with pytest.raises(ValueError, match=error):
            compare()
    records[key] = source
    sample = source["diagnostic_samples"][0]
    sample["get_nodes"][1]["active_ccu_workers"] = 4
    with pytest.raises(ValueError, match="worker evidence"):
        compare()
    sample["get_nodes"][1]["active_ccu_workers"] = 3
    sample["get_nodes"][0]["resolver_scope"] = "mix_full_leader"
    with pytest.raises(ValueError, match="publication"):
        compare()
    sample["get_nodes"][0]["resolver_scope"] = "post_finalize"
    sample["producer_stages"]["score_shards"][4]["aiv"] = 48
    with pytest.raises(ValueError, match="score shard outside"):
        compare()
    shards = sample["producer_stages"]["score_shards"]
    shards[4]["aiv"] = 0
    last = shards.pop()
    assert last["aiv"] == 47
    with pytest.raises(ValueError, match="missing active score lanes"):
        compare()
    shards.append(last)
    # Beating a regressed pair alone cannot qualify either.
    records["ccu-mix4-tail-rolling"]["timing"] = timing_summary([210] * 10)
    source["timing"] = timing_summary([185] * 10)
    pair = compare()["post_pairs"][key]
    assert pair["beats_two_resolvers"] and not pair["beats_pair_and_controls"]


def test_post_ccu_validates_real_zero_resolver_leases_and_same_card(tmp_path):
    log = tmp_path / "post.log"
    ready = ("[KVAF_CCU] READY mode=loop resolver=aiv workers=4 device=0 physical=4 aiv_cores=2 wave_reads=64 "
             "prime_waves=8 pipeline=1 sq_wqe_blocks=512 sq_depth=128 cq_depth=256 mix_gate=1 fused_tail=1 rolling_cke=0 "
             "ordinary_count=600 mix_start=2400 mix_count=956\n")
    order = "[KVAF_CCU] GRAPH_ORDER disjoint_worker_lookahead=0 workers=4\n"
    lease = "[KVAF_CCU] GRAPH_MIX resolver_blocks=0 workers=4 wave_reads=64\n"
    log.write_text(ready + (order + lease) * 10)
    key = "ccu-post4-tail"
    probe = Probe(key)
    assert probe.post_ccu and probe.mix_ccu and probe.persistent and probe.resolver_lookahead
    assert probe.fetch_aiv_count == 0 and probe.producer_aics == 32
    for candidate, reference in POST_CCU_PAIRS.items():
        assert Probe(candidate).microcode_flags(False, True) == Probe(reference).microcode_flags(False, True)
    flags = probe.microcode_flags(False, True)
    assert read_ccu_ready(log, key, uses_ccu=True, physical_device=4, **flags)["physical"] == 4
    with pytest.raises(ValueError, match="READY device"):
        read_ccu_ready(log, key, uses_ccu=True, physical_device=0, **flags)
    assert read_graph_order(log, key, probe)["resolver_blocks"] == 0
    with pytest.raises(ValueError, match="GRAPH_MIX"):
        read_graph_order(log, "ccu-mix4-tail", Probe("ccu-mix4-tail"))
    log.write_text(ready + (order + lease) * 9 + order + lease.replace("blocks=0", "blocks=2"))
    with pytest.raises(ValueError, match="GRAPH_MIX"):
        read_graph_order(log, key, probe)


@pytest.mark.parametrize("key,workers,independent", [
    ("ccu-post4-stripe", 4, 0), ("ccu-post4-stream", 4, 1), ("ccu-post6-stream", 6, 1),
    ("ccu-post6-publish", 6, 1),
])
def test_striped_post_verifies_worker_programs_and_fork(tmp_path, key, workers, independent):
    log = tmp_path / "stripe.log"
    ready = (f"[KVAF_CCU] READY mode=loop resolver=aiv workers={workers} device=0 physical=1 aiv_cores=2 "
             "wave_reads=64 prime_waves=8 pipeline=1 sq_wqe_blocks=512 sq_depth=128 cq_depth=256 "
             f"mix_gate=1 fused_tail=1 rolling_cke=0 ordinary_count=600 mix_start={600 * workers} mix_count=956\n")
    order = f"[KVAF_CCU] GRAPH_ORDER disjoint_worker_lookahead={independent} workers={workers}\n"
    lease = f"[KVAF_CCU] GRAPH_MIX resolver_blocks=0 workers={workers} wave_reads=64 stripe=1\n"
    probe = Probe(key)
    flags = probe.microcode_flags(False, True)
    assert flags == dict(mix_gate=True, fused_tail=True, rolling_cke=False)
    leases = 21 if probe.prefilled else 10
    log.write_text(ready + (order + lease) * leases)
    assert read_graph_order(log, key, probe) == dict(disjoint_worker_lookahead=independent, workers=workers,
        ready_wait=False, mix_leases=leases, resolver_blocks=0, post_stripe=1)
    assert read_ccu_ready(log, key, uses_ccu=True, physical_device=1, **flags)["mix_start"] == 600 * workers
    for damaged in (lease.replace(" stripe=1", ""), lease.replace("stripe=1", "stripe=0"),
                    lease.replace("blocks=0", "blocks=2"), lease.replace("wave_reads=64", "wave_reads=128")):
        log.write_text((order + lease) * 9 + order + damaged)
        with pytest.raises(ValueError, match="GRAPH_MIX"):
            read_graph_order(log, key, probe)
    log.write_text((order.replace(f"ahead={independent}", f"ahead={1-independent}") + lease) * 10)
    with pytest.raises(ValueError, match="GRAPH_ORDER"):
        read_graph_order(log, key, probe)
    log.write_text(ready.replace(f"mix_start={600 * workers}", "mix_start=0"))
    with pytest.raises(ValueError, match="READY.mix_start"):
        read_ccu_ready(log, key, uses_ccu=True, physical_device=1, **flags)


def test_chain_requires_real_missions_and_one_join(tmp_path):
    key = "ccu-post6-chain"
    probe = Probe(key)
    log = tmp_path / "chain.log"
    order = "[KVAF_CCU] GRAPH_ORDER disjoint_worker_lookahead=1 workers=6\n"
    lease = "[KVAF_CCU] GRAPH_MIX resolver_blocks=0 workers=6 wave_reads=64 stripe=1\n"
    data = "".join((order+lease)*5 + f"[KVAF_CCU] GRAPH_CHAIN leases=5 missions=6 joins=1 profile={p}\n"
                   for p in (0, 0, 0, 1))
    log.write_text(data)
    assert read_graph_order(log, key, probe)["chain_captures"] == 4
    for old, new in (("missions=6", "missions=30"), ("joins=1", "joins=5"), ("profile=1", "profile=0")):
        log.write_text(data.replace(old, new))
        with pytest.raises(ValueError, match="GRAPH_CHAIN"):
            read_graph_order(log, key, probe)


def test_post_ccu_cli_keeps_historical_arms_and_requires_masked_device(monkeypatch, capsys):
    import b16_ccu_probe as probe

    calls = []
    monkeypatch.setattr(probe, "run_case", calls.append)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")

    def invoke(key, mode="--post-ccu"):
        argv = ["probe", "run", "--arm", key.removeprefix("historical-"), mode, "--group", "7",
                "--batch", "20", "--snapshot", "snapshot", "--kvaf-root", "sdk", "--peer", "peer",
                "--out", "run.json", "--persistent-suite", "--audit-root", "operators",
                "--audit-log", "run.log", "--physical-device", "0"]
        if key.startswith("historical-"):
            argv.append("--historical")
        monkeypatch.setattr(sys, "argv", argv)
        probe.main()

    for key in POST_CCU_ARMS:
        invoke(key)
    assert [("historical-" if a.historical else "") + a.arm for a in calls] == list(POST_CCU_ARMS)
    assert all(a.post_ccu and not a.mix_ccu for a in calls)
    with pytest.raises(SystemExit):
        invoke("ccu-post4-tail", "--mix-ccu")
    assert "matching arm" in capsys.readouterr().err
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4")
    with pytest.raises(SystemExit):
        invoke("ccu-post4-tail")
    assert "single visible" in capsys.readouterr().err
