# SPDX-License-Identifier: Apache-2.0
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from b16_ccu_probe import (BANK_CCU_ARMS, BANK_CCU_PREFILLED, BANK_ORDERS, FAST_CCU_ARMS, FAST_CCU_PATCH,
                           FLOW_CCU_ARMS, FLOW_CCU_PREFILLED, MIX_CCU_ARMS, MIX_CCU_PATCHES,
                           POST_CCU_ARMS, POST_CCU_LEGACY_ARMS, POST_CCU_PAIRS, POST_CCU_STRIPED,
                           SCALE_CCU_ARMS, SCALE_CCU_PREFILLED, STREAM_CCU_ARMS, STREAM_CCU_GRID, STREAM_CCU_PREFILLED,
                           Probe, SPLIT_FIRST_ARMS, STRIPE_CCU_ARMS, STRIPE_CCU_ORDERS, TARGETED_ARMS,
                           compare_audit, mix_entries, post_partitions, read_ccu_ready, read_graph_order)
from b16_targeted_report import targeted_report
from b16_stage_diagnostics import fast_worker_reads, striped_worker_reads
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


def _flow_transport(probe, key):
    order = "ABBA" * 5
    delayed = [0, 53801, 108004, 157542, 209415]
    result = dict(order=order, delayed_ticks=delayed)
    durations = {"ccu-post6-fastchain": (130, 150), "ccu-post6-flow": (120, 162), "ccu-post6-credit16": (150, 154),
                 "ccu-post6-overlap": (440, 445), "ccu-post6-balance": (416, 442),
                 "ccu-post7-overlap": (390, 422), "ccu-post7-balance": (377, 399), "ccu-post7-pivot": (365, 374),
                 "ccu-post7-stripe1": (355, 382), "ccu-post7-stripe8": (350, 390), "ccu-post7-rolling": (390, 392),
                 "ccu-post7-stream": (341, 370), "ccu-post7-stream1": (335, 365), "ccu-post7-stream8": (340, 366),
                 **dict.fromkeys(STRIPE_CCU_ORDERS, (320, 330)),
                 **dict.fromkeys(BANK_ORDERS, (310, 325)),
                 **{k: (325+c+a, 354+c-a) for k, (c, a) in STREAM_CCU_GRID.items()}}[key]
    for letter, mode, duration in zip("AB", ("open", "delayed"), durations):
        starts = [1000000 * (i + 1) for i, item in enumerate(order) if item == letter]
        offsets = delayed if letter == "B" else [0] * 5
        releases = [[s, *(s + 100 + offsets[i] + 30 * i for i in range(1, 5))] for s in starts]
        result[mode] = dict(probe, gates_open=0, release_ticks=releases,
                            first_done_ticks=[s + 100 for s in starts], timing=timing_summary([duration] * 10))
    return result


def test_stripe_suite_preserves_order_and_checks_capture(monkeypatch, tmp_path):
    records = targeted_records(monkeypatch, STRIPE_CCU_ARMS)
    assert len(records) == 17
    winner = "ccu-post7-join-full"
    records[winner]["timing"] = timing_summary([25] * 10)
    for key, record in records.items():
        (tmp_path / f"{key}.json").write_text(json.dumps(record))
    (tmp_path / "stripe-ccu").write_text("\n".join(records) + "\n")
    runner = Path(__file__).with_name("b16_ccu.sh")
    folder = tmp_path / "confirm"
    folder.mkdir()
    (folder / "selected").write_text(winner + "\n")
    for key in (winner, "historical-aiv"):
        (folder / f"{key}.json").write_text(json.dumps(records[key]))
    proc = subprocess.run(["bash", str(runner), "--compare", str(tmp_path)], capture_output=True, text=True,
                          env=dict(os.environ, PEER_REPLAY_PYTHON=sys.executable))
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.count("STRIPE_CCU_GATE arm=") == 14
    assert proc.stdout.count("STRIPE_CCU_PHASE round=confirm ") == 2
    assert "beat_aiv_both_rounds=YES" in proc.stdout
    result = json.loads((tmp_path / "compare.json").read_text())["stripe_ccu"]
    assert result["tuning"]["selected"] == winner
    ranked = result["tuning"]["ranking"]
    assert {row["stripe"] for row in ranked} == {1}
    assert {(row["ragged"], row["fused_publish"], row["direct_join"]) for row in ranked
            if row["policy"] == "wave"} == {(r, p, j) for r in (0, 1) for p in (0, 1) for j in (0, 1)}
    assert {row["arm"] for row in ranked} == set(STRIPE_CCU_ARMS[3:])
    assert {row["arm"]: (row["credit"], row["ahead"]) for row in ranked if row["policy"] == "stream"} == {
        "ccu-post7-stream1": (16, 0), "ccu-post7-full-c8-a0": (8, 0), "ccu-post7-full-c16-a0": (16, 0),
        "ccu-post7-full-c32-a0": (32, 0), "ccu-post7-full-c32-a4": (32, 4), "ccu-post7-full-c16-a8": (16, 8)}
    audit = compare_audit(list(records.values()), STRIPE_CCU_ARMS)
    records[winner]["direct_join"] = False
    with pytest.raises(ValueError, match="direct_join"):
        targeted_report(audit, records, stripe_ccu=True)
    records[winner]["direct_join"] = True
    records[winner]["post_headers"][10][4]["stripe_block"] = 1
    with pytest.raises(ValueError, match="stripe_block"):
        targeted_report(audit, records, stripe_ccu=True)


def test_bank_suite_uses_each_programs_five_cuts_and_frozen_confirmation(monkeypatch, tmp_path):
    from b16_ccu_tuning import rank, tune

    records = targeted_records(monkeypatch, BANK_CCU_ARMS)
    winner = "ccu-post7-early896-c16-a8"
    records[winner]["timing"] = timing_summary([15] * 10)
    records["ccu-lookahead4"]["timing"] = timing_summary([10] * 10)
    # Vary the last observed worker and include a tie. Subtracting the
    # separate lane medians would understate the lag of lanes 2 through 6.
    for sample, pair in zip(records[winner]["diagnostic_samples"], ((0, 0), (0, 2), (2, 0), (3, 1), (1, 3))):
        sample["worker_finish_bound_ticks"] = [250 - n for n in (*pair, 4, 5, 6, 7, 8)]
    for key, record in records.items():
        (tmp_path / f"{key}.json").write_text(json.dumps(record))
    (tmp_path / "bank-ccu").write_text("\n".join(records) + "\n")
    folder = tmp_path / "confirm"
    folder.mkdir()
    (folder / "selected").write_text(winner + "\n")
    (folder / "historical-aiv.json").write_text(json.dumps(records["historical-aiv"]))
    # A faster repeat mean alone cannot confirm a win when the repeat median is slower.
    fresh = deepcopy(records[winner])
    fresh["timing"] = timing_summary([1] + [201] * 9)
    (folder / f"{winner}.json").write_text(json.dumps(fresh))
    runner = Path(__file__).with_name("b16_ccu.sh")
    proc = subprocess.run(["bash", str(runner), "--compare", str(tmp_path)], capture_output=True, text=True,
                          env=dict(os.environ, PEER_REPLAY_PYTHON=sys.executable))
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.count("STRIPE_CCU_PHASE round=screen ") == 17
    assert proc.stdout.count("STRIPE_CCU_PHASE round=confirm ") == 2
    assert proc.stdout.count("STREAM_CCU_RANK rank=") == 16
    assert proc.stdout.count("BANK_CCU_GATE arm=") == 16
    assert proc.stdout.count("BANK_CCU_LANES arm=") == 17
    frozen = [line for line in proc.stdout.splitlines() if line.startswith(f"BANK_CCU_GET arm={winner} ")]
    assert len(frozen) == 2 and all("group_reads=2688,2688,2688,3584,2851" in line for line in frozen)
    assert f"STREAM_CCU_CONFIRM arm={winner} order=ccu,aiv" in proc.stdout
    assert "beat_aiv_both_rounds=NO" in proc.stdout
    report = json.loads((tmp_path / "compare.json").read_text())["bank_ccu"]
    assert tuple(report["timing"]) == BANK_CCU_ARMS
    tuning = report["tuning"]
    assert tuning["selected"] == winner
    assert tuning["ranking"][0]["beat_aiv"] and not tuning["confirmation"]["beat_aiv_both_rounds"]
    assert set(tuning["phases"]["confirm"]) == {"historical-aiv", winner}
    with pytest.raises(ValueError, match="Incomplete"):
        rank({key: value for key, value in report["timing"].items() if key != winner})
    ranked = {row["arm"]: row for row in tuning["ranking"]}
    assert set(ranked) == set(BANK_CCU_PREFILLED)
    # Independently derived from cumulative row counts, then striped in W64
    # and rotated by three physical workers after each of the five groups.
    cuts = {0: [2953, 2981, 2830, 3271, 2464], 64: [2944, 2944, 2816, 3328, 2467],
            448: [2688, 3136, 2688, 3136, 2851], 896: [2688, 2688, 2688, 3584, 2851]}
    loads = {0: [2055, 2085, 2112, 2062, 2057, 2080, 2048], 64: [2112, 2048, 2112, 2048, 2048, 2083, 2048],
             448: [2048, 2048, 2112, 2112, 2083, 2048, 2048], 896: [2048, 2048, 2112, 2112, 2083, 2048, 2048]}
    odds = {0: [2, 4, 3, 3, 3, 1, 1], 64: [2, 3, 3, 2, 2, 1, 1], 448: [2] * 7, 896: [0] * 7}
    control = report["bank_get"]
    assert control["same_ledger"] and control["same_source"] and control["group_reads"] == cuts[0]
    assert set(control["group_reads_by_arm"]) == set(ranked)
    # Early Post moves a stamp across slot emission. Only per-Q intervals
    # can be added without double counting work on different lanes.
    stage_pairs = report["producer_stages"][winner]
    shifted = stage_pairs["ccu-post7-bank896-c16-a8"]["stages"]
    for scope in ("queries", "rows", "rounds"):
        metrics = shifted[scope]["locations"][0]["durations"]
        assert not {"lidu_ticks", "plan_install_ticks"}.intersection(metrics)
        assert ("lidu_and_plan_ticks" in metrics) == (scope == "queries")
    assert shifted["queries"]["locations"][0]["durations"]["lidu_and_plan_ticks"]["candidate_p50_ticks"] == 8
    unchanged = stage_pairs["ccu-post7-early-c16-a8"]["stages"]["queries"]["locations"][0]["durations"]
    assert {"lidu_ticks", "plan_install_ticks"}.issubset(unchanged)
    for key, row in ranked.items():
        width = next((size for size in (64, 448, 896) if str(size) in key), 0)
        early = int("early" in key)
        assert row["stripe"] == row["direct_join"] == row["ragged"] == row["fused_publish"] == 1
        assert (row["post_alignment"], row["early_post"]) == (width, early)
        if "-c" in key:
            credit, ahead = map(int, key.split("-c")[-1].split("-a"))
            assert (row["policy"], row["credit"], row["ahead"]) == ("stream", credit, ahead)
        else:
            assert (row["policy"], row["credit"], row["ahead"]) == ("wave", 64, 0)
        assert control["group_reads_by_arm"][key] == cuts[width]
        timeline = report["timelines"][key]
        assert timeline["total_reads_per_group"] == cuts[width]
        if width:
            assert timeline["gathered_reads_per_group"] == cuts[0]
            assert timeline["request_offsets"] == [sum(cuts[width][:i]) for i in range(6)]
        geometry = report["geometry"][key]
        assert geometry["min_observed_score_aivs_per_round"] == [64, 48, 48, 48, 48]
        assert geometry["fetch_aivs"] == geometry["mix_resolver_aivs"] == 0
        for info in (timeline, geometry):
            assert (info["post_alignment"], info["early_post"]) == (width, early)
            assert info["post_step"] == 3 and info["planned_reads_per_worker"] == loads[width]
            assert info["odd_waves_first4_per_worker"] == odds[width]
            assert info["last_finish_count_per_worker"] == ([3, 3] + [0] * 5 if key == winner else [5] + [0] * 6)
            expected = [0, 0, 4, 5, 6, 7, 8] if key == winner else list(range(7))
            assert info["median_to_last_finish_bound_ticks"] == expected
    # A valid screening replay cannot mask a changed retained layout on repeat.
    fresh["post_headers"][10][-1]["stripe_block"] = 0xB1
    (folder / f"{winner}.json").write_text(json.dumps(fresh))
    with pytest.raises(ValueError, match="stripe_block"):
        tune(report, records, folder)


def test_bank_rejects_invalid_cut_rotation_and_prefill(monkeypatch):
    records = targeted_records(monkeypatch, BANK_CCU_ARMS)
    audit = compare_audit(list(records.values()), BANK_CCU_ARMS)
    arm = records["ccu-post7-bank896-c8-a8"]
    node = arm["diagnostic_samples"][4]["get_nodes"][1]
    header = arm["post_headers"][9][1]
    # A W448 partition has the same ledger and the same aggregate lane
    # totals as W896. Only the individual group boundaries distinguish them.
    other = records["ccu-post7-bank448"]["transport_probe"]["open"]["group_reads"]
    for obj, field, bad, error in (
            (arm, "post_aligned", False, "post_aligned"),
            (arm, "post_rotate", False, "post_rotate"),
            (arm, "direct_join", False, "direct_join"),
            (arm["ccu_ready"], "post_step", 1, "READY.post_step"),
            (arm["ccu_ready"], "post_credit", 16, "READY.post_credit"),
            (header, "worker_reads", [448] * 7, "publication"),
            (header, "stripe_block", 0x71, "stripe_block"),
            (node, "request_begin", 2689, "request_begin"),
            (node, "request_end", 5824, "request_end"),
            (node, "gathered_reads", 2688, "gathered_reads"),
            (arm["transport_probe"]["open"], "group_reads", other, "prefilled"),
            (arm["transport_probe"]["delayed"], "group_reads", other, "prefilled"),
            (arm["transport_probe"]["delayed"], "ledger_sha256", "0" * 64, "ledger")):
        original = obj[field]
        obj[field] = bad
        with pytest.raises(ValueError, match=error):
            targeted_report(audit, records, bank_ccu=True)
        obj[field] = original


def test_fast_clean_sweep_and_reverse_confirmation(monkeypatch, tmp_path):
    from b16_ccu_tuning import tune

    aiv, control, fixed, cursor = FAST_CCU_ARMS
    records = targeted_records(monkeypatch, FAST_CCU_ARMS)
    assert tuple(records) == ("historical-aiv", "ccu-post7-bank896-c16-a15",
                              "ccu-post7-fast896-c16-a15", "ccu-post7-fast128-c16-a15")
    (tmp_path / "fast-ccu").write_text("\n".join(records) + "\n")
    for key, record in records.items():
        (tmp_path / f"{key}.json").write_text(json.dumps(record))
    runner = Path(__file__).with_name("b16_ccu.sh")

    def compare():
        proc = subprocess.run(["bash", str(runner), "--compare", str(tmp_path)], capture_output=True, text=True,
                              env=dict(os.environ, PEER_REPLAY_PYTHON=sys.executable))
        assert proc.returncode == 0, proc.stderr
        assert "references=historical-aiv beat_aiv=" in proc.stdout
        assert proc.stdout.count("STRIPE_CCU_PHASE round=screen ") == 4
        assert proc.stdout.count("FAST_CCU_LANES arm=") == 4
        assert f"STREAM_CCU_BEST arm={cursor}" in proc.stdout
        assert not any(token in proc.stdout for token in ("PRODUCER_ONLY", "_GATE arm=", "AIV_BUDGET", "historical-ccu"))
        data = json.loads((tmp_path / "compare.json").read_text())
        assert tuple(data["audit"]["timing"]) == FAST_CCU_ARMS
        assert all(set(row) == {"aiv"} for row in data["audit"]["target_deltas"].values())
        return data["fast_ccu"], proc.stdout

    report, _ = compare()
    assert report["tuning"]["confirmation"] is None
    assert report["beats_aiv"] == [control, fixed, cursor]
    assert [r["arm"] for r in report["tuning"]["ranking"]] == [cursor, fixed, control]
    assert not {"isolated_producer_timing", "prefilled_get", "aiv_budgets", "bank_get", "stripe_get"}.intersection(report)
    assert set(report["comparisons"][cursor]) == {aiv, control, fixed}
    for key, tag, prefetch, instructions in ((control, 0xB1, 0, 966), (fixed, 0x3B1, 1, 987), (cursor, 0x331, 1, 987)):
        settings = Probe(key).enable_fast_suite()
        assert settings.fast_suite and not settings.prefilled and settings.post_prefetch == bool(prefetch)
        assert records[key]["ccu_ready"]["mix_count"] == instructions
        assert records[key]["graph_order"]["chain_captures"] == 2
        assert records[key]["graph_order"]["mix_leases"] == 10
        geometry = report["geometry"][key]
        assert geometry["post_prefetch"] == prefetch
        assert geometry["stripe_block"] == tag
        assert geometry["early_post"] == prefetch
        if prefetch:
            assert report["timelines"][key]["ub_packed_queries_per_replay"] == [79] * 5
            assert report["timelines"][key]["ub_packed_queries_per_group_over_5_replays"] == [75, 80, 80, 80, 80]
        else:
            assert "ub_packed_queries_per_replay" not in report["timelines"][key]
        assert geometry["post_stream"] == geometry["rolling_cke"] == 1
        assert (geometry["post_credit"], geometry["post_ahead"]) == (16, 15)
        assert geometry["post_step"] == 3
        assert geometry["odd_waves_first4_per_worker"] == [0] * 7
        assert geometry["min_observed_score_aivs_per_round"] == [64, 48, 48, 48, 48]
        assert geometry["fetch_aivs"] == geometry["mix_resolver_aivs"] == 0
        if key == cursor:
            assert geometry["post_alignment"] == 128
            assert geometry["planned_reads_per_worker"] == [2112, 2112, 2083, 2048, 2048, 2048, 2048]
            assert report["timelines"][key]["total_reads_per_group"] == [2944, 2944, 2816, 3328, 2467]
        else:
            assert geometry["post_alignment"] == 896
            assert geometry["planned_reads_per_worker"] == [2048, 2048, 2112, 2112, 2083, 2048, 2048]
            assert report["timelines"][key]["total_reads_per_group"] == [2688, 2688, 2688, 3584, 2851]
    assert (report["timelines"][control]["planned_worker_reads_per_group"]
            == report["timelines"][fixed]["planned_worker_reads_per_group"])
    folder = tmp_path / "confirm"
    folder.mkdir()
    (folder / "selected").write_text(cursor + "\n")
    (folder / f"{cursor}.json").write_text(json.dumps(records[cursor]))
    (folder / f"{aiv}.json").write_text(json.dumps(dict(records[aiv], timing=timing_summary([150] * 10))))
    checked, log = compare()
    assert checked["tuning"]["ranking"] == report["tuning"]["ranking"]
    assert not checked["tuning"]["confirmation"]["beat_aiv_both_rounds"]
    assert f"STREAM_CCU_CONFIRM arm={cursor} order=ccu,aiv" in log
    assert log.count("ub_packed_queries_per_replay=79,79,79,79,79 queries_per_replay=80") == 3
    assert "aiv_first_us=150.00 ccu_first_us=170.00 primary_samples=10" in log
    assert log.count("STRIPE_CCU_PHASE round=confirm ") == 2
    fresh = deepcopy(records[cursor])
    fresh["post_headers"][10][3]["worker_reads"][0] = 1
    (folder / f"{cursor}.json").write_text(json.dumps(fresh))
    with pytest.raises(ValueError, match="publication"):
        tune(report, records, folder)


def test_fast_rejects_stale_microcode_and_unrotated_headers(monkeypatch, tmp_path):
    records = targeted_records(monkeypatch, FAST_CCU_ARMS)
    audit = compare_audit(list(records.values()), FAST_CCU_ARMS)
    stream = records["ccu-post7-fast128-c16-a15"]
    fixed = records["ccu-post7-fast896-c16-a15"]
    ready = stream["ccu_ready"]
    probe = Probe(stream["arm"]).enable_fast_suite()
    path = tmp_path / "ready.log"
    line = "[KVAF_CCU] READY " + " ".join(f"{k}={v}" for k, v in ready.items())
    path.write_text(line)
    flags = probe.microcode_flags(False, True)
    assert read_ccu_ready(path, stream["arm"], uses_ccu=True, physical_device=0, **flags)["mix_count"] == 987
    path.write_text(line.replace("post_prefetch=1", "post_prefetch=0"))
    with pytest.raises(ValueError, match="READY.post_prefetch"):
        read_ccu_ready(path, stream["arm"], uses_ccu=True, **flags)
    for obj, field, bad, error in (
            (stream, "producer_only", {}, "separate control"),
            (fixed["ccu_ready"], "post_ahead", 8, "READY.post_ahead"),
            (fixed["diagnostic_samples"][1]["get_nodes"][0], "post_commit_q_ticks", [[0]*4]*4, "latest Fast Post vote"),
            (stream["diagnostic_samples"][1]["get_nodes"][0], "post_ub_packed_q", [[2]*4]*4, "post_ub_packed_q"),
            (fixed["ccu_ready"], "post_prefetch", 0, "READY.post_prefetch"),
            (fixed["post_headers"][0][-1], "stripe_block", 0xB1, "stripe_block"),
            (fixed["post_headers"][1][-1], "worker_reads", fast_worker_reads([2688]*3+[3584, 2851], 4), "publication"),
            (ready, "post_prefetch", 0, "READY.post_prefetch"),
            (ready, "static_instructions", 10962, "READY.static_instructions"),
            (ready, "mix_count", 966, "READY.mix_count"),
            (stream["graph_order"], "mix_leases", 15, "GRAPH_MIX"),
            (stream["post_headers"][9][1], "worker_reads", striped_worker_reads(2944, 7), "publication"),
            (stream["post_headers"][10][1], "stripe_block", 0x131, "stripe_block")):
        old = obj.get(field)
        obj[field] = bad
        with pytest.raises(ValueError, match=error):
            targeted_report(audit, records, fast_ccu=True)
        obj[field] = old


def targeted_records(monkeypatch, arms=TARGETED_ARMS):
    fast = arms == FAST_CCU_ARMS
    stream = fast or arms in (STREAM_CCU_ARMS, STRIPE_CCU_ARMS, BANK_CCU_ARMS)
    scale = stream or arms == SCALE_CCU_ARMS
    gated = arms == FLOW_CCU_ARMS or scale
    post = arms == POST_CCU_ARMS or gated
    counts = [2000] * 7 + [499] + [0] * 12
    if gated:
        counts = [441, 958, 564, 990, 565, 1171, 443, 802, 548, 848, 421, 1013, 927, 771, 1036, 537, 564, 443, 421, 1036]
    elif arms == POST_CCU_ARMS:
        counts[7], counts[8] = counts[8], counts[7]
    monkeypatch.setattr(stages, "COUNTS", counts)
    controls = {r["audit_key"]: r for r in audit_records()}
    template = controls["ccu-overlap4-resolver2"]
    records = {}
    for i, key in enumerate(arms):
        arm = key.removeprefix("historical-")
        p = Probe(arm)
        if fast:
            p.enable_fast_suite()
        elif stream:
            p.enable_stream_suite()
        elif scale:
            p.enable_scale_suite()
        elif gated:
            p.enable_flow_suite()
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
        if post or arms in (SPLIT_FIRST_ARMS, MIX_CCU_ARMS):
            r.update(split_first=p.split_first, rolling_cke=p.rolling_cke)
            r["identity"]["targeted_sdk_patches_sha256"]["kvaf-ccu-rolling-cke"] = "f"*64
            if p.split_first:
                r["captured_launches"]["mix"] = [[0, 4], [4, 20]]
            if p.uses_ccu:
                r["ccu_ready"]["rolling_cke"] = int(p.rolling_cke)
                r["producer_only"] = dict(timing=timing_summary([95+i]*10))
            if post:
                r["post_ccu"] = p.post_ccu
                r["post_stripe"] = p.post_stripe
                if gated:
                    r.update(post_overlap=p.post_overlap, post_gsa8=p.post_gsa8)
                    r["identity"]["targeted_sdk_patches_sha256"]["kvaf-ccu-post-flow"] = "c"*64
                    if scale:
                        r["identity"]["targeted_sdk_patches_sha256"]["kvaf-ccu-post-scale"] = "d"*64
                        r["post_pivot"] = p.post_pivot
                    if stream:
                        r["identity"]["targeted_sdk_patches_sha256"]["kvaf-ccu-post-stream"] = "e"*64
                        r["identity"]["targeted_sdk_patches_sha256"]["kvaf-ccu-post-tune"] = "9"*64
                        if p.post_chain:
                            if fast or arms in (STRIPE_CCU_ARMS, BANK_CCU_ARMS):
                                r["direct_join"] = p.direct_join
                            r.update(post_stream=p.post_stream, stripe_block=p.stripe_block,
                                     post_credit=p.post_credit, post_ahead=p.post_ahead)
                r.update(post_chain=p.post_chain, post_rotate=p.post_rotate, combined_reset=p.combined_reset,
                         fast_publish=p.fast_publish, post_aligned=p.post_aligned)
                lengths = post_partitions(counts, p.post_alignment or 384)
                group_reads = lengths["aligned" if p.post_aligned else "rows"]
                if fast:
                    r["identity"]["targeted_sdk_patches_sha256"][FAST_CCU_PATCH] = "8" * 64
                if p.prefilled or (key == "historical-aiv" and not fast):
                    r["transport_probe"] = dict(checked=10, gates_open=5, correctness="PASS",
                        row_counts=counts, reads=sum(counts), payload_bytes=656*sum(counts),
                        group_reads=group_reads, ledger_mode="reused",
                        ledger_sha256="3"*64, source_sha256="4"*64, oracle_sha256="5"*64,
                        timing=timing_summary([150-i]*10))
                    probe = r["transport_probe"]
                    aligned = dict(probe, group_reads=lengths["aligned"], ledger_mode="reused")
                    if p.prefill_whole:
                        probe["whole"] = dict(probe, group_reads=lengths["whole"], gates_open=1, ledger_mode="reused")
                    if p.prefilled and gated:
                        r["transport_probe"] = _flow_transport(probe, key)
                    elif p.prefilled:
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
            if post or arms == MIX_CCU_ARMS:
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
                        r["graph_order"].update(missions_per_graph=p.ccu_workers, joins_per_graph=1,
                                                chain_captures=4 if p.prefilled else 2)
                        if gated:
                            r["ccu_ready"].update(post_overlap=int(p.post_overlap), post_gsa8=int(p.post_gsa8),
                                                  **mix_entries(True, p.rolling_cke, p.ccu_workers, True,
                                                                p.post_rotate, p.post_overlap, p.post_gsa8,
                                                                p.post_pivot, p.post_stream,
                                                                p.post_credit, p.post_ahead, p.post_prefetch))
                            if fast:
                                r["ccu_ready"].update(post_prefetch=int(p.post_prefetch),
                                                      static_instructions=4200 + 7 * r["ccu_ready"]["mix_count"])
                            if scale:
                                r["ccu_ready"].update(post_step=p.post_step, post_pivot=int(p.post_pivot))
                            if stream:
                                r["ccu_ready"].update(post_stream=int(p.post_stream), post_credit=p.post_credit,
                                                      post_ahead=p.post_ahead)
                            if p.prefilled:
                                r["graph_order"].update(mix_leases=15, chain_captures=3)
                        if p.fast_publish:
                            r["post_headers"] = [
                                [dict(sequence=step + 3, reads=n, active_workers=min(p.ccu_workers, (n + 63) // 64),
                                      worker_reads=(fast_worker_reads(group_reads, j) if p.post_alignment == 128 and step < 10
                                                    else striped_worker_reads(n, p.ccu_workers)))
                                 for j, n in enumerate(group_reads if step < 10 else [0] * 5)] for step in range(11)]
                            if stream:
                                for replay in r["post_headers"]:
                                    for header in replay:
                                        header["stripe_block"] = p.stripe_block
                    if p.post_stripe:
                        r["graph_order"]["post_stripe"] = 1
                    for report in r["diagnostic_samples"]:
                        if scale and p.post_chain:
                            report["worker_finish_bound_ticks"] = [
                                report["all_get_done_bound_tick"] - i - 1 for i in range(p.ccu_workers)]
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
                                if p.post_prefetch:
                                    start = node["get_start_tick"]
                                    node["round_release_tick"] = start
                                    node["post_commit_q_ticks"] = [[start - q for q in range(4)] for _ in range(4)]
                                    node["post_ub_packed_q"] = [[1, 1, 1, 1] for _ in range(4)]
                                    if not node["row_begin"]:
                                        node["post_ub_packed_q"][2][0] = 0
                                if p.post_stripe:
                                    if p.post_aligned:
                                        part = node["row_begin"] // 4
                                        offset = sum(group_reads[:part])
                                        node.update(reads=group_reads[part], gathered_reads=sum(group),
                                                    request_begin=offset, request_end=offset + group_reads[part])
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
        if fast:
            r.update(transport_probe=None, producer_only=None)
        records[key] = r
    if stream and not fast:
        records["historical-aiv"]["aiv_budgets"] = dict(
            order="ABBA" * 5,
            A=dict(limit=1280, checked=10, cq_completed=[190]*10, **timing_summary([201]*10)),
            B=dict(limit=896, checked=10, cq_completed=[264]*10, **timing_summary([216]*10)))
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


def test_flow_archive_separates_gate_effect_from_same_schedule_programs(monkeypatch, tmp_path):
    records = targeted_records(monkeypatch, FLOW_CCU_ARMS)
    runner = Path(__file__).with_name("b16_ccu.sh")
    (tmp_path / "flow-ccu").write_text("\n".join(records) + "\n")
    base, combo, credit = FLOW_CCU_PREFILLED
    # The median alone is faster than AIV.
    records[combo]["timing"] = timing_summary([190] * 9 + [310])
    records[combo]["transport_probe"]["delayed"]["timing"] = timing_summary([168, 164, 156, 160] + [162] * 6)
    for key, record in records.items():
        (tmp_path / f"{key}.json").write_text(json.dumps(record))
    for command in ("--compare", "--resume"):
        proc = subprocess.run(["bash", str(runner), command, str(tmp_path)], capture_output=True, text=True,
                              env=dict(os.environ, PEER_REPLAY_PYTHON=sys.executable))
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.count("FLOW_CCU_PLAN arm=") == 9
        assert "FLOW_CCU_STEP arm=ccu-post6-credit16 reference=ccu-post6-flow " in proc.stdout
        assert "FLOW_CCU_GATE arm=ccu-post6-flow delayed_minus_open_mean_us=+42.00" in proc.stdout
        assert "FLOW_CCU_GATE arm=ccu-post6-credit16 delayed_minus_open_mean_us=+4.00" in proc.stdout
        assert proc.stdout.count("FLOW_CCU_GET_DELTA ") == 6
        for mode in ("open", "delayed"):
            for key, ref in ((combo, base), (credit, combo), (credit, base)):
                assert f"FLOW_CCU_GET_DELTA mode={mode} arm={key} reference={ref} " in proc.stdout
    report = json.loads((tmp_path / "compare.json").read_text())["flow_ccu"]
    assert tuple(report["timing"]) == FLOW_CCU_ARMS
    assert combo not in report["beats_three_controls"] and not report["post_steps"][combo]["beats_aiv"]
    assert report["post_steps"][base]["reference"] == "ccu-post6-publish"
    assert "post_pairs" not in report
    refs = {base, "ccu-post6-gsa8", "ccu-post6-overlap", "ccu-post6-publish"}
    assert set(report["producer_comparisons"][combo]) == refs
    assert all(refs <= report[field][combo].keys() for field in
               ("comparisons", "producer_stages", "first_get_contrasts"))
    assert credit == "ccu-post6-credit16"
    assert set(report["comparisons"][credit]) == {*FLOW_CCU_ARMS[:3], combo, base}
    assert set(report["producer_comparisons"][credit]) == {combo, base}
    assert {combo, base} <= report["first_get_contrasts"][credit].keys()
    for key in FLOW_CCU_ARMS[4:]:
        if key != base:
            assert report["post_steps"][key]["reference"] == (combo if key == credit else base)
        assert report["geometry"][key]["min_observed_score_aivs_per_round"] == [64, 48, 48, 48, 48]
        data = report["timelines"][key]
        assert data["post_overlap"] == int(key in ("ccu-post6-overlap", combo, credit))
        assert data["post_gsa8"] == int(key in ("ccu-post6-gsa8", combo, credit))
        assert data["rolling_cke"] == int(key == credit)
        assert data["joins"] == 1 and data["missions"] == 6
        assert data["total_reads_per_group"] == [2953, 2981, 2830, 3271, 2464]
    control = report["flow_get"]
    assert set(control["timing"]) == {base, combo, credit}
    assert control["same_ledger"] and control["same_source"]
    assert control["order"] == "ABBA" * 5
    assert control["gate_effect"][base]["delta_mean_us"] == 20
    assert control["gate_effect"][combo]["delta_mean_us"] == 42
    assert control["gate_effect"][combo]["abba_block_delta_mean_us"] == [46, 38, 42, 42, 42]
    assert control["gate_effect"][credit]["abba_block_delta_mean_us"] == [4] * 5
    for mode, expected in (("open", (-10, 30, 20)), ("delayed", (12, -8, 4))):
        pairs = {(d["candidate"], d["reference"]): d["delta_mean_us"] for d in control["mode_comparisons"][mode]}
        assert pairs == {(combo, base): expected[0], (credit, combo): expected[1], (credit, base): expected[2]}
    stamps = control["stamps"][combo]["delayed"]
    assert stamps["release_ticks"] == records[combo]["transport_probe"]["delayed"]["release_ticks"]
    assert stamps["relative_ticks"] == [[-100, 53831, 108064, 157632, 209535]] * 10


def test_flow_rejects_changed_program_geometry_and_status(monkeypatch):
    records = targeted_records(monkeypatch, FLOW_CCU_ARMS)
    audit = compare_audit(list(records.values()), FLOW_CCU_ARMS)
    base, combo, credit = FLOW_CCU_PREFILLED
    with pytest.raises(ValueError, match="complete"):
        targeted_report(audit, {k: r for k, r in records.items() if k != base}, flow_ccu=True)
    for obj, field, bad, error in (
            (audit["identity"]["targeted_sdk_patches_sha256"], "kvaf-ccu-post-flow", None, "patch"),
            (records["historical-aiv"], "post_overlap", None, "post_overlap"),
            (records[base]["ccu_ready"], "post_overlap", 1, "READY.post_overlap"),
            (records[combo]["ccu_ready"], "post_gsa8", 0, "READY.post_gsa8"),
            (records[combo]["ccu_ready"], "mix_count", 0, "READY.mix_count"),
            (records[credit]["ccu_ready"], "rolling_cke", 0, "READY.rolling_cke"),
            (records[credit], "rolling_cke", False, "rolling_cke"),
            (records[credit]["graph_order"], "mix_leases", 10, "GRAPH_MIX"),
            (records[credit]["graph_order"], "chain_captures", 2, "GRAPH_ORDER"),
            (records["ccu-post6-overlap"], "post_gsa8", True, "post_gsa8"),
            (records["ccu-post6-gsa8"], "post_aligned", True, "post_aligned"),
            (records[combo]["graph_order"], "mix_leases", 10, "GRAPH_MIX"),
            (records[base]["graph_order"], "chain_captures", 2, "GRAPH_ORDER"),
            (records[combo]["post_headers"][10][2], "reads", 1, "publication"),
            (records[combo]["post_headers"][2][4], "worker_reads", [1] * 6, "publication"),
            (records[combo]["producer_only"], "embedded_descriptors", False, "producer-only")):
        original = obj.pop(field)
        if bad is not None:
            obj[field] = bad
        with pytest.raises(ValueError, match=error):
            targeted_report(audit, records, flow_ccu=True)
        obj[field] = original


def test_flow_rejects_missing_ledger_or_incorrect_release_evidence(monkeypatch):
    from b16_targeted_report import _flow_get

    records = targeted_records(monkeypatch, FLOW_CCU_ARMS)
    counts = records["historical-aiv"]["checked"][0]["counts"]
    fast, flow, credit = (records[key]["transport_probe"] for key in FLOW_CCU_PREFILLED)
    delayed = fast["delayed"]
    for obj, key, bad in (
            (records["historical-aiv"]["transport_probe"], "ledger_mode", "reused"),
            (flow, "order", "AABB" * 5), (fast, "delayed_ticks", [0] * 5),
            (fast["open"], "gates_open", 5), (flow["delayed"], "checked", 9),
            (credit["open"], "ledger_sha256", "7" * 64), (credit, "delayed", None),
            (flow["open"], "source_sha256", "0" * 64), (delayed, "oracle_sha256", "1" * 64),
            (delayed, "ledger_sha256", "2" * 64), (delayed, "group_reads", post_partitions(counts)["aligned"]),
            (delayed, "first_done_ticks", delayed["first_done_ticks"][:-1]),
            (flow["open"], "release_ticks", flow["open"]["release_ticks"][1:])):
        original, obj[key] = obj[key], bad
        with pytest.raises(ValueError):
            _flow_get(records, counts)
        obj[key] = original
    # The lower bound uses actual first-gate completion, not the earlier issue stamp.
    anchor = delayed["first_done_ticks"][-1]
    original = delayed["release_ticks"][-1][-1]
    for delta in (-1, 0, 24000, 24001):
        delayed["release_ticks"][-1][-1] = anchor + 209415 + delta
        if 0 <= delta <= 24000:
            _flow_get(records, counts)
        else:
            with pytest.raises(ValueError):
                _flow_get(records, counts)
    delayed["release_ticks"][-1][-1] = original
    # Individually valid releases are insufficient if the clocks show a different replay order.
    for field in ("release_ticks", "first_done_ticks"):
        flow["open"][field].reverse()
    with pytest.raises(ValueError, match="ABBA"):
        _flow_get(records, counts)


def test_scale_report_verifies_rotated_loads_and_compares_all_prefilled_programs(monkeypatch, tmp_path):
    records = targeted_records(monkeypatch, SCALE_CCU_ARMS)
    runner = Path(__file__).with_name("b16_ccu.sh")
    (tmp_path / "scale-ccu").write_text("\n".join(records) + "\n")
    base, six, seven, balanced, pivot = SCALE_CCU_PREFILLED
    totals = {base: [2560, 2560, 2478, 2375, 2286, 2240], six: [2389, 2368, 2432, 2469, 2409, 2432],
              seven: [2240, 2240, 2133, 2080, 1966, 1920, 1920], balanced: [2055, 2085, 2112, 2062, 2057, 2080, 2048]}
    totals[pivot] = totals[balanced]
    pairs = {(six, base), (seven, base), (balanced, base), (balanced, six), (balanced, seven),
             (pivot, balanced), (pivot, base)}
    for key, record in records.items():
        (tmp_path / f"{key}.json").write_text(json.dumps(record))
    for command in ("--compare", "--resume"):
        proc = subprocess.run(["bash", str(runner), command, str(tmp_path)], capture_output=True, text=True,
                              env=dict(os.environ, PEER_REPLAY_PYTHON=sys.executable))
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.count("SCALE_CCU_PLAN arm=") == len(SCALE_CCU_ARMS)
        assert proc.stdout.count("SCALE_CCU_STEP arm=") == len(pairs)
        assert proc.stdout.count("SCALE_CCU_GATE arm=") == len(totals)
        assert proc.stdout.count("SCALE_CCU_GET_DELTA ") == 2 * len(pairs)
        for key, ref in pairs:
            assert f"SCALE_CCU_STEP arm={key} reference={ref} " in proc.stdout
            for mode in ("open", "delayed"):
                assert f"SCALE_CCU_GET_DELTA mode={mode} arm={key} reference={ref} " in proc.stdout
        for key, values in totals.items():
            plan = next(line for line in proc.stdout.splitlines() if line.startswith(f"SCALE_CCU_PLAN arm={key} "))
            assert f"post_pivot={int(key == pivot)} " in plan
            assert f"planned_reads_per_worker={','.join(map(str, values))} " in plan
            assert f"max_planned_worker_reads={max(values)}" in plan
    report = json.loads((tmp_path / "compare.json").read_text())["scale_ccu"]
    assert tuple(report["timing"]) == SCALE_CCU_ARMS
    assert proc.stdout.count("SCALE_CCU_REPLAY arm=") == len(SCALE_CCU_ARMS)
    for key in SCALE_CCU_ARMS:
        values = report["timing"][key]["samples_us"]
        assert len(values) == 10
        assert report["replay_split"][key] == pytest.approx(dict(
            first_us=values[0], later_mean_us=sum(values[1:])/9, later_p50_us=sorted(values[1:])[4]))
    assert set(report["producer_swimlanes"]) == {"historical-aiv", *SCALE_CCU_PREFILLED}
    assert "post_pairs" not in report and "flow_get" not in report
    for key, values in totals.items():
        timeline, geom = report["timelines"][key], report["geometry"][key]
        assert timeline["missions"] == len(values) == geom["workers"]
        assert timeline["median_worker_spread_ticks"] == len(values) - 1
        assert timeline["median_last_worker_to_join_ticks"] == 1
        assert len(timeline["median_worker_finish_bound_ticks"]) == len(values)
        assert timeline["joins"] == 1 and timeline["post_overlap"] == 1
        assert timeline["clean_headers_checked"] == 10 and timeline["retained_headers_checked"] == 1
        assert timeline["post_rotate"] == int(key in (six, balanced, pivot))
        assert timeline["post_step"] == geom["post_step"] == {six: 1, balanced: 3, pivot: 3}.get(key, 0)
        assert timeline["post_pivot"] == geom["post_pivot"] == int(key == pivot)
        if key in (balanced, pivot):
            # Rotation by three puts each partial wave on a different physical worker.
            tails = [idx for row in timeline["planned_worker_reads_per_group"]
                     for idx, reads in enumerate(row) if reads % 64]
            assert tails == [4, 1, 3, 0, 5]
        assert timeline["planned_reads_per_worker"] == values and timeline["max_planned_worker_reads"] == max(values)
        assert timeline["total_reads_per_group"] == [2953, 2981, 2830, 3271, 2464]
        assert geom["min_observed_score_aivs_per_round"] == [64, 48, 48, 48, 48]
    for field in ("producer_stages", "producer_comparisons", "comparisons", "first_get_contrasts"):
        assert all(ref in report[field][key] for key, ref in pairs)
    assert report["post_steps"][balanced]["reference"] == base
    assert report["post_steps"][pivot]["reference"] == balanced
    assert report["comparisons"][pivot][balanced]["delta_mean_us"] == pytest.approx(-10)
    control = report["scale_get"]
    assert set(control["timing"]) == set(totals)
    assert control["same_ledger"] and control["same_source"]
    for mode, reduction in (("open", -13), ("delayed", -23)):
        deltas = {(d["candidate"], d["reference"]): d["delta_mean_us"] for d in control["mode_comparisons"][mode]}
        assert set(deltas) == pairs and deltas[balanced, seven] == reduction
        assert deltas[pivot, balanced] == (-12 if mode == "open" else -25)
        assert deltas[pivot, base] == (-75 if mode == "open" else -71)


def test_scale_rejects_incomplete_or_mismatched_evidence(monkeypatch):
    records = targeted_records(monkeypatch, SCALE_CCU_ARMS)
    audit = compare_audit(list(records.values()), SCALE_CCU_ARMS)
    base, six, seven, balanced, pivot = SCALE_CCU_PREFILLED
    with pytest.raises(ValueError, match="complete"):
        targeted_report(audit, {k: v for k, v in records.items() if k != six}, scale_ccu=True)
    for obj, field, bad, error in (
            (audit["identity"]["targeted_sdk_patches_sha256"], "kvaf-ccu-post-scale", None, "patch"),
            (audit["identity"]["targeted_sdk_patches_sha256"], "kvaf-ccu-post-flow", None, "patch"),
            (records[base]["graph_order"], "mix_leases", 10, "GRAPH_MIX"),
            (records["historical-aiv"], "post_pivot", None, "post_pivot"),
            (records[pivot], "post_pivot", False, "post_pivot"),
            (records[pivot]["ccu_ready"], "post_pivot", 0, "READY.post_pivot"),
            (records[balanced]["ccu_ready"], "post_pivot", None, "READY.post_pivot"),
            (records[pivot]["ccu_ready"], "mix_count", 0, "READY.mix_count"),
            (records[pivot]["transport_probe"], "delayed", None, "prefilled"),
            (records[balanced]["graph_order"], "missions_per_graph", 6, "GRAPH_ORDER"),
            (records[balanced]["ccu_ready"], "mix_start", 3600, "READY.mix_start"),
            (records[balanced]["ccu_ready"], "mix_count", 1005, "READY.mix_count"),
            (records[six]["ccu_ready"], "post_rotate", 0, "READY.post_rotate"),
            (records[balanced]["ccu_ready"], "post_step", 1, "READY.post_step"),
            (records[seven]["ccu_ready"], "post_step", None, "READY.post_step"),
            (records[balanced]["post_headers"][6][3], "worker_reads", [576, 576, 576, 519, 512, 512], "publication"),
            (records[seven]["post_headers"][10][2], "worker_reads", [0] * 6, "publication"),
            (records[seven]["diagnostic_samples"][1]["get_nodes"][2], "active_ccu_workers", 6, "worker"),
            (records[seven]["diagnostic_samples"][0], "worker_finish_bound_ticks", [0]*7, "worker completion"),
            (records[pivot]["diagnostic_samples"][2], "worker_finish_bound_ticks", [999999]*7, "worker completion"),
            (records[seven]["transport_probe"]["delayed"], "ledger_sha256", "6"*64, "ledger"),
            (records[balanced]["transport_probe"], "open", None, "prefilled")):
        original = obj.pop(field)
        if bad is not None:
            obj[field] = bad
        with pytest.raises(ValueError, match=error):
            targeted_report(audit, records, scale_ccu=True)
        obj[field] = original


def test_stream_report_holds_striping_or_reclamation_fixed(monkeypatch, tmp_path):
    records = targeted_records(monkeypatch, STREAM_CCU_ARMS)
    base, one, eight, rolling, stream, stream1, stream8, *grid = STREAM_CCU_PREFILLED
    assert set(grid) == set(STREAM_CCU_GRID)
    assert STREAM_CCU_GRID == {f"ccu-post7-c{credit}-a{ahead}": (credit, ahead)
                               for credit in (8, 16, 32) for ahead in (0, 4, 8, 15) if ahead <= credit and (credit, ahead) != (16, 0)}
    # A fast outlier wins on the mean alone. It must not pass either target.
    records[stream8]["timing"] = timing_summary([1] + [201] * 9)
    pairs = {(one, base), (eight, base), (rolling, base), (stream, rolling), (stream, base),
             (stream1, one), (stream1, stream), (stream1, base),
             (stream8, eight), (stream8, stream), (stream8, base)}
    for key, (credit, ahead) in STREAM_CCU_GRID.items():
        pairs.update(((key, stream), (key, base)))
        if credit != 16 and ahead:
            pairs.update(((key, f"ccu-post7-c{credit}-a0"), (key, f"ccu-post7-c16-a{ahead}")))
    assert len(pairs) == 41
    for key, record in records.items():
        (tmp_path / f"{key}.json").write_text(json.dumps(record))
    (tmp_path / "stream-ccu").write_text("\n".join(records) + "\n")
    runner = Path(__file__).with_name("b16_ccu.sh")
    for command in ("--compare", "--resume"):
        proc = subprocess.run(["bash", str(runner), command, str(tmp_path)], capture_output=True, text=True,
                              env=dict(os.environ, PEER_REPLAY_PYTHON=sys.executable))
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.count("STREAM_CCU_REPLAY arm=") == len(STREAM_CCU_ARMS)
        assert proc.stdout.count("STREAM_CCU_GATE arm=") == len(STREAM_CCU_PREFILLED)
        assert "limit896_minus_1280_mean_us=+15.00 p50_us=+15.00" in proc.stdout
        assert proc.stdout.count("STREAM_CCU_STEP arm=") == len(pairs)
        assert proc.stdout.count("STREAM_CCU_GET_DELTA ") == 2 * len(pairs)
        for key, ref in pairs:
            line = next(line for line in proc.stdout.splitlines()
                        if line.startswith(f"STREAM_CCU_STEP arm={key} reference={ref} "))
            assert ("beat_aiv=NO beat_all=NO" if key == stream8 else "beat_aiv=YES beat_all=YES") in line
            for mode in ("open", "delayed"):
                assert f"STREAM_CCU_GET_DELTA mode={mode} arm={key} reference={ref} " in proc.stdout
    report = json.loads((tmp_path / "compare.json").read_text())["stream_ccu"]
    assert tuple(report["timing"]) == STREAM_CCU_ARMS
    assert report["beats_three_controls"] == [key for key in STREAM_CCU_PREFILLED if key != stream8]
    assert "flow_get" not in report and "scale_get" not in report
    for key in STREAM_CCU_PREFILLED:
        geom = report["geometry"][key]
        assert geom["min_observed_score_aivs_per_round"] == [64, 48, 48, 48, 48]
        assert geom["fetch_aivs"] == geom["mix_resolver_aivs"] == 0
        for info in (report["timelines"][key], geom):
            assert info["stripe_block"] == {one: 1, eight: 8, stream1: 1, stream8: 8}.get(key, 0)
            assert info["post_stream"] == int(key in (stream, stream1, stream8, *grid))
            assert info["rolling_cke"] == int(key in (rolling, stream, stream1, stream8, *grid))
            assert (info["post_credit"], info["post_ahead"]) == STREAM_CCU_GRID.get(key, (16, 0))
            assert info["post_step"] == 3
            assert info["planned_reads_per_worker"] == [2055, 2085, 2112, 2062, 2057, 2080, 2048]
    for field in ("producer_stages", "producer_comparisons", "comparisons", "first_get_contrasts"):
        assert all(ref in report[field][key] for key, ref in pairs)
    control = report["stream_get"]
    assert control["same_ledger"] and control["same_source"]
    for mode in ("open", "delayed"):
        deltas = {(d["candidate"], d["reference"]): d["delta_mean_us"] for d in control["mode_comparisons"][mode]}
        assert set(deltas) == pairs
        assert deltas[stream1, one] == (-20 if mode == "open" else -17)
        assert deltas[stream1, stream] == (-6 if mode == "open" else -5)
        assert deltas[stream1, base] == (-42 if mode == "open" else -34)
        assert deltas["ccu-post7-c8-a4", "ccu-post7-c16-a4"] == -8
        assert deltas["ccu-post7-c8-a4", "ccu-post7-c8-a0"] == (4 if mode == "open" else -4)
        assert deltas["ccu-post7-c8-a4", stream] == (-4 if mode == "open" else -12)


def test_stream_rejects_incomplete_or_mismatched_evidence(monkeypatch):
    records = targeted_records(monkeypatch, STREAM_CCU_ARMS)
    audit = compare_audit(list(records.values()), STREAM_CCU_ARMS)
    base, one, eight, rolling, stream, stream1, stream8 = STREAM_CCU_PREFILLED[:7]
    point = records["ccu-post7-c8-a4"]
    with pytest.raises(ValueError, match="complete"):
        targeted_report(audit, {k: v for k, v in records.items() if k != rolling}, stream_ccu=True)
    for obj, field, bad, error in (
            (audit["identity"]["targeted_sdk_patches_sha256"], "kvaf-ccu-post-stream", None, "patch"),
            (audit["identity"]["targeted_sdk_patches_sha256"], "kvaf-ccu-post-tune", None, "patch"),
            (records[base], "post_ahead", False, "post_ahead"),
            (point, "post_credit", 16, "post_credit"),
            (point, "post_ahead", 0, "post_ahead"),
            (point["ccu_ready"], "post_credit", None, "READY.post_credit"),
            (point["ccu_ready"], "post_ahead", 8, "READY.post_ahead"),
            (point["ccu_ready"], "mix_count", 966, "READY.mix_count"),
            (records["historical-aiv"]["aiv_budgets"]["B"], "limit", 1280, "AIV budget"),
            (records[base], "stripe_block", None, "stripe_block"),
            (records[one], "stripe_block", True, "stripe_block"),
            (records[eight], "stripe_block", 1, "stripe_block"),
            (records[one]["post_headers"][3][4], "stripe_block", True, "stripe_block"),
            (records[stream8]["post_headers"][10][0], "stripe_block", None, "stripe_block"),
            (records[rolling], "post_stream", True, "post_stream"),
            (records[stream1], "post_stream", 1, "post_stream"),
            (records[stream8], "rolling_cke", False, "rolling_cke"),
            (records[rolling]["ccu_ready"], "post_stream", None, "READY.post_stream"),
            (records[stream]["ccu_ready"], "post_stream", 0, "READY.post_stream"),
            (records[stream]["ccu_ready"], "mix_count", 1015, "READY.mix_count"),
            (records[stream1]["ccu_ready"], "post_step", 1, "READY.post_step"),
            (records[stream8]["diagnostic_samples"][2], "worker_finish_bound_ticks", [0]*7, "worker completion"),
            (records[one]["transport_probe"]["delayed"], "ledger_sha256", "6"*64, "ledger"),
            (records[rolling]["transport_probe"], "open", None, "prefilled")):
        original = obj.pop(field)
        if bad is not None:
            obj[field] = bad
        with pytest.raises(ValueError, match=error):
            targeted_report(audit, records, stream_ccu=True)
        obj[field] = original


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
    calls.clear()
    for key in FLOW_CCU_ARMS:
        invoke(key, "--flow-ccu")
    assert [("historical-" if a.historical else "") + a.arm for a in calls] == list(FLOW_CCU_ARMS)
    assert all(a.flow_ccu and a.post_ccu for a in calls)
    calls.clear()
    for key in STREAM_CCU_ARMS:
        invoke(key, "--stream-ccu")
    assert [("historical-" if a.historical else "") + a.arm for a in calls] == list(STREAM_CCU_ARMS)
    assert all(a.stream_ccu and a.post_ccu for a in calls)
    calls.clear()
    for key in STRIPE_CCU_ARMS:
        invoke(key, "--stripe-ccu")
    assert [("historical-" if a.historical else "") + a.arm for a in calls] == list(STRIPE_CCU_ARMS)
    assert all(a.stripe_ccu and a.stream_ccu and a.post_ccu for a in calls)
    calls.clear()
    for key in BANK_CCU_ARMS:
        invoke(key, "--bank-ccu")
    assert [("historical-" if a.historical else "") + a.arm for a in calls] == list(BANK_CCU_ARMS)
    assert all(a.bank_ccu and a.stripe_ccu and a.stream_ccu and a.post_ccu for a in calls)
    calls.clear()
    for key in FAST_CCU_ARMS:
        invoke(key, "--fast-ccu")
    assert [("historical-" if a.historical else "") + a.arm for a in calls] == list(FAST_CCU_ARMS)
    assert all(a.fast_ccu and a.stripe_ccu and a.stream_ccu and a.post_ccu for a in calls)
    for key, mode in (("ccu-post7-fast896-c16-a15", "--bank-ccu"), ("ccu-post7-bank896", "--fast-ccu"),
                      ("historical-ccu", "--fast-ccu"), ("ccu-lookahead4", "--fast-ccu")):
        with pytest.raises(SystemExit):
            invoke(key, mode)
        assert "matching arm" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        invoke("ccu-post7-bank896", "--stripe-ccu")
    assert "matching arm" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        invoke("ccu-post7-stripe1", "--bank-ccu")
    assert "matching arm" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        invoke("ccu-post7-join-full", "--stream-ccu")
    assert "matching arm" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        invoke("ccu-post7-stream8", "--scale-ccu")
    assert "matching arm" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        invoke("ccu-post6-flow", "--post-ccu")
    assert "matching arm" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        invoke("ccu-post4-tail", "--mix-ccu")
    assert "matching arm" in capsys.readouterr().err
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4")
    with pytest.raises(SystemExit):
        invoke("ccu-post4-tail")
    assert "single visible" in capsys.readouterr().err
