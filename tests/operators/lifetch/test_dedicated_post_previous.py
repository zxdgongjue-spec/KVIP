# SPDX-License-Identifier: Apache-2.0
import shutil

import pytest

import dedicated_natural_report as natural
import dedicated_post_previous as previous
from test_b20_q4_matrix_report import write
from test_dedicated_natural_report import natural_fixture


@pytest.fixture
def pair(tmp_path):
    out = natural_fixture(tmp_path)
    root = tmp_path / f"large-q4-dedicated-post-B20-NPU7-{previous.PREVIOUS}-testboot"
    shutil.copytree(out, root)
    (root/"native.txt").write_text(previous.PREVIOUS)
    rows = {}
    cells = {}
    for n in (1,2):
        relative = f"p8/g7/bs32/block{n}/fused"
        source = root/relative
        prior = previous.load(source/"packed_result.json")
        prior["identity"]["native"] = previous.PREVIOUS
        prior["committed_work"] = prior["fixed_work"]
        prior["guarded_li"] = True
        write(source/"packed_result.json", prior)
        target = out/relative
        data = previous.load(target/"packed_result.json")
        data["fixed_performance"] = dict(previous_cell=str(source), graph_protocol=prior["graph_protocol"],
            unprofiled_graph_us=[v - 100 for v in prior["unprofiled_graph_us"]],
            mean_us=dict(LI=prior["mean_us"]["LI"], tail=prior["mean_us"]["tail"]-8),
            traffic=prior["traffic"], tail_binary_sha256=data["tail_binary_sha256"],
            li_binary_sha256=prior["li_binary_sha256"])
        write(target/"packed_result.json", data)
        rows[n] = natural.candidate(out,7,n,8)
        cells[n] = source
    return out, root, rows, cells


def test_compares_previous_per_width_graph_using_identical_ten_call_work(pair):
    out, root, rows, cells = pair
    for b,c in cells.items():
        assert previous.find_cell(out,7,b,8,c/"thp.json") == c
    result = previous.report_fixed_delta(out,7,8,rows)
    for row in result.values():
        assert row["saved_us"] == pytest.approx(dict(graph=10.,LI=0.,tail=8.))
        assert row["same_guarded_li_elf"]


@pytest.mark.parametrize("fault", ["foreign_boot_and_machine", "corrupt_plan", "changed_get",
                                   "wrong_queue_cuts", "wrong_protocol", "wrong_tail_elf"])
def test_refuses_unmatched_hardware_code_and_work(pair, fault):
    out, root, rows, cells = pair
    source = cells[2]
    cell = out / "p8/g7/bs32/block2/fused/packed_result.json"
    rec = previous.load(cell)
    perf = rec["fixed_performance"]
    if fault == "foreign_boot_and_machine":
        (root/"machine_id.txt").write_text("another-server")
        (root/"boot_id.txt").write_text("another-boot")
        assert previous.find_cell(out,7,2,8) is None
    elif fault == "corrupt_plan":
        (root/"g7/frozen-plan.npz").write_bytes(b"new content")
        assert previous.find_cell(out,7,2,8) is None
    elif fault == "changed_get":
        rows[2]["fixed_work"][3]["windows"] = "f"*64
    elif fault == "wrong_queue_cuts":
        t = perf["traffic"][1]
        t["row_query_final"][0] = [0,256,0,0]
        t["row_query_final_cqes"][0] = [0,4,0,0]
    elif fault == "wrong_protocol":
        perf["graph_protocol"]["official_graph_submissions"] = 10
    else:
        perf["tail_binary_sha256"] = "f"*64
    write(cell,rec)
    with pytest.raises(ValueError):
        previous.report_fixed_delta(out,7,8,rows)


@pytest.fixture
def row_pair(tmp_path):
    out = natural_fixture(tmp_path)
    root = tmp_path / f"large-q4-dedicated-post-natural-B20-NPU7-{previous.NATURAL}-boot"
    shutil.copytree(out, root)
    (root/"native.txt").write_text(previous.NATURAL)
    rows, cells = {}, {}
    for block in previous.BLOCKS:
        relative = f"p8/g7/bs32/block{block}/fused"
        oldfile = root / relative / "packed_result.json"
        newfile = out / relative / "packed_result.json"
        old = previous.load(oldfile)
        old["identity"]["native"] = previous.NATURAL
        # Make the natural timing deliberately different from the guarded one.
        old["unprofiled_graph_us"] = [3000.] * 3
        old["fixed_performance"] = dict(graph_protocol=old["graph_protocol"], unprofiled_graph_us=[5000.] * 3,
            mean_us=dict(LI=200.,tail=250.), traffic=old["traffic"], li_binary_sha256="d"*64,
            tail_binary_sha256=old["tail_binary_sha256"])
        write(oldfile, old)
        new = previous.load(newfile)
        new["row_owned_prefetch"] = True
        new["unprofiled_graph_us"] = [2900.] * 3
        new["fixed_performance"] = dict(old["fixed_performance"], previous_cell=str(oldfile.parent),
                                        unprofiled_graph_us=[4790.]*3, mean_us=dict(LI=199.,tail=230.),
                                        row_owned_prefetch=True)
        new["row_prefetch_diagnostics"] = [dict(drained_rows=32, owners=list(range(8,40)),
            last_prefetch_observed_from_entry_us=300., max_owner_drain_span_us=7.)]*10
        write(newfile, new)
        rows[block] = natural.candidate(out,7,block,8,study=previous.ROW_MODE)
        cells[block] = oldfile.parent
    return out, root, rows, cells


def test_new_report_pairs_natural_and_fixed_independently(row_pair):
    out, _, _, cells = row_pair
    assert previous.find_cell(out,7,1,8,cells[1]/"thp.json",study=previous.ROW_MODE) == cells[1]
    natural.report(out,7,study=previous.ROW_MODE)
    row = previous.load(out/"g7-bs32-dedicated-post-row-cq.json")["candidates"]["8"]
    assert row["vs_previous_fixed"]["1"]["saved_us"] == dict(graph=21., LI=1., tail=20.)
    assert row["vs_previous_natural"]["1"]["saved_us"]["graph"] == 10.
    assert row["row_prefetch_clock_graph"]["means_us"]["max_owner_drain_span_us"] == 7.


@pytest.mark.parametrize("fault", ["no_perf", "wrong_guard", "foreign_machine", "wrong_previous_tail", "ordered_tail"])
def test_row_drain_refuses_to_substitute_another_measurement(row_pair, fault):
    out, root, rows, cells = row_pair
    path = cells[1]/"packed_result.json"
    old = previous.load(path)
    if fault == "no_perf":
        del old["fixed_performance"]
    elif fault == "wrong_guard":
        old["fixed_performance"]["li_binary_sha256"] = "e"*64
    elif fault == "foreign_machine":
        (root/"machine_id.txt").write_text("foreign")
    elif fault == "wrong_previous_tail":
        old["fixed_performance"]["tail_binary_sha256"] = "e"*64
    else:
        old["fixed_work"][3]["tail_by_q"] = "e"*64
    write(path,old)
    if fault == "no_perf":
        assert previous.find_cell(out,7,1,8,study=previous.ROW_MODE) is None
        assert previous.find_cell(out,7,1,8,study=previous.ROW_MODE,need_fixed=False) == cells[1]
    else:
        with pytest.raises(ValueError):
            previous.report_fixed_delta(out,7,8,rows,study=previous.ROW_MODE)


def test_row_owned_plan_prefers_previous_natural_and_survives_relabeling(row_pair):
    from dedicated_post_report import reuse_plan
    out, _, _, _ = row_pair
    path = out / "g7/frozen-plan.npz"
    expected = path.read_bytes()
    path.unlink()
    reuse_plan(out,7,study=previous.ROW_MODE)
    assert path.read_bytes() == expected


def test_row_clocks_only_aggregate_count_matched_graphs(row_pair):
    _, _, rows, _ = row_pair
    rows[2]["clock_counts"] = 9
    rows[2]["prefetch_clocks"][0]["last_prefetch_observed_from_entry_us"] = 9999.
    isolated = natural.row_clock_report("G7 BS32", rows)
    assert isolated["count_matched_calls"] == 10
    assert isolated["means_us"]["last_prefetch_observed_from_entry_us"] == 300.


@pytest.fixture
def progress_pair(row_pair):
    out, _, _, _ = row_pair
    old = out.parent / f"large-q4-{previous.ROW_MODE}-B20-NPU7-{previous.ROW_CQ}-boot"
    shutil.copytree(out, old)
    (old/"native.txt").write_text(previous.ROW_CQ)
    rows = {}
    for block in previous.BLOCKS:
        rel = f"p8/g7/bs32/block{block}/fused/packed_result.json"
        a = previous.load(old/rel)
        a["identity"]["native"] = previous.ROW_CQ
        a["fixed_performance"]["mean_us"]["graph"] = 499.
        for c in a["row_prefetch_diagnostics"]:
            c["last_prefetch_minus_last_private_cq_us"] = -44.
        write(old/rel, a)
        b = previous.load(out/rel)
        b["private_progress"] = True
        b["pair_finish_order_codes"] = {
            graph: [[2] * n + [1] * (16 - n) for _ in range(10)]
            for n, graph in enumerate(natural.ROUTE_GRAPHS, 1)}
        b["unprofiled_graph_us"] = [2790.] * 3
        b["fixed_performance"].update(private_progress=True, previous_cell=str((old/rel).parent),
                                      unprofiled_graph_us=[4670.]*3, mean_us=dict(graph=495., LI=199., tail=216.))
        for c in b["row_prefetch_diagnostics"]:
            c["last_prefetch_minus_last_private_cq_us"] = 28.
        write(out/rel, b)
        rows[block] = natural.candidate(out,7,block,8,study=previous.PROGRESS_MODE)
    return out, old, rows


def test_progress_pairs_against_only_row_owned_previous(progress_pair):
    from dedicated_post_report import reuse_plan
    out, old, _ = progress_pair
    plan = out/"g7/frozen-plan.npz"
    plan.unlink()
    reuse_plan(out, 7, study=previous.PROGRESS_MODE)
    assert plan.read_bytes() == (old/"g7/frozen-plan.npz").read_bytes()
    natural.report(out,7,study=previous.PROGRESS_MODE)
    r = previous.load(out/"g7-bs32-dedicated-post-progress.json")["candidates"]["8"]
    for n, graph in enumerate(natural.ROUTE_GRAPHS, 1):
        stats = r["pair_finish_order"][graph]
        assert (stats["first_row_first"],stats["second_row_first"],stats["both_zero_get"]) == (320-20*n,20*n,0)
        assert len(stats["codes_by_block"]["2"]) == 10
    for b in ("1", "2"):
        fixed = r["vs_previous_fixed"][b]
        measured = r["vs_previous_natural"][b]
        assert fixed["previous_revision"] == measured["previous_revision"] == previous.ROW_CQ
        assert fixed["saved_us"] == dict(graph=12., LI=0., tail=14.)
        assert fixed["profiled_saved_us"] == dict(graph=4.)
        assert measured["saved_us"]["graph"] == 11.
        assert measured["previous_clock_order"] == dict(private_calls=10,prefetch_later=0,mean_prefetch_minus_private_us=-44.)
        assert measured["new_clock_order"] == dict(private_calls=10,prefetch_later=10,mean_prefetch_minus_private_us=28.)


@pytest.mark.parametrize("fault", ["wrong_root", "bad_natural_role", "bad_fixed_role", "bad_current_role",
                                   "missing_fixed", "wrong_hot", "wrong_cold", "wrong_window"])
def test_progress_refuses_missing_foreign_or_unmatched_source(progress_pair, fault):
    out, old, rows = progress_pair
    rel = "p8/g7/bs32/block1/fused/packed_result.json"
    a = previous.load(old/rel)
    b = previous.load(out/rel)
    if fault == "wrong_root":
        (old/"native.txt").write_text(previous.NATURAL)
    elif fault == "wrong_hot":
        a["li_hot_binary_sha256"] = "7"*64
    elif fault == "wrong_cold":
        a["fixed_performance"]["li_binary_sha256"] = "7"*64
    elif fault == "bad_natural_role":
        a["row_owned_prefetch"] = False
    elif fault == "bad_fixed_role":
        a["fixed_performance"]["private_progress"] = True
    elif fault == "bad_current_role":
        del b["fixed_performance"]["private_progress"]
    elif fault == "wrong_window":
        a["fixed_work"][5]["windows"] = "8"*64
    else:
        a.pop("fixed_performance")
    write(old/rel, a)
    write(out/rel, b)
    if fault == "missing_fixed":
        assert previous.find_cell(out,7,1,8,study=previous.PROGRESS_MODE) is None
        assert previous.find_cell(out,7,1,8,study=previous.PROGRESS_MODE,need_fixed=False) == (old/rel).parent
        return
    with pytest.raises(ValueError):
        previous.report_fixed_delta(out,7,8,rows,study=previous.PROGRESS_MODE)


@pytest.mark.parametrize("fault", ["absent", "missing_clock", "short_block", "short_call", "bool", "not_written"])
def test_progress_requires_device_route_markers(progress_pair, fault):
    out, _, _ = progress_pair
    path = out/"p8/g7/bs32/block1/fused/packed_result.json"
    data = previous.load(path)
    routes = data["pair_finish_order_codes"]
    if fault == "absent":
        del data["pair_finish_order_codes"]
    elif fault == "missing_clock":
        del routes["clock"]
    elif fault == "short_block":
        routes["natural"].pop()
    elif fault == "short_call":
        routes["fixed"][9].pop()
    else:
        routes["clock"][5][12] = True if fault == "bool" else 0
    write(path, data)
    with pytest.raises(ValueError, match="two-row route"):
        natural.candidate(out, 7, 1, 8, study=previous.PROGRESS_MODE)


def test_progress_g2_zero_get_routes():
    routes = {k: [[3] * 16 for _ in range(10)] for k in natural.ROUTE_GRAPHS}
    data = dict(pair_finish_order_codes=routes)
    assert natural.read_pair_routes(data, 2, "test") == routes
    routes["clock"][5][8] = 2
    with pytest.raises(ValueError, match="Unexpected final GET"):
        natural.read_pair_routes(data, 2, "test")


def test_progress_with_only_local_original_and_no_previous_candidate(progress_pair):
    out, old, _ = progress_pair
    shutil.rmtree(old)
    for block in previous.BLOCKS:
        path = out / f"p8/g7/bs32/block{block}/fused/packed_result.json"
        data = previous.load(path)
        del data["fixed_performance"]
        write(path, data)
    natural.report(out, 7, study=previous.PROGRESS_MODE)
    r = previous.load(out/"g7-bs32-dedicated-post-progress.json")["candidates"]["8"]
    assert r["paired"]["graph"]["blocks"] == [1, 2]
    assert not r["vs_previous_fixed"] and not r["vs_previous_natural"]
    assert r["profiled_serial_gain_pct"] is None
    assert len(r["pair_finish_order"]["fixed"]["codes_by_block"]["1"]) == 10


def test_progress_serial_targets_require_identical_graph_protocol(progress_pair, capsys):
    from dedicated_serial_target import report_targets
    from large_q4_combined_report import REFERENCE, local_control
    from test_b20_q4_matrix_report import meta, packed

    out, _, rows = progress_pair
    group = 7
    pub = natural.portable_summary(out, natural.REFERENCE_FILE)[group, 32]
    old = meta(out.parent / "serial-raw", REFERENCE)
    for block in previous.BLOCKS:
        packed(old, group, 32, block, "serial", 320 + block, sha=pub["sequence_sha256"])
    serial = local_control(out, [old.name], pub, "serial", rows[1]["identity"])
    assert serial["root"] == str(old)
    clean = report_targets(out, group, serial, rows, pub)
    assert clean["profiled_graph"]["two_blocks_verified"] is True
    assert clean["unprofiled_graph"] is None
    assert "unprofiled_graph=UNAVAILABLE" in capsys.readouterr().out

    alt = meta(out.parent/"another-serial-run", REFERENCE)
    for block, event_us in ((1, 310.), (2, 380.)):
        path = packed(alt, group, 32, block, "serial", 405+block, sha=pub["sequence_sha256"])
        record = previous.load(path)
        record["unprofiled_graph_us"] = [event_us*10+5, event_us*10, event_us*10-10]
        write(path,record)
        pair = report_targets(out, group, serial, rows, pub)
        event = pair["unprofiled_graph"]
        assert event["two_blocks_verified"] is (block == 2)
        assert event["source"] == str(alt)
        assert pair["profiled_graph"] == clean["profiled_graph"]
        now = event["by_block"][block]
        assert now["serial_us"] == event_us and now["candidate_us"] == rows[block]["graph"]
        assert now["gap15_us"] == pytest.approx(rows[block]["graph"] - event_us * 0.85)
        assert now["gap20_us"] == pytest.approx(rows[block]["graph"] - event_us * 0.80)
    assert event["by_block"][1]["gap15_us"] > 0 and event["by_block"][2]["gap20_us"] < 0
    assert event["paired_mean"]["gap15_us"] == pytest.approx(279.-0.85*345.)
    (alt/"machine_id.txt").write_text("foreign")
    assert report_targets(out, group, serial, rows, pub)["unprofiled_graph"] is None


@pytest.fixture
def credited(progress_pair):
    out, old, _ = progress_pair
    for b in previous.BLOCKS:
        path = out/f"p8/g7/bs32/block{b}/fused/packed_result.json"
        record = previous.load(path)
        record.pop("pair_finish_order_codes")
        record.update(private_token_cap=128, private_progress=False)
        record["fixed_performance"].update(private_token_cap=128, private_progress=False)
        record["private_credit_by_owner"] = {
            graph: [[dict(owner=i, posted_tokens=1024, retired_tokens=1024, peak_tokens=128,
                          max_batch_tokens=90, oversize_alone=0, blocked_Qs=i % 2)
                     for i in range(8)] for _ in range(10)] for graph in natural.ROUTE_GRAPHS}
        write(path,record)
    return out, old


def test_credit_pairs_with_row_owned_parent_and_reports_trigger(credited):
    out, old = credited
    natural.report(out, 7, study=previous.CREDIT_MODE)
    row = previous.load(out/"g7-bs32-dedicated-post-credit.json")["candidates"]["8"]
    assert "pair_finish_order" not in row
    assert row["vs_previous_fixed"]["1"]["previous_revision"] == previous.ROW_CQ
    for b in previous.BLOCKS:
        assert row["vs_previous_natural"][str(b)]["previous_cell"].startswith(str(old))
    for graph in natural.ROUTE_GRAPHS:
        receipt = row["private_credit_by_owner"][graph]
        assert receipt["blocked_calls"] == 20 and receipt["blocked_Q_occurrences"] == 80
        assert receipt["max_owner_peak_tokens"] == 128 and receipt["posted_tokens"] == 20*8192
        assert len(receipt["records_by_block"]["2"][9]) == 8
    assert row["same_card_targets"]["unprofiled_graph"] is None


@pytest.mark.parametrize("fault", ["missing", "wrong_owner", "overflow", "bad_retire", "wrong_payload",
                                   "oversize", "blocked", "progress", "wrong_cap", "short_graph"])
def test_credit_rejects_unverified_counters_and_combined_treatment(credited, fault):
    out, _ = credited
    file = out/"p8/g7/bs32/block1/fused/packed_result.json"
    r = previous.load(file)
    counts = r["private_credit_by_owner"]["natural"][0]
    x = counts[0]
    if fault == "missing": del r["private_credit_by_owner"]
    if fault == "wrong_owner": x["owner"] = 1
    if fault == "overflow": x["peak_tokens"] = 129
    if fault == "bad_retire": x["retired_tokens"] -= 1
    if fault == "wrong_payload": x.update(posted_tokens=1023,retired_tokens=1023)
    if fault == "oversize": x["oversize_alone"] = 1
    if fault == "blocked": x["blocked_Qs"] = 17
    if fault == "progress": r["private_progress"] = True
    if fault == "wrong_cap": r["private_token_cap"] = 127
    if fault == "short_graph": r["private_credit_by_owner"]["fixed"].pop()
    write(file,r)
    with pytest.raises(ValueError):
        natural.candidate(out,7,1,8,study=previous.CREDIT_MODE)


def test_credit_allows_indivisible_oversize_only_and_zero_get():
    from dedicated_credit_report import read_private_credit
    rec = {g:[[dict(owner=i, posted_tokens=0, retired_tokens=0, peak_tokens=0, max_batch_tokens=0,
                    oversize_alone=0, blocked_Qs=0) for i in range(8)] for _ in range(10)] for g in natural.ROUTE_GRAPHS}
    traffic = [dict(final=0) for _ in range(10)]
    assert read_private_credit(dict(private_credit_by_owner=rec), traffic, "zero") == rec
    traffic[0]["final"] = 190
    rec["natural"][0][3].update(posted_tokens=190, retired_tokens=190, peak_tokens=190,
                                 max_batch_tokens=190, oversize_alone=1)
    assert read_private_credit(dict(private_credit_by_owner=rec), traffic, "oversize") == rec


def test_pipeline_diagnostics_use_independent_graphs_and_archive(progress_pair):
    out, _, _ = progress_pair
    for b in previous.BLOCKS:
        rec = out/f"p8/g7/bs32/block{b}/fused/packed_result.json"
        data = previous.load(rec)
        data.pop("pair_finish_order_codes")
        data.update(private_pipeline=True, private_progress=False)
        data["fixed_performance"].update(private_pipeline=True, private_progress=False)
        data["private_pipeline_calls"] = {g: [dict(nonempty_Q=32, long_Q=32, depth_two_Q=30, second_before_first_CQ_Q=30,
                                                       peak_batches_in_flight=2,Q_fallback_depth_one=2) for _ in range(10)]
                                            for g in natural.ROUTE_GRAPHS}
        if b == 1:
            data["isolated_private_get"] = {k: dict(correctness="PASS", graph_submissions=1, calls=[dict(ordinal=i, bytes=2048*656,
                first_post_to_last_cq_us=us, first_post_to_first_cq_us=5,
                live_address_queue_plan_sha256=str(i)*64) for i in range(10)])
                for k, us in (("fused_fixed", 100), ("depth1", 80), ("depth2", 60))}
        data["dedicated_clock_match_calls"] = 5
        for s in data["dedicated_first_last"]:
            s.update(dict(zip(previous.CLOCKS, (20, 40*b, 30, 40*b+10))), final_tokens=500*b)
        write(rec,data)
    natural.report(out, 7, study=previous.PIPELINE_MODE)
    r = previous.load(out/"g7-bs32-dedicated-post-pipeline.json")["candidates"]["8"]
    assert r["vs_previous_fixed"]["1"]["previous_revision"] == previous.ROW_CQ
    measurements = r["private_get_bandwidth"]
    first = measurements["1"]["candidate"]
    assert first["first_cq_to_last_cq_mean_us"] == 20 and first["diagnostic_order_matched_calls"] == 0
    assert first["diagnostic_count_matched_calls"] == 5 and first["payload_bytes"] == 10*500*656
    assert measurements["pooled"]["candidate"]["GBps"] == pytest.approx((500+1000)*656/(120*1000))
    assert measurements["pooled"]["candidate"]["first_cq_to_last_cq_mean_us"] == 40.
    assert measurements["pooled"]["natural_event_graph_saved_us"] == pytest.approx(11.)
    assert "previous" in measurements["1"] and "same_card_targets" in r
    assert r["private_pipeline_calls"]["fixed"]["second_before_first_CQ_Q"] == 600
    assert r["isolated_private_get"]["depth2"]["GBps"] == pytest.approx(2048*656/60000)


def test_pipeline_diagnostic_empty_partial_and_invalid_spans():
    from dedicated_pipeline_report import clock_bandwidth, pool
    rows = dict(diagnostic_calls=[dict.fromkeys(previous.CLOCKS) for _ in range(10)],
                identity=({"token_bytes":656},None), workload=(None,[dict(final=0) for _ in range(10)]),
                clock_counts=10, clock_exact=0)
    sample = clock_bandwidth(rows)
    assert sample["payload_bytes"] == 0 and pool([sample])["GBps"] is None
    rows["clock_counts"] = 9
    assert clock_bandwidth(rows) is None
    for s in rows["diagnostic_calls"]:
        s.update(final_tokens=1)
    with pytest.raises(ValueError,match="intervals"):
        clock_bandwidth(rows)
    rows["clock_counts"] = 10
    with pytest.raises(ValueError,match="count"):
        clock_bandwidth(rows)


@pytest.mark.parametrize("fault", ["mismatch_address", "different_payload", "missing_ordinal", "short", "missing_cell"])
def test_isolated_pure_get_requires_three_matching_calls(fault):
    from dedicated_pipeline_report import read_isolated
    groups = {k: dict(correctness="PASS", graph_submissions=1, calls=[dict(ordinal=i, bytes=656, live_address_queue_plan_sha256="a"*64,
                                 first_post_to_last_cq_us=20, first_post_to_first_cq_us=2) for i in range(10)])
              for k in ("depth1", "depth2", "fused_fixed")}
    if fault == "mismatch_address": groups["depth2"]["calls"][9]["live_address_queue_plan_sha256"] = "b"*64
    elif fault == "different_payload": groups["fused_fixed"]["calls"][0]["bytes"] += 1
    elif fault == "missing_ordinal": groups["depth1"]["calls"][4]["ordinal"] += 1
    elif fault == "short": groups["fused_fixed"]["calls"].pop()
    else: groups.pop("depth1")
    with pytest.raises(ValueError):
        read_isolated(dict(isolated_private_get=groups), True)
