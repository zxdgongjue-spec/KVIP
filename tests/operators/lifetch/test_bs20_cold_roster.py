# SPDX-License-Identifier: Apache-2.0
from collections import Counter
from graphlib import TopologicalSorter
import json
from types import SimpleNamespace

import numpy as np
import pytest

from bs20_cold_roster import compare, row_groups
from bs20_roster import IDLE, TABLE, duties
from bs20_roster_replay import DUTY_WORDS, SCORE_END, TRACE_END, bind, check_owners, clock_inputs, work_hashes


@pytest.mark.parametrize("permitted,selected", [(["4", "3"], "3"), (["0"], "0"), (["7"], "7")])
def test_hbm_admission_uses_only_permitted_cards_and_pins_all_arms(monkeypatch, tmp_path, permitted, selected):
    import sys
    import bs20_cold_roster as exp
    from support import packed_hbm as h
    for key in ("PEER_PHYSICAL_NPU", "BS20_ROSTER_FIXED_ROOT", "BS20_ROSTER_PLACEMENT_ROOT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", ",".join(permitted))
    if len(permitted) == 1:
        monkeypatch.setenv("PEER_PHYSICAL_NPU", selected)
    monkeypatch.setenv("PEER_G2_WORK", str(tmp_path))
    with pytest.raises(ValueError, match="permitted"):
        h.allowed_cards(["3"], {"ASCEND_RT_VISIBLE_DEVICES": "4"})
    assert h.allowed_cards(None, {}) == ["4"]
    calls = []
    busy = True
    def probe(card):
        calls.append(card)
        return (int(29.25*2**20) if busy or card != selected else 24*h.GIB), 92*h.GIB
    monkeypatch.setattr(h, "probe", probe)
    with pytest.raises(SystemExit, match="HBM_NOT_READY"):
        h.admit(h.allowed_cards(permitted[:1], exp.os.environ), 20, 0)
    assert calls == permitted[:1]
    busy = False
    picked = []
    def run(env, arm, base, *, guarded):
        picked.append((arm, env["PEER_PHYSICAL_NPU"], env["ASCEND_RT_VISIBLE_DEVICES"]))
        return tmp_path/arm
    monkeypatch.setattr(exp, "run_arm", run)
    monkeypatch.setattr(exp, "report", lambda *args: [])
    monkeypatch.setattr(sys, "argv", ["roster", "--cards", *permitted, "--wait-seconds", "0"])
    exp.main()
    assert calls == permitted[:1] + permitted and picked == [(arm, selected, selected) for arm in exp.ARMS]


@pytest.mark.parametrize("mapping_api", ["get_phy_dev_id_by_user_dev_id", "get_phy_dev_id_by_logic_dev_id"])
def test_hbm_probe_checks_container_mapping_before_opening_a_device(mapping_api):
    from support.packed_hbm import read_hbm
    from unittest.mock import Mock
    def physical(user):
        # B20's CANN rejects the container ID (7) as a user index after masking.
        return (7, 0) if user == 0 else (0, 107001)

    mapper = Mock(side_effect=physical)
    rt = SimpleNamespace(set_device=Mock(return_value=0), get_mem_info=Mock(return_value=(5, 6, 0)),
                         get_logic_dev_id_by_user_dev_id=Mock(return_value=(7, 0)), **{mapping_api: mapper})
    with pytest.raises(RuntimeError, match="visible index 0 -> physical NPU7.*expected physical NPU0"):
        read_hbm(rt, "0")
    rt.get_logic_dev_id_by_user_dev_id.assert_not_called()
    rt.set_device.assert_not_called()
    rt.get_mem_info.assert_not_called()
    assert read_hbm(rt, "7") == (5, 6)
    mapper.assert_called_with(0)
    rt.set_device.assert_called_once_with(0)
    rt.set_device.reset_mock()
    rt.get_mem_info.reset_mock()
    mapper.side_effect = None
    mapper.return_value = (0, 107001)
    with pytest.raises(RuntimeError, match="ACL 107001"):
        read_hbm(rt, "0")
    rt.set_device.assert_not_called()
    rt.get_mem_info.assert_not_called()
    mapper.return_value = (0, 0)
    assert read_hbm(rt, "0") == (5, 6)
    rt.set_device.assert_called_once_with(0)


def test_roster_upload_does_not_allocate_an_intermediate_device_tensor():
    from execution import FusedReplayState
    torch = pytest.importorskip("torch")
    # No device is available for a .to(state.device) staging copy.
    state = SimpleNamespace(torch=torch, device="invalid", large_window_launch=SimpleNamespace(bs20_arm="fixed"))
    target = torch.zeros(3, 2, dtype=torch.int64)
    source = np.arange(6).reshape(2, 3)[:, ::-1]
    FusedReplayState.upload(state, target, source)
    assert target.tolist() == [[2, 1], [0, 5], [4, 3]]


def test_whole_chip_rotation_exhausts_groups_per_job_without_collisions():
    plans = [duties("global", s) for s in range(32)]
    for s, global_plan in enumerate(plans):
        fixed, team = duties("fixed", s), duties("team", s)
        assert row_groups(fixed) == [list(range(20))]*3
        for w in team:
            assert all(w.index(r) in (r, 20+r%12) for r in range(20))
        for plan in (global_plan, team):
            assert all(sorted(v for v in w if v != IDLE) == list(range(20)) for w in plan)
            assert Counter(sum(w[g] != IDLE for w in plan) for g in range(32)) == {1: 4, 2: 28}
    for w in range(3):
        for r in range(20):
            assert {p[w].index(r) for p in plans} == set(range(32))
        for start in range(0, 32, 8):
            assert {sum(p[w][g] != IDLE for p in plans[start:start+8]) for g in range(32)} == {5}
    slots = json.loads(TABLE.read_text())
    slots["row_slots"][0][1] = slots["row_slots"][0][0]
    with pytest.raises(ValueError, match="permutation"):
        duties("global", 0, slots)
    with pytest.raises(ValueError, match="phase"):
        duties("team", 32)


def test_no_wait_cycle_with_fixed_score_partitions_and_two_independent_lanes():
    for mode in ("team", "global"):
        for phase in range(32):
            graph = TopologicalSorter()
            last = {(g, lane): ("LI2", g, lane) for g in range(32) for lane in range(2)}
            for w, row_to_group in enumerate(row_groups(duties(mode, phase)), 1):
                for g in range(32):
                    # Cube returns both credits before either lane publishes.
                    graph.add(("banks", w, g), last[g, 0], last[g, 1])
                    for lane in range(2):
                        last[g, lane] = ("banks", w, g)
                        if g >= 20:
                            for r in range(g-20, 20, 12):
                                node = ("suffix", w, r, lane)
                                graph.add(node, last[g, lane])
                                last[g, lane] = node
                for r in range(20):
                    for lane in range(2):
                        node = ("ready", w, r, lane)
                        graph.add(node, last[r, lane], ("suffix", w, r, lane))
                        last[r, lane] = node
                for r, g in enumerate(row_to_group):
                    for lane in range(2):
                        node = ("rank", w, r, lane)
                        graph.add(node, last[g, lane], ("ready", w, r, lane), ("commit", w-1, r))
                        last[g, lane] = node
                    commit = ("commit", w, r)
                    graph.add(commit, last[g, 0], last[g, 1])
                    last[g, 0] = commit
            order = list(graph.static_order())
            assert sum(n[0] == "commit" and n[1] == 3 for n in order) == 20


def test_binding_survives_replay_and_wraps_phase_in_independent_states(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("BS20_ROSTER_PHASE", "31")
    monkeypatch.delenv("BS20_ROSTER_FIXED_ROOT", raising=False)
    states = []
    for i in range(2):
        words = torch.zeros(16, dtype=torch.int64)
        state = SimpleNamespace(torch=torch, device="cpu", batch=20, roster_index=i,
            rotating=SimpleNamespace(runtime_shape=SimpleNamespace(rounds=4)),
            forward=SimpleNamespace(terminal=SimpleNamespace(workspace=words.view(torch.uint8))))
        bind(state, "global")
        states.append(state)
        assert words[12].item() == state.bs20_buffer.data_ptr()
        assert words.count_nonzero().item() == 1
        assert state.bs20_buffer.is_contiguous() and state.bs20_buffer.numel() == TRACE_END
        ready = state.bs20_buffer[DUTY_WORDS:SCORE_END].reshape(20, 2, 32)
        ready[:, :, 0] = 3
        ready[:, :, 0] = 0
        assert state.bs20_buffer[:96].reshape(3, 32).tolist() == duties("global", (31+i)%32)
        with pytest.raises(ValueError, match="reserved"):
            bind(state, "global")
    assert states[0].bs20_buffer.data_ptr() != states[1].bs20_buffer.data_ptr()


def test_rotating_last_window_uses_producer_not_aliased_query_trace_and_rejects_bad_evidence():
    from report_large_li_phases import li_diagnostic, score_exposure
    from window_density import summarize
    buf = np.zeros(TRACE_END, dtype=np.int32)
    producer = buf[DUTY_WORDS:SCORE_END].view("<u8").reshape(20, 2, 16)
    service = buf[SCORE_END:].view("<u8").reshape(3, 20, 2, 16)
    clocks = np.zeros(128*20, dtype=np.uint64)
    public = clocks[64*20:].reshape(20, 4, 16)
    public[:, :, :2] = [10, 20]
    producer[:, 0, 10] = 150
    service[-1, :, 0, 2] = 550
    service[-1, 11, 0, 2] = 551
    events = []
    for w, owners in enumerate([range(20), *row_groups(duties("team", 0))]):
        now = 200 + 100*w
        events.append([[now+8, now+28, (w << 32) | g, 1, now, 0, 0, 0, 0, 0, 0, 0, 0, now+4, now+8, 0]
                       for g in owners])
        if w:
            producer[:, :, 1+3*(w-1):4+3*(w-1)] = [now-75, now-5, now-4]
            service[w-1, :, 1, :2] = [now+1, now+5]
            public[:, 0, 4*w:4*w+2] = [now-75, now-5]
    public[11, 0, 12:14] = [600, 610]  # Third-epoch mirror is not the producer's receipt.
    full, _, checks, spans = clock_inputs(buf, clocks, events)
    li = dict(clock_mhz=1., per_query_cycle_stamps=full[64*20:].reshape(20, 4, 16)[:, :, :4].tolist())
    with pytest.raises(ValueError, match="epoch=3 row=11 lane=post_owner"):
        summarize(events, li, 656, score_spans=dict(post_owner=public[:, 0, 4:16].reshape(20, 3, 4)[:, :, :2]))
    density = summarize(events, li, 656, sibling_checks=checks, score_spans=spans)
    assert density["epochs"][-1]["producer_even_mean_score_overlap_previous_service_us"] == 3
    assert li["per_query_cycle_stamps"][11][0] == [10, 20, 150, 551]
    events[2][11][1] = 503  # The new duty group arrives before the preceding commit.
    li["spans"] = dict(LI2_active_us=10, LI3_active_us=401, overlap_us=0)
    record = dict(bs20_arm="team", bs20_measured=[dict(phase=0)], separate_window_event_u64=events,
                  separate_LI_diagnostic=li, separate_sibling_predecessor_cycles=checks,
                  bs20_producer_score_span_cycles=spans)
    critical = li_diagnostic(record)
    split = score_exposure(record, critical)[-1]
    assert critical["row"] == 11 and split["producer_even_score_in_cold_gap"] == 0
    assert split["duty_odd_exposed_predecessor"] == 2 and split["producer_odd_score_call"] == 70
    service[2, 11, 1, 1] = 0
    with pytest.raises(ValueError, match="duty R11 epoch=3"):
        clock_inputs(buf, clocks, events)
    service[2, 11, 1, 1] = 505
    producer[11, 0, 8] = 610
    with pytest.raises(ValueError, match=r"producer R11 epoch=3 lane=0: begin=425 end=610"):
        clock_inputs(buf, clocks, events)
    producer[11, 0, 8] = 495
    service[-1, 11, 0, 2] = 0
    with pytest.raises(ValueError, match="LI3 boundary R11"):
        clock_inputs(buf, clocks, events)


def test_completed_events_identify_executing_groups_even_with_no_posts():
    table = duties("global", 7)
    groups = [list(range(20)), *row_groups(table)]
    e = np.zeros((4, 20, 16), dtype=np.uint64)
    for w in range(4):
        e[w, :, 2] = np.array(groups[w], dtype=np.uint64) + (w << 32)
    e[:, :, 3] = 1
    assert check_owners(e, table) == groups
    e[1, 0, 2] = e[1, 1, 2]
    with pytest.raises(ValueError, match="scheduled"):
        check_owners(e, table)


def test_timed_slot_ledger_matches_actual_ordered_sources_and_rejects_reordering():
    inp = SimpleNamespace(geometry={"token_bytes": 656}, logical_address_valid=np.ones((1, 256)),
                          captured_layout=np.arange(256)[None, ::-1])
    pages = SimpleNamespace(page_indices=np.array([[7, 9]]))
    slots, layout = np.array([[3, 0, 2, 1]]), np.array([[129, 128, 37, 5]])
    counts = [4], [[0, 2, 0, 0]], [[1, 0, 1, 0]]
    journal = {f"r0_{k}{i}": np.empty((0, 5), dtype="<i4") for k in ("w", "q") for i in range(4)}
    journal["r0_w1"] = np.array([[250, 5, 7, 5*656, 3], [126, 129, 9, 656, 0]])
    journal["r0_q0"] = np.array([[127, 128, 9, 0, 1]])
    journal["r0_q2"] = np.array([[218, 37, 7, 37*656, 2]])
    trace = journal, np.array([[3, 0, 2, 0]])
    expected = work_hashes(slots, layout, *counts, inp, pages, trace=trace)
    captured = {}
    natural = work_hashes(slots, layout, *counts, inp, pages, reservations=(trace[1], captured))
    from four_rank_controlled import list_digest
    assert natural == dict(expected, tail_by_q=list_digest(journal, "q"), ambiguous_rows=[])
    assert sorted(captured) == sorted(journal)
    assert all(np.array_equal(captured[key], journal[key]) for key in journal)
    with pytest.raises(ValueError, match="overlap or leave a gap"):
        work_hashes(slots, layout, *counts, inp, pages, reservations=(np.array([[2,0,2,0]]), {}))
    actual = work_hashes(slots[:, [1, 0, 2, 3]], layout, *counts, inp, pages)
    assert actual["windows"] != expected["windows"] and actual["tail"] == expected["tail"]
    with pytest.raises(ValueError, match="pre-retirement"):
        work_hashes(slots[:, [1, 0, 2, 3]], layout, *counts, inp, pages, trace=trace)
    with pytest.raises(ValueError, match="repeated"):
        work_hashes(np.array([[3, 0, 0, 1]]), layout, *counts, inp, pages)


def test_comparison_does_not_infer_fixed_work_from_equal_counts_or_one_good_trace():
    counts = dict(row_window_prefetch=[[0, 2, 0, 0]], row_query_final=[[1, 0, 1, 0]])
    rec = dict(bs20_measured=[dict(work={"windows": "w", "tail": "t"}) for _ in range(10)],
               traffic=[counts]*10, graph_mean_us=8., mean_us={"LI23": 3.}, bs20_window_sha256="w",
               bs20_tail_sha256="t", bs20_window_us_by_group=[2.]*32,
               bs20_clocks=[dict(window=2, score_begin_minus_prior_commit_us=[-2., 1.],
                                 score_ready_to_useful_post_us=None)])
    base = dict(rec, graph_mean_us=10.)
    assert compare(base, rec)["fixed_work_graph_saved_us"] == 2.
    new = dict(rec, bs20_measured=[*rec["bs20_measured"][:-1], dict(work={"windows": "w", "tail": "x"})])
    assert compare(base, new)["paired_measured_work_calls"] == 9
    assert compare(base, new)["fixed_work_graph_saved_us"] is None
    assert compare(base, dict(rec, bs20_window_sha256="different"))["fixed_work_graph_saved_us"] is None


def test_global_vs_team_uses_its_own_work_pair(monkeypatch, tmp_path):
    import bs20_cold_roster as exp
    roots = {k: tmp_path/k for k in exp.ARMS}
    for path in roots.values():
        path.mkdir()
        for key in ("host", "machine_id", "physical_npu", "native", "kvaf", "kvaf_tree"):
            (path/(key+".txt")).write_text("identical")
    def read(root, g, arm, phase, guarded):
        fixed = arm == "fixed"
        image = "baseline" if fixed else "rotated"
        rec = dict(identity={"group": g}, cold_build_fingerprint=image,
                   bs20_measured=[{"work": image}]*10, traffic=[dict(row_window_prefetch=[], row_query_final=[])]*10,
                   bs20_window_sha256=image, bs20_tail_sha256="tail", bs20_window_us_by_group=(
                       [3.]*20 + [1.]*12 if arm == "team" else [2.]*32),
                   bs20_clocks=[dict(window=3, score_ready_to_useful_post_us=None,
                                     score_begin_minus_prior_commit_us=[-1., 2.])],
                   graph_mean_us={"fixed": 9., "team": 8., "global": 7.}[arm], mean_us={"LI23": 3.})
        return rec, ("0", "ub")
    monkeypatch.setattr(exp, "load_arm", read)
    rows = exp.report(roots, 0, False)
    for row in (r for r in rows if r["arm"] == "global"):
        assert row["fixed_work_graph_saved_us"] is None
        assert row["vs_team"] == dict(paired_measured_work_calls=10, diagnostic_ordered_match=True,
                                      fixed_work_graph_saved_us=1., peak_group_saved_us=1.,
                                      primary_helper_gap_reduction_us=2.)


def test_score_helper_mode_keeps_post_owners_and_saves_natural_results_before_guard(monkeypatch, tmp_path):
    import sys
    import bs20_cold_roster as exp
    from bs20_roster import SCORE_GROUPS
    assert all(duties("rolling", i) == duties("fixed", i) for i in range(32))
    monkeypatch.setenv("PEER_G2_WORK", str(tmp_path))
    monkeypatch.setenv("PEER_PHYSICAL_NPU", "0")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(exp, "admit", lambda *_: "0")
    calls = []
    def run(env, arm, base, *, guarded):
        assert tuple(map(int, env["FIXED_Q4_GROUPS"].split())) == SCORE_GROUPS
        assert env["BS20_SCORE_HELPERS"] == "1" and env["PEER_PHYSICAL_NPU"] == "0"
        calls.append((arm, base, guarded))
        if guarded:
            saved, = tmp_path.glob("peer-baseline/bs20-score-helpers.*/comparison.json")
            obj = json.loads(saved.read_text())
            assert "natural" in obj and "guarded" not in obj
            raise SystemExit("frozen ordered GET mismatch")
        return tmp_path / arm
    monkeypatch.setattr(exp, "run_arm", run)
    monkeypatch.setattr(exp, "report", lambda roots, *_: [
        {"group": g, "arm": "rolling", "observed_fixed_minus_rolling_mean_us": {"LI": 5.}} for g in SCORE_GROUPS])
    monkeypatch.setattr(sys, "argv", ["roster", "--cards", "0", "--score-helpers", "--guarded"])
    with pytest.raises(SystemExit, match="ordered GET mismatch"):
        exp.main()
    assert calls == [("fixed", None, False), ("rolling", tmp_path / "fixed", False), ("fixed", tmp_path / "fixed", True)]


def test_score_helper_preflight_accepts_all_five_fixed_length_traces_only(monkeypatch):
    from bs20_roster import SCORE_GROUPS
    from bs20_roster_replay import preflight
    args = SimpleNamespace(group=10, batch=20, window_density=True, captured_score_oracle=True,
                           large_window_policy="four-ranks")
    inputs = SimpleNamespace(query_ends=np.full((20, 4), 128_000), geometry={"resident": 16_384})
    monkeypatch.delenv("BS20_ROSTER_FIXED_ROOT", raising=False)
    for arm in ("fixed", "rolling"):
        monkeypatch.setenv("BS20_ROSTER_ARM", arm)
        monkeypatch.setenv("BS20_SCORE_HELPERS", "1")
        for group in SCORE_GROUPS:
            args.group = group
            monkeypatch.setenv("BS20_ROSTER_GROUP", str(group))
            preflight(args, {}, inputs, None)
    monkeypatch.setenv("BS20_ROSTER_ARM", "team")
    with pytest.raises(ValueError, match="Expected arms"):
        preflight(args, {}, inputs, None)
    monkeypatch.setenv("BS20_ROSTER_ARM", "rolling")
    inputs.query_ends.fill(16_384)
    with pytest.raises(ValueError, match="24 cold tiles"):
        preflight(args, {}, inputs, None)


def test_score_helper_reports_separate_window_and_per_query_tail_counts():
    from bs20_cold_roster import scorer_work_counts
    traffic = [dict(row_window_prefetch=[1], row_query_final=[0])] * 10
    def record(q, w="w"):
        return dict(work=dict(windows=w, tail="same-row", tail_by_q=q), ordered={"actual_final_sha256": "frozen"})
    fixed = dict(traffic=traffic, bs20_measured=[record("q") for _ in range(10)])
    rolling = dict(traffic=traffic, bs20_measured=[record("q") for _ in range(8)] + [record(None), record("q", "x")])
    assert scorer_work_counts(fixed, rolling, False) == dict(windows=9, tail=9, both=8, ambiguous_tail=1)
    assert scorer_work_counts(fixed, rolling, True) == dict(windows=9, tail=10, both=9, ambiguous_tail=0)


def test_score_helper_guard_reports_li_when_the_tail_differs(monkeypatch, tmp_path):
    import bs20_cold_roster as exp

    monkeypatch.setattr(exp, "same_card", lambda *_: True)
    monkeypatch.setattr(exp, "field", lambda *_: "same")

    def read(root, group, arm, phase, guarded, *, prefetch_only):
        assert guarded and prefetch_only
        fixed = arm == "fixed"
        timing = dict(LI=290. if fixed else 284., LI1=37., LI23=253. if fixed else 247., tail=73. if fixed else 90.)
        call = dict(work=dict(windows="fixed-prefetch", tail=arm),
                    ordered=dict(actual_final_sha256=arm, ordered_tail_source_match=True,
                                 ordered_tail_destination_match=fixed))
        clocks = [dict(window=w, score_begin_minus_prior_commit_us=[-2., 1.],
                       score_ready_to_useful_post_us=23., primary_prefix_score_us=[45., 46.],
                       after_primary_prefix_to_ready_us=[.25, .28]) for w in range(1, 4)]
        return dict(identity={"group": group}, cold_build_fingerprint=arm,
                    measured_cold_symbol="v9_li_large_four_ranks" if fixed else exp.ROLLING_SYMBOL,
                    diagnostic_cold_symbol="v9_li_large_four_ranks_trace" if fixed else exp.ROLLING_SYMBOL + "_trace",
                    traffic=[dict(row_window_prefetch=[], row_query_final=[])]*10,
                    bs20_measured=[call]*10, bs20_window_sha256="fixed-prefetch", bs20_tail_sha256=arm,
                    bs20_clocks=clocks, bs20_window_us_by_group=[2.]*32,
                    graph_mean_us=380. if fixed else 401., mean_us=timing, p50_us=timing), ("0", "ub")

    monkeypatch.setattr(exp, "load_arm", read)
    roots = {arm: tmp_path / arm for arm in exp.SCORE_ARMS}
    rows = exp.report(roots, 0, True)
    assert len(rows) == 10
    for row in (r for r in rows if r["arm"] == "rolling"):
        assert row["fixed_prefetch_saved_mean_us"] == dict(LI=6., LI1=0., LI23=6.)
        assert row["ordered_work_matches"] == dict(windows=10, tail=0, both=0, ambiguous_tail=0)
        assert row["tail_matches_natural_reference"] == dict(source=10, destination=0)
        assert row["fixed_work_graph_saved_us"] is None


def test_score_helper_resume_runs_only_guarded_arms(monkeypatch, tmp_path):
    import sys
    import bs20_cold_roster as exp
    from support import bs20_guard_resume

    archive = tmp_path / "archived.json"
    archive.write_text('{"natural": ["proven archive"]}')
    data = json.loads(archive.read_text())
    monkeypatch.setenv("PEER_G2_WORK", str(tmp_path))
    monkeypatch.setattr(exp, "admit", lambda *_: "0")
    monkeypatch.setattr(bs20_guard_resume, "recover_natural", lambda *_, **__: (data, tmp_path / "old_fixed"))
    monkeypatch.setattr(exp, "field", lambda *_: bs20_guard_resume.ORIGINAL_SCORER)
    calls = []

    def run(env, arm, base, *, guarded):
        assert env["BS20_RESUMED_NATIVE"] == bs20_guard_resume.ORIGINAL_SCORER
        calls.append((arm, base, guarded))
        return tmp_path / arm

    monkeypatch.setattr(exp, "run_arm", run)
    monkeypatch.setattr(exp, "report", lambda *_: [
        dict(arm="rolling", fixed_prefetch_saved_mean_us={"LI": 6.}) for _ in exp.SCORE_GROUPS])
    monkeypatch.setattr(sys, "argv", ["roster", "--score-helpers", "--guarded", "--resume-guard", str(archive)])
    exp.main()
    assert calls == [(arm, tmp_path / "old_fixed", True) for arm in exp.SCORE_ARMS]
    result, = tmp_path.glob("peer-baseline/bs20-score-helpers.*/comparison.json")
    saved = json.loads(result.read_text())
    assert saved["natural"] == ["proven archive"]
    assert saved["guarded_five_group_equal_weight_fixed_prefetch_saved_mean_us"] == {"LI": 6.}
    assert json.loads(archive.read_text()) == {"natural": ["proven archive"]}
