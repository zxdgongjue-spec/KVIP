# SPDX-License-Identifier: Apache-2.0
"""Archive-free natural comparison on B20 NPU0; reject stale card receipts."""
from types import SimpleNamespace

import pytest

import bs20_live_combined as live
import bs20_combined_pair as pair


def environment():
    return dict(BS20_TAIL_SITE="B20", PEER_PHYSICAL_NPU="0", ASCEND_RT_VISIBLE_DEVICES="0",
                BS20_SCORE_HELPERS="1", BS20_ROSTER_ARM="rolling", BS20_SCORE_DONOR_PHASE="2",
                BS20_ROSTER_PHASE="0", BS20_ROSTER_GROUP="4", BS20_TAIL_COMBINED="1",
                BS20_TAIL_CONTROLLER_REV="controller")


def test_reject_wrong_device_runtime_or_frozen_work_before_replay(tmp_path, monkeypatch):
    args = SimpleNamespace(timed=tmp_path / "native", output=tmp_path, group=4)
    native = live.B20_NATIVE

    def revision(root, *cmd):
        if cmd[0] == "status":
            return ""
        return native if root == args.timed else "controller"

    monkeypatch.setattr(live, "git", revision)
    (tmp_path / "hbm.txt").write_text("HBM_CHECK physical_NPU=0 free_GiB=42.12 total_GiB=91.75 required_GiB=32 batch=20\n")
    env = environment()
    live.check_target(args, env)
    for changes in ({"PEER_PHYSICAL_NPU": "7"}, {"ASCEND_RT_VISIBLE_DEVICES": "7"},
                    {"BS20_TAIL_SITE": "B24"}, {"BS20_ROSTER_FIXED_ROOT": "/old"},
                    {"BS20_SCORE_DONOR_PHASE": "0"}):
        with pytest.raises(ValueError):
            live.check_target(args, {**env, **changes})
    native = "another build"
    with pytest.raises(ValueError, match="clean B20"):
        live.check_target(args, env)
    native = live.B20_NATIVE
    (tmp_path / "hbm.txt").write_text("HBM_CHECK physical_NPU=7 free_GiB=76.00 batch=20\n")
    with pytest.raises(ValueError, match="admission receipt"):
        live.check_target(args, env)


def test_live_natural_pair_keeps_independent_hashes_per_call_and_arm(tmp_path):
    states = [object() for _ in range(10)]
    timing = {"graph": 100, "LI": 50, "tail": 30}
    receipts = {}
    def measure(ex, torch, current, seq, cfg, dest, args, oracle, control, scope, proof, *, stage_arm, flow):
        assert current is states and control is None and scope == "natural"
        label = "on" if flow else "off"
        receipts[label] = [dict(phase=i, work=dict(windows="w" + str(i), tail=label + str(i))) for i in range(10)]
        proof.update(scope=scope, symbol="symbol", li_build_fingerprint="li", tail_build_fingerprint="tail",
                     graph_protocol={"calls_per_graph": 10}, mean_us=timing, p50_us=timing, scheduling=[],
                     traffic={}, gate_receipt={}, flow_work=[(flow, i) for i in range(10)],
                     natural_work_receipts=receipts[label])
        return {"correctness":"PASS"}

    proof = {}
    pair.measure(measure, None, None, states, None, None, tmp_path, SimpleNamespace(group=4),
                 None, None, "natural", proof, "B20")
    assert proof["flow_same_work_calls"] == 0
    assert proof["natural_work_by_arm"] == receipts
    assert "natural_work_receipts" not in proof
    assert "control_mean_us" not in proof


def test_live_official_measurement_uses_actual_li_image_and_has_no_archive(tmp_path, monkeypatch):
    import bs20_roster
    import bs20_stage_candidate
    import bs20_tail_recovery as recovery
    import fixed_q4_packed_worker

    states = [SimpleNamespace(large_window_launch=SimpleNamespace(source_fingerprint="loaded-LI")) for _ in range(10)]
    checks = []
    traffic = [{"prefetch": k, "final": k, "row_query_final": []} for k in range(10)]
    frozen = SimpleNamespace(reset=lambda state: None, roster_checks=[{"phase": i} for i in range(10)],
                             traffic=traffic, exact=713)
    monkeypatch.setattr(fixed_q4_packed_worker, "FrozenPackedRound", lambda *a, **kw: frozen)
    monkeypatch.setattr(bs20_stage_candidate, "attach", lambda *a, **kw: ("fine-stage-entry", "loaded-tail"))
    monkeypatch.setattr(bs20_stage_candidate, "read_schedule", lambda *a: {"done": 80})
    monkeypatch.setattr(pair, "arm_receipts", lambda *a: ({"complete": True}, list(range(10))))
    monkeypatch.setattr(recovery, "check_natural_index", lambda state, inputs: checks.append(id(state)))
    actual = {"calls_per_graph": 10, "captured_graphs": 1, "official_graph_submissions": 1}

    def profile(*a, **kw):
        assert kw["batch"] == 20 and kw["expected_li23"] == bs20_roster.ROLLING_SYMBOL
        assert kw["expected_tail"] == "fine-stage-entry"
        return {"packed": {"graph_protocol": actual, "mean_us": {"graph": 1}}}

    def run(*a, profile, fused, frozen):
        assert a[1] is states and fused
        profile()
        return {"correctness": "PASS", "failures": []}

    monkeypatch.setattr(recovery, "profile_fixed_graph_batch", profile)
    proof = {}
    measured = recovery.measure_candidate(SimpleNamespace(measure_replay_batch=run), None, states,
        SimpleNamespace(rounds=[1], inputs=object()), SimpleNamespace(warmup=4, mode="bench"), tmp_path,
        SimpleNamespace(timed=tmp_path, output=tmp_path, group=4), object(), None, "natural", proof,
        stage_arm="fine_order", flow=False)
    assert measured["correctness"] == "PASS" and len(checks) == len(set(checks)) == 10
    assert proof["li_build_fingerprint"] == "loaded-LI" and proof["graph_protocol"] == actual
    assert proof["traffic"] == {"prefetch": 4.5, "final": 4.5}
    assert proof["natural_work_receipts"] == frozen.roster_checks
    assert set(proof).isdisjoint({"archived_traffic", "saved_us", "control_mean_us", "control_P50_us"})


def test_live_describe_reports_paired_timing_without_old_archive(capsys):
    from bs20_tail_recovery import describe

    times = dict(graph=200., LI=140., tail=50.)
    describe(dict(group=4, scope="natural", combined_pair=True, flow_off=dict(mean_us=times),
                  flow_on=dict(mean_us=times), flow_saved_us=dict.fromkeys(times, 0.),
                  flow_diagnostics={"on":{"totals":{}}}, flow_same_work_calls=10, control_root=None))
    assert "same_work_calls=10/10" in capsys.readouterr().out
