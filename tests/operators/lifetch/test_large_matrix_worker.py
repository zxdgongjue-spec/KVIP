# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

import large_batch_pair
import large_matrix_worker as worker
from fixed_q4_packed_timing import packed_account
from large_two_cold import MATRIX_SYMBOL
from test_fixed_q4_packed_timing import fixture


@pytest.mark.parametrize("batch", [20, 24, 28, 32])
def test_profile_requires_current_shape_li_and_tail(batch):
    tail = f"v9_parallel_terminal_large_bs{batch}_fine_order"
    opts = dict(batch=batch, fused=True, expected_li23=MATRIX_SYMBOL, expected_tail=tail)
    events = fixture(["v9_li_large_hot", MATRIX_SYMBOL, tail])
    assert packed_account(events, "scope", 1000, **opts)["graph_mean_us"] == 100
    wrong_bs = 20 if batch != 20 else 32
    with pytest.raises(ValueError):
        packed_account(events, "scope", 1000, **dict(opts, batch=wrong_bs))
    with pytest.raises(ValueError):
        packed_account(fixture(["v9_li_large_hot", MATRIX_SYMBOL, "v9_parallel_terminal_large"]), "scope", 1000, **opts)


@pytest.mark.parametrize("card", [str(i) for i in range(8)])
def test_live_worker_fixes_donors_and_graph_protocol(monkeypatch, card):
    from pathlib import Path

    checkout = Path(worker.__file__).resolve().parents[4]
    args = NS(timed=checkout, group=2, batch=28)
    monkeypatch.setenv("PEER_PHYSICAL_NPU", card)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", card)
    monkeypatch.setenv("BS20_SCORE_DONOR_PHASE", "2")
    with pytest.raises(ValueError, match="original donor rows"):
        worker.run(args)
    monkeypatch.delenv("BS20_SCORE_DONOR_PHASE")
    monkeypatch.setenv("KVIP_LARGE_MATRIX_LI", "0")
    recorded = []
    monkeypatch.setattr(large_batch_pair, "run", recorded.append)
    worker.run(args)
    assert recorded == [args]
    assert (args.round, args.cohort, args.arm, args.large_window_policy) == (1, 0, "fused", "four-ranks")
    assert args.packed_ten and args.captured_score_oracle and not args.window_density


@pytest.mark.parametrize("batch", [20, 24, 28, 32])
def test_measured_worker_checks_complete_graph_and_all_retirements(tmp_path, monkeypatch, batch):
    li = tmp_path / "li.so"
    tail = tmp_path / "tail.so"
    li.write_bytes(b"li-binary")
    tail.write_bytes(b"tail-binary")
    launch = NS(matrix_li=True, matrix_library=str(li), trace_only=False, window_policy="four-ranks", source_fingerprint="li")
    states = [NS(batch=batch, large_window_launch=launch, _bs20_stage_guard=None,
                 _bs20_stage_libraries=[NS(_name=str(tail))]) for _ in range(10)]
    sequence = NS(rounds=[object()], inputs=object())
    checked = []
    def bind(states, repo, arm):
        assert arm == "fine_order"
        return f"v9_parallel_terminal_large_bs{batch}_fine_order", "tail-key"
    def checked_profile(*args, **kwargs):
        assert kwargs["expected_li23"] == MATRIX_SYMBOL
        assert kwargs["expected_tail"] == f"v9_parallel_terminal_large_bs{batch}_fine_order"
        return dict(packed={"graph_mean_us":300.})
    monkeypatch.setattr(worker, "attach", bind)
    monkeypatch.setattr(worker, "FrozenPackedRound", lambda *args: NS(exact=0, traffic=[{}]*10))
    monkeypatch.setattr(worker, "profile_fixed_graph_batch", checked_profile)
    monkeypatch.setattr(worker, "check_natural_index", lambda state, inputs: checked.append(id(state)))
    monkeypatch.setattr(worker, "read_schedule", lambda s, arm: dict(retired_queries=4*batch, staged_pairs=batch-16))
    def replay(*args, **kwargs):
        kwargs["profile"]()
        return dict(correctness="PASS", failures=[])
    proofs = {}
    worker.measure_matrix(NS(measure_replay_batch=replay), proofs, object(), object(), states, sequence,
                          NS(mode="bench", warmup=4), tmp_path, fused=True, timed=tmp_path)
    assert len(set(checked)) == 10
    assert proofs["private_CQ_checked_queries"] == 40*batch and proofs["ordered_Index_checked_rows"] == 10*batch
    assert proofs["donor_phase"] == 0 and proofs["window_ranks"] == [1024, 1568, 1792, 2048]
    assert not proofs["flow_gate"]
    assert (proofs["li_binary_sha256"], proofs["tail_binary_sha256"]) == (worker.sha256(li), worker.sha256(tail))
    monkeypatch.setattr(worker, "read_schedule", lambda s, arm: dict(retired_queries=4*batch-1, staged_pairs=batch-16))
    with pytest.raises(ValueError, match="unfinished"):
        worker.measure_matrix(NS(measure_replay_batch=replay), {}, object(), object(), states, sequence,
                              NS(mode="bench", warmup=4), tmp_path, fused=True, timed=tmp_path)


def test_measurement_block_is_cell_specific(tmp_path):
    cell = tmp_path / "g10/bs24/block2/fused"
    assert worker.measurement_block(cell, 10, 24) == 2
    with pytest.raises(ValueError, match="directory layout"):
        worker.measurement_block(cell, 10, 28)


@pytest.mark.parametrize(("by_row", "progress", "cap", "pipe"), [(False, False, 0, False), (True, False, 0, False), (True, True, 0, False), (True, False, 128, False), (True, False, 0, True)])
def test_dedicated_natural_times_original_li_before_enabling_any_guard(tmp_path, monkeypatch, by_row, progress, cap, pipe):
    import dedicated_post_worker as dedicated

    mode = "dedicated-post-row-cq" if by_row else "dedicated-post-natural"
    mode = "dedicated-post-progress" if progress else mode
    if pipe:
        mode = "dedicated-post-pipeline"
    monkeypatch.setenv("PEER_MATRIX_STUDY", "dedicated-post-credit" if cap else mode)
    monkeypatch.setenv("PEER_DEDICATED_POST", "8")
    image = tmp_path / "unmodified.so"
    image.write_bytes(b"natural production library")
    launch = NS(matrix_li=True, matrix_library=str(image), matrix_scorer="current", trace_only=False,
                window_policy="four-ranks", source_fingerprint="native")
    states = [NS(batch=32, large_window_launch=launch, large_window_build_args=(None, image),
                 _bs20_stage_libraries=[NS(_name=image)]) for _ in range(10)]
    sequence = NS(rounds=[object()], inputs=object())
    stages = []
    def attach(states, _, arm, *, post_cores, row_owned_prefetch=False, private_progress=False, private_token_cap=0, private_pipeline=False):
        assert private_pipeline == pipe
        assert private_token_cap == cap
        assert private_progress == progress
        assert row_owned_prefetch == by_row
        assert post_cores == 8 and arm == "fine_order" and all(s.large_window_launch is launch for s in states)
        return "v9_parallel_terminal_large_bs32_fine_order", "tail"
    def timed(*_, **kwargs):
        assert kwargs["unprofiled_graph_us"] == []
        kwargs["unprofiled_graph_us"].extend([1000]*3)
        stages.append("time")
        return dict(correctness="PASS", failures=[])
    def diagnostics(ex, proofs, torch, states, frozen, sequence, config, directory, repo, cores):
        assert proofs["private_pipeline"] == pipe
        assert proofs["private_token_cap"] == cap
        assert proofs["private_progress"] == progress
        assert proofs["row_owned_prefetch"] == by_row
        assert not proofs["guarded_li"] and cores == 8
        assert proofs["li_binary_sha256"] == proofs["li_hot_binary_sha256"] == worker.sha256(image)
        assert proofs["unprofiled_graph_us"] == [1000]*3
        stages.append("audit")
    monkeypatch.setattr(worker, "attach", attach)
    monkeypatch.setattr(dedicated, "OrderedRound", lambda *_: NS(exact=0,traffic=[{}]*10))
    monkeypatch.setattr(dedicated, "collect_natural", diagnostics)
    monkeypatch.setattr(worker, "check_natural_index", lambda *_: None)
    monkeypatch.setattr(worker, "read_schedule", lambda *_: dict(staged_pairs=16,retired_queries=128))
    worker.measure_matrix(NS(measure_replay_batch=timed), {}, None, None, states, sequence,
                          NS(mode="bench",warmup=4), tmp_path, fused=True, timed=tmp_path)
    assert stages == ["time", "audit"]
    launch.frozen_guard_sha256 = "different"
    with pytest.raises(ValueError, match="ordinary four-window"):
        worker.measure_matrix(None, {}, None, None, states, sequence, NS(mode="bench", warmup=4),
                              tmp_path, fused=True, timed=tmp_path)


def test_natural_w2_uses_once_calibrated_native_image_for_all_five_groups(tmp_path, monkeypatch):
    import large_two_cold as cold

    calibrated = []
    def calibrate(mhz):
        calibrated.append(mhz)
        return mhz
    built = []
    def build(args, ticks):
        built.append((args, ticks))
        return NS(natural_w2_step_ticks=ticks)
    monkeypatch.setattr(cold, "build_natural_w2", build, raising=False)
    monkeypatch.setattr(cold, "attach", lambda state, launch: setattr(state, "large_window_launch", launch))
    for group in (7, 2, 10, 4, 17):
        for block, order in enumerate((("off", "w2"), ("w2", "off")), 1):
            for arm in order:
                measured_mhz = 999 + 0.03 * group + (block - 1) * 0.61
                states = [
                    NS(batch=32, large_window_launch=NS(), large_window_build_args="production",
                       forward=NS(calibrate_counter_mhz=lambda: calibrate(measured_mhz))) for _ in range(10)
                ]
                directory = tmp_path / arm / f"g{group}/bs32/block{block}/fused/path"
                evidence = worker.bind_natural_w2(states, directory, arm)
                assert evidence == dict(natural_phase_counter_mhz=999.21, natural_phase_arm=arm,
                                        natural_phase_step_ticks=1998 if arm == "w2" else 0)
                if arm == "w2":
                    assert all(s.large_window_launch is states[0].large_window_launch for s in states)
    assert calibrated == [999.21]
    assert built == [("production", 1998)] * 10
    assert (tmp_path / "w2_step_ticks.json").is_file()


def test_natural_w2_rejects_wrong_cell_and_unapplied_treatment(tmp_path, monkeypatch):
    import large_two_cold as cold

    states = [NS(batch=32, large_window_launch=NS(), large_window_build_args="production",
                 forward=NS(calibrate_counter_mhz=lambda: 1000.0))]
    cell = tmp_path / "w2/g7/bs32/block1/fused/path"
    with pytest.raises(ValueError, match="performance cell"):
        worker.bind_natural_w2(states, cell, "off")
    monkeypatch.setattr(cold, "build_natural_w2", lambda *_: NS(natural_w2_step_ticks=0), raising=False)
    with pytest.raises(ValueError, match="Cold image"):
        worker.bind_natural_w2(states, cell, "w2")
