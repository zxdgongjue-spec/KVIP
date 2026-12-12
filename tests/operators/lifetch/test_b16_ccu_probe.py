# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pytest

from b16_ccu_probe import ARMS, CALLS, OPTIMIZE_ARMS, Probe, ReplayRound, compare, compare_optimization, expand_bs20


def test_donor_phase_two_preserves_page_sharing_within_each_bank():
    source = {field.name: np.arange(16) for field in fields(ReplayRound)}
    source.update(source_round=1, scheduler_round=51, geometry={"batch": 16}, source_paths=(),
                  identities=tuple((row,) for row in range(16)), page_keys=(((0, 3), None),) * 16)
    expanded, donors = expand_bs20(ReplayRound(**source), 2)
    assert donors == [*range(16), 2, 6, 10, 14]
    assert expanded.query.tolist() == donors
    assert len(set(expanded.identities)) == 20
    assert expanded.page_keys[:16] == (((0, 0, 3), None),) * 16
    assert expanded.page_keys[16:] == (((1, 0, 3), None),) * 4


@pytest.mark.parametrize("arm", ["ccu-fixed", "ccu"])
def test_ccu_get_resources_use_sdk_transport_defaults(arm, tmp_path):
    probe = Probe(arm)
    capacity = 20 * 4 * 2048
    kernel = tmp_path / "kvaf_execute_batch_get_kernels.o"

    def execution_resources(*, request_capacity, kernel_path):
        return request_capacity, kernel_path

    kvaf = SimpleNamespace(ExecutionResources=execution_resources)
    assert probe.ccu_get_resources(kvaf, kernel, capacity) == (capacity, str(kernel))


def test_export_publication_nonempty_and_retained_zero():
    record = np.array([[0, 2, 1], [2, 0, 1], [2, 3, 1]])
    Probe.check_row_publication(record, [2, 0, 3])
    Probe.check_row_publication(np.array([[0, 0, 1]] * 3), [0, 0, 0])
    for column in range(3):
        wrong = record.copy()
        wrong[1, column] += 1
        with pytest.raises(AssertionError, match="Post descriptor"):
            Probe.check_row_publication(wrong, [2, 0, 3])


def test_fetch_wqe_and_completion_receipts():
    initial = [(0x4B564151, 1, 100, 20, 4, 0, 0)] * 4
    current = [(0x4B564151, 1, 110, 22, 5, 0, 0)] * 4
    Probe.check_fetch_queues(initial, current, 40)
    Probe.check_fetch_queues(current, current, 0)
    with pytest.raises(AssertionError, match="posted"):
        Probe.check_fetch_queues(initial, current, 39)
    for column, value in [(0, 0), (1, 0), (3, 20), (4, 4), (5, 1), (6, 1)]:
        wrong = [list(row) for row in current]
        wrong[-1][column] = value
        with pytest.raises(AssertionError, match="Jetty"):
            Probe.check_fetch_queues(initial, wrong, 40)


def test_selected_mapping_and_payload_on_retained_replay():
    torch = pytest.importorskip("torch")
    picked = torch.tensor([[[2, 1]]], dtype=torch.int32)
    slots = torch.tensor([[[0, 1]]], dtype=torch.int32)
    mapping = torch.tensor([[-1, 1, 0]], dtype=torch.int32)
    inverse = torch.tensor([[2, 1]], dtype=torch.int32)
    payload = torch.tensor([[[1, 4], [7, 8], [11, 12]]], dtype=torch.uint8)
    output = payload[0][[2, 1]].clone()
    probe = Probe("ccu")

    def replay(step, reads):
        probe.check_replay(step, picked, slots, mapping, inverse, output, [reads], payload,
                           lambda row, indices: indices, torch, 2)

    replay(0, 1)
    output.bitwise_not_()
    output[0].copy_(payload[0, 2])  # An incorrectly replayed old GET.
    output.bitwise_not_()
    with pytest.raises(AssertionError, match="Fetched KV"):
        replay(None, 0)
    output.copy_(payload[0][[2, 1]])
    replay(None, 0)
    assert probe.retained
    with pytest.raises(AssertionError, match="issued GETs"):
        replay(None, 1)
    output[1, 1] = 0
    with pytest.raises(AssertionError, match="Fetched KV"):
        replay(1, 1)
    output.copy_(payload[0][[2, 1]])
    inverse[0, 1] = 0
    with pytest.raises(AssertionError, match="Forward/inverse"):
        replay(1, 1)


def comparison_records(*, logical=False):
    records = [dict(arm=arm, identity={"batch": 2, "data": "donor"}, correctness="PASS", retained_gets=0,
                    checked=[{"counts": [2, 3], "result_sha256": "a" * 64} for _ in range(CALLS)],
                    reads=5, payload_bytes=5 * 656, timing={"samples_us": [t] * CALLS})
               for arm, t in zip(ARMS, [90., 70., 50.])]
    if logical:
        fields = ("selected_sha256", "logical_kv_sha256", "topk_order_sha256", "physical_slots_sha256")
        for record in records:
            record["query_evidence"] = [[[dict.fromkeys(fields, "b" * 64) for _ in range(4)]
                                          for _ in range(2)] for _ in range(CALLS)]
            record["cache_evidence"] = [["c" * 64] * 2 for _ in range(CALLS)]
    return records


def test_compare_requires_matched_workload_and_complete_samples():
    records = comparison_records()
    result = compare(records)
    assert result["logical_output_match"] == "MATCH"
    assert result["saved_mean_us"] == {"ccu-fixed": 20., "ccu": 40.}
    assert result["ccu_fixed_minus_ccu_us"] == 20.
    for key, value in [("identity", {}), ("checked", []), ("retained_gets", 5),
                       ("reads", 4), ("timing", {"samples_us": [1.]})]:
        mismatch = deepcopy(records)
        mismatch[1][key] = value
        with pytest.raises(ValueError, match="ccu-fixed"):
            compare(mismatch)
    records[2]["checked"][-1]["counts"] = [3, 2]
    with pytest.raises(ValueError, match="ccu: GET count differs at replay 10, row 1"):
        compare(records)


def test_legacy_raw_difference_reports_timing_without_asserting_equivalence():
    records = comparison_records()
    records[1]["checked"][-1]["result_sha256"] = "d" * 64
    result = compare(records)
    assert result["correctness"] == "INCONCLUSIVE"
    assert result["per_arm_correctness"] == "PASS"
    assert result["logical_output_match"] == "UNVERIFIED_LEGACY"
    assert result["output_checks"]["ccu-fixed"]["unverified_legacy_replays"] == [10]
    assert result["timing"]["ccu-fixed"]["mean_us"] == 70


def test_compare_accepts_query_reordering_and_live_slot_permutations():
    records = comparison_records(logical=True)
    arm = records[1]
    arm["checked"][-1]["result_sha256"] = "d" * 64
    query = arm["query_evidence"][-1][1][3]
    query["topk_order_sha256"] = "e" * 64
    query["physical_slots_sha256"] = "f" * 64
    result = compare(records)
    assert result["correctness"] == "PASS"
    assert result["output_checks"]["ccu-fixed"] == dict(raw_digest_diff_replays=[10], unverified_legacy_replays=[],
                                                          reordered_queries=1, remapped_queries=1)
    for field in ("selected_sha256", "logical_kv_sha256"):
        old = query[field]
        query[field] = "0" * 64
        with pytest.raises(ValueError, match=f"{field} differs from aiv at replay 10, row 2, Q4"):
            compare(records)
        query[field] = old
    arm["cache_evidence"][-1][1] = "0" * 64
    with pytest.raises(ValueError, match="live cache token/KV digest differs from aiv at replay 10, row 2"):
        compare(records)
    del arm["cache_evidence"]
    with pytest.raises(ValueError, match="ccu-fixed: incomplete logical evidence"):
        compare(records)


def optimization_records():
    baseline = comparison_records(logical=True)[0]
    # One candidate wins on median alone, another wins on mean alone.
    timings = [[90.] * CALLS, [120.] * CALLS, [145.] * CALLS, [70.] * 9 + [300.],
               [30.] * 4 + [100.] * 6, [79.] * CALLS, [81.] * CALLS]
    assert len(timings) == len(OPTIMIZE_ARMS)
    records = []
    for arm, samples in zip(OPTIMIZE_ARMS, timings):
        settings = Probe(arm)
        records.append(dict(deepcopy(baseline), arm=arm, timing={"samples_us": samples},
                            chunk_rows=settings.chunk_rows, producer_aics=settings.producer_aics,
                            prime_waves=settings.prime_waves if settings.uses_ccu else None))
    return records


def test_optimization_target_requires_both_timings_and_correct_logical_values():
    records = optimization_records()
    result = compare_optimization(records)
    assert result["beat_aiv"] == ["ccu-overlap4-prime2", "ccu-overlap4-resolver2"]
    assert result["beat_original_ccu"] == list(OPTIMIZE_ARMS[3:])
    assert result["split_cost_mean_us"] == 25
    assert result["overlap_saved_mean_us"] == 52
    assert result["prime_saved_mean_us"] == 14
    assert result["resolver_room_saved_mean_us"] == 12
    records[-1]["query_evidence"][-1][1][0]["logical_kv_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="logical_kv_sha256 differs"):
        compare_optimization(records)


def test_optimization_rejects_missing_evidence_and_mislabeled_schedule():
    records = optimization_records()
    records[-1]["producer_aics"] = 32
    with pytest.raises(ValueError, match="expected producer_aics=31"):
        compare_optimization(records)
    records[-1]["producer_aics"] = 31
    del records[0]["query_evidence"], records[0]["cache_evidence"]
    with pytest.raises(ValueError, match="per-query and live cache evidence"):
        compare_optimization(records)


def audit_records():
    from b16_ccu_probe import HISTORICAL

    records = optimization_records()
    current_revision = "d" * 40
    shared = dict(harness_revision=current_revision, harness_sha256="8" * 64, sdk_module_sha256="4" * 64,
                  sdk_put_sha256="5" * 64, sdk_kernel_sha256="6" * 64, operands_sha256="7" * 64)
    for record in records:
        record["identity"].update(shared, library_sha256="0" * 64)
        record["operator_source"] = dict(revision=current_revision, tree="e" * 40,
                                         builder_sha256="f" * 64, source_sha256="9" * 64)
        record["audit_key"] = record["arm"]
        record["ccu_ready"] = (None if record["arm"] == "aiv" else
                               dict(mode="loop", resolver="aiv", workers=4, aiv_cores=2, wave_reads=64,
                                    prime_waves=record["prime_waves"], pipeline=1, sq_wqe_blocks=512,
                                    sq_depth=128, cq_depth=256))
    for idx, (arm, (commit, tree)) in enumerate(HISTORICAL.items(), 1):
        record = deepcopy(next(r for r in records if r["audit_key"] == arm))
        record["audit_key"] = "historical-" + arm
        record["operator_source"].update(revision=commit, tree=tree, source_sha256=str(idx) * 64)
        record["identity"]["library_sha256"] = str(idx) * 64
        record["timing"] = {"samples_us": [[75., 78., 110.][idx - 1]] * CALLS}
        records.append(record)
    return records


def test_audit_targets_real_historical_binaries_and_checks_only_operator_difference():
    from b16_ccu_probe import compare_audit

    records = audit_records()
    report = compare_audit(records)
    assert report["beat_both_historical_baselines"] == []
    assert report["before_after"]["aiv"]["mean_us"] == {"before": 75., "after": 90., "saved": -15.}
    prime = next(r for r in records if r["arm"] == "ccu-overlap4-prime2")
    prime["timing"]["samples_us"] = [70.] * CALLS
    assert compare_audit(records)["beat_both_historical_baselines"] == ["ccu-overlap4-prime2"]
    for key, value in [("sdk_module_sha256", "2"*64), ("operands_sha256", "8"*64),
                       ("library_sha256", "1"*64)]:
        broken = deepcopy(records)
        broken[0]["identity"][key] = value
        with pytest.raises(ValueError):
            compare_audit(broken)
    broken = deepcopy(records)
    broken[-1]["operator_source"]["revision"] = "c"*40
    with pytest.raises(ValueError, match="operator source"):
        compare_audit(broken)
    broken = deepcopy(records)
    broken[-1]["cache_evidence"][-1][-1] = "3"*64
    with pytest.raises(ValueError, match="live cache"):
        compare_audit(broken)


def test_audit_offline_cli_reads_archived_records(tmp_path):
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys

    for record in audit_records():
        (tmp_path / (record["audit_key"] + ".json")).write_text(json.dumps(record))
    shell = Path(__file__).with_name("b16_ccu.sh")
    result = subprocess.run(["bash", str(shell), "--compare", str(tmp_path)], check=True,
                            env={**os.environ, "PEER_REPLAY_PYTHON": sys.executable},
                            text=True, capture_output=True)
    assert "BEFORE_AFTER arm=ccu-overlap4" in result.stdout
    assert "references=1ad360fc_aiv,3fbf689b_ccu beat_both=NONE" in result.stdout
    assert json.loads((tmp_path / "compare.json").read_text())["correctness"] == "PASS"


def test_audit_preserves_actual_b16_ccu_ready_and_rejects_resource_drift(tmp_path):
    from b16_ccu_probe import compare_audit, read_ccu_ready

    # Layout and numeric fields of the successful 612aac36 B16 CCU GET.
    line = ("[KVAF_CCU] READY mode=loop workers=4 device=0 physical=0 die=0 fe=2 "
            "eid=000000000000020000100000df020101 peer_eid=00000000007f020000100000df222b01 "
            "tpns=[8388641,8388647,8388648,8388649] sq_wqe_blocks=512 sq_depth=128 cq_depth=256 "
            "static_instructions=2400 caps(inst=32768,mission=16,loop=200,gsa=3072,xn=3072,"
            "cke=1024,ms=1536,ch=128,jetty=128,pfe=20) witness=0 no_window_mr=1 resolver=aiv "
            "aiv_cores=2 aicpu_workers=4 wave_reads=64 pipeline=1 prime_waves=8 gsa_tier=1 "
            "parallel_rem=1 total_xns=1128 total_gsas=1052 total_ckes=60 loop_ch=4 loop_fe=3 "
            "loop_tpn=0 loop_shared_ctx=0\n")
    log = tmp_path / "ccu.log"
    records = audit_records()
    record = next(r for r in records if r["audit_key"] == "ccu-overlap4")
    log.write_text("starting runtime\n" + line + line)
    assert read_ccu_ready(log, record["arm"], uses_ccu=True) == record["ccu_ready"]
    for name, bad in [("workers", 2), ("wave_reads", 32), ("aiv_cores", 1), ("pipeline", 0),
                      ("sq_wqe_blocks", 256), ("sq_depth", 64), ("cq_depth", 128),
                      ("resolver", "host"), ("prime_waves", 2)]:
        altered = deepcopy(records)
        next(r for r in altered if r["audit_key"] == "ccu-overlap4")["ccu_ready"][name] = bad
        with pytest.raises(ValueError, match="ccu-overlap4: .*READY." + name):
            compare_audit(altered)
    log.write_text(line + line.replace("workers=4 ", "workers=2 ", 1))
    with pytest.raises(ValueError, match="READY.workers changed"):
        read_ccu_ready(log, "ccu", uses_ccu=True)
    log.write_text("AIV queue initialized\n")
    assert read_ccu_ready(log, "aiv", uses_ccu=False) is None
    with pytest.raises(ValueError, match="missing .*READY"):
        read_ccu_ready(log, "historical-ccu", uses_ccu=True)


def test_unordered_publication_must_cover_every_descriptor_once():
    counts = [2, 0, 3, 1]
    record = np.array([[3, 2, 1], [0, 0, 1], [0, 3, 1], [5, 1, 1]], dtype=np.int32)
    Probe.check_row_publication(record, counts, unordered=True)
    Probe.check_row_publication(np.array([[0, 0, 1]] * 4), [0] * 4, unordered=True)
    for row, column, value in [(0, 0, 2), (0, 0, 4), (1, 0, 7), (2, 1, 4), (3, 2, 0)]:
        broken = record.copy()
        broken[row, column] = value
        with pytest.raises(AssertionError, match="Post"):
            Probe.check_row_publication(broken, counts, unordered=True)
    with pytest.raises(AssertionError):
        Probe.check_row_publication(record, counts)


def test_persistent_controls_reserve_resolver_room_and_use_actual_worker_count():
    from b16_ccu_probe import validate_audit_ready

    stagger = Probe("ccu-stagger4-8-8")
    assert not stagger.persistent and stagger.export_ranges(20) == [(0, 4), (4, 12), (12, 20)]
    assert stagger.export_ranges(13)[-1] == (12, 13)
    for name in ("ccu-persistent4", "ccu-persistent4-w6"):
        cfg = Probe(name)
        assert cfg.persistent and cfg.producer_aics == stagger.producer_aics == 31
        assert cfg.export_ranges(20) == [(i, i + 4) for i in range(0, 20, 4)]
    record = deepcopy(next(r for r in audit_records() if r["audit_key"] == "ccu"))
    reference = dict(record["ccu_ready"])
    record.update(arm="ccu-persistent4-w6", audit_key="ccu-persistent4-w6")
    with pytest.raises(ValueError, match="READY.workers"):
        validate_audit_ready(record, reference)
    record["ccu_ready"]["workers"] = 6
    validate_audit_ready(record, reference)
