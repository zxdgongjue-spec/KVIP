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
