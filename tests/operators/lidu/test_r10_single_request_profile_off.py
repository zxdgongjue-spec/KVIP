#!/usr/bin/env python3
"""R10: one-request / one-query LIDU smoke test with profiling disabled.

This is a diagnostic-only test. It does not modify production kernel code.
It isolates the R9 profiling-enabled variable while keeping the same core
geometry: B=1, Q=1, H=4096, TopK=2048, QCAP=32.

Run after sourcing CANN and scripts/env.sh, with the local LIDU OPP selected:
  ASCEND_RT_VISIBLE_DEVICES=7 \
  ASCEND_CUSTOM_OPP_PATH="$PWD/csrc/operators/lidu/_custom_opp/vendors/customize" \
  PYTHONPATH="$PWD/python:$PWD/csrc/operators/lidu/torch_extension" \
  python3 tests/operators/lidu/test_r10_single_request_profile_off.py --device 0
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT / "python"),
    str(ROOT / "csrc/operators/lidu/torch_extension"),
]

BATCH = 1
HISTORY = 4096
TOPK = 2048
QCAP = 32
BITMAP_WORDS = 4176
DESCRIPTOR_CAPACITY = BATCH * 4 * TOPK


def run(device_index: int, profile_mode: int) -> None:
    print("OPP_PATH_BEFORE_TORCH:", os.environ.get("ASCEND_CUSTOM_OPP_PATH", ""))
    import torch
    print("OPP_PATH_AFTER_TORCH:", os.environ.get("ASCEND_CUSTOM_OPP_PATH", ""))
    import torch_npu  # noqa: F401
    print("OPP_PATH_AFTER_TORCH_NPU:", os.environ.get("ASCEND_CUSTOM_OPP_PATH", ""))
    import nanovllm_dsa_lidu_fused_batch_get_prepare_mtp as opp
    print("OPP_PATH_AFTER_LIDU_IMPORT:", os.environ.get("ASCEND_CUSTOM_OPP_PATH", ""))
    import kvip
    print("OPP_PATH_AFTER_KVIP_IMPORT:", os.environ.get("ASCEND_CUSTOM_OPP_PATH", ""))

    torch.npu.set_device(device_index)
    device = torch.device(f"npu:{device_index}")

    print("TORCH:", torch.__version__)
    print("TORCH_NPU:", torch_npu.__version__)
    print("OPAPI:", opp._OPAPI)
    print("KVIP_MODULE:", kvip.__file__)
    print("LIDU_EXTENSION:", opp._C.__file__)
    print("ASCEND_CUSTOM_OPP_PATH:", os.environ.get("ASCEND_CUSTOM_OPP_PATH", ""))

    # First prove that the selected logical NPU can execute and synchronize.
    x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=device)
    y = x + 1.0
    torch.npu.synchronize()
    assert y.cpu().tolist() == [2.0, 3.0]
    print("NPU_BASIC_COMPUTE_PASS")

    def i32(values):
        return torch.tensor(values, dtype=torch.int32, device=device).contiguous()

    # One real request with one packed query. The selected tokens are resident:
    # token->slot is identity and the miss-slot membership bitmap is empty.
    topk = torch.arange(TOPK, dtype=torch.int32, device=device).reshape(
        BATCH, 1, TOPK
    ).contiguous()
    actual_query = i32([1])
    req_pool_entries = i32([0])
    token_to_slot_pool = torch.arange(
        HISTORY, dtype=torch.int32, device=device
    ).reshape(BATCH, HISTORY).contiguous()
    slot_to_token_pool = torch.arange(
        HISTORY, dtype=torch.int32, device=device
    ).reshape(BATCH, HISTORY).contiguous()
    eviction_cursors = i32([0])
    cache_tokens = i32([HISTORY])
    candidate_lens = i32([HISTORY])
    miss_slots = torch.full(
        (BATCH, TOPK), -1, dtype=torch.int32, device=device
    ).contiguous()
    miss_slot_bitmap = torch.zeros(
        (BATCH, BITMAP_WORDS), dtype=torch.int32, device=device
    ).contiguous()
    resident_block_table = torch.arange(
        HISTORY // 128, dtype=torch.int32, device=device
    ).reshape(BATCH, HISTORY // 128).contiguous()
    logical_seq_lengths = i32([HISTORY])

    # R10's only diagnostic change relative to R9 is profile_enabled=0.
    profile_enabled = i32([profile_mode])

    destination_slots = torch.full_like(topk, -999)
    miss_counts = torch.full((BATCH + 1,), -777, dtype=torch.int32, device=device)
    indices = torch.full(
        (DESCRIPTOR_CAPACITY,), -666, dtype=torch.int32, device=device
    )
    offsets = torch.full_like(indices, -666)
    output_indices = torch.full_like(indices, -666)
    resident_seq_lengths = torch.full(
        (BATCH,), -888, dtype=torch.int32, device=device
    )
    profiling = torch.full(
        (BATCH, 8, 32), -444, dtype=torch.int64, device=device
    )

    print("TOPK_DEVICE:", topk.device)
    print("TOPK_SHAPE:", tuple(topk.shape))
    print("FORWARD_SHAPE:", tuple(token_to_slot_pool.shape))
    print("BITMAP_SHAPE:", tuple(miss_slot_bitmap.shape))
    print("PROFILE_ENABLED:", profile_enabled.cpu().tolist())
    print("===== CALL LIDU =====")

    result = kvip.lidu(
        topk,
        actual_query,
        req_pool_entries,
        token_to_slot_pool,
        slot_to_token_pool,
        eviction_cursors,
        cache_tokens,
        candidate_lens,
        miss_slots,
        miss_slot_bitmap,
        resident_block_table,
        logical_seq_lengths,
        profile_enabled,
        destination_slots,
        miss_counts,
        indices,
        offsets,
        output_indices,
        resident_seq_lengths,
        profiling,
        0,      # layer_id
        1,      # num_layers
        BATCH,  # max_num_reqs
        QCAP,
    )
    print("RETURN_COUNT:", len(result))
    assert len(result) == 6, f"RETURN_COUNT_FAIL: {len(result)}"
    output_refs = [
        destination_slots, miss_counts, indices, offsets,
        output_indices, resident_seq_lengths,
    ]
    print("OUTPUT_ALIAS:", [
        result[index].data_ptr() == output_refs[index].data_ptr()
        for index in range(6)
    ])

    print("===== EXPLICIT DEVICE SYNCHRONIZATION =====")
    try:
        torch.npu.synchronize()
        print("POST_LIDU_SYNC_PASS")
    except BaseException as error:
        print("POST_LIDU_SYNC_FAIL")
        print("ERROR_TYPE:", type(error).__name__)
        print("ERROR:", repr(error))
        raise

    counts = miss_counts.cpu().tolist()
    resident = resident_seq_lengths.cpu().tolist()
    destinations = destination_slots.cpu().reshape(-1).tolist()
    profile_values = profiling.cpu()

    print("COUNTS:", counts)
    print("RESIDENT:", resident)
    print("DESTINATION_HEAD:", destinations[:16])
    print("DESTINATION_TAIL:", destinations[-16:])
    print("PROFILE_HEAD:", profile_values.reshape(-1)[:16].tolist())

    assert counts == [0, 0], f"COUNTS_FAIL: {counts}"
    assert resident == [HISTORY], f"RESIDENT_FAIL: {resident}"
    assert sorted(destinations) == list(range(TOPK)), "DESTINATION_FAIL"
    if profile_mode == 0:
        assert bool(torch.all(profile_values == -444)), (
            "PROFILE_SHOULD_REMAIN_UNTOUCHED_WHEN_DISABLED"
        )
        print("R10_SINGLE_REQUEST_PROFILE_OFF_PASS")
    else:
        assert not bool(torch.all(profile_values == -444)), (
            "PROFILE_SHOULD_BE_WRITTEN_WHEN_ENABLED"
        )
        print("R10_SINGLE_REQUEST_PROFILE_ON_PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--profile-enabled", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    run(args.device, args.profile_enabled)
