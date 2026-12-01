#!/usr/bin/env python3
"""C2.2 DevicePlan host pack + asynchronous H2D staging contract test."""
import argparse
import ctypes as ct
import hashlib
import json
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

B, Q = 16, 4
DEVICE_PLAN_BYTES = 6688
STATUS_BYTES = 4096

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--cann", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert args.library.is_file() and args.cann.is_dir()
    import numpy as np
    import torch
    import torch_npu
    import acl

    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    assert acl.get_soc_name() == "Ascend950DT_9582"
    device = torch.device("npu:0")
    stream = torch.npu.current_stream(device)

    lib = ct.CDLL(str(args.library.resolve()))
    def scalar(name):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = [], ct.c_uint32
        return int(fn())
    assert scalar("kvip_nextgen_device_plan_bytes") == DEVICE_PLAN_BYTES
    assert scalar("kvip_nextgen_stage_status_bytes") == STATUS_BYTES
    assert scalar("kvip_nextgen_score_binding_count") == 16
    assert scalar("kvip_nextgen_local_binding_count") == 9
    assert scalar("kvip_nextgen_global_binding_count") == 10

    planner_workspace_bytes = scalar("kvip_nextgen_planner_workspace_bytes")
    pack_workspace_bytes = scalar("kvip_nextgen_pack_workspace_bytes")
    host_workspace_bytes = scalar("kvip_nextgen_host_workspace_bytes")
    assert planner_workspace_bytes >= 100 * 1024, planner_workspace_bytes
    assert pack_workspace_bytes >= 13 * 1024, pack_workspace_bytes
    assert host_workspace_bytes == planner_workspace_bytes + pack_workspace_bytes

    # Four physical K tiers, with four consecutive causal visible ends per row.
    tiers = (524288, 262144, 131072, 65536)
    def fixture(seed):
        key_lengths = [tiers[(b + seed) % len(tiers)] for b in range(B)]
        visible = []
        for k in key_lengths:
            visible.extend((k - 3, k - 2, k - 1, k))
        return key_lengths, visible

    key_lengths, visible = fixture(0)
    assert len(visible) == B * Q

    U32P = ct.POINTER(ct.c_uint32)
    pack = lib.kvip_nextgen_pack_device_plan
    pack.argtypes = [U32P, U32P, ct.c_uint32, ct.c_uint32,
                     ct.c_void_p, ct.c_uint32, ct.POINTER(ct.c_uint32)]
    pack.restype = ct.c_int32

    # Exercise same-thread reuse and concurrent per-thread isolation using
    # different geometries. Compare the complete fixed-size DevicePlan image.
    def pack_fixture(seed):
        ks, vis = fixture(seed)
        ks_c = (ct.c_uint32 * B)(*ks)
        vis_c = (ct.c_uint32 * (B * Q))(*vis)
        host_buf = ct.create_string_buffer(DEVICE_PLAN_BYTES)
        count = ct.c_uint32(0)
        rc = pack(ks_c, vis_c, 524288, 1, ct.cast(host_buf, ct.c_void_p),
                  DEVICE_PLAN_BYTES, ct.byref(count))
        assert rc == 0, ("parallel host pack", seed, rc)
        return count.value, host_buf.raw

    seeds = list(range(8))
    serial_images = [pack_fixture(seed) for seed in seeds]
    with ThreadPoolExecutor(max_workers=8) as pool:
        parallel_images = list(pool.map(pack_fixture, seeds))
    assert parallel_images == serial_images, "per-thread Host workspace contamination"


    # Page-locked host memory is required for a genuinely asynchronous H2D copy.
    host = torch.empty((DEVICE_PLAN_BYTES,), dtype=torch.uint8, pin_memory=True)
    host.fill_(0)
    ks_c = (ct.c_uint32 * B)(*key_lengths)
    vis_c = (ct.c_uint32 * (B * Q))(*visible)
    task_count = ct.c_uint32(0)
    rc = pack(ks_c, vis_c, 524288, 1, ct.c_void_p(host.data_ptr()),
              DEVICE_PLAN_BYTES, ct.byref(task_count))
    assert rc == 0, ("kvip_nextgen_pack_device_plan", rc)
    assert 32 <= task_count.value <= 256

    raw = host.numpy().tobytes()
    score = struct.unpack_from("<5I", raw, 0)
    local = struct.unpack_from("<4I", raw, 32)
    global_ = struct.unpack_from("<4I", raw, 64)
    assert score == (0x42313631, 2, 524288, task_count.value, 0), score
    assert local == (0x42313632, 2, 524288, task_count.value), local
    assert global_ == (0x42313633, 2, 524288, task_count.value), global_

    queue_offsets = struct.unpack_from("<33I", raw, 96)
    tasks = [struct.unpack_from("<4I", raw, 256 + i * 16)
             for i in range(task_count.value)]
    row_offsets = struct.unpack_from("<65I", raw, 4352)
    row_ids = struct.unpack_from("<%dI" % (2 * task_count.value), raw, 4640)
    assert queue_offsets[0] == 0 and queue_offsets[-1] == task_count.value
    assert all(a <= b for a, b in zip(queue_offsets, queue_offsets[1:]))
    assert row_offsets[0] == 0 and row_offsets[-1] == 2 * task_count.value
    assert all(a < b and b - a <= 8 for a, b in zip(row_offsets, row_offsets[1:]))
    assert sorted(row_ids) == list(range(2 * task_count.value))

    for row in range(B * Q):
        end = 0
        for pos in range(row_offsets[row], row_offsets[row + 1]):
            task_id = row_ids[pos]
            b, g, lo, hi = tasks[task_id // 2]
            assert b == row // Q and g == (row % Q) // 2
            assert task_id % 2 == row % 2
            assert lo == end and lo < hi
            end = hi
        assert end == key_lengths[row // Q] // 128

    device_plan = torch.empty((DEVICE_PLAN_BYTES,), dtype=torch.uint8, device=device)
    stage = lib.kvip_nextgen_stage_device_plan
    stage.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_uint32, ct.c_void_p]
    stage.restype = ct.c_uint32
    stage_rc = stage(ct.c_void_p(host.data_ptr()),
                     ct.c_void_p(device_plan.data_ptr()),
                     DEVICE_PLAN_BYTES,
                     ct.c_void_p(stream.npu_stream))
    assert stage_rc == 0, ("kvip_nextgen_stage_device_plan", stage_rc)
    stream.synchronize()
    copied = device_plan.cpu().numpy().tobytes()
    assert copied == raw, "H2D DevicePlan image differs from the checked host image"

    result = dict(
        status="PASS",
        soc=acl.get_soc_name(),
        h_cap=524288,
        key_lengths=key_lengths,
        visible=visible,
        task_count=task_count.value,
        device_plan_bytes=DEVICE_PLAN_BYTES,
        stage_status_bytes=STATUS_BYTES,
        binding_counts=dict(score=16, local=9, global_=10),
        host_workspace_bytes=dict(planner=planner_workspace_bytes,
                                  pack=pack_workspace_bytes,total=host_workspace_bytes),
        concurrent_pack=dict(workers=8,fixtures=8,exact_image_match=True),
        host_plan_sha256=hashlib.sha256(raw).hexdigest(),
        device_plan_sha256=hashlib.sha256(copied).hexdigest(),
        scope="MTP Planner + DevicePlan Pack + caller-owned asynchronous H2D; no Score/TopK launch",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("C2_2_DEVICE_PLAN_H2D_PASS", json.dumps({
        "tasks": task_count.value,
        "bytes": DEVICE_PLAN_BYTES,
        "sha256": result["device_plan_sha256"],
    }), flush=True)

if __name__ == "__main__":
    main()
