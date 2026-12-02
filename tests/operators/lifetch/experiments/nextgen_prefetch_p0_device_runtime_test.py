#!/usr/bin/env python3
"""A5 runtime test for NextGen Prefetch Candidate and Finalize upstream gates.

Most cases inject synthetic, epoch-valid Score/Local/Global status and
Finalize query-error records to isolate Candidate AIV behavior. Two fault
cases invoke the real Finalize+Candidate host wrapper with a stale Score or
Local lane and verify that Finalize leaves Locations canaries untouched.
This does NOT run the real Score/Local/Global producer kernels,
non-empty FinalizeExternalTopK classification, KVAF WQE submission, Resolver, or CQ.
"""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path

BATCH = 16
QUERIES = 4
TOPK = 2048
RESIDENT = 16384
STAGE_LANES = 64
STAGE_STATUS_BYTES = 4096
QUERY_ERROR_STRIDE = 32
FINALIZE_EPOCH_WORD = 2
PREFETCH_MAGIC = 0x50524631
PREFETCH_ABI_VERSION = 3
PREFETCH_FLAG_VALIDATE_GLOBAL_STATUS = 1
PREFETCH_FLAG_VALIDATE_UPSTREAM_STATUS = 2
PREFETCH_FLAG_VALIDATE_VISIBLE_LENGTHS = 4
PHASE_FILTERED = 1
PHASE_FAILED = 3
STATUS_COMPLETE = 1
STATUS_EMPTY = 2
ERR_INVALID_TOKEN = 1 << 0
ERR_FINALIZE = 1 << 16
ERR_FINALIZE_INCOMPLETE = 1 << 17
ERR_GLOBAL_STAGE_INCOMPLETE = 1 << 18
ERR_UPSTREAM_STAGE_INCOMPLETE = 1 << 19
ERR_VISIBLE_LENGTH_INVALID = 1 << 20
ERR_TOKEN_BEYOND_VISIBLE = 1 << 1


class RuntimeShape(ct.Structure):
    _fields_ = [
        ("batch", ct.c_uint32), ("history", ct.c_uint32),
        ("resident", ct.c_uint32), ("indexHeads", ct.c_uint32),
        ("aicCount", ct.c_uint32), ("splitQ", ct.c_uint32),
        ("liCores", ct.c_uint32), ("rounds", ct.c_uint32),
        ("serviceAics", ct.c_uint32), ("serviceLanes", ct.c_uint32),
        ("finalWorkers", ct.c_uint32), ("finalCores", ct.c_uint32),
        ("finalPostOffset", ct.c_uint32), ("finalOwnerBytes", ct.c_uint32),
        ("tokenBytes", ct.c_uint32), ("postGroups", ct.c_uint32),
        ("postThreads", ct.c_uint32), ("postBank", ct.c_uint32),
        ("batchedRows", ct.c_uint32), ("scanTokens", ct.c_uint32),
    ]


class RotatingContext(ct.Structure):
    _fields_ = [
        ("progress", ct.c_uint64), ("rows", ct.c_uint64),
        ("mapping", ct.c_uint64), ("locations", ct.c_uint64),
        ("events", ct.c_uint64), ("hits", ct.c_uint64),
        ("selected", ct.c_uint64), ("owners", ct.c_uint64),
        ("args", ct.c_uint64), ("sourceBlocks", ct.c_uint64),
        ("sourceOffsets", ct.c_uint64), ("destinations", ct.c_uint64),
        ("count", ct.c_uint64), ("rowStatus", ct.c_uint64),
        ("finalStatus", ct.c_uint64),
        ("prefetchLimit", ct.c_uint32), ("windowLimit", ct.c_uint32),
        ("lruSlots", ct.c_uint64), ("reservedHot", ct.c_uint64),
        ("changes", ct.c_uint64), ("queryEnds", ct.c_uint64),
        ("fallbackAddresses", ct.c_uint64), ("fallbackValid", ct.c_uint64),
        ("hotValid", ct.c_uint64), ("rowOwners", ct.c_uint64),
        ("tokenAddresses", ct.c_uint64), ("addressStride", ct.c_uint64),
        ("outputStride", ct.c_uint64), ("tailBounds", ct.c_uint64),
        ("shape", RuntimeShape),
        ("changeSlots", ct.c_uint64), ("changeCount", ct.c_uint64),
        ("incremental", ct.c_uint64), ("prefetchRankStart", ct.c_uint64),
        ("mappingJournal", ct.c_uint64), ("rowAddressBase", ct.c_uint64),
    ]


class StreamingArgs(ct.Structure):
    _fields_ = [
        ("context", ct.c_uint64), ("keys", ct.c_uint64),
        ("scales", ct.c_uint64), ("addresses", ct.c_uint64),
        ("logical", ct.c_uint64), ("valid", ct.c_uint64),
        ("flags", ct.c_uint64), ("eventsSrc", ct.c_uint64),
        ("eventsDst", ct.c_uint64), ("workerStatus", ct.c_uint64),
        ("times", ct.c_uint64),
        ("history", ct.c_uint32), ("resident", ct.c_uint32),
        ("prefetchCount", ct.c_uint32), ("maxEvents", ct.c_uint32),
        ("queryBitmaps", ct.c_uint64), ("queryErrors", ct.c_uint64),
        ("updateBindings", ct.c_uint64), ("denseShadow", ct.c_uint64),
        ("packedFetch", ct.c_uint64), ("completedFlags", ct.c_uint64),
        ("liveCount", ct.c_uint64), ("completedRows", ct.c_uint64),
        ("completedEvents", ct.c_uint64), ("completedMapping", ct.c_uint64),
        ("completedJournal", ct.c_uint64),
        # pipeline_ab::Args is alignas(128): 192 bytes of fields plus 64 padding.
        ("alignment_padding", ct.c_uint8 * 64),
    ]


class NextgenPrefetchArgs(ct.Structure):
    _fields_ = [
        ("context", ct.c_uint64), ("global_topk_ids", ct.c_uint64),
        ("workspace", ct.c_uint64), ("streaming_workspace", ct.c_uint64),
        ("finalize_bindings", ct.c_uint64),
        ("magic", ct.c_uint32), ("abi_version", ct.c_uint32),
        ("struct_bytes", ct.c_uint32), ("expected_global_epoch", ct.c_uint32),
        ("batch", ct.c_uint32), ("history", ct.c_uint32),
        ("resident", ct.c_uint32), ("token_bytes", ct.c_uint32),
        ("topk_row_stride", ct.c_uint32), ("topk_k", ct.c_uint32),
        ("prefetch_limit", ct.c_uint32), ("candidate_capacity", ct.c_uint32),
        ("service_blocks", ct.c_uint32), ("wqe_bank_size", ct.c_uint32),
        ("flags", ct.c_uint32), ("reserved0", ct.c_uint32),
        ("workspace_bytes", ct.c_uint64),
        ("global_stage_status", ct.c_uint64),
        ("global_stage_status_bytes", ct.c_uint64),
        ("score_stage_status", ct.c_uint64),
        ("score_stage_status_bytes", ct.c_uint64),
        ("local_stage_status", ct.c_uint64),
        ("local_stage_status_bytes", ct.c_uint64),
        ("visible_lengths", ct.c_uint64),
        ("visible_lengths_bytes", ct.c_uint64),
        ("reserved", ct.c_uint64 * 2),
    ]


class PrefetchWorkspaceHeader(ct.Structure):
    _fields_ = [
        ("magic", ct.c_uint32), ("abi_version", ct.c_uint32),
        ("struct_bytes", ct.c_uint32), ("flags", ct.c_uint32),
        ("batch", ct.c_uint32), ("history", ct.c_uint32),
        ("bitmap_words_per_request", ct.c_uint32),
        ("candidate_capacity", ct.c_uint32),
        ("request_state_offset", ct.c_uint32),
        ("request_state_stride_bytes", ct.c_uint32),
        ("bitmap_offset", ct.c_uint32), ("bitmap_stride_bytes", ct.c_uint32),
        ("candidate_ids_offset", ct.c_uint32),
        ("candidate_ids_stride_bytes", ct.c_uint32),
        ("total_bytes", ct.c_uint32), ("reserved0", ct.c_uint32),
        ("validation_status", ct.c_uint32), ("reserved1", ct.c_uint32),
        ("reserved", ct.c_uint64 * 7),
    ]


def aligned_buffer(torch, nbytes, alignment, device=None, pin=False):
    base = torch.empty((nbytes + alignment,), dtype=torch.uint8,
                       device=device, pin_memory=pin)
    offset = (-base.data_ptr()) % alignment
    view = base[offset:offset + nbytes]
    assert view.data_ptr() % alignment == 0
    return view


def bind_library(lib):
    def bind(name, argtypes, restype):
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
        return fn

    u32 = ct.c_uint32
    p = ct.c_void_p
    return {
        "args_bytes": bind("kvip_nextgen_prefetch_args_bytes", [], u32),
        "header_bytes": bind("kvip_nextgen_prefetch_workspace_header_bytes", [], u32),
        "layout": bind("kvip_nextgen_prefetch_workspace_layout",
                       [u32, u32, u32, p, u32], ct.c_int32),
        "stage_args": bind("kvip_nextgen_stage_prefetch_args",
                           [p, p, u32, p], u32),
        "stage_header": bind("kvip_nextgen_stage_prefetch_workspace_header",
                             [p, p, u32, p], u32),
        "candidate_only": bind("kvip_nextgen_prefetch_candidates_only",
                               [p, p, p], u32),
        "prepare_shape": bind("kvip_nextgen_prepare_shape",
                              [ct.POINTER(RuntimeShape)], u32),
        "finalize_candidates": bind(
            "kvip_nextgen_finalize_and_build_prefetch_candidates",
            [p, p, p, ct.POINTER(RuntimeShape), u32], u32),
    }


def make_fixture(np, history, request_base=0):
    topk = np.full((BATCH, QUERIES, TOPK), -1, dtype=np.int32)
    locations = np.full_like(topk, -1)

    def put(b, q, rank, token, location=-1):
        # A non-padding cold miss must be outside the resident window.
        # token == history is deliberately retained for the invalid-token case.
        if location == -1 and token != -1 and token < history:
            assert token >= RESIDENT, (
                "fixture marks a resident token as a cold miss",
                token, history, RESIDENT
            )
        topk[b, q, rank] = token
        locations[b, q, rank] = location

    return topk, locations, put


def make_stage_and_errors(np, epoch):
    stage = np.zeros((STAGE_LANES, 16), dtype=np.uint32)
    stage[:, 0] = epoch
    stage[:, 1] = epoch
    stage[:, 2] = STATUS_COMPLETE
    errors = np.zeros((BATCH * QUERIES, QUERY_ERROR_STRIDE), dtype=np.uint32)
    errors[:, FINALIZE_EPOCH_WORD] = epoch
    return stage, errors


def verify_workspace(np, workspace_bytes, header, epoch, expected,
                    expected_errors=None, limit=TOPK):
    raw = workspace_bytes
    words = np.frombuffer(raw[:128], dtype=np.uint32)
    assert int(words[1]) == PREFETCH_ABI_VERSION, ("workspace ABI version", int(words[1]))
    assert int(words[16]) == 2, ("workspace validation status", int(words[16]))
    state_offset = int(words[8])
    state_stride = int(words[9])
    candidate_offset = int(words[12])
    candidate_stride = int(words[13])
    assert state_offset == header.request_state_offset
    assert state_stride == header.request_state_stride_bytes
    assert candidate_offset == header.candidate_ids_offset
    assert candidate_stride == header.candidate_ids_stride_bytes

    observed = {}
    for b in range(BATCH):
        state = np.frombuffer(raw, dtype=np.uint32, count=32,
                              offset=state_offset + b * state_stride)
        generation, phase, error, count = map(int, state[:4])
        assert generation == epoch, (b, "generation", generation, epoch)
        assert int(state[4]) == 0, (b, "accepted_count", int(state[4]))
        assert int(state[5]) == 0, (b, "submitted_wqes", int(state[5]))
        assert int(state[6]) == 0, (b, "submitted_batches", int(state[6]))
        assert int(state[7]) == 0, (b, "completed_batches", int(state[7]))
        exp = expected[b]
        exp_phase = exp["phase"]
        exp_error = exp["error"]
        exp_ids = exp["ids"]
        assert np.all(state[24:32] == 0), (
            b, "reserved request-state tail must remain zero",
            state[24:32].tolist()
        )
        assert phase == exp_phase, (b, "phase", phase, exp_phase)
        assert error == exp_error, (b, "error", hex(error), hex(exp_error))
        assert count == len(exp_ids), (b, "count", count, len(exp_ids))
        assert count <= limit <= TOPK
        got = np.frombuffer(raw, dtype=np.uint32, count=count,
                            offset=candidate_offset + b * candidate_stride).tolist()
        assert got == exp_ids, (b, "candidate ids", got[:16], exp_ids[:16])
        ids_image = np.asarray(got, dtype=np.uint32).tobytes()
        observed[b] = {
            "phase": phase,
            "error": error,
            "count": count,
            "ids_prefix": got[:16],
            "ids_sha256": hashlib.sha256(ids_image).hexdigest(),
        }
    return observed


def success(ids):
    return {"phase": PHASE_FILTERED, "error": 0, "ids": list(ids)}


def failure(error):
    return {"phase": PHASE_FAILED, "error": error, "ids": []}


def run_history_suite(torch, np, lib, api, stream, device, history, epoch_base):
    assert ct.sizeof(RuntimeShape) == 80
    assert ct.sizeof(RotatingContext) == 352
    assert ct.sizeof(StreamingArgs) == 256
    assert ct.sizeof(NextgenPrefetchArgs) == 192
    assert ct.sizeof(PrefetchWorkspaceHeader) == 128
    assert int(api["args_bytes"]()) == 192
    assert int(api["header_bytes"]()) == 128

    shape = RuntimeShape()
    shape.batch = BATCH
    shape.history = history
    shape.resident = RESIDENT
    shape.indexHeads = 32
    shape.aicCount = 32
    shape.splitQ = 1
    shape.rounds = 1
    shape.tokenBytes = 656
    shape_rc = api["prepare_shape"](ct.byref(shape))
    assert shape_rc == 0, ("NextGen shape preparation", history, shape_rc)
    assert shape.liCores == 32 and shape.finalCores == 64

    # Allocate all device-visible objects with the ABI-required alignment.
    host_header = aligned_buffer(torch, 128, 128, pin=True)
    rc = api["layout"](BATCH, history, TOPK,
                       ct.c_void_p(host_header.data_ptr()), 128)
    assert rc == 0, ("workspace layout", history, rc)
    header = ct.cast(host_header.data_ptr(),
                     ct.POINTER(PrefetchWorkspaceHeader)).contents
    assert header.total_bytes > 128
    workspace_bytes = int(header.total_bytes)

    dev_workspace = aligned_buffer(torch, workspace_bytes, 128, device=device)
    dev_args = aligned_buffer(torch, 192, 64, device=device)
    dev_context = aligned_buffer(torch, ct.sizeof(RotatingContext), 64, device=device)
    dev_stream_args = aligned_buffer(torch, ct.sizeof(StreamingArgs), 128, device=device)
    dev_bindings = aligned_buffer(torch, 16 * 8, 64, device=device).view(torch.uint64)
    dev_dummy = aligned_buffer(torch, 256, 128, device=device)
    dev_topk = aligned_buffer(torch, BATCH * QUERIES * TOPK * 4, 128,
                              device=device).view(torch.int32).reshape(BATCH, QUERIES, TOPK)
    dev_locations = aligned_buffer(torch, BATCH * QUERIES * TOPK * 4, 128,
                                   device=device).view(torch.int32).reshape(BATCH, QUERIES, TOPK)
    dev_status = aligned_buffer(torch, STAGE_STATUS_BYTES, 64, device=device).view(torch.int32)
    dev_score_status = aligned_buffer(torch, STAGE_STATUS_BYTES, 64, device=device).view(torch.int32)
    dev_local_status = aligned_buffer(torch, STAGE_STATUS_BYTES, 64, device=device).view(torch.int32)
    dev_visible_lengths = aligned_buffer(torch, BATCH * QUERIES * 4, 128, device=device).view(torch.uint32)
    dev_query_errors = aligned_buffer(
        torch, BATCH * QUERIES * QUERY_ERROR_STRIDE * 4, 128,
        device=device).view(torch.int32).reshape(BATCH * QUERIES, QUERY_ERROR_STRIDE)

    host_context = aligned_buffer(torch, ct.sizeof(RotatingContext), 64, pin=True)
    host_stream_args = aligned_buffer(torch, ct.sizeof(StreamingArgs), 128, pin=True)
    host_bindings = aligned_buffer(torch, 16 * 8, 64, pin=True).view(torch.uint64)
    host_topk = aligned_buffer(
        torch, BATCH * QUERIES * TOPK * 4, 64, pin=True
    ).view(torch.int32).reshape(BATCH, QUERIES, TOPK)
    host_locations = aligned_buffer(
        torch, BATCH * QUERIES * TOPK * 4, 64, pin=True
    ).view(torch.int32).reshape(BATCH, QUERIES, TOPK)
    host_status = aligned_buffer(torch, STAGE_STATUS_BYTES, 64, pin=True).view(torch.int32)
    host_score_status = aligned_buffer(torch, STAGE_STATUS_BYTES, 64, pin=True).view(torch.int32)
    host_local_status = aligned_buffer(torch, STAGE_STATUS_BYTES, 64, pin=True).view(torch.int32)
    host_visible_lengths = aligned_buffer(torch, BATCH * QUERIES * 4, 128, pin=True).view(torch.uint32)
    host_query_errors = aligned_buffer(
        torch, BATCH * QUERIES * QUERY_ERROR_STRIDE * 4, 128, pin=True
    ).view(torch.int32).reshape(BATCH * QUERIES, QUERY_ERROR_STRIDE)
    host_args = aligned_buffer(torch, 192, 64, pin=True)

    dev_context_metadata = aligned_buffer(torch, 4096, 128, device=device)
    dev_query_bitmaps = aligned_buffer(
        torch, BATCH * QUERIES * ((RESIDENT + 31) // 32) * 4,
        128, device=device
    )

    ctx = RotatingContext()
    ctx.locations = dev_locations.data_ptr()
    # Candidate does not dereference these metadata arrays; the real Finalize
    # path does. Supply valid aligned non-null owners in the synthetic fixture.
    ctx.rows = dev_context_metadata.data_ptr()
    ctx.mapping = dev_context_metadata.data_ptr()
    ctx.lruSlots = dev_context_metadata.data_ptr()
    ct.memmove(ct.addressof(ctx.shape), ct.byref(shape), ct.sizeof(shape))
    ct.memmove(host_context.data_ptr(), ct.byref(ctx), ct.sizeof(ctx))

    stream_args = StreamingArgs()
    stream_args.context = dev_context.data_ptr()
    stream_args.history = history
    stream_args.resident = RESIDENT
    stream_args.queryErrors = dev_query_errors.data_ptr()
    stream_args.queryBitmaps = dev_query_bitmaps.data_ptr()
    ct.memmove(host_stream_args.data_ptr(), ct.byref(stream_args),
               ct.sizeof(stream_args))

    bind_np = host_bindings.numpy()
    bind_np[:] = 0
    for i in range(8):
        bind_np[i] = dev_dummy.data_ptr()
    bind_np[9] = dev_topk.data_ptr()
    bind_np[12] = dev_dummy.data_ptr()
    bind_np[14] = dev_context.data_ptr()
    bind_np[15] = dev_stream_args.data_ptr()

    # Queue all immutable fixture images and the initial Workspace header on
    # the current NPU stream. The Candidate launch uses that same stream.
    dev_context.copy_(host_context, non_blocking=True)
    dev_stream_args.copy_(host_stream_args, non_blocking=True)
    dev_bindings.copy_(host_bindings, non_blocking=True)
    assert api["stage_header"](
        ct.c_void_p(host_header.data_ptr()),
        ct.c_void_p(dev_workspace.data_ptr()),
        workspace_bytes,
        ct.c_void_p(stream.npu_stream),
    ) == 0

    scenarios = []

    # 1. Stable cross-query dedup: first occurrence in Q/rank order wins.
    epoch = epoch_base
    topk, locations, put = make_fixture(np, history)
    expected_ids = {}
    for b in range(BATCH):
        base = RESIDENT + b * 32
        for rank, token in enumerate((7, 8, 9)):
            put(b, 0, rank, base + token)
        for rank, token in enumerate((8, 10, 7, 11)):
            put(b, 1, rank, base + token)
        for rank, token in enumerate((11, 12)):
            put(b, 2, rank, base + token)
        if b != 0:
            for rank, token in enumerate((12, 13)):
                put(b, 3, rank, base + token)
        expected_ids[b] = [base + x for x in
                           ((7, 8, 9, 10, 11, 12) if b == 0 else
                            (7, 8, 9, 10, 11, 12, 13))]
    scenarios.append(("cross_query_dedup", epoch, TOPK, topk, locations,
                      {b: success(expected_ids[b]) for b in range(BATCH)}, None, None))

    # 2. Request-local bitmaps must not deduplicate IDs across different requests.
    epoch += 1
    topk, locations, put = make_fixture(np, history)
    for b in range(BATCH):
        put(b, 0, 0, RESIDENT + 101)
        put(b, 1, 0, RESIDENT + 102)
    scenarios.append(("cross_request_isolation", epoch, TOPK, topk, locations,
                      {b: success([RESIDENT + 101, RESIDENT + 102]) for b in range(BATCH)}, None, None))

    # 3. Resolved IDs and -1 padding are excluded; duplicates across Q are stable.
    epoch += 1
    topk, locations, put = make_fixture(np, history)
    expected_ids = {}
    for b in range(BATCH):
        base = RESIDENT + b * 32
        put(b, 0, 0, base + 1, 1)
        put(b, 0, 1, base + 2)
        put(b, 1, 0, base + 2)
        put(b, 1, 1, base + 3, 10)
        put(b, 3, 0, base + 4)
        expected_ids[b] = [base + 2, base + 4]
    scenarios.append(("resolved_and_padding", epoch, TOPK, topk, locations,
                      {b: success(expected_ids[b]) for b in range(BATCH)}, None, None))

    # 4. All resolved IDs produce an empty, successful Candidate result.
    epoch += 1
    topk, locations, put = make_fixture(np, history)
    for b in range(BATCH):
        base = RESIDENT + b * 32
        put(b, 0, 0, base + 14, 1)
        put(b, 1, 0, base + 15, 2)
        put(b, 2, 0, base + 16, 3)
    scenarios.append(("all_resolved", epoch, TOPK, topk, locations,
                      {b: success([]) for b in range(BATCH)}, None, None))

    # 5. Zero budget must still complete cleanly with no output.
    epoch += 1
    topk, locations, put = make_fixture(np, history)
    for b in range(BATCH):
        put(b, 0, 0, RESIDENT + b * 32 + 5)
        put(b, 1, 0, RESIDENT + b * 32 + 6)
    scenarios.append(("budget_zero", epoch, 0, topk, locations,
                      {b: success([]) for b in range(BATCH)}, None, None))

    # 6. Query priority is deterministic when Q0 consumes the full budget.
    epoch += 1
    topk, locations, put = make_fixture(np, history)
    expected_ids = {}
    for b in range(BATCH):
        base = RESIDENT + b * 32
        put(b, 0, 0, base + 10)
        put(b, 0, 1, base + 11)
        put(b, 1, 0, base + 12)
        put(b, 2, 0, base + 13)
        expected_ids[b] = [base + 10, base + 11]
    scenarios.append(("q0_budget_priority", epoch, 2, topk, locations,
                      {b: success(expected_ids[b]) for b in range(BATCH)}, None, None))

    # 7. Exact output-capacity boundary: 2048 IDs/request, no overwrite.
    epoch += 1
    topk, locations, put = make_fixture(np, history)
    expected_ids = {}
    for b in range(BATCH):
        first = RESIDENT
        for rank in range(TOPK):
            put(b, 0, rank, first + rank)
        expected_ids[b] = list(range(first, first + TOPK))
    scenarios.append(("capacity_2048", epoch, TOPK, topk, locations,
                      {b: success(expected_ids[b]) for b in range(BATCH)}, None, None))

    # 8. A bad token after the budget is full must still fail that request only.
    epoch += 1
    topk, locations, put = make_fixture(np, history)
    expected = {}
    for b in range(BATCH):
        base = RESIDENT + b * 32
        put(b, 0, 0, base + 30)
        put(b, 1, 0, base + 31)
        if b == 4:
            put(b, 3, TOPK - 1, history)
            expected[b] = failure(ERR_INVALID_TOKEN)
        else:
            expected[b] = success([base + 30])
    scenarios.append(("invalid_after_budget", epoch, 1, topk, locations,
                      expected, None, None))

    # 9. A stale Global TopK lane fails only its owning request.
    epoch += 1
    topk, locations, put = make_fixture(np, history)
    expected = {}
    stage_mutation = (5, 2, epoch - 1, STATUS_COMPLETE)
    for b in range(BATCH):
        put(b, 0, 0, RESIDENT + b * 32 + 20)
        expected[b] = failure(ERR_GLOBAL_STAGE_INCOMPLETE) if b == 5 else success([RESIDENT + b * 32 + 20])
    scenarios.append(("stale_global_epoch", epoch, TOPK, topk, locations,
                      expected, stage_mutation, None))

    # 10. A stale Score lane invalidates the batch-wide upstream contract.
    epoch += 1
    topk, locations, put = make_fixture(np, history)
    for b in range(BATCH):
        put(b, 0, 0, RESIDENT + b * 32 + 22)
    scenarios.append(("stale_score_epoch", epoch, TOPK, topk, locations,
                      {b: failure(ERR_UPSTREAM_STAGE_INCOMPLETE) for b in range(BATCH)}, None, None))

    # 11. A stale Local lane also invalidates the batch-wide upstream contract.
    epoch += 1
    topk, locations, put = make_fixture(np, history)
    for b in range(BATCH):
        put(b, 0, 0, RESIDENT + b * 32 + 23)
    scenarios.append(("stale_local_epoch", epoch, TOPK, topk, locations,
                      {b: failure(ERR_UPSTREAM_STAGE_INCOMPLETE) for b in range(BATCH)}, None, None))

    # 12. An Empty Global row with stale TopK contents must be skipped.
    epoch += 1
    topk, locations, put = make_fixture(np, history)
    for rank, token in enumerate((RESIDENT + 41, RESIDENT + 42)):
        put(0, 3, rank, token)
    scenarios.append(("empty_global_stale_topk", epoch, TOPK, topk, locations,
                      {b: success([]) for b in range(BATCH)}, None, None))

    # 13. Empty status with non-zero visible length is an invalid contract.
    epoch += 1
    topk, locations, put = make_fixture(np, history)
    put(0, 0, 0, RESIDENT + 43)
    stage_mutation = (0, 0, epoch, STATUS_EMPTY)
    scenarios.append(("global_empty_visible_mismatch", epoch, TOPK, topk, locations,
                      {0: failure(ERR_VISIBLE_LENGTH_INVALID),
                       **{b: success([]) for b in range(1, BATCH)}}, stage_mutation, None))

    # 14. Complete status with zero visible length is also invalid.
    epoch += 1
    topk, locations, put = make_fixture(np, history)
    put(0, 0, 0, RESIDENT + 44)
    scenarios.append(("global_complete_zero_visible_mismatch", epoch, TOPK, topk, locations,
                      {0: failure(ERR_VISIBLE_LENGTH_INVALID),
                       **{b: success([]) for b in range(1, BATCH)}}, None, None))

    # 15. Non-padding TopK token at the exclusive visible end is rejected.
    epoch += 1
    topk, locations, put = make_fixture(np, history)
    put(0, 0, 0, RESIDENT + 5)
    scenarios.append(("token_beyond_visible", epoch, TOPK, topk, locations,
                      {0: failure(ERR_TOKEN_BEYOND_VISIBLE),
                       **{b: success([]) for b in range(1, BATCH)}}, None, None))

    # 16. A short but valid visible prefix retains in-range cold candidates.
    epoch += 1
    topk, locations, put = make_fixture(np, history)
    put(0, 0, 0, RESIDENT + 1)
    put(0, 0, 1, RESIDENT + 4)
    scenarios.append(("short_visible_valid", epoch, TOPK, topk, locations,
                      {0: success([RESIDENT + 1, RESIDENT + 4]),
                       **{b: success([]) for b in range(1, BATCH)}}, None, None))

    # 17. Real Finalize must clear Locations/Bitmap for a batch of Empty rows.
    epoch += 1
    topk, locations, put = make_fixture(np, history)
    for b in range(BATCH):
        for q in range(QUERIES):
            put(b, q, 0, RESIDENT + b * 4 + q)
    scenarios.append(("finalize_all_empty_rows", epoch, TOPK, topk, locations,
                      {b: success([]) for b in range(BATCH)}, None, None))

    # 18. A stale Finalize epoch fails only its owning request.
    epoch += 1
    topk, locations, put = make_fixture(np, history)
    expected = {}
    query_mutation = (9, 3, epoch - 1)
    for b in range(BATCH):
        put(b, 0, 0, RESIDENT + b * 32 + 21)
        expected[b] = failure(ERR_FINALIZE | ERR_FINALIZE_INCOMPLETE) if b == 9 else success([RESIDENT + b * 32 + 21])
    scenarios.append(("stale_finalize_epoch", epoch, TOPK, topk, locations,
                      expected, None, query_mutation))

    results = []
    for name, epoch, limit, topk_np, locations_np, expected, stage_mutation, query_mutation in scenarios:
        stage_np = np.zeros((STAGE_LANES, 16), dtype=np.uint32)
        stage_np[:, 0] = epoch
        stage_np[:, 1] = epoch
        stage_np[:, 2] = STATUS_COMPLETE
        score_stage_np = stage_np.copy()
        local_stage_np = stage_np.copy()
        if name == "stale_score_epoch":
            score_stage_np[7, 1] = epoch - 1
        if name == "stale_local_epoch":
            local_stage_np[11, 1] = epoch - 1
        visible_np = np.full((BATCH, QUERIES), history, dtype=np.uint32)
        if name in ("cross_query_dedup", "empty_global_stale_topk"):
            # Global Empty is valid only when the corresponding visible end is zero.
            stage_np[3, 2] = STATUS_EMPTY
            visible_np[0, 3] = 0
        if name == "global_empty_visible_mismatch":
            stage_np[0, 2] = STATUS_EMPTY
        if name == "global_complete_zero_visible_mismatch":
            visible_np[0, 0] = 0
        if name == "token_beyond_visible":
            visible_np[0, 0] = RESIDENT + 5
        if name == "short_visible_valid":
            visible_np[0, 0] = RESIDENT + 5
        if name == "finalize_all_empty_rows":
            stage_np[:, 2] = STATUS_EMPTY
            visible_np[:, :] = 0
        if stage_mutation:
            request, query, published, code = stage_mutation
            lane = request * QUERIES + query
            stage_np[lane, 1] = published
            stage_np[lane, 2] = code

        errors_np = np.zeros((BATCH * QUERIES, QUERY_ERROR_STRIDE), dtype=np.uint32)
        errors_np[:, FINALIZE_EPOCH_WORD] = epoch
        if query_mutation:
            request, query, finalize_epoch = query_mutation
            errors_np[request * QUERIES + query, FINALIZE_EPOCH_WORD] = finalize_epoch

        finalize_canary = np.int32(0x5A5A5A5A)
        if name in ("stale_score_epoch", "stale_local_epoch", "finalize_all_empty_rows"):
            locations_np[:] = finalize_canary
        host_topk.view(torch.int32).numpy()[:] = topk_np
        host_locations.view(torch.int32).numpy()[:] = locations_np
        host_status.view(torch.int32).numpy().view(np.uint32).reshape(STAGE_LANES, 16)[:] = stage_np
        host_score_status.view(torch.int32).numpy().view(np.uint32).reshape(STAGE_LANES, 16)[:] = score_stage_np
        host_local_status.view(torch.int32).numpy().view(np.uint32).reshape(STAGE_LANES, 16)[:] = local_stage_np
        host_visible_lengths.view(torch.uint32).numpy().reshape(BATCH, QUERIES)[:] = visible_np
        host_query_errors.view(torch.int32).numpy().view(np.uint32).reshape(
            BATCH * QUERIES, QUERY_ERROR_STRIDE)[:] = errors_np

        # Copy synthetic completed upstream records. This intentionally bypasses
        # Score/Local/Global and Finalize; those are separate integration gates.
        dev_topk.copy_(host_topk, non_blocking=True)
        dev_locations.copy_(host_locations, non_blocking=True)
        dev_status.copy_(host_status, non_blocking=True)
        dev_score_status.copy_(host_score_status, non_blocking=True)
        dev_local_status.copy_(host_local_status, non_blocking=True)
        dev_visible_lengths.copy_(host_visible_lengths, non_blocking=True)
        dev_query_errors.copy_(host_query_errors, non_blocking=True)

        # First isolate H2D/ABI fixture correctness before blaming Candidate.
        # Read back the exact device inputs and pointer-bearing structs once.
        if name == "cross_query_dedup":
            stream.synchronize()
            topk_probe = dev_topk[0, 0, :4].cpu().tolist()
            locations_probe = dev_locations[0, 0, :4].cpu().tolist()
            assert topk_probe == [RESIDENT + 7, RESIDENT + 8, RESIDENT + 9, -1], (
                "device TopK fixture mismatch", topk_probe
            )
            assert locations_probe == [-1, -1, -1, -1], (
                "device Locations fixture mismatch", locations_probe
            )
            context_image = dev_context.cpu().numpy().tobytes()
            context_probe = RotatingContext.from_buffer_copy(context_image)
            assert context_probe.locations == dev_locations.data_ptr(), (
                "device Context.locations mismatch",
                hex(context_probe.locations), hex(dev_locations.data_ptr())
            )
            assert context_probe.shape.history == history
            assert context_probe.shape.tokenBytes == 656
            bindings_probe = dev_bindings.cpu().numpy().tolist()
            assert bindings_probe[9] == dev_topk.data_ptr()
            assert bindings_probe[14] == dev_context.data_ptr()
            assert bindings_probe[15] == dev_stream_args.data_ptr()
            stream_args_image = dev_stream_args.cpu().numpy().tobytes()
            stream_args_probe = StreamingArgs.from_buffer_copy(stream_args_image)
            assert stream_args_probe.queryErrors == dev_query_errors.data_ptr()
            assert stream_args_probe.queryBitmaps == dev_query_bitmaps.data_ptr()
            print(
                "PREFETCH_DEVICE_INPUT_PREFLIGHT_PASS",
                json.dumps({
                    "history": history,
                    "topk0": topk_probe,
                    "locations0": locations_probe,
                    "context_locations": hex(context_probe.locations),
                    "query_errors": hex(stream_args_probe.queryErrors),
                }),
                flush=True,
            )

        prefetch = NextgenPrefetchArgs()
        prefetch.context = dev_context.data_ptr()
        prefetch.global_topk_ids = dev_topk.data_ptr()
        prefetch.workspace = dev_workspace.data_ptr()
        prefetch.streaming_workspace = dev_stream_args.data_ptr()
        prefetch.finalize_bindings = dev_bindings.data_ptr()
        prefetch.magic = PREFETCH_MAGIC
        prefetch.abi_version = PREFETCH_ABI_VERSION
        prefetch.struct_bytes = ct.sizeof(NextgenPrefetchArgs)
        prefetch.expected_global_epoch = epoch
        prefetch.batch = BATCH
        prefetch.history = history
        prefetch.resident = RESIDENT
        prefetch.token_bytes = 656
        prefetch.topk_row_stride = TOPK
        prefetch.topk_k = TOPK
        prefetch.prefetch_limit = limit
        prefetch.candidate_capacity = TOPK
        prefetch.service_blocks = BATCH
        prefetch.wqe_bank_size = 256
        prefetch.workspace_bytes = workspace_bytes
        prefetch.global_stage_status = dev_status.data_ptr()
        prefetch.global_stage_status_bytes = STAGE_STATUS_BYTES
        prefetch.score_stage_status = dev_score_status.data_ptr()
        prefetch.score_stage_status_bytes = STAGE_STATUS_BYTES
        prefetch.local_stage_status = dev_local_status.data_ptr()
        prefetch.local_stage_status_bytes = STAGE_STATUS_BYTES
        prefetch.visible_lengths = dev_visible_lengths.data_ptr()
        prefetch.visible_lengths_bytes = BATCH * QUERIES * 4
        prefetch.flags = (PREFETCH_FLAG_VALIDATE_GLOBAL_STATUS |
                          PREFETCH_FLAG_VALIDATE_UPSTREAM_STATUS |
                          PREFETCH_FLAG_VALIDATE_VISIBLE_LENGTHS)
        ct.memmove(host_args.data_ptr(), ct.byref(prefetch), ct.sizeof(prefetch))

        stage_rc = api["stage_args"](
            ct.c_void_p(host_args.data_ptr()),
            ct.c_void_p(dev_args.data_ptr()),
            192,
            ct.c_void_p(stream.npu_stream),
        )
        assert stage_rc == 0, (name, "stage args", stage_rc)
        if name in ("stale_score_epoch", "stale_local_epoch", "finalize_all_empty_rows"):
            if name == "finalize_all_empty_rows":
                dev_query_bitmaps.view(torch.int32).fill_(0x5A5A5A5A)
                stream.synchronize()
            launch_rc = api["finalize_candidates"](
                ct.c_void_p(dev_bindings.data_ptr()),
                ct.c_void_p(dev_args.data_ptr()),
                ct.c_void_p(stream.npu_stream),
                ct.byref(shape),
                1,
            )
            assert launch_rc == 0, (name, "Finalize + Candidate launch", launch_rc)
        else:
            launch_rc = api["candidate_only"](
                ct.c_void_p(dev_args.data_ptr()),
                ct.c_void_p(dev_bindings.data_ptr()),
                ct.c_void_p(stream.npu_stream),
            )
            assert launch_rc == 0, (name, "candidate launch", launch_rc)
        stream.synchronize()

        if name in ("stale_score_epoch", "stale_local_epoch"):
            observed_locations = dev_locations.cpu().numpy()
            assert np.all(observed_locations == finalize_canary), (
                name, "Finalize must not modify Locations after failed upstream gate"
            )
            observed_errors = dev_query_errors.cpu().numpy().view(np.uint32)
            assert np.all(observed_errors[:, 0] == ERR_UPSTREAM_STAGE_INCOMPLETE), (
                name, "Finalize upstream error", observed_errors[:, 0].tolist()
            )
            assert np.all(observed_errors[:, FINALIZE_EPOCH_WORD] == 0), (
                name, "Finalize must not publish success epoch on failed upstream gate"
            )
            print("PREFETCH_FINALIZE_UPSTREAM_GATE_DEVICE_CASE_PASS",
                  history, name, flush=True)

        if name == "finalize_all_empty_rows":
            observed_locations = dev_locations.cpu().numpy().view(np.uint32)
            assert np.all(observed_locations == 0xFFFFFFFF), (
                name, "Empty Finalize must clear Locations to UINT32_MAX"
            )
            observed_bitmap = dev_query_bitmaps.view(torch.int32).cpu().numpy()
            assert np.all(observed_bitmap == 0), (
                name, "Empty Finalize must clear QueryBitmap"
            )
            observed_errors = dev_query_errors.cpu().numpy().view(np.uint32)
            assert np.all(observed_errors[:, 0] == 0), (
                name, "Empty Finalize query error", observed_errors[:, 0].tolist()
            )
            assert np.all(observed_errors[:, FINALIZE_EPOCH_WORD] == epoch), (
                name, "Empty Finalize completion epoch", observed_errors[:, FINALIZE_EPOCH_WORD].tolist()
            )
            print("PREFETCH_FINALIZE_EMPTY_ROW_DEVICE_CASE_PASS",
                  history, name, flush=True)

        workspace_image = dev_workspace.cpu().numpy().tobytes()
        observed = verify_workspace(
            np, workspace_image, header, epoch, expected, limit=limit
        )
        results.append({
            "case": name,
            "epoch": epoch,
            "prefetch_limit": limit,
            "requests": observed,
        })
        print("PREFETCH_CANDIDATE_DEVICE_CASE_PASS", history, name,
              json.dumps({"epoch": epoch, "limit": limit}), flush=True)

    return results, workspace_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert args.library.is_file()

    import numpy as np
    import torch
    import torch_npu
    import acl

    assert torch.npu.device_count() == 1
    physical_npu = int(os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "-1"))
    assert physical_npu in (0, 6, 7), physical_npu
    torch.npu.set_device(0)
    assert acl.get_soc_name() == "Ascend950DT_9582", acl.get_soc_name()
    properties = torch.npu.get_device_properties(0)
    assert properties.cube_core_num == 32 and properties.vector_core_num == 64, properties
    device = torch.device("npu:0")
    stream = torch.npu.current_stream(device)

    lib = ct.CDLL(str(args.library.resolve()))
    api = bind_library(lib)
    assert ct.sizeof(RotatingContext) == 352
    assert ct.sizeof(StreamingArgs) == 256
    assert ct.sizeof(NextgenPrefetchArgs) == 192
    assert ct.sizeof(PrefetchWorkspaceHeader) == 128

    results = {}
    sizes = {}
    for history, epoch_base in ((32768, 1001), (524288, 2001)):
        cases, workspace_bytes = run_history_suite(
            torch, np, lib, api, stream, device, history, epoch_base
        )
        results[str(history)] = cases
        sizes[str(history)] = workspace_bytes

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "PASS",
        "soc": acl.get_soc_name(),
        "physical_npu": physical_npu,
        "device_properties": str(properties),
        "torch_version": str(torch.__version__),
        "torch_npu_version": str(getattr(torch_npu, "__version__", "unknown")),
        "cann_root": os.environ.get("ASCEND_CANN_PACKAGE_PATH", ""),
        "batch": BATCH,
        "queries_per_request": QUERIES,
        "topk": TOPK,
        "history_workspace_bytes": sizes,
        "cases": results,
        "scope": (
            "A5 Candidate AIV runtime with synthetic Score/Local/Global StageStatus; "
            "stale Score/Local cases additionally execute the real Finalize+Candidate "
            "host wrapper and verify Locations canaries; no real Score/Local/Global "
            "producer kernels, WQE submission, Resolver, CQ, or performance claim"
        ),
        "library_sha256": hashlib.sha256(args.library.read_bytes()).hexdigest(),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("NEXTGEN_PREFETCH_P0_CANDIDATE_A5_RUNTIME_PASS", flush=True)


if __name__ == "__main__":
    main()
