#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""C6B-3A.3 production-object-graph preflight for the B16 NoWork Resolver fixture.

This test constructs the real KVAF Runtime lease/QueueView and the production
LIFetchBinding, DirectIndexUpdate and StreamingLIFetchForward objects. It then
checks their actual device pointer images and permitted aliases.

It does not call any KVIP/AscendC kernel entrypoint, submit WQEs, consume CQEs,
or execute Resolver. A four-block remote pool and a zero-valid placeholder
address table are sufficient because this stage only closes the Host/Device
object graph; the later NoWork Eager test must retain the candidate_count=0
guard before any address-table access.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python"))

BATCH = 16
QUERIES = 4
TOPK = 2048
RESIDENT = 16384
HISTORY = 131072
INDEX_HEADS = 32
AIC_COUNT = 32
WINDOWS = 1
FETCH_WORKERS_PER_QUERY = 4
KVAF_WORKERS = 40
QUEUE_VIEWS = KVAF_WORKERS * 2
TOKEN_BYTES = 656
BLOCK_TOKENS = 128
PREFETCH_LIMIT = 0
EPOCH = 1
PREFETCH_FLAGS = 1 | 2 | 4
PREFETCH_MAGIC = 0x50524631
PREFETCH_ABI_VERSION = 3
MAX_EVENTS = 10240


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def as_int(value) -> int:
    if isinstance(value, ct.c_void_p):
        return int(value.value or 0)
    return int(value)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def require_pointer(label: str, actual, expected) -> None:
    actual, expected = as_int(actual), as_int(expected)
    if actual != expected:
        raise RuntimeError(
            f"{label} pointer mismatch: actual=0x{actual:x}, expected=0x{expected:x}"
        )


def tensor_bytes(tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def tensor_record(name: str, tensor) -> dict:
    return {
        "name": name,
        "pointer": int(tensor.data_ptr()),
        "bytes": tensor_bytes(tensor),
        "alignment_mod_128": int(tensor.data_ptr() % 128),
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "contiguous": bool(tensor.is_contiguous()),
        "device": str(tensor.device),
    }


def check_tensor(name: str, tensor, *, alignment: int = 128, device_type: str = "npu") -> None:
    require(tensor is not None, f"{name} is missing")
    require(tensor.device.type == device_type, f"{name} is not on {device_type}: {tensor.device}")
    require(tensor.is_contiguous(), f"{name} is not contiguous")
    require(int(tensor.data_ptr()) != 0, f"{name} has a null pointer")
    require(int(tensor.data_ptr()) % alignment == 0,
            f"{name} is not {alignment}-byte aligned: 0x{int(tensor.data_ptr()):x}")


def check_disjoint_group(name: str, tensors: dict) -> dict:
    ranges = []
    for label, tensor in tensors.items():
        begin = int(tensor.data_ptr())
        size = tensor_bytes(tensor)
        require(size > 0, f"{name}.{label} has zero capacity")
        ranges.append((begin, begin + size, label))
    ranges.sort()
    for left, right in zip(ranges, ranges[1:]):
        if left[1] > right[0]:
            raise RuntimeError(
                f"Unexpected overlap in {name}: {left[2]} "
                f"[0x{left[0]:x},0x{left[1]:x}) / {right[2]} "
                f"[0x{right[0]:x},0x{right[1]:x})"
            )
    return {"name": name, "allocation_count": len(ranges), "overlap": False}


def stage_ctypes_struct(torch, np, abi_helper, value, device, alignment):
    raw = ct.string_at(ct.addressof(value), ct.sizeof(value))
    host = abi_helper.aligned_buffer(torch, len(raw), alignment, pin=True)
    host.numpy()[:] = np.frombuffer(raw, dtype=np.uint8)
    target = abi_helper.aligned_buffer(torch, len(raw), alignment, device=device)
    target.copy_(host, non_blocking=True)
    return target, host, raw


def create_urma_runtime(kvaf, get_kernel: Path, put_kernel: Path, device_id: int, workers: int):
    put = kvaf.PutExecutionConfig("urma", "aiv")
    get = kvaf.GetExecutionConfig("urma", "aiv", "direct")
    jetty_config = {"jettys": 2}
    return kvaf.NpuRuntime(
        batch_get_token_bytes=TOKEN_BYTES,
        batch_get_tokens_per_block=BLOCK_TOKENS,
        device_id=device_id,
        transport_mode="urma",
        default_put=put,
        default_get=get,
        put_resources=[
            (put, kvaf.ExecutionResources(
                cores=workers, kernel_path=str(put_kernel), **jetty_config
            ))
        ],
        get_resources=[
            (get, kvaf.ExecutionResources(
                cores=workers, kernel_path=str(get_kernel), **jetty_config
            ))
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--kvaf-root", type=Path, required=True)
    parser.add_argument("--kvaf-include", type=Path, required=True)
    parser.add_argument("--abi-manifest-dir", type=Path, required=True)
    parser.add_argument("--kvaf-server", default="127.0.0.1:28999")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    library = args.library.resolve()
    kvaf_root = args.kvaf_root.resolve()
    kvaf_include = args.kvaf_include.resolve()
    abi_directory = args.abi_manifest_dir.resolve()
    require(library.is_file(), f"KVIP bridge library missing: {library}")
    require(kvaf_root.is_dir(), f"KVAF root missing: {kvaf_root}")

    # Reuse the accepted KVAF c44b0d15 ABI evidence and ctypes definitions.
    # This keeps the fixture's ABI interpretation tied to the exact build header.
    import nextgen_prefetch_resolver_allocation_preflight as abi_helper

    kvaf_abi = abi_helper.verify_abi_evidence(abi_directory, kvaf_include)
    kvaf_head = subprocess.check_output(
        ["git", "-C", str(kvaf_root), "rev-parse", "HEAD"], text=True
    ).strip()
    require(kvaf_head == kvaf_abi["kvaf_commit"],
            f"KVAF root commit mismatch: {kvaf_head} != {kvaf_abi['kvaf_commit']}")

    build = kvaf_root / "build-npu"
    kvaf_python = build / "python"
    get_kernel = build / "bin/kvaf_execute_batch_get_kernels.o"
    put_kernel = build / "bin/kvaf_execute_batch_put_kernels.o"
    for path in (kvaf_python / "kvaf" / "__init__.py", get_kernel, put_kernel):
        require(path.is_file(), f"KVAF runtime dependency missing: {path}")

    sys.path.insert(0, str(kvaf_python))
    import numpy as np
    import torch
    import torch_npu  # noqa: F401
    import acl
    import kvaf
    kvaf_origin = Path(kvaf.__file__).resolve()
    require(kvaf_origin.is_relative_to(kvaf_python.resolve()),
            f"KVAF imported from unexpected package: {kvaf_origin}")

    if torch.npu.device_count() != 1:
        raise RuntimeError(f"Expected one visible NPU, got {torch.npu.device_count()}")
    physical_raw = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    if physical_raw:
        physical_ids = [int(item.strip()) for item in physical_raw.split(",") if item.strip()]
        if any(item not in (0, 6, 7) for item in physical_ids):
            raise RuntimeError(f"Unexpected physical NPU mapping: {physical_raw}")
    torch.npu.set_device(args.device)
    if acl.get_soc_name() != "Ascend950DT_9582":
        raise RuntimeError(f"Unexpected SoC: {acl.get_soc_name()}")
    properties = torch.npu.get_device_properties(args.device)
    if properties.cube_core_num != AIC_COUNT or properties.vector_core_num != 64:
        raise RuntimeError(f"Unexpected A5 core geometry: {properties}")

    device = torch.device(f"npu:{args.device}")
    stream = torch.npu.current_stream(device)
    lib, api = abi_helper.bind_library(library)
    if (int(api["args_bytes"]()), int(api["header_bytes"]()),
        int(api["stage_status_bytes"]())) != (192, 128, 4096):
        raise RuntimeError("KVIP NextGen Prefetch ABI sizes differ from the accepted ABI")

    from kvip.adapters.kvaf import KvafGetLease, KvafQueueView
    from kvip.cache.index_storage import IndexCacheStorage
    from kvip.operators.lifetch.binding import LIFetchBinding
    from kvip.operators.lifetch.geometry import final_aivs
    from kvip.operators.lifetch.index_update import DirectIndexUpdate
    from kvip.operators.lifetch.streaming import StreamingLIFetchForward
    from kvip.operators.lifetch.workspace import LIFetchWorkspace

    runtime = None
    lease = None
    keepalive = []
    report = None
    try:
        # A small real Runtime pool is sufficient to construct the live Entity,
        # QueueState and CoreStatus objects. No batch_put, access-table import,
        # BatchGet, WQE submission or CQ consumption is performed here.
        runtime = create_urma_runtime(
            kvaf, get_kernel, put_kernel, int(device.index or 0), KVAF_WORKERS
        )
        runtime.link_to(args.kvaf_server)
        block_bytes = BLOCK_TOKENS * TOKEN_BYTES
        runtime.initialize(4 * block_bytes, block_bytes)

        # Read back the effective KVAF main resource budget. The configured
        # 40-core / 2-Jetty layout is required by the 80-view KVIP resolver;
        # max_inflight_total remains KVAF's topology-selected default.
        execution = kvaf.GetExecutionConfig("urma", "aiv", "direct")
        effective_resources = runtime.get_execution_resources(execution)
        effective_cores = int(effective_resources.cores)
        effective_jettys = int(effective_resources.jettys)
        effective_inflight = effective_resources.max_inflight_total
        if effective_inflight is None:
            raise RuntimeError("KVAF main did not resolve max_inflight_total")
        effective_inflight = int(effective_inflight)
        require(effective_cores == KVAF_WORKERS,
                f"KVAF effective core count mismatch: {effective_cores}")
        require(effective_jettys == 2,
                f"KVAF effective Jetty count mismatch: {effective_jettys}")
        require(effective_inflight >= 2 * effective_cores,
                f"KVAF effective in-flight budget is too small: {effective_inflight}")

        # The registered output has the production [request, resident] stride.
        # It is real HBM registered with KVAF, not a synthetic Entity image.
        output = torch.empty((BATCH * RESIDENT, TOKEN_BYTES),
                             dtype=torch.uint8, device=device)
        # NoWork exits before reading the remote address table. Keep the table
        # shape valid and explicit, but mark every entry invalid for this stage.
        address_table = torch.zeros(
            (BATCH * (HISTORY // BLOCK_TOKENS),), dtype=torch.int64, device=device
        )
        address_valid = torch.zeros(address_table.shape, dtype=torch.uint8, device=device)
        lease = KvafGetLease(torch, runtime, library, output, stream)
        queue_view = KvafQueueView(lease, output, address_table, address_valid)
        queue_args = queue_view.build_device_args(library)

        required_queue_views = max(
            BATCH * (final_aivs(BATCH, "auto", AIC_COUNT, 4) + 1),
            2 * BATCH + 16,
        )
        require(required_queue_views == QUEUE_VIEWS == 80,
                f"Unexpected production queue requirement: {required_queue_views}")
        require(int(queue_view.context["worker_count"]) == KVAF_WORKERS,
                f"KVAF worker count mismatch: {queue_view.context['worker_count']}")
        require(int(queue_view.context["jettys_per_core"]) == 2,
                f"KVAF jetty count mismatch: {queue_view.context['jettys_per_core']}")
        require(queue_view.total_inflight_budget == effective_inflight,
                "KVAF QueueView budget differs from get_execution_resources()")
        expected_per_view = effective_inflight // QUEUE_VIEWS if effective_inflight else 0
        require(queue_view.per_view_max_inflight == expected_per_view,
                f"KVAF per-QueueView budget mismatch: {queue_view.per_view_max_inflight}")
        require(queue_view.per_view_max_inflight * QUEUE_VIEWS <= effective_inflight,
                "KVIP per-QueueView budgets exceed the KVAF global READ budget")
        require(tuple(queue_args.shape) == (QUEUE_VIEWS, kvaf_abi["args_size"]),
                f"KVAF Args shape mismatch: {tuple(queue_args.shape)}")
        require(queue_args.dtype == torch.uint8, f"Unexpected KVAF Args dtype: {queue_args.dtype}")
        require(tuple(queue_view.core_status.shape) ==
                (QUEUE_VIEWS, kvaf_abi["core_status_size"]),
                f"KVAF CoreStatus shape mismatch: {tuple(queue_view.core_status.shape)}")
        require(tuple(queue_view.descriptors.shape) == (4, 8192),
                f"KVAF descriptor scratch shape mismatch: {tuple(queue_view.descriptors.shape)}")
        for key, expected in (
            ("args", kvaf_abi["args_size"]),
            ("entity", kvaf_abi["entity_size"]),
            ("queue", kvaf_abi["queue_state_size"]),
            ("status", kvaf_abi["core_status_size"]),
        ):
            require(int(lease.sizes[key]) == int(expected),
                    f"KVAF {key} size mismatch: {lease.sizes[key]} != {expected}")
        require(int(lease.context["output_bytes"]) == tensor_bytes(output),
                "KVAF registered output byte size mismatch")
        require(int(lease.context["output_bytes"]) // TOKEN_BYTES == BATCH * RESIDENT,
                "KVAF registered output row count mismatch")

        # Verify the serialized QueueView Args produced by the real
        # owner.build_device_args() implementation, including every per-view
        # Entity/QueueState/CoreStatus pointer and the shared output pointer.
        queue_args_host = queue_args.detach().cpu().numpy()
        args_offsets = kvaf_abi["args_offsets"]
        queue_context = queue_view.context
        for queue in range(QUEUE_VIEWS):
            expected_fields = {
                "channel_entity": (
                    as_int(queue_context["device_channel_entity"])
                    + queue * int(lease.sizes["entity"])
                ),
                "queue_state": (
                    as_int(queue_context["device_queue_state"])
                    + queue * int(lease.sizes["queue"])
                ),
                "output": int(output.data_ptr()),
                "core_status": (
                    int(queue_view.core_status.data_ptr())
                    + queue * int(lease.sizes["status"])
                ),
            }
            row = queue_args_host[queue]
            for field, expected in expected_fields.items():
                offset = int(args_offsets[field])
                observed = int.from_bytes(row[offset:offset + 8].tobytes(), "little")
                if observed != expected:
                    raise RuntimeError(
                        f"KVAF Args[{queue}].{field} pointer mismatch: "
                        f"0x{observed:x} != 0x{expected:x}"
                    )
            budget_offset = int(args_offsets["batch_get_max_inflight_total"])
            observed_budget = int.from_bytes(
                row[budget_offset:budget_offset + 4].tobytes(), "little"
            )
            if observed_budget != queue_view.per_view_max_inflight:
                raise RuntimeError(
                    f"KVAF Args[{queue}].max_inflight_total mismatch: "
                    f"{observed_budget} != {queue_view.per_view_max_inflight}"
                )

        # Reuse the production LIFetch workspace, Index storage, rotating
        # binding and 28-word DirectIndexUpdate ABI.
        storage = IndexCacheStorage(torch, BATCH, HISTORY, RESIDENT, device)
        workspace = LIFetchWorkspace(
            torch, batch=BATCH, history=HISTORY, aics=AIC_COUNT,
            windows=WINDOWS, device=device, index_heads=INDEX_HEADS,
        )
        workspace.inputs.prepare([QUERIES] * BATCH, query_owners=list(range(BATCH)))
        workspace.allocate_rotation(
            torch, batch=BATCH, history=HISTORY, resident=RESIDENT,
            aics=AIC_COUNT, windows=WINDOWS, status_bytes=lease.sizes["status"],
        )
        arguments = workspace.arguments(storage)
        query_ends = workspace.inputs.query_ends.view(BATCH, QUERIES)
        rotating = LIFetchBinding(
            torch, library, arguments, queue_view,
            batch=BATCH, history=HISTORY, resident=RESIDENT,
            prefetch_limit=PREFETCH_LIMIT, prefetch_rank_start=1024,
            intermediate_fetches=WINDOWS, aic_count=AIC_COUNT, final_workers=4,
            token_bytes=TOKEN_BYTES, query_ends=query_ends,
            hot_valid=storage.hot_valid, row_owners=workspace.inputs.row_owners,
            token_addresses=storage.addresses, output_stride=RESIDENT,
            scratch=workspace.scratch,
        )
        require(tuple(rotating.rows.shape) == (BATCH, 256),
                f"Rows shape mismatch: {tuple(rotating.rows.shape)}")
        require(tuple(rotating.mapping.shape) == (BATCH, HISTORY),
                f"Mapping shape mismatch: {tuple(rotating.mapping.shape)}")
        require(tuple(rotating.lru_slots.shape) == (BATCH, TOPK),
                f"LruSlots shape mismatch: {tuple(rotating.lru_slots.shape)}")
        require(tensor_bytes(rotating.final_status) ==
                BATCH * 2 * int(lease.sizes["status"]),
                "FinalStatus must use the live KVAF status_bytes")

        update_status = torch.zeros((BATCH,), dtype=torch.int32, device=device)
        update_outputs = torch.zeros(
            (2, BATCH * QUERIES, 1, TOPK), dtype=torch.int32, device=device
        )
        update = DirectIndexUpdate(
            torch, keys=storage.keys, scales=storage.scales,
            addresses=storage.addresses, logical_ids=storage.logical_ids,
            row_owners=workspace.inputs.row_owners, rotating=rotating,
            status=update_status, query_inputs=workspace.inputs,
            outputs=update_outputs,
        )
        require(update.bindings.numel() == 28,
                f"DirectIndexUpdate binding count mismatch: {update.bindings.numel()}")

        # StreamingLIFetchForward intentionally owns a live Context image
        # separate from the completed rotating buffers for this URMA path.
        # Do not set rotating.lease here: that would bypass its live/completed
        # publication bridge and would test a different object graph.
        streaming = StreamingLIFetchForward(
            rotating, update, torch, PREFETCH_LIMIT,
            fused_final=True, q_workers=FETCH_WORKERS_PER_QUERY,
        )
        require(streaming.resolver_cores == 3, "Unexpected Streaming Resolver core count")
        require(streaming.workspace.numel() == 256,
                f"Streaming Args bytes mismatch: {streaming.workspace.numel()}")
        require(streaming.bindings.numel() == 16,
                f"Finalize binding count mismatch: {streaming.bindings.numel()}")
        require(streaming._context.data_ptr() != rotating.context.data_ptr(),
                "URMA live Context must be a distinct image from completed Context")

        # All 64 queries are prepared as Empty for the upcoming NoWork case.
        # This stage only prepares and inspects the object graph; it does not
        # launch Finalize or Candidate.
        query_ends.zero_()
        streaming.query_bitmaps.zero_()
        streaming.query_errors.zero_()
        global_topk_ids = arguments[9]
        visible_lengths = rotating.query_ends

        # Allocate the real NextGen Prefetch Workspace layout through the
        # exported host helper, then stage its header and Args descriptor.
        host_header = abi_helper.aligned_buffer(torch, 128, 128, pin=True)
        layout_rc = api["layout"](
            BATCH, HISTORY, TOPK, ct.c_void_p(host_header.data_ptr()), 128
        )
        if layout_rc != 0:
            raise RuntimeError(f"Prefetch Workspace layout helper failed: {layout_rc}")
        header = abi_helper.PrefetchWorkspaceHeader.from_buffer_copy(
            ct.string_at(host_header.data_ptr(), 128)
        )
        require(header.total_bytes > 128 and header.total_bytes % 128 == 0,
                f"Invalid Prefetch Workspace capacity: {header.total_bytes}")
        require(header.validation_status == 0,
                "Prefetch Workspace must remain NotRun before Candidate")
        prefetch_workspace = torch.zeros(
            (int(header.total_bytes),), dtype=torch.uint8, device=device
        )
        prefetch_workspace[:128].copy_(host_header, non_blocking=True)

        stage_shape = (64, 16)
        global_stage_status = torch.zeros(stage_shape, dtype=torch.int32, device=device)
        score_stage_status = torch.zeros(stage_shape, dtype=torch.int32, device=device)
        local_stage_status = torch.zeros(stage_shape, dtype=torch.int32, device=device)
        global_stage_status[:, 0].fill_(EPOCH)
        score_stage_status[:, 0].fill_(EPOCH)
        local_stage_status[:, 0].fill_(EPOCH)

        prefetch = abi_helper.NextgenPrefetchArgs()
        prefetch.context = int(streaming._context.data_ptr())
        prefetch.global_topk_ids = int(global_topk_ids.data_ptr())
        prefetch.workspace = int(prefetch_workspace.data_ptr())
        prefetch.streaming_workspace = int(streaming.workspace.data_ptr())
        prefetch.finalize_bindings = int(streaming.bindings.data_ptr())
        prefetch.magic = PREFETCH_MAGIC
        prefetch.abi_version = PREFETCH_ABI_VERSION
        prefetch.struct_bytes = ct.sizeof(abi_helper.NextgenPrefetchArgs)
        prefetch.expected_global_epoch = EPOCH
        prefetch.batch, prefetch.history, prefetch.resident = BATCH, HISTORY, RESIDENT
        prefetch.token_bytes = TOKEN_BYTES
        prefetch.topk_row_stride = TOPK
        prefetch.topk_k = TOPK
        prefetch.prefetch_limit = PREFETCH_LIMIT
        prefetch.candidate_capacity = TOPK
        prefetch.service_blocks = BATCH
        prefetch.wqe_bank_size = 256
        prefetch.flags = PREFETCH_FLAGS
        prefetch.workspace_bytes = int(header.total_bytes)
        prefetch.global_stage_status = int(global_stage_status.data_ptr())
        prefetch.global_stage_status_bytes = 4096
        prefetch.score_stage_status = int(score_stage_status.data_ptr())
        prefetch.score_stage_status_bytes = 4096
        prefetch.local_stage_status = int(local_stage_status.data_ptr())
        prefetch.local_stage_status_bytes = 4096
        prefetch.visible_lengths = int(visible_lengths.data_ptr())
        prefetch.visible_lengths_bytes = BATCH * QUERIES * 4
        device_prefetch_args, host_prefetch_args, prefetch_image = stage_ctypes_struct(
            torch, np, abi_helper, prefetch, device, 64
        )

        # Check ABI-critical buffers for their required device, contiguity and alignment.
        aligned_tensors = [
            ("KVAF output", output, 128),
            ("KVAF address table", address_table, 128),
            ("KVAF address validity", address_valid, 128),
            ("KVAF Args", queue_args, 64),
            ("KVAF CoreStatus", queue_view.core_status, 128),
            ("KVAF descriptors", queue_view.descriptors, 128),
            ("Context", streaming._context, 128),
            ("Rows", rotating.rows, 128),
            ("Mapping", rotating.mapping, 128),
            ("LruSlots", rotating.lru_slots, 128),
            ("FinalStatus", rotating.final_status, 128),
            ("FinalPosts", rotating.final_posts, 128),
            ("PrefetchStatus", rotating.prefetch_status, 128),
            ("Streaming Args", streaming.workspace, 128),
            ("Streaming bindings", streaming.bindings, 8),
            ("IndexUpdate bindings", update.bindings, 8),
            ("Prefetch Workspace", prefetch_workspace, 128),
            ("Prefetch Args", device_prefetch_args, 64),
            ("Global StageStatus", global_stage_status, 64),
            ("Score StageStatus", score_stage_status, 64),
            ("Local StageStatus", local_stage_status, 64),
            ("Global TopK IDs", global_topk_ids, 128),
            ("Visible lengths", visible_lengths, 4),
        ]
        for label, tensor, alignment in aligned_tensors:
            check_tensor(label, tensor, alignment=alignment)

        check_disjoint_group("PrefixAndWindowStorage", {
            "prefix_storage": workspace.prefix_storage,
            "window_topk_storage": rotating.window_topk_storage,
        })

        # Fence all H2D setup before reading back pointer images.
        torch.npu.synchronize(device)

        context_image = bytes(streaming._context.detach().cpu().numpy().tobytes())
        context = abi_helper.RotatingContext.from_buffer_copy(context_image)
        stream_image = bytes(streaming.workspace.detach().cpu().numpy().tobytes())
        stream_args = abi_helper.StreamingArgs.from_buffer_copy(stream_image)
        update_words = update.bindings.detach().cpu().numpy().view(np.uint64).tolist()
        finalize_words = streaming.bindings.detach().cpu().numpy().view(np.uint64).tolist()
        observed_prefetch_image = bytes(device_prefetch_args.detach().cpu().numpy().tobytes())
        observed_header = bytes(prefetch_workspace[:128].detach().cpu().numpy().tobytes())

        # Context pointer image: the live fields point to the Streaming-owned
        # live buffers; completed buffers remain separate and are explicitly
        # carried in StreamingArgs.
        context_checks = {
            "progress": (context.progress, rotating.progress.data_ptr()),
            "rows": (context.rows, streaming._live_rows.data_ptr()),
            "mapping": (context.mapping, streaming._live_mapping.data_ptr()),
            "locations": (context.locations, rotating.locations.data_ptr()),
            "events": (context.events, streaming._live_events.data_ptr()),
            "selected": (context.selected, global_topk_ids.data_ptr()),
            "owners": (context.owners, rotating.owners.data_ptr()),
            "args": (context.args, queue_args.data_ptr()),
            "sourceBlocks": (context.sourceBlocks, rotating.blocks.data_ptr()),
            "sourceOffsets": (context.sourceOffsets, rotating.offsets.data_ptr()),
            "destinations": (context.destinations, rotating.destinations.data_ptr()),
            "count": (context.count, rotating.count.data_ptr()),
            "rowStatus": (context.rowStatus, rotating.row_status.data_ptr()),
            "finalStatus": (context.finalStatus, rotating.final_status.data_ptr()),
            "lruSlots": (context.lruSlots, rotating.lru_slots.data_ptr()),
            "reservedHot": (context.reservedHot, rotating.reserved_hot.data_ptr()),
            "changes": (context.changes, rotating.changes.data_ptr()),
            "queryEnds": (context.queryEnds, visible_lengths.data_ptr()),
            "fallbackAddresses": (context.fallbackAddresses, rotating.fallback_addresses.data_ptr()),
            "fallbackValid": (context.fallbackValid, rotating.fallback_valid.data_ptr()),
            "hotValid": (context.hotValid, rotating.hot_valid.data_ptr()),
            "rowOwners": (context.rowOwners, rotating.row_owners.data_ptr()),
            "tokenAddresses": (context.tokenAddresses, storage.addresses.data_ptr()),
            "changeSlots": (context.changeSlots, rotating.change_slots.data_ptr()),
            "changeCount": (context.changeCount, rotating.change_count.data_ptr()),
            "incremental": (context.incremental, rotating.incremental.data_ptr()),
            "mappingJournal": (context.mappingJournal, streaming._live_journal.data_ptr()),
        }
        for label, (actual, expected) in context_checks.items():
            require_pointer(f"Context.{label}", actual, expected)
        require_pointer(
            "Context.hits",
            context.hits,
            arguments[13].data_ptr() + BATCH * (4 * TOPK * 6 + 1024),
        )
        require_pointer(
            "Context.rowAddressBase",
            context.rowAddressBase,
            arguments[13].data_ptr() + BATCH * (4 * TOPK * 6 + 1024 + 8 * HISTORY),
        )
        require(context.prefetchLimit == PREFETCH_LIMIT,
                f"Context prefetchLimit mismatch: {context.prefetchLimit}")
        require(context.windowLimit == 1,
                f"Context windowLimit mismatch: {context.windowLimit}")
        require(context.outputStride == RESIDENT,
                f"Context outputStride mismatch: {context.outputStride}")
        require(
            ct.string_at(ct.addressof(context.shape), ct.sizeof(context.shape))
            == ct.string_at(ct.addressof(rotating.runtime_shape), ct.sizeof(rotating.runtime_shape)),
            "Context RuntimeShape image differs from the production binding",
        )

        # Context interior pointers and view aliases are checked against their
        # true owning allocation, not treated as independent allocations.
        prefix_begin = int(arguments[13].data_ptr())
        prefix_end = prefix_begin + tensor_bytes(arguments[13])
        for label, pointer in (
            ("Context.hits", int(context.hits)),
            ("Context.rowAddressBase", int(context.rowAddressBase)),
        ):
            require(prefix_begin <= pointer < prefix_end,
                    f"{label} is outside Prefix Storage")
        window_begin = int(rotating.window_topk_storage.data_ptr())
        window_end = window_begin + tensor_bytes(rotating.window_topk_storage)
        incremental_begin = int(context.incremental)
        require(window_begin <= incremental_begin < window_end,
                "Context.incremental is outside Window TopK Storage")
        final_posts_expected = int(rotating.owners.data_ptr()) + int(rotating.runtime_shape.finalPostOffset)
        require_pointer("FinalPosts view", rotating.final_posts.data_ptr(), final_posts_expected)
        require_pointer("PrefetchStatus view", rotating.prefetch_status.data_ptr(),
                        queue_view.core_status.data_ptr())

        # Streaming Args pointer image includes both live and completed
        # publication buffers. These must not be collapsed into one allocation.
        streaming_checks = {
            "context": (stream_args.context, streaming._context.data_ptr()),
            "keys": (stream_args.keys, storage.keys.data_ptr()),
            "scales": (stream_args.scales, storage.scales.data_ptr()),
            "addresses": (stream_args.addresses, storage.addresses.data_ptr()),
            "logical": (stream_args.logical, storage.logical_ids.data_ptr()),
            "valid": (stream_args.valid, rotating.hot_valid.data_ptr()),
            "flags": (stream_args.flags, streaming._live_flags.data_ptr()),
            "eventsSrc": (stream_args.eventsSrc, streaming.events_src.data_ptr()),
            "eventsDst": (stream_args.eventsDst, streaming.events_dst.data_ptr()),
            "workerStatus": (stream_args.workerStatus, streaming.worker_status.data_ptr()),
            "times": (stream_args.times, streaming.times.data_ptr()),
            "queryBitmaps": (stream_args.queryBitmaps, streaming.query_bitmaps.data_ptr()),
            "queryErrors": (stream_args.queryErrors, streaming.query_errors.data_ptr()),
            "updateBindings": (stream_args.updateBindings, update.bindings.data_ptr()),
            "denseShadow": (stream_args.denseShadow, streaming.dense_shadow.data_ptr()),
            "packedFetch": (stream_args.packedFetch, streaming.packed_fetch.data_ptr()),
            "completedFlags": (stream_args.completedFlags, streaming.flags.data_ptr()),
            "liveCount": (stream_args.liveCount, streaming._live_count.data_ptr()),
            "completedRows": (stream_args.completedRows, rotating.rows.data_ptr()),
            "completedEvents": (stream_args.completedEvents, rotating.events.data_ptr()),
            "completedMapping": (stream_args.completedMapping, rotating.mapping.data_ptr()),
            "completedJournal": (stream_args.completedJournal, rotating.mapping_journal.data_ptr()),
        }
        for label, (actual, expected) in streaming_checks.items():
            require_pointer(f"StreamingArgs.{label}", actual, expected)
        require(stream_args.history == HISTORY and stream_args.resident == RESIDENT,
                "Streaming Args history/resident mismatch")
        require(stream_args.prefetchCount == (FETCH_WORKERS_PER_QUERY << 16),
                f"Streaming Args prefetchCount mismatch: {stream_args.prefetchCount}")
        require(stream_args.maxEvents == MAX_EVENTS,
                f"Streaming Args maxEvents mismatch: {stream_args.maxEvents}")

        # DirectIndexUpdate is the production 28-word pointer ABI, not a
        # manually reconstructed list of placeholder pointers.
        update_checks = {
            0: storage.keys.data_ptr(),
            1: storage.scales.data_ptr(),
            2: storage.addresses.data_ptr(),
            3: storage.logical_ids.data_ptr(),
            4: rotating.change_slots.data_ptr(),
            5: rotating.changes.data_ptr(),
            6: update.status.data_ptr(),
            8: rotating.rows.data_ptr(),
            9: workspace.inputs.row_owners.data_ptr(),
            10: rotating.row_status.data_ptr(),
            11: rotating.final_posts.data_ptr(),
            12: rotating.prefetch_status.data_ptr(),
            13: rotating.final_status.data_ptr(),
            16: rotating.hot_valid.data_ptr(),
            18: global_topk_ids.data_ptr(),
            19: rotating.locations.data_ptr(),
            20: workspace.inputs.unpack_indices.data_ptr(),
            21: workspace.inputs.output_valid.data_ptr(),
            22: update.logical_output.data_ptr(),
            23: update.slot_output.data_ptr(),
            26: rotating.change_count.data_ptr(),
        }
        for index, expected in update_checks.items():
            require_pointer(f"DirectIndexUpdate[{index}]", update_words[index], expected)
        require(update_words[7] == HISTORY, "DirectIndexUpdate address stride mismatch")
        require(update_words[14] == 4, "DirectIndexUpdate FinalWorkers mismatch")
        require(update_words[15] == int(lease.sizes["status"]),
                "DirectIndexUpdate status_bytes mismatch")
        require(update_words[24] == HISTORY and update_words[25] == RESIDENT,
                "DirectIndexUpdate history/resident mismatch")
        require(update_words[17] == 0 and update_words[27] == 0,
                "Reserved DirectIndexUpdate Plan/Work fields must be null")

        # The 16-word Finalize binding image is the exact one used by the
        # Streaming object; its final two entries must point at live Context
        # and Streaming Args, not the pre-Streaming copies.
        require_pointer("FinalizeBindings[14]", finalize_words[14], streaming._context.data_ptr())
        require_pointer("FinalizeBindings[15]", finalize_words[15], streaming.workspace.data_ptr())
        require_pointer("NextgenArgs.context", prefetch.context, streaming._context.data_ptr())
        require_pointer("NextgenArgs.global_topk_ids", prefetch.global_topk_ids,
                        global_topk_ids.data_ptr())
        require_pointer("NextgenArgs.workspace", prefetch.workspace, prefetch_workspace.data_ptr())
        require_pointer("NextgenArgs.streaming_workspace", prefetch.streaming_workspace,
                        streaming.workspace.data_ptr())
        require_pointer("NextgenArgs.finalize_bindings", prefetch.finalize_bindings,
                        streaming.bindings.data_ptr())
        require_pointer("NextgenArgs.global_stage_status", prefetch.global_stage_status,
                        global_stage_status.data_ptr())
        require_pointer("NextgenArgs.score_stage_status", prefetch.score_stage_status,
                        score_stage_status.data_ptr())
        require_pointer("NextgenArgs.local_stage_status", prefetch.local_stage_status,
                        local_stage_status.data_ptr())
        require_pointer("NextgenArgs.visible_lengths", prefetch.visible_lengths,
                        visible_lengths.data_ptr())
        require(prefetch.prefetch_limit == PREFETCH_LIMIT,
                "Nextgen Prefetch budget mismatch")
        require(prefetch.workspace_bytes == header.total_bytes,
                "Nextgen Prefetch Workspace byte capacity mismatch")
        require(prefetch.visible_lengths_bytes == BATCH * QUERIES * 4,
                "Nextgen visible-length capacity mismatch")
        require(observed_prefetch_image == prefetch_image,
                "Staged Nextgen Prefetch Args image differs from host ABI image")
        require(observed_header == ct.string_at(host_header.data_ptr(), 128),
                "Staged Prefetch Workspace header image differs from host ABI image")

        # Critical independent Context buffers must never alias. Other views
        # are recorded in the explicit whitelist below.
        critical_context = {
            "Rows": rotating.rows,
            "Mapping": rotating.mapping,
            "LruSlots": rotating.lru_slots,
        }
        check_disjoint_group("Rows-Mapping-LruSlots", critical_context)
        require(len({int(t.data_ptr()) for t in critical_context.values()}) == 3,
                "Rows/Mapping/LruSlots pointer alias detected")

        disjoint_groups = [
            check_disjoint_group("RotatingScratch", workspace.scratch),
            check_disjoint_group("IndexStorage", {
                "keys": storage.keys, "scales": storage.scales,
                "addresses": storage.addresses, "identity": storage.identity,
                "logical_ids": storage.logical_ids, "hot_valid": storage.hot_valid,
            }),
            check_disjoint_group("StreamingOwned", {
                "flags": streaming.flags, "live_flags": streaming._live_flags,
                "events_src": streaming.events_src, "events_dst": streaming.events_dst,
                "worker_status": streaming.worker_status, "times": streaming.times,
                "query_bitmaps": streaming.query_bitmaps, "query_errors": streaming.query_errors,
                "dense_shadow": streaming.dense_shadow, "packed_fetch": streaming.packed_fetch,
                "live_count": streaming._live_count, "live_rows": streaming._live_rows,
                "live_events": streaming._live_events, "live_mapping": streaming._live_mapping,
                "live_journal": streaming._live_journal,
            }),
            check_disjoint_group("KVAFQueueViewOwned", {
                "output": output, "address_table": address_table,
                "address_valid": address_valid, "core_status": queue_view.core_status,
                "descriptors": queue_view.descriptors, "device_args": queue_args,
            }),
            check_disjoint_group("PrefetchOwned", {
                "workspace": prefetch_workspace, "device_args": device_prefetch_args,
                "global_stage_status": global_stage_status,
                "score_stage_status": score_stage_status,
                "local_stage_status": local_stage_status,
            }),
        ]

        # All buffers that remain live through the last pointer-image check.
        keepalive.extend([
            output, address_table, address_valid, queue_args, queue_view.core_status,
            queue_view.descriptors, storage.keys, storage.scales, storage.addresses,
            storage.identity, storage.logical_ids, storage.hot_valid,
            *workspace.scratch.values(), workspace.prefix_storage, workspace.compute,
            workspace.topk, workspace.inputs.query, workspace.inputs.weights,
            workspace.inputs.scale, workspace.inputs.block_table, workspace.inputs.query_ends,
            workspace.inputs.row_owners, update.bindings, update.logical_output,
            update.slot_output, streaming.workspace, streaming.bindings,
            streaming._context, streaming.flags, streaming._live_flags,
            streaming.events_src, streaming.events_dst, streaming.worker_status,
            streaming.times, streaming.query_bitmaps, streaming.query_errors,
            streaming.dense_shadow, streaming.packed_fetch, streaming._live_count,
            streaming._live_rows, streaming._live_events, streaming._live_mapping,
            streaming._live_journal, prefetch_workspace, device_prefetch_args,
            global_stage_status, score_stage_status, local_stage_status,
            host_header, host_prefetch_args,
        ])
        torch.npu.synchronize(device)

        allocations = [
            tensor_record("kvaf.output", output),
            tensor_record("kvaf.address_table_placeholder", address_table),
            tensor_record("kvaf.address_valid_placeholder", address_valid),
            tensor_record("kvaf.args_80x112", queue_args),
            tensor_record("kvaf.core_status_80x1216", queue_view.core_status),
            tensor_record("kvaf.descriptors_4x8192", queue_view.descriptors),
            tensor_record("context.completed.rows", rotating.rows),
            tensor_record("context.live.rows", streaming._live_rows),
            tensor_record("context.live.mapping", streaming._live_mapping),
            tensor_record("context.completed.mapping", rotating.mapping),
            tensor_record("context.lru_slots", rotating.lru_slots),
            tensor_record("context.final_status", rotating.final_status),
            tensor_record("index.keys", storage.keys),
            tensor_record("index.scales", storage.scales),
            tensor_record("index.addresses", storage.addresses),
            tensor_record("index.logical_ids", storage.logical_ids),
            tensor_record("streaming.args", streaming.workspace),
            tensor_record("streaming.bindings", streaming.bindings),
            tensor_record("update.bindings", update.bindings),
            tensor_record("prefetch.workspace", prefetch_workspace),
            tensor_record("prefetch.args", device_prefetch_args),
            tensor_record("stage.global", global_stage_status),
            tensor_record("stage.score", score_stage_status),
            tensor_record("stage.local", local_stage_status),
        ]
        report = {
            "status": "PASS",
            "stage": "C6B-3A.3_LIVE_PRODUCTION_OBJECT_GRAPH",
            "repository": str(ROOT),
            "repository_head": subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
            ).strip(),
            "kvaf_root": str(kvaf_root),
            "kvaf_commit": kvaf_head,
            "kvaf_header_sha256": kvaf_abi["kvaf_header_sha256"],
            "kvaf_server": args.kvaf_server,
            "soc": acl.get_soc_name(),
            "device": args.device,
            "geometry": {
                "batch": BATCH, "queries_per_request": QUERIES,
                "total_queries": BATCH * QUERIES, "history": HISTORY,
                "resident": RESIDENT, "index_heads": INDEX_HEADS,
                "aic_count": AIC_COUNT, "windows": WINDOWS,
                "final_workers": 4, "fetch_workers_per_query": FETCH_WORKERS_PER_QUERY,
                "prefetch_limit": PREFETCH_LIMIT,
            },
            "kvaf": {
                "worker_count": int(queue_view.context["worker_count"]),
                "jettys_per_core": int(queue_view.context["jettys_per_core"]),
                "effective_resources": {
                    "cores": effective_cores,
                    "jettys": effective_jettys,
                    "max_inflight_total": effective_inflight,
                    "request_capacity": int(effective_resources.request_capacity),
                },
                "required_queue_views": required_queue_views,
                "actual_queue_views": int(queue_args.shape[0]),
                "args_size": int(lease.sizes["args"]),
                "entity_size": int(lease.sizes["entity"]),
                "queue_state_size": int(lease.sizes["queue"]),
                "status_size": int(lease.sizes["status"]),
                "core_status_shape": list(queue_view.core_status.shape),
                "output_bytes": tensor_bytes(output),
                "output_rows": int(lease.context["output_bytes"]) // TOKEN_BYTES,
                "remote_pool_blocks": 4,
                "queue_args_pointer_images_checked": QUEUE_VIEWS * 4,
                "queue_view_inflight_budget": {
                    "global_max_inflight_total": effective_inflight,
                    "per_view_max_inflight": int(queue_view.per_view_max_inflight),
                    "queue_views": QUEUE_VIEWS,
                    "aggregate_max_inflight_total": (
                        QUEUE_VIEWS * int(queue_view.per_view_max_inflight)
                    ),
                },
                "address_table": "full-shape zero-valid placeholder; not dereferenced by this preflight",
            },
            "abi": {
                "context_bytes": ct.sizeof(abi_helper.RotatingContext),
                "streaming_args_bytes": ct.sizeof(abi_helper.StreamingArgs),
                "update_binding_words": int(update.bindings.numel()),
                "finalize_binding_words": int(streaming.bindings.numel()),
                "prefetch_args_bytes": ct.sizeof(abi_helper.NextgenPrefetchArgs),
                "prefetch_workspace_bytes": int(header.total_bytes),
                "final_status_bytes": tensor_bytes(rotating.final_status),
            },
            "object_pointers": {
                "context": int(streaming._context.data_ptr()),
                "streaming_workspace": int(streaming.workspace.data_ptr()),
                "finalize_bindings": int(streaming.bindings.data_ptr()),
                "update_bindings": int(update.bindings.data_ptr()),
                "kvaf_args": int(queue_args.data_ptr()),
                "prefetch_workspace": int(prefetch_workspace.data_ptr()),
                "prefetch_args": int(device_prefetch_args.data_ptr()),
            },
            "context_alias_whitelist": [
                "Streaming Context is a distinct clone; live rows/mapping/events/journal point to Streaming-owned buffers.",
                "completed rows/mapping/events/journal remain separate rotating buffers carried in StreamingArgs.",
                "Context.hits and Context.rowAddressBase are interior pointers into Prefix Storage.",
                "Context.incremental is a view into Window TopK Storage.",
                "rotating.final_posts is a view into Owners at RuntimeShape.finalPostOffset.",
                "rotating.prefetch_status is a view into KVAF QueueView CoreStatus.",
                "rotating.hot_valid aliases IndexCacheStorage.hot_valid.",
                "rotating.query_ends aliases QueryInputs.query_ends.",
                "rotating.row_owners aliases QueryInputs.row_owners.",
                "Finalize binding words 14/15 point to Streaming Context/Args.",
            ],
            "disjoint_groups": disjoint_groups,
            "allocations": allocations,
            "initial_state": {
                "visible_lengths": "all 64 query rows set to zero",
                "query_bitmaps": "zeroed",
                "query_errors": "zeroed",
                "stage_status": "expected_epoch=1; published_epoch=0; NotRun",
                "prefetch_workspace": "zero payload with host-computed ABI header; validation_status=NotRun",
                "candidate_count": "zero-initialized workspace state; Candidate has not run",
                "kvaf_core_status": "real QueueView-owned zero-initialized CoreStatus",
                "queue_state": "real Runtime-owned QueueState; no WQE submitted",
            },
            "kernel_entrypoints_invoked": [],
            "wqe_submissions": 0,
            "cq_consumptions": 0,
            "kvip_operator_kernel_launches": 0,
            "torch_npu_tensor_ops_may_launch_runtime_kernels": True,
            "device_actions": [
                "real KVAF Runtime link/initialize",
                "real KVAF Get lease and output registration",
                "production KvafQueueView.build_device_args",
                "production LIFetchBinding/DirectIndexUpdate/StreamingLIFetchForward construction",
                "NPU allocations and tensor initialization",
                "pinned-host-to-device ABI header/Args copies",
                "PyTorch NPU tensor initialization may dispatch runtime kernels",
                "stream synchronization and pointer-image readback",
            ],
            "scope": (
                "Production Host/Device object graph preflight only. No KVIP or AscendC "
                "operator kernel entrypoint, Finalize, Candidate, Prefetch Service, Resolver, WQE "
                "submission or CQ consumption was invoked. PyTorch tensor initialization "
                "and copies may dispatch NPU runtime kernels; no KVIP operator entrypoint "
                "was invoked. The remote address table is "
                "intentionally all-invalid because this fixture must take candidate_count=0. "
                "This is not a NoWork Resolver Eager PASS or real transport PASS."
            ),
            "library_sha256": sha256_file(library),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        # No WQE is submitted by this script. Close the output lease before
        # shutting down the Runtime so its registered HBM and queue resources
        # are released in the same order as the production adapter.
        if lease is not None and not lease.closed:
            lease.close()
        if runtime is not None:
            runtime.shutdown()

    # Emit PASS markers only after the KVAF lease and Runtime close cleanly.
    print("C6B3A_LIVE_KVAF_OWNER_PASS", flush=True)
    print("C6B3A_PRODUCTION_LIFETCH_BINDING_PASS", flush=True)
    print("C6B3A_STREAMING_WORKSPACE_POINTER_PASS", flush=True)
    print("C6B3A_CONTEXT_ALIAS_AUDIT_PASS", flush=True)
    print("C6B3A_NO_KVIP_KERNEL_ENTRYPOINT=1", flush=True)
    print("NEXTGEN_PREFETCH_C6B3A3_LIVE_OBJECT_GRAPH_PASS", flush=True)
    print(f"REPORT={args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
