#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""C6B-3A.2 Host Fixture Allocation Preflight.

Allocates the complete B16/H131072 NoWork fixture, builds and stages its
host-side pointer images, and validates capacity/alignment/alias contracts.
Only NPU allocations, pinned-host staging copies and stream synchronization
are used. No KVIP/AscendC kernel entrypoint is called.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path

BATCH = 16
QUERIES = 4
TOPK = 2048
RESIDENT = 16384
HISTORY = 131072
TOKEN_BYTES = 656
WORKERS = 4
MAX_EVENTS = 10240
PREFETCH_LIMIT = 2048
EPOCH = 1

PREFETCH_MAGIC = 0x50524631
PREFETCH_ABI_VERSION = 3
PREFETCH_FLAGS = 1 | 2 | 4

EXPECTED_KVAF_COMMIT = "c44b0d15f79114f8f7f7855f28d78836b9fbda87"
EXPECTED_KVAF_HEADER_SHA256 = "be1a368e764f19679b5a0b9725bbb64c46b02523f180ea5b5ed9c142f3cc06b8"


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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_key_values(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key.strip()] = value.strip()
    return result


def verify_abi_evidence(directory: Path, kvaf_include: Path) -> dict:
    layout = directory / "abi-layout.txt"
    identity_path = directory / "source-identity.txt"
    evidence = directory / "evidence-sha256.txt"
    for path in (layout, identity_path, evidence):
        if not path.is_file():
            raise RuntimeError(f"ABI evidence file missing: {path}")

    for line in evidence.read_text().splitlines():
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise RuntimeError(f"Malformed ABI evidence row: {line}")
        digest, raw_path = parts
        item = Path(raw_path.strip())
        if not item.is_file() or sha256_file(item) != digest:
            raise RuntimeError(f"ABI evidence hash mismatch: {item}")

    identity = parse_key_values(identity_path)
    if identity.get("KVAF_COMMIT") != EXPECTED_KVAF_COMMIT:
        raise RuntimeError("ABI manifest KVAF commit differs from the accepted KVAF c44b0d15 ABI")
    if identity.get("KVAF_ABI_HEADER_SHA256") != EXPECTED_KVAF_HEADER_SHA256:
        raise RuntimeError("ABI manifest KVAF header hash differs from the accepted R11 ABI")
    recorded_include = identity.get("KVAF_INCLUDE")
    if not recorded_include or Path(recorded_include).resolve() != kvaf_include.resolve():
        raise RuntimeError("KVAF_INCLUDE differs from the directory used by the Host ABI probe")

    header = kvaf_include / "batch_get_abi.h"
    if not header.is_file() or sha256_file(header) != EXPECTED_KVAF_HEADER_SHA256:
        raise RuntimeError("Current KVAF c44b0d15 batch_get_abi.h hash mismatch")
    recorded_library = identity.get("LIB")
    recorded_library_sha256 = identity.get("LIB_SHA256")
    if not recorded_library or not recorded_library_sha256:
        raise RuntimeError("ABI evidence does not bind the exact rebuilt KVIP library")
    recorded_library_path = Path(recorded_library).resolve()
    if not recorded_library_path.is_file() or sha256_file(recorded_library_path) != recorded_library_sha256:
        raise RuntimeError("ABI evidence KVIP library hash mismatch")
    git_root = subprocess.check_output(
        ["git", "-C", str(kvaf_include), "rev-parse", "--show-toplevel"], text=True
    ).strip()
    git_head = subprocess.check_output(
        ["git", "-C", git_root, "rev-parse", "HEAD"], text=True
    ).strip()
    if git_head != EXPECTED_KVAF_COMMIT:
        raise RuntimeError(f"KVAF checkout commit mismatch: {git_head}")

    text = layout.read_text()
    if "ABI_HOST_PROBE_PASS (no device allocation, no kernel launch)" not in text:
        raise RuntimeError("ABI layout output lacks the Host ABI PASS marker")

    type_sizes = {}
    for line in text.splitlines():
        match = re.match(r"TYPE\s+(\S+)\s+size=(\d+)\s+align=(\d+)", line)
        if match:
            type_sizes[match.group(1)] = {
                "size": int(match.group(2)), "align": int(match.group(3))
            }
    expected_types = {
        "KvafExecuteBatchGetKernelArgs": (112, 8),
        "KvafBatchGetQueueState": (64, 8),
        "KvafBatchGetCoreStatus": (1216, 8),
        "KvafBatchGetDirectUrmaEntity": (192, 8),
    }
    for name, expected in expected_types.items():
        observed = type_sizes.get(name)
        if not observed or (observed["size"], observed["align"]) != expected:
            raise RuntimeError(f"KVAF ABI type mismatch: {name}: {observed}")

    offsets = {}
    entity_offsets = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) == 4 and fields[0] == "OFF" and fields[1] == "KvafExecuteBatchGetKernelArgs":
            offsets[fields[2]] = int(fields[3])
        if len(fields) == 4 and fields[0] == "OFF" and fields[1] == "KvafBatchGetDirectUrmaEntity":
            entity_offsets[fields[2]] = int(fields[3])
    required = ("channel_entity", "queue_state", "output", "core_status")
    for field in required:
        offset = offsets.get(field)
        if offset is None or offset % 8 or offset + 8 > 112:
            raise RuntimeError(f"Invalid KVAF Args field offset: {field}={offset}")
    budget_offset = offsets.get("batch_get_max_inflight_total")
    if budget_offset != 108 or budget_offset + 4 > 112:
        raise RuntimeError(
            "Invalid KVAF Args batch_get_max_inflight_total offset: "
            f"{budget_offset}"
        )
    for field, expected_offset in (
        ("local_hbm_address", 32),
        ("local_hbm_size", 40),
        ("registered_base", 136),
        ("reserved", 144),
    ):
        offset = entity_offsets.get(field)
        if offset is None or offset % 8 or offset + 8 > 192:
            raise RuntimeError(f"Invalid KVAF Entity field offset: {field}={offset}")
        if offset != expected_offset:
            raise RuntimeError(f"KVAF Entity V2 offset mismatch: {field}={offset}, expected={expected_offset}")
    return {
        "kvaf_commit": git_head,
        "kvaf_header_sha256": sha256_file(header),
        "args_size": 112,
        "entity_size": 192,
        "queue_state_size": 64,
        "core_status_size": 1216,
        "args_offsets": {
            **{field: offsets[field] for field in required},
            "batch_get_max_inflight_total": budget_offset,
        },
        "entity_offsets": {field: entity_offsets[field] for field in ("local_hbm_address", "local_hbm_size", "registered_base", "reserved")},
        "library_path": str(recorded_library_path),
        "library_sha256": recorded_library_sha256,
        "abi_layout_sha256": sha256_file(layout),
    }


def aligned_buffer(torch, nbytes: int, alignment: int, device=None, pin=False):
    base = torch.empty((nbytes + alignment,), dtype=torch.uint8, device=device, pin_memory=pin)
    offset = (-base.data_ptr()) % alignment
    view = base[offset:offset + nbytes]
    if view.numel() != nbytes or view.data_ptr() % alignment:
        raise RuntimeError("Aligned allocation failed")
    return view


def bind_library(library: Path):
    lib = ct.CDLL(str(library.resolve()))

    def bind(name, argtypes, restype):
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
        return fn

    u32, p = ct.c_uint32, ct.c_void_p
    return lib, {
        "args_bytes": bind("kvip_nextgen_prefetch_args_bytes", [], u32),
        "header_bytes": bind("kvip_nextgen_prefetch_workspace_header_bytes", [], u32),
        "stage_status_bytes": bind("kvip_nextgen_stage_status_bytes", [], u32),
        "layout": bind(
            "kvip_nextgen_prefetch_workspace_layout",
            [u32, u32, u32, p, u32], ct.c_int32
        ),
        "prepare_shape": bind(
            "kvip_nextgen_prepare_shape", [ct.POINTER(RuntimeShape)], u32
        ),
    }


class Fixture:
    def __init__(self, torch, np, device, stream, api, kvaf_abi):
        self.torch, self.np, self.device, self.stream = torch, np, device, stream
        self.api, self.kvaf_abi = api, kvaf_abi
        self.raw = {}
        self.objects = {}
        self.allocations = []
        self.host_images = []
        self.staging = []

    def alloc(self, name, nbytes, alignment=128, owner="fixture"):
        if name in self.raw:
            raise RuntimeError(f"Duplicate allocation name: {name}")
        raw = aligned_buffer(self.torch, int(nbytes), alignment, device=self.device)
        self.raw[name] = raw
        self.objects[name] = raw
        self.allocations.append({
            "name": name, "pointer": int(raw.data_ptr()), "bytes": int(nbytes),
            "alignment": int(alignment), "owner": owner,
            "initialization": "UNINITIALIZED_BY_DESIGN",
        })
        return raw

    def tensor(self, name, shape, dtype, alignment=128, owner="fixture"):
        count = math.prod(shape)
        element_bytes = self.torch.empty((), dtype=dtype).element_size()
        raw = self.alloc(name, count * element_bytes, alignment, owner)
        value = raw.view(dtype).reshape(shape)
        self.objects[name] = value
        self.allocations[-1]["dtype"] = str(dtype)
        self.allocations[-1]["shape"] = list(shape)
        return value

    def ptr(self, name):
        return int(self.objects[name].data_ptr())

    def stage_blob(self, name, destination, blob, alignment=128, pattern="host-image"):
        if len(blob) != destination.numel():
            raise RuntimeError(
                f"Staging size mismatch for {name}: {len(blob)} != {destination.numel()}"
            )
        host = aligned_buffer(self.torch, len(blob), alignment, pin=True)
        if blob:
            host.numpy()[:] = self.np.frombuffer(blob, dtype=self.np.uint8)
        destination.copy_(host, non_blocking=True)
        self.host_images.append(host)
        digest = hashlib.sha256(blob).hexdigest()
        self.staging.append({
            "name": name, "bytes": len(blob), "sha256": digest,
            "method": "pinned-host-to-device-copy",
            "initialization": pattern,
        })
        for row in self.allocations:
            if row["name"] == name:
                row["initialization"] = pattern
                row["initialization_sha256"] = digest
                break

    def stage_array(self, name, destination, array, alignment=128, pattern="array-image"):
        image = self.np.ascontiguousarray(array).view(self.np.uint8).reshape(-1).tobytes()
        self.stage_blob(name, destination, image, alignment, pattern)

    def stage_zeros(self, name, destination, pattern="zero-initialized"):
        self.stage_blob(name, destination, bytes(destination.numel()), 128, pattern)

    def stage_struct(self, name, destination, value, alignment=128, pattern="ABI-struct-image"):
        self.stage_blob(
            name, destination,
            ct.string_at(ct.addressof(value), ct.sizeof(value)),
            alignment, pattern,
        )

    def require(self, label, pointer, size, alignment=1):
        pointer, size = int(pointer), int(size)
        if not pointer or pointer % alignment:
            raise RuntimeError(
                f"Pointer contract failed: {label} ptr=0x{pointer:x} align={alignment}"
            )
        for allocation in self.allocations:
            begin = allocation["pointer"]
            end = begin + allocation["bytes"]
            if begin <= pointer and pointer + size <= end:
                return {
                    "label": label, "pointer": pointer, "bytes": size,
                    "alignment": alignment, "owner": allocation["name"],
                    "offset": pointer - begin,
                }
        raise RuntimeError(
            f"Pointer capacity contract failed: {label} ptr=0x{pointer:x} bytes={size}"
        )

    def verify_no_overlap(self):
        ordered = sorted(self.allocations, key=lambda x: x["pointer"])
        for left, right in zip(ordered, ordered[1:]):
            if left["pointer"] + left["bytes"] > right["pointer"]:
                raise RuntimeError(
                    f"Unexpected device allocation overlap: {left['name']} / {right['name']}"
                )

    def run(self, output: Path, library: Path, abi_directory: Path):
        np, torch = self.np, self.torch
        B, H, R, K, W = BATCH, HISTORY, RESIDENT, TOPK, WORKERS
        # Prepare the exact opt-in NextGen RuntimeShape using the host-only API.
        shape = RuntimeShape()
        shape.batch, shape.history, shape.resident = B, H, R
        shape.indexHeads, shape.aicCount, shape.splitQ = 32, 32, 1
        shape.rounds, shape.tokenBytes, shape.finalWorkers = 1, TOKEN_BYTES, 4
        rc = self.api["prepare_shape"](ct.byref(shape))
        if rc != 0:
            raise RuntimeError(f"kvip_nextgen_prepare_shape failed: {rc}")
        if (shape.liCores, shape.serviceLanes, shape.finalWorkers, shape.finalCores) != (32, 64, 4, 64):
            raise RuntimeError("Prepared RuntimeShape differs from the accepted B16/Q4 geometry")
        if (shape.finalPostOffset, shape.finalOwnerBytes) != (75776, 83968):
            raise RuntimeError("Prepared FinalPost/Owners offsets differ from the accepted R11 ABI")
        if shape.finalOwnerBytes > B * (32 + 4 * 320) * 4:
            raise RuntimeError("Owners allocation formula is smaller than finalOwnerBytes")
        shape_image = ct.string_at(ct.addressof(shape), ct.sizeof(shape))
        prepared_again = RuntimeShape.from_buffer_copy(shape_image)
        rc = self.api["prepare_shape"](ct.byref(prepared_again))
        if rc != 0 or ct.string_at(ct.addressof(prepared_again), ct.sizeof(prepared_again)) != shape_image:
            raise RuntimeError("RuntimeShape preparation is not byte-stable")

        if (ct.sizeof(RuntimeShape), ct.sizeof(RotatingContext), ct.sizeof(StreamingArgs),
            ct.sizeof(NextgenPrefetchArgs), ct.sizeof(PrefetchWorkspaceHeader)) != (80, 352, 256, 192, 128):
            raise RuntimeError("KVIP host-side ctypes ABI size mismatch")
        offsets = (
            (RotatingContext.shape.offset, 224),
            (RotatingContext.changeSlots.offset, 304),
            (RotatingContext.rowAddressBase.offset, 344),
            (StreamingArgs.updateBindings.offset, 120),
            (StreamingArgs.denseShadow.offset, 128),
            (StreamingArgs.packedFetch.offset, 136),
            (NextgenPrefetchArgs.workspace_bytes.offset, 104),
            (NextgenPrefetchArgs.global_stage_status.offset, 112),
            (NextgenPrefetchArgs.visible_lengths.offset, 160),
        )
        if any(observed != expected for observed, expected in offsets):
            raise RuntimeError(f"KVIP ctypes field-offset mismatch: {offsets}")
        if (int(self.api["args_bytes"]()), int(self.api["header_bytes"]()),
            int(self.api["stage_status_bytes"]())) != (192, 128, 4096):
            raise RuntimeError("R11 library exported ABI byte sizes differ")

        # Compute the Workspace layout through the R11 host helper.
        host_header = aligned_buffer(torch, 128, 128, pin=True)
        layout_rc = self.api["layout"](
            B, H, K, ct.c_void_p(host_header.data_ptr()), 128
        )
        if layout_rc != 0:
            raise RuntimeError(f"Prefetch Workspace layout helper failed: {layout_rc}")
        header = PrefetchWorkspaceHeader.from_buffer_copy(
            ct.string_at(host_header.data_ptr(), 128)
        )
        if header.total_bytes <= 128 or header.total_bytes % 128:
            raise RuntimeError("Invalid Prefetch Workspace total_bytes")
        if header.validation_status != 0:
            raise RuntimeError("Workspace validation_status must remain NotRun before Candidate")
        self.host_images.append(host_header)

        # Core ABI allocations.
        self.alloc("context", ct.sizeof(RotatingContext), 128)
        self.alloc("streaming_args", ct.sizeof(StreamingArgs), 128)
        self.alloc("prefetch_args", ct.sizeof(NextgenPrefetchArgs), 64)
        self.alloc("finalize_bindings", 16 * 8, 64)
        self.alloc("update_bindings", 28 * 8, 64)
        self.alloc("prefetch_workspace", header.total_bytes, 128)

        # Finalize inputs. These are valid, correctly sized allocations even
        # though the first NoWork fixture does not execute Score/Local/Global.
        self.alloc("query_input", B * 4 * 32 * 128, 128)
        self.alloc("key_input", H * 128, 128)
        self.alloc("weights_input", B * 4 * 32 * 2, 128)
        self.alloc("query_scale_input", B * 4 * 32 * 4, 128)
        self.alloc("key_scale_input", H * 4, 128)
        self.alloc("actual_query_lengths", B * 4, 128)
        self.alloc("actual_key_lengths", B * 4, 128)
        self.alloc("block_table", B * (H // 128) * 4, 128)
        self.alloc("unused_binding_dummy", 256, 128)
        self.alloc("compute_workspace", max(16 * 1024 * 1024, shape.liCores * 4 * H * 4 + 1024 * 1024), 128)
        prefix_bytes = 4 * K * 6 + 1024 + 4 * H * 2
        tail_bytes = H * 8 + 8192 * 64 + 4 * 128
        prefix_storage_bytes = B * (prefix_bytes + tail_bytes)
        self.alloc("prefix_storage", prefix_storage_bytes, 128)

        # Persistent rotating Context buffers, matching workspace.py rotation_spec.
        self.alloc("progress", B * 4 * 32 * 4, 128)
        self.alloc("rows", B * 1024, 128)
        self.alloc("mapping", B * H * 4, 128)
        self.alloc("locations", B * 4 * K * 4, 128)
        self.alloc("events", max(1, shape.rounds) * shape.serviceLanes * 128, 128)
        self.alloc("owners", (B * 32 + B * shape.finalWorkers * 320) * 4, 128)
        self.alloc("source_blocks", B * 8192 * 4, 128)
        self.alloc("source_offsets", B * 8192 * 4, 128)
        self.alloc("destinations", B * 8192 * 4, 128)
        self.alloc("count", 4, 128)
        self.alloc("row_status", B * 32 * 4, 128)
        self.alloc("final_status", B * 2 * self.kvaf_abi["core_status_size"], 128)
        self.alloc("lru_slots", B * K * 4, 128)
        self.alloc("reserved_hot", B * R * 4, 128)
        self.alloc("changes", B * 10240 * 4, 128)
        self.alloc("change_slots", B * 10240 * 4, 128)
        self.alloc("change_count", B * 4, 128)
        self.alloc("fallback_addresses", B * 8192 * 8, 128)
        self.alloc("fallback_valid", B * 8192, 128)
        self.alloc("hot_valid", B * R * 4, 128)
        self.alloc("row_owners", B * 4, 128)
        incremental_bytes = B * (
            512 + 4 * K * 6 + 1024 + ((H + 255) // 256) * 32 + 4 * 32 * 8
        )
        self.alloc("incremental_storage", incremental_bytes, 128)
        self.alloc("mapping_journal", B * 8320, 128)

        # The production resolver Args and its per-query work areas.
        self.alloc("kvaf_args", 64 * self.kvaf_abi["args_size"], 64)
        self.alloc("kvaf_entities", 64 * self.kvaf_abi["entity_size"], 64)
        self.alloc("kvaf_queue_states", 64 * 2 * self.kvaf_abi["queue_state_size"], 64)
        self.alloc("kvaf_core_status", 64 * self.kvaf_abi["core_status_size"], 64)
        output_stride = (TOKEN_BYTES + 63) & ~63
        self.alloc("kvaf_outputs", 64 * output_stride, 64)
        self.alloc("flags", B * 16 * 128, 128)
        self.alloc("events_src", B * MAX_EVENTS * 4, 128)
        self.alloc("events_dst", B * MAX_EVENTS * 4, 128)
        self.alloc("worker_status", B * 32 * 4, 128)
        times_words = B * 256 + (3 * B + 4 * W) * 32
        self.alloc("times", times_words * 8, 128)
        bitmap_words = (R + 31) // 32
        self.alloc("query_bitmaps", B * 4 * bitmap_words * 4, 128)
        self.alloc("query_errors", B * 4 * 32 * 4, 128)
        dense_words_per_request = max(3 * H, 2 * min(R, 10240) * 19)
        self.alloc("dense_shadow", B * dense_words_per_request * 8, 128)
        metadata_words = (3 * B + 31) & ~31
        packed_words = 4 * W * (9 * (B * K) + metadata_words + 64)
        self.alloc("packed_fetch", packed_words * 4, 128)

        # NextGen Prefetch input and upstream status arrays.
        self.alloc("global_topk_ids", B * 4 * K * 4, 128)
        self.alloc("visible_lengths", B * 4 * 4, 128)
        self.alloc("global_stage_status", 4096, 64)
        self.alloc("score_stage_status", 4096, 64)
        self.alloc("local_stage_status", 4096, 64)

        # Full Index tensors are allocated even though the NoWork path must
        # not dereference their payloads. This matches DirectIndexUpdate shapes.
        self.alloc("index_keys", B * H * 128, 128, "DirectIndexUpdate keys [owner,H,128]")
        self.alloc("index_scales", B * H * 4, 128, "DirectIndexUpdate scales [owner,H]")
        self.alloc("index_addresses", B * H * 8, 128, "DirectIndexUpdate addresses [owner,H]")
        self.alloc("index_logical_ids", B * H * 8, 128, "DirectIndexUpdate logical IDs [owner,H]")
        self.alloc("update_status", B * 4, 128, "DirectIndexUpdate status [B]")

        # KVAF pointers are unique per view. Each QueueState view reserves two
        # 64-byte queue records; CoreStatus and Entity are independent objects.
        args_offsets = self.kvaf_abi["args_offsets"]
        args_image = bytearray(64 * self.kvaf_abi["args_size"])
        for view in range(64):
            fields = {
                "channel_entity": self.ptr("kvaf_entities") + view * self.kvaf_abi["entity_size"],
                "queue_state": self.ptr("kvaf_queue_states") + view * 2 * self.kvaf_abi["queue_state_size"],
                "output": self.ptr("kvaf_outputs") + view * output_stride,
                "core_status": self.ptr("kvaf_core_status") + view * self.kvaf_abi["core_status_size"],
            }
            base = view * self.kvaf_abi["args_size"]
            for field, pointer in fields.items():
                offset = args_offsets[field]
                args_image[base + offset:base + offset + 8] = int(pointer).to_bytes(8, "little")
        self.stage_blob("kvaf_args", self.raw["kvaf_args"], bytes(args_image), 64,
                        "64-view-pointer-table; synthetic-NoWork-only")

        # Host-side initial images. These are H2D copies, not device kernels.
        workspace_image = bytearray(header.total_bytes)
        workspace_image[:128] = ct.string_at(host_header.data_ptr(), 128)
        self.stage_blob("prefetch_workspace", self.raw["prefetch_workspace"],
                        bytes(workspace_image), 128,
                        "zero-payload; header-layout-valid; validation-status-NotRun")
        self.stage_zeros("prefix_storage", self.raw["prefix_storage"],
                         "zeroed-LIFetchWorkspace-prefix-storage")

        self.stage_array("actual_query_lengths", self.raw["actual_query_lengths"],
                         np.full((B,), 4, dtype="<i4"))
        self.stage_array("actual_key_lengths", self.raw["actual_key_lengths"],
                         np.full((B,), H, dtype="<i4"))
        self.stage_zeros("block_table", self.raw["block_table"])
        self.stage_zeros("rows", self.raw["rows"])
        self.stage_array("mapping", self.raw["mapping"],
                         np.full((B, H), 0xFFFFFFFF, dtype="<u4"))
        self.stage_array("locations", self.raw["locations"],
                         np.full((B, 4, K), 0xFFFFFFFF, dtype="<u4"))
        self.stage_zeros("events", self.raw["events"])
        owners_image = bytearray(self.raw["owners"].numel())
        final_post_offset = int(shape.finalPostOffset)
        for b in range(B):
            for q in range(4):
                offset = final_post_offset + (b * 4 + q) * 128
                descriptor = b * 8192 + q * K
                # FinalPost payload: six uint32 values followed by one uint64.
                import struct
                struct.pack_into("<6IQ", owners_image, offset, 0, 0, 0, 0,
                                 descriptor, 0, 0)
        self.stage_blob("owners", self.raw["owners"], bytes(owners_image), 128,
                        "zeroed-owner-area; 64 seeded empty FinalPost records")
        self.stage_zeros("source_blocks", self.raw["source_blocks"])
        self.stage_zeros("source_offsets", self.raw["source_offsets"])
        self.stage_zeros("destinations", self.raw["destinations"])
        self.stage_zeros("count", self.raw["count"])
        self.stage_zeros("row_status", self.raw["row_status"])
        self.stage_zeros("final_status", self.raw["final_status"])
        self.stage_array("lru_slots", self.raw["lru_slots"],
                         np.tile(np.arange(K, dtype="<i4"), B))
        self.stage_array("reserved_hot", self.raw["reserved_hot"],
                         np.full((B, R), -1, dtype="<i4"))
        self.stage_array("changes", self.raw["changes"],
                         np.full((B, 10240), -1, dtype="<i4"))
        self.stage_zeros("change_slots", self.raw["change_slots"])
        self.stage_zeros("change_count", self.raw["change_count"])
        self.stage_zeros("fallback_addresses", self.raw["fallback_addresses"])
        self.stage_array("fallback_valid", self.raw["fallback_valid"],
                         np.ones((B, 8192), dtype=np.uint8))
        self.stage_array("hot_valid", self.raw["hot_valid"],
                         np.ones((B, R), dtype="<i4"))
        self.stage_array("row_owners", self.raw["row_owners"],
                         np.arange(B, dtype="<i4"))
        self.stage_zeros("update_status", self.raw["update_status"],
                         "zeroed-DirectIndexUpdate-status")
        self.stage_zeros("incremental_storage", self.raw["incremental_storage"])
        self.stage_zeros("mapping_journal", self.raw["mapping_journal"])
        entity_image = bytearray(self.raw["kvaf_entities"].numel())
        for view in range(64):
            base = view * self.kvaf_abi["entity_size"]
            entity_image[
                base + self.kvaf_abi["entity_offsets"]["local_hbm_address"]:
                base + self.kvaf_abi["entity_offsets"]["local_hbm_address"] + 8
            ] = (self.ptr("kvaf_outputs") + view * output_stride).to_bytes(8, "little")
            entity_image[
                base + self.kvaf_abi["entity_offsets"]["local_hbm_size"]:
                base + self.kvaf_abi["entity_offsets"]["local_hbm_size"] + 8
            ] = TOKEN_BYTES.to_bytes(8, "little")
        self.stage_blob("kvaf_entities", self.raw["kvaf_entities"], bytes(entity_image), 64,
                        "synthetic-Entity;local-output-pointer-and-size-only;no-live-URMA")
        self.stage_zeros("kvaf_queue_states", self.raw["kvaf_queue_states"])
        self.stage_zeros("kvaf_core_status", self.raw["kvaf_core_status"])
        self.stage_zeros("kvaf_outputs", self.raw["kvaf_outputs"])
        self.stage_zeros("flags", self.raw["flags"])
        self.stage_zeros("events_src", self.raw["events_src"])
        self.stage_zeros("events_dst", self.raw["events_dst"])
        self.stage_zeros("worker_status", self.raw["worker_status"])
        self.stage_zeros("times", self.raw["times"])
        self.stage_zeros("query_bitmaps", self.raw["query_bitmaps"])
        self.stage_zeros("query_errors", self.raw["query_errors"])
        self.stage_zeros("packed_fetch", self.raw["packed_fetch"])
        self.stage_array("global_topk_ids", self.raw["global_topk_ids"],
                         np.broadcast_to(
                             np.arange(4 * K, dtype="<i4").reshape(1, 4, K),
                             (B, 4, K)
                         ).copy(),
                         pattern="all-resident-IDs-q*2048+rank")
        self.stage_array("visible_lengths", self.raw["visible_lengths"],
                         np.full((B, 4), H, dtype="<u4"))
        stage_status = np.zeros((64, 16), dtype="<u4")
        stage_status[:, 0] = EPOCH
        # published_epoch/code remain zero: upstream producers have not run.
        self.stage_array("global_stage_status", self.raw["global_stage_status"], stage_status,
                         64, "expected-epoch-set;published-epoch-zero;NotRun")
        self.stage_array("score_stage_status", self.raw["score_stage_status"], stage_status,
                         64, "expected-epoch-set;published-epoch-zero;NotRun")
        self.stage_array("local_stage_status", self.raw["local_stage_status"], stage_status,
                         64, "expected-epoch-set;published-epoch-zero;NotRun")

        # Full Index tensors are allocated even though the NoWork path must
        # not dereference their payloads. This matches DirectIndexUpdate shapes.
        # Construct the exact 28-word DirectIndexUpdate ABI.
        pointers = [
            self.ptr("index_keys"), self.ptr("index_scales"),
            self.ptr("index_addresses"), self.ptr("index_logical_ids"),
            self.ptr("change_slots"), self.ptr("changes"),
            self.ptr("update_status"), H, self.ptr("rows"),
            self.ptr("row_owners"), self.ptr("row_status"),
            self.ptr("owners") + final_post_offset,
            self.ptr("kvaf_core_status"), self.ptr("final_status"),
            shape.finalWorkers, self.kvaf_abi["core_status_size"],
            self.ptr("hot_valid"), 0,
            self.ptr("global_topk_ids"), self.ptr("locations"),
            0, 0, 0, 0, H, R, self.ptr("change_count"), 0,
        ]
        if len(pointers) != 28:
            raise RuntimeError("DirectIndexUpdate must contain exactly 28 words")
        update_image = np.asarray(pointers, dtype="<u8").tobytes()
        self.stage_blob("update_bindings", self.raw["update_bindings"], update_image,
                        64, "DirectIndexUpdate-28-word-ABI")

        # Build the Context image after all pointer targets exist.
        context = RotatingContext()
        context.progress = self.ptr("progress")
        context.rows = self.ptr("rows")
        context.mapping = self.ptr("mapping")
        context.locations = self.ptr("locations")
        context.events = self.ptr("events")
        context.hits = self.ptr("prefix_storage") + B * (4 * K * 6 + 1024)
        context.selected = self.ptr("global_topk_ids")
        context.owners = self.ptr("owners")
        context.args = self.ptr("kvaf_args")
        context.sourceBlocks = self.ptr("source_blocks")
        context.sourceOffsets = self.ptr("source_offsets")
        context.destinations = self.ptr("destinations")
        context.count = self.ptr("count")
        context.rowStatus = self.ptr("row_status")
        context.finalStatus = self.ptr("final_status")
        context.prefetchLimit = PREFETCH_LIMIT
        context.windowLimit = PREFETCH_LIMIT
        context.lruSlots = self.ptr("lru_slots")
        context.reservedHot = self.ptr("reserved_hot")
        context.changes = self.ptr("changes")
        context.queryEnds = self.ptr("visible_lengths")
        context.fallbackAddresses = self.ptr("fallback_addresses")
        context.fallbackValid = self.ptr("fallback_valid")
        context.hotValid = self.ptr("hot_valid")
        context.rowOwners = self.ptr("row_owners")
        context.tokenAddresses = 0
        context.addressStride = 0
        context.outputStride = R
        context.tailBounds = 0
        context.shape = shape
        context.changeSlots = self.ptr("change_slots")
        context.changeCount = self.ptr("change_count")
        context.incremental = self.ptr("incremental_storage")
        context.prefetchRankStart = 1024
        context.mappingJournal = self.ptr("mapping_journal")
        context.rowAddressBase = 0
        self.stage_struct("context", self.raw["context"], context, 128)

        # Streaming Args shares the same Context and Index storage.
        streaming = StreamingArgs()
        streaming.context = self.ptr("context")
        streaming.keys = self.ptr("index_keys")
        streaming.scales = self.ptr("index_scales")
        streaming.addresses = self.ptr("index_addresses")
        streaming.logical = self.ptr("index_logical_ids")
        streaming.valid = self.ptr("hot_valid")
        streaming.flags = self.ptr("flags")
        streaming.eventsSrc = self.ptr("events_src")
        streaming.eventsDst = self.ptr("events_dst")
        streaming.workerStatus = self.ptr("worker_status")
        streaming.times = self.ptr("times")
        streaming.history = H
        streaming.resident = R
        streaming.prefetchCount = PREFETCH_LIMIT | (W << 16)
        streaming.maxEvents = MAX_EVENTS
        streaming.queryBitmaps = self.ptr("query_bitmaps")
        streaming.queryErrors = self.ptr("query_errors")
        streaming.updateBindings = self.ptr("update_bindings")
        streaming.denseShadow = self.ptr("dense_shadow")
        streaming.packedFetch = self.ptr("packed_fetch")
        self.stage_struct("streaming_args", self.raw["streaming_args"], streaming, 128)

        # Finalize pointer array: the indices consumed by nextgen_launch.cpp
        # are populated, and every required 0..7 input pointer is non-null.
        binding_pointers = [
            self.ptr("query_input"), self.ptr("key_input"),
            self.ptr("weights_input"), self.ptr("query_scale_input"),
            self.ptr("key_scale_input"), self.ptr("actual_query_lengths"),
            self.ptr("actual_key_lengths"), self.ptr("block_table"),
            self.ptr("unused_binding_dummy"), self.ptr("global_topk_ids"),
            self.ptr("unused_binding_dummy"), self.ptr("unused_binding_dummy"),
            self.ptr("compute_workspace"), self.ptr("prefix_storage"),
            self.ptr("context"), self.ptr("streaming_args"),
        ]
        self.stage_array("finalize_bindings", self.raw["finalize_bindings"],
                         np.asarray(binding_pointers, dtype="<u8"))

        # NextGen descriptor points to the exact same Context, Global TopK,
        # Streaming Args and Finalize binding array.
        prefetch = NextgenPrefetchArgs()
        prefetch.context = self.ptr("context")
        prefetch.global_topk_ids = self.ptr("global_topk_ids")
        prefetch.workspace = self.ptr("prefetch_workspace")
        prefetch.streaming_workspace = self.ptr("streaming_args")
        prefetch.finalize_bindings = self.ptr("finalize_bindings")
        prefetch.magic = PREFETCH_MAGIC
        prefetch.abi_version = PREFETCH_ABI_VERSION
        prefetch.struct_bytes = ct.sizeof(NextgenPrefetchArgs)
        prefetch.expected_global_epoch = EPOCH
        prefetch.batch, prefetch.history, prefetch.resident = B, H, R
        prefetch.token_bytes = TOKEN_BYTES
        prefetch.topk_row_stride = K
        prefetch.topk_k = K
        prefetch.prefetch_limit = PREFETCH_LIMIT
        prefetch.candidate_capacity = K
        prefetch.service_blocks = B
        prefetch.wqe_bank_size = 256
        prefetch.flags = PREFETCH_FLAGS
        prefetch.workspace_bytes = header.total_bytes
        prefetch.global_stage_status = self.ptr("global_stage_status")
        prefetch.global_stage_status_bytes = 4096
        prefetch.score_stage_status = self.ptr("score_stage_status")
        prefetch.score_stage_status_bytes = 4096
        prefetch.local_stage_status = self.ptr("local_stage_status")
        prefetch.local_stage_status_bytes = 4096
        prefetch.visible_lengths = self.ptr("visible_lengths")
        prefetch.visible_lengths_bytes = B * 4 * 4
        self.stage_struct("prefetch_args", self.raw["prefetch_args"], prefetch, 64)

        # The Index arrays are deliberately allocated at full DirectIndexUpdate
        # shape, but their contents remain uninitialized because the zero-miss
        # path must not read them.
        self.verify_no_overlap()
        return self.finish(output, shape, header, context, streaming, prefetch,
                           binding_pointers, pointers, args_offsets, bytes(args_image),
                           library, abi_directory)

    def finish(self, output, shape, header, context, streaming, prefetch,
               binding_pointers, update_pointers, args_offsets, args_image,
               library, abi_directory):
        B, H, R, K = BATCH, HISTORY, RESIDENT, TOPK
        output_stride = (TOKEN_BYTES + 63) & ~63
        checked = []
        def check(label, name, size, alignment=1, offset=0):
            checked.append(self.require(
                label, self.ptr(name) + offset, size, alignment
            ))

        # All device-visible ABI descriptors.
        check("Context", "context", 352, 128)
        check("StreamingArgs", "streaming_args", 256, 128)
        check("NextgenPrefetchArgs", "prefetch_args", 192, 64)
        check("Finalize bindings", "finalize_bindings", 128, 8)
        check("DirectIndexUpdate bindings", "update_bindings", 224, 8)
        check("Prefetch Workspace", "prefetch_workspace", header.total_bytes, 128)
        check("KVAF Args[64]", "kvaf_args", 64 * 112, 64)

        # Finalize and DirectIndexUpdate backing capacities.
        for name, size in (
            ("query_input", B * 4 * 32 * 128),
            ("key_input", H * 128),
            ("weights_input", B * 4 * 32 * 2),
            ("query_scale_input", B * 4 * 32 * 4),
            ("key_scale_input", H * 4),
            ("actual_query_lengths", B * 4),
            ("actual_key_lengths", B * 4),
            ("block_table", B * (H // 128) * 4),
            ("unused_binding_dummy", 256),
            ("compute_workspace", self.raw["compute_workspace"].numel()),
            ("prefix_storage", self.raw["prefix_storage"].numel()),
            ("index_keys", B * H * 128),
            ("index_scales", B * H * 4),
            ("index_addresses", B * H * 8),
            ("index_logical_ids", B * H * 8),
            ("update_status", B * 4),
        ):
            check(name, name, size, 128)

        # Context and Resolver arrays.
        for name, size in (
            ("progress", B * 4 * 128), ("rows", B * 1024),
            ("mapping", B * H * 4), ("locations", B * 4 * K * 4),
            ("events", shape.rounds * shape.serviceLanes * 128),
            ("owners", (B * 32 + B * shape.finalWorkers * 320) * 4),
            ("source_blocks", B * 8192 * 4), ("source_offsets", B * 8192 * 4),
            ("destinations", B * 8192 * 4), ("count", 4),
            ("row_status", B * 32 * 4),
            ("final_status", B * 2 * self.kvaf_abi["core_status_size"]),
            ("lru_slots", B * K * 4), ("reserved_hot", B * R * 4),
            ("changes", B * 10240 * 4), ("change_slots", B * 10240 * 4),
            ("change_count", B * 4), ("fallback_addresses", B * 8192 * 8),
            ("fallback_valid", B * 8192), ("hot_valid", B * R * 4),
            ("row_owners", B * 4), ("incremental_storage", self.raw["incremental_storage"].numel()),
            ("mapping_journal", B * 8320),
        ):
            check(name, name, size, 128)

        # Streaming Args work areas.
        for name in ("flags", "events_src", "events_dst", "worker_status",
                     "times", "query_bitmaps", "query_errors", "dense_shadow", "packed_fetch"):
            check(name, name, self.raw[name].numel(), 128)

        # NextGen stage inputs and the KVAF view backing objects.
        for name in ("global_topk_ids", "visible_lengths"):
            check(name, name, self.raw[name].numel(), 128)
        for name in ("global_stage_status", "score_stage_status", "local_stage_status"):
            check(name, name, 4096, 64)
        check("KVAF Entity table", "kvaf_entities", 64 * 192, 64)
        check("KVAF QueueState table", "kvaf_queue_states", 64 * 2 * 64, 64)
        check("KVAF CoreStatus table", "kvaf_core_status", 64 * 1216, 64)
        check("KVAF Output table", "kvaf_outputs", 64 * output_stride, 64)

        # FinalPost records live at shape.finalPostOffset, not Owners base.
        final_post_bytes = B * 4 * 128
        final_post_pointer = self.ptr("owners") + int(shape.finalPostOffset)
        checked.append(self.require("FinalPost[16][4]", final_post_pointer,
                                    final_post_bytes, 128))
        hits_offset = B * (4 * K * 6 + 1024)
        checked.append(self.require("Context.hits prefix-storage interior",
                                    self.ptr("prefix_storage") + hits_offset,
                                    self.raw["prefix_storage"].numel() - hits_offset, 128))

        # Required Finalize bindings and DirectIndexUpdate field targets.
        for i in list(range(8)) + [9, 12, 13, 14, 15]:
            pointer = int(binding_pointers[i])
            if not pointer:
                raise RuntimeError(f"Required Finalize binding[{i}] is null")
        if int(binding_pointers[9]) != self.ptr("global_topk_ids"):
            raise RuntimeError("Finalize binding[9] does not alias Global TopK")
        if int(binding_pointers[14]) != self.ptr("context") or int(binding_pointers[15]) != self.ptr("streaming_args"):
            raise RuntimeError("Finalize binding[14/15] mismatch")

        expected_update = {
            0: "index_keys", 1: "index_scales", 2: "index_addresses",
            3: "index_logical_ids", 4: "change_slots", 5: "changes",
            6: "update_status", 8: "rows", 9: "row_owners",
            10: "row_status", 12: "kvaf_core_status", 13: "final_status",
            16: "hot_valid", 18: "global_topk_ids", 19: "locations",
            26: "change_count",
        }
        for word, name in expected_update.items():
            if int(update_pointers[word]) != self.ptr(name):
                raise RuntimeError(f"DirectIndexUpdate word {word} does not point to {name}")
        if int(update_pointers[11]) != final_post_pointer:
            raise RuntimeError("DirectIndexUpdate word 11 must point to Owners + finalPostOffset")
        if int(update_pointers[7]) != H or int(update_pointers[14]) != 4 or int(update_pointers[15]) != 1216:
            raise RuntimeError("DirectIndexUpdate scalar ABI fields mismatch")
        if any(update_pointers[i] != 0 for i in (17, 20, 21, 22, 23, 27)):
            raise RuntimeError("Optional Plan/Output/Work fields must remain zero in this fixture")

        # Cross-component pointer identity and the three-way prefetch budget.
        aliases = [
            ["Context.selected", "Finalize bindings[9]", "NextgenArgs.global_topk_ids"],
            ["Context.queryEnds", "NextgenArgs.visible_lengths"],
            ["Context.hotValid", "DirectIndexUpdate[16]", "StreamingArgs.valid"],
            ["Context.changeCount", "DirectIndexUpdate[26]"],
            ["Context.rows", "DirectIndexUpdate[8]"],
            ["Context.rowOwners", "DirectIndexUpdate[9]"],
            ["Context.rowStatus", "DirectIndexUpdate[10]"],
            ["Context.finalStatus", "DirectIndexUpdate[13]"],
            ["Context.owners + finalPostOffset", "DirectIndexUpdate[11]"],
            ["Context.args", "KVAF Args[64]"],
            ["StreamingArgs.updateBindings", "DirectIndexUpdate[28]"],
            ["NextgenArgs.context", "Context"],
            ["NextgenArgs.streaming_workspace", "StreamingArgs"],
            ["NextgenArgs.finalize_bindings", "Finalize bindings[16]"],
        ]
        if context.selected != binding_pointers[9] or context.selected != prefetch.global_topk_ids:
            raise RuntimeError("Global TopK alias contract failed")
        if context.queryEnds != prefetch.visible_lengths:
            raise RuntimeError("Visible-length alias contract failed")
        if context.hotValid != update_pointers[16] or streaming.valid != context.hotValid:
            raise RuntimeError("HotValid alias contract failed")
        if context.changeCount != update_pointers[26] or context.rows != update_pointers[8]:
            raise RuntimeError("Context/update ABI alias contract failed")
        if context.rowOwners != update_pointers[9] or context.rowStatus != update_pointers[10]:
            raise RuntimeError("Row owner/status alias contract failed")
        if context.finalStatus != update_pointers[13] or context.owners + shape.finalPostOffset != update_pointers[11]:
            raise RuntimeError("FinalStatus/FinalPost alias contract failed")
        context_expected = {
            "progress": "progress", "rows": "rows", "mapping": "mapping",
            "locations": "locations", "events": "events", "owners": "owners",
            "args": "kvaf_args", "sourceBlocks": "source_blocks",
            "sourceOffsets": "source_offsets", "destinations": "destinations",
            "count": "count", "rowStatus": "row_status",
            "finalStatus": "final_status", "lruSlots": "lru_slots",
            "reservedHot": "reserved_hot", "changes": "changes",
            "fallbackAddresses": "fallback_addresses", "fallbackValid": "fallback_valid",
            "hotValid": "hot_valid", "rowOwners": "row_owners",
            "changeSlots": "change_slots", "changeCount": "change_count",
            "incremental": "incremental_storage", "mappingJournal": "mapping_journal",
        }
        for field, allocation_name in context_expected.items():
            if int(getattr(context, field)) != self.ptr(allocation_name):
                raise RuntimeError(f"Context.{field} pointer image mismatch")
        if context.hits != self.ptr("prefix_storage") + B * (4 * K * 6 + 1024):
            raise RuntimeError("Context.hits interior pointer mismatch")
        if context.queryEnds != self.ptr("visible_lengths") or context.selected != self.ptr("global_topk_ids"):
            raise RuntimeError("Context queryEnds/selected pointer mismatch")
        if context.args != self.ptr("kvaf_args"):
            raise RuntimeError("Context Args pointer mismatch")
        if streaming.context != self.ptr("context") or streaming.updateBindings != self.ptr("update_bindings"):
            raise RuntimeError("Streaming Args pointer mismatch")
        if prefetch.context != self.ptr("context") or prefetch.streaming_workspace != self.ptr("streaming_args"):
            raise RuntimeError("NextGen Args pointer mismatch")
        if prefetch.finalize_bindings != self.ptr("finalize_bindings"):
            raise RuntimeError("NextGen Finalize binding pointer mismatch")
        if prefetch.workspace != self.ptr("prefetch_workspace") or prefetch.workspace_bytes != header.total_bytes:
            raise RuntimeError("NextGen Workspace pointer/capacity mismatch")
        if prefetch.global_stage_status != self.ptr("global_stage_status"):
            raise RuntimeError("NextGen Global status pointer mismatch")
        if prefetch.score_stage_status != self.ptr("score_stage_status"):
            raise RuntimeError("NextGen Score status pointer mismatch")
        if prefetch.local_stage_status != self.ptr("local_stage_status"):
            raise RuntimeError("NextGen Local status pointer mismatch")
        if prefetch.visible_lengths != self.ptr("visible_lengths"):
            raise RuntimeError("NextGen visible-length pointer mismatch")
        if not (prefetch.prefetch_limit == context.prefetchLimit ==
                (streaming.prefetchCount & 0xFFFF) == PREFETCH_LIMIT):
            raise RuntimeError("Three-way prefetch budget contract failed")
        if streaming.prefetchCount >> 16 & 0xFF != WORKERS:
            raise RuntimeError("Streaming Fetch worker count mismatch")
        if prefetch.expected_global_epoch != EPOCH or prefetch.flags != PREFETCH_FLAGS:
            raise RuntimeError("NextGen Prefetch descriptor epoch/flags mismatch")

        # Validate that the actual host Args image contains the pointers
        # derived from the exact KVAF ABI offsets, then prove each target range.
        view_checks = []
        for view in range(64):
            expected_fields = {
                "channel_entity": self.ptr("kvaf_entities") + view * 192,
                "queue_state": self.ptr("kvaf_queue_states") + view * 128,
                "output": self.ptr("kvaf_outputs") + view * output_stride,
                "core_status": self.ptr("kvaf_core_status") + view * 1216,
            }
            base = view * 112
            for field, expected_pointer in expected_fields.items():
                offset = args_offsets[field]
                observed_pointer = int.from_bytes(args_image[base + offset:base + offset + 8], "little")
                if observed_pointer != expected_pointer:
                    raise RuntimeError(f"KVAF Args[{view}].{field} pointer image mismatch")
            view_checks.append(self.require(
                f"KVAF view[{view}].Entity",
                self.ptr("kvaf_entities") + view * 192, 192, 64
            ))
            view_checks.append(self.require(
                f"KVAF view[{view}].QueueState[2]",
                self.ptr("kvaf_queue_states") + view * 128, 128, 64
            ))
            view_checks.append(self.require(
                f"KVAF view[{view}].CoreStatus",
                self.ptr("kvaf_core_status") + view * 1216, 1216, 64
            ))
            view_checks.append(self.require(
                f"KVAF view[{view}].Output",
                self.ptr("kvaf_outputs") + view * output_stride, TOKEN_BYTES, 64
            ))
        if len(view_checks) != 256:
            raise RuntimeError("KVAF view capacity audit incomplete")

        # H2D only: flush the staged fixture images. No kernel API is called.
        self.stream.synchronize()
        self.staging_count = len(self.staging)
        self.verify_no_overlap()

        report = {
            "status": "PASS",
            "stage": "C6B-3A.2",
            "fixture": "B16_H131072_R16384_Q4_K2048_Workers4_AllResident_NoWork",
            "soc": "Ascend950DT_9582",
            "physical_npu": int(os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "-1")),
            "device": str(self.device),
            "runtime_shape": {
                name: int(getattr(shape, name)) for name, _ in shape._fields_
            },
            "prefetch_workspace": {
                "total_bytes": int(header.total_bytes),
                "request_state_offset": int(header.request_state_offset),
                "request_state_stride_bytes": int(header.request_state_stride_bytes),
                "bitmap_offset": int(header.bitmap_offset),
                "bitmap_stride_bytes": int(header.bitmap_stride_bytes),
                "candidate_ids_offset": int(header.candidate_ids_offset),
                "candidate_ids_stride_bytes": int(header.candidate_ids_stride_bytes),
                "validation_status": int(header.validation_status),
            },
            "kvaf_abi": self.kvaf_abi,
            "queue_view_matrix": {
                "prefetch_views": 32, "fetch_views": 32,
                "total_views": 64, "args_bytes": 64 * 112,
                "queue_states_per_view": 2,
                "output_stride_bytes": output_stride,
                "output_capacity_bytes": TOKEN_BYTES,
                "finalize_q3_pairs": [56, 58, 60, 62],
            },
            "prefetch_budget": {
                "nextgen_args": int(prefetch.prefetch_limit),
                "context": int(context.prefetchLimit),
                "streaming_args_low16": int(streaming.prefetchCount & 0xFFFF),
                "workers": WORKERS,
            },
            "initial_state": {
                "rows": "zero; pending=0; error=0",
                "final_posts": "64 seeded records; count=0; descriptor=b*8192+q*2048",
                "hot_valid": "all ones",
                "reserved_hot": "all -1",
                "mapping": "all UINT32_MAX",
                "locations": "all UINT32_MAX until Finalize runs",
                "lru_slots": "identity 0..2047 per request",
                "changes": "all -1",
                "change_count": "zero; Resolver producer initializes its per-request count",
                "stage_status": "expected_epoch=1; published_epoch=0; code=NotRun",
                "workspace_validation_status": "zero; Candidate has not run",
                "kvaf_entities": "synthetic records with local_hbm_address/output and local_hbm_size=656; remote URMA fields remain zero",
                "queue_states": "zeroed; no SQ/CQ work has been submitted",
                "core_status": "zeroed",
                "topk_ids": "q*2048+rank; every ID is inside resident window",
                "visible_lengths": "all history",
            },
            "pointer_aliases": aliases,
            "pointer_checks": checked,
            "kvaf_view_pointer_checks": view_checks,
            "allocations": sorted(self.allocations, key=lambda x: x["name"]),
            "staging": self.staging,
            "kernel_entrypoints_invoked": [],
            "device_actions": [
                "NPU allocations",
                "pinned-host-to-device copies",
                "stream synchronization",
            ],
            "scope": (
                "Allocation and pointer-image preflight only. No Finalize, Candidate, "
                "Prefetch Service, Resolver, CQ, WQE or any AscendC/KVIP kernel was launched. "
                "Synthetic Entity/QueueState memory is valid for allocation inspection only; "
                "it is not a live URMA transport validation."
            ),
            "library_sha256": sha256_file(library),
            "abi_manifest_dir": str(abi_directory),
            "kernel_launches": 0,
            "h2d_staging_copies": self.staging_count,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
        print("ALLOCATION_PREFLIGHT_DEVICE_BUFFERS_PASS", flush=True)
        print("ALLOCATION_PREFLIGHT_POINTER_ABI_PASS", flush=True)
        print("ALLOCATION_PREFLIGHT_ALIAS_AUDIT_PASS", flush=True)
        print("NO_KERNEL_LAUNCH=1", flush=True)
        print("NEXTGEN_PREFETCH_C6B3A2_ALLOCATION_PREFLIGHT_PASS", flush=True)
        print(f"REPORT={output}", flush=True)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--abi-manifest-dir", type=Path, required=True)
    parser.add_argument("--kvaf-include", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    library = args.library.resolve()
    abi_directory = args.abi_manifest_dir.resolve()
    kvaf_include = args.kvaf_include.resolve()
    if not library.is_file():
        raise FileNotFoundError(library)
    library_sha = sha256_file(library)
    kvaf_abi = verify_abi_evidence(abi_directory, kvaf_include)
    if Path(kvaf_abi["library_path"]).resolve() != library:
        raise RuntimeError("ABI evidence belongs to a different KVIP library path")
    if library_sha != kvaf_abi["library_sha256"]:
        raise RuntimeError(f"KVIP library SHA256 mismatch: {library_sha}")

    import numpy as np
    import torch
    import torch_npu  # noqa: F401
    import acl

    if torch.npu.device_count() != 1:
        raise RuntimeError(f"Expected one visible NPU, got {torch.npu.device_count()}")
    physical_npu = int(os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "-1"))
    if physical_npu not in (0, 6, 7):
        raise RuntimeError(f"Unexpected physical NPU mapping: {physical_npu}")
    torch.npu.set_device(args.device)
    if acl.get_soc_name() != "Ascend950DT_9582":
        raise RuntimeError(f"Unexpected SoC: {acl.get_soc_name()}")
    properties = torch.npu.get_device_properties(args.device)
    if properties.cube_core_num != 32 or properties.vector_core_num != 64:
        raise RuntimeError(f"Unexpected A5 core geometry: {properties}")

    device = torch.device(f"npu:{args.device}")
    stream = torch.npu.current_stream(device)
    lib, api = bind_library(library)

    fixture = Fixture(torch, np, device, stream, api, kvaf_abi)
    report = fixture.run(args.output.resolve(), library, abi_directory)
    print(json.dumps({
        "status": report["status"],
        "stage": report["stage"],
        "allocations": len(report["allocations"]),
        "staging_copies": report["h2d_staging_copies"],
        "kernel_launches": report["kernel_launches"],
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
