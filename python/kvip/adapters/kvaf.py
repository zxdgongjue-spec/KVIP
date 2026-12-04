# SPDX-License-Identifier: Apache-2.0
"""One stream-ordered KVAF lease for fused decode and ordinary Get graphs."""

import ctypes
import struct

from kvip.runtime.loader import load_lifetch_library, load_native_get
from contextlib import contextmanager

import numpy as np


class StreamLease:
    """Shared graph-capture lifecycle for transport-specific KVAF leases."""

    capture_scope_name = "fused"

    @staticmethod
    def output_key(output):
        return output.data_ptr(), output.numel() * output.element_size()

    @contextmanager
    def capture_scope(self):
        self.check_stream()
        if self.capturing_startup:
            raise RuntimeError(f"Nested {self.capture_scope_name} capture scopes are unsupported")
        self.torch.npu.synchronize(self.device)
        self.capturing_startup = True
        try:
            yield
        finally:
            try:
                self.torch.npu.synchronize(self.device)
            except BaseException:
                self.capture_fence_failed = True
                raise
            finally:
                self.capturing_startup = False


class LeasedRuntime:
    """Preserve Runtime calls while routing Get through its existing lease.

    Descriptor bindings are cached by storage address, shape and dtype, not
    Python tensor identity: service callers often pass fresh views each round.
    Cached plans retain the underlying storage for the lease lifetime.
    """

    def __init__(self, lease):
        self.lease = lease
        self.bindings = {}

    def __getattr__(self, name):
        return getattr(self.lease.runtime, name)

    def batch_get(self, *args, synchronize=False):
        if len(args) == 6:
            table, *descriptors = args
            args = (table.addresses, table.valid, *descriptors)
        if len(args) != 7:
            raise TypeError("BatchGet requires a table and five descriptors, or seven tensors")
        self.lease.check_stream()
        key = tuple((t.data_ptr(), tuple(t.shape), t.dtype) for t in args)
        plan = self.bindings.get(key)
        if plan is None:
            plan = self.lease.prepare_get(*args)
            self.bindings[key] = plan
        plan()
        if synchronize:
            self.lease.check_stream().synchronize()

    def shutdown(self):
        # Release must fence outstanding DMA before Runtime destroys queues.
        self.lease.close()
        self.bindings.clear()
        self.lease.runtime.shutdown()


class GetLaunch:
    """Prepared native Get: replay only enqueues a kernel, with no H2D or wait."""

    def __init__(self, owner, arguments, tensors):
        self.owner, self.arguments, self.tensors = owner, arguments, tensors

    def __call__(self):
        owner = self.owner
        stream = owner.check_stream()
        code = owner.get(self.arguments, stream.npu_stream)
        if code:
            raise RuntimeError(f"Leased BatchGet launch failed: {code}")


def _require_fused_runtime(runtime, transport, methods):
    missing = [method for method in methods if not callable(getattr(runtime, method, None))]
    if missing:
        raise RuntimeError(f"KVIP {transport} fused Get requires KVAF bindings: {', '.join(missing)}")


class KvafGetLease(StreamLease):
    """Setup/teardown owner, not a second Runtime or DDR allocation.

    Register outputs and prepare descriptor bindings before graph capture.
    The caller keeps graph lifetimes inside this object's lifetime. Queue
    cursors belong to KVAF and must never be cleared between replays.
    """

    def __init__(self, torch, runtime, library, output, stream):
        _require_fused_runtime(runtime, "URMA", ("get_graph_urma_resources",))
        self.torch, self.runtime, self.stream = torch, runtime, stream
        self.library = load_lifetch_library(library)
        self.sizes = {}
        for name in ("args", "status", "entity", "queue"):
            fn = getattr(self.library, f"refactor_fetch_{name}_bytes")
            fn.argtypes, fn.restype = [], ctypes.c_uint32
            self.sizes[name] = int(fn())
        self.pack = self.library.refactor_fetch_pack_args
        self.pack.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32]
        self.pack.restype = ctypes.c_uint32
        self.native_library, self.get = load_native_get(runtime)
        self.context = self._bind_output(output)
        self.device = output.device
        self.outputs = {self.output_key(output): (output, self.context)}
        self.plans = []
        self.closed = False
        self.capturing_startup = False
        self.capture_fence_failed = False

    def _bind_output(self, output):
        import kvaf

        execution = kvaf.GetExecutionConfig("urma", "aiv", "direct")
        lease_id = self.runtime.begin_get_graph(execution, output, 1, self.stream)
        try:
            view = self.runtime.get_graph_urma_resources(lease_id)
            return dict(
                view, lease_id=lease_id,
                output_bytes=self.output_key(output)[1],
                token_bytes=self.runtime.batch_get_token_bytes,
                tokens_per_block=self.runtime.batch_get_tokens_per_block,
            )
        except Exception:
            self.runtime.end_get_graph(lease_id, self.stream, discard_result=True)
            raise

    def check_stream(self):
        if self.closed:
            raise RuntimeError("Fused Get lease has been released")
        stream = self.torch.npu.current_stream(self.device)
        if stream.npu_stream != self.stream.npu_stream and not self.capturing_startup:
            raise RuntimeError("Fused and ordinary Get must use the lease stream")
        return stream

    def register_output(self, output):
        self.check_stream()
        key = self.output_key(output)
        if key not in self.outputs:
            view = self._bind_output(output)
            self.outputs[key] = output, view
        return self.outputs[key][1]

    def serialize(self, fields):
        blob = ctypes.create_string_buffer(self.sizes["args"])
        values = (ctypes.c_uint64 * len(fields))(*fields)
        code = self.pack(blob, len(blob), values, len(fields))
        if code:
            raise ValueError(f"Invalid KVAF argument fields: {code}")
        return blob.raw

    def prepare_get(self, addresses, valid, indices, offsets, count, destinations, output, *, max_inflight=2048):
        self.check_stream()
        tensors = addresses, valid, indices, offsets, count, destinations, output
        if any(t.device != self.device or not t.is_contiguous() for t in tensors):
            raise ValueError("Leased Get requires contiguous tensors on the Runtime device")
        if indices.numel() != offsets.numel() or indices.numel() != destinations.numel() or count.numel() != 1:
            raise ValueError("Get descriptor capacities differ or count is not scalar")
        if addresses.numel() != valid.numel():
            raise ValueError("Get address and validity tables differ")
        if addresses.dtype not in (self.torch.int64, self.torch.uint64) or valid.dtype != self.torch.uint8:
            raise ValueError("Get address/valid tables must be int64 or uint64 / uint8")
        if any(t.dtype != self.torch.int32 for t in (indices, offsets, count, destinations)):
            raise ValueError("Get descriptors and count must be int32")
        context = self.register_output(output)
        if type(max_inflight) is not int or max_inflight < 0 or (0 < max_inflight < 2 * context["worker_count"]):
            raise ValueError("Get inflight budget must be zero or at least twice the worker count")
        fields = [t.data_ptr() for t in tensors[:6]] + [
            output.data_ptr(),
            context["device_core_status"],
            context["device_channel_entity"],
            context["device_queue_state"],
            addresses.numel(),
            indices.numel(),
            context["output_bytes"] // context["token_bytes"],
            context["token_bytes"],
            context["tokens_per_block"],
            context["worker_count"],
            context["jettys_per_core"],
            max_inflight,
        ]
        # Immutable host launch arguments; all mutable counts/descriptors remain
        # device pointers. ACL copies this struct at enqueue/capture time, so
        # replay observes current device data without H2D or a host count read.
        # Use KVAF's compiled kernel and launch attributes, not a recompiled
        # copy inheriting LI's manual-sync compiler flags.
        arguments = ctypes.create_string_buffer(self.serialize(fields))
        plan = GetLaunch(self, arguments, tensors)
        self.plans.append(plan)
        return plan

    def close(self):
        if not self.closed:
            if self.capture_fence_failed:
                raise RuntimeError("Fused capture stream completion failed; transport remains retained")
            # Native release fences this stream and validates persistent queue
            # status. On failure keep every tensor and registration alive.
            self.torch.npu.synchronize(self.device)
            while self.outputs:
                key = next(reversed(self.outputs))
                _, context = self.outputs[key]
                self.runtime.end_get_graph(context["lease_id"], self.stream, discard_result=True)
                del self.outputs[key]
            self.closed = True
            self.plans.clear()
            self.outputs.clear()


class KvafQueueView:
    """Original LIFetch owner interface backed by a service Runtime lease.

    The original launcher takes one single-jetty argument view per physical AIV.
    This adapter only slices the existing channel/queue arrays; it does not
    construct another Runtime, allocate DDR, reset queues, or import a fixture.
    """

    def __init__(self, lease, output, addresses, valid, *, jettys_per_core=2):
        lease.check_stream()
        self.lease, self.output = lease, output
        self.addresses, self.valid = addresses, valid
        self.device, self.abi_sizes = lease.device, lease.sizes
        self.context = lease.register_output(output)
        self.jettys_per_core = jettys_per_core
        if self.context["jettys_per_core"] != jettys_per_core:
            raise ValueError(
                f"LIFetch requires {jettys_per_core} jettys per KVAF worker; "
                f"runtime reported {self.context['jettys_per_core']}"
            )
        if addresses.device != self.device or valid.device != self.device:
            raise ValueError("Fused queue address tables must be on the Runtime device")
        if not addresses.is_contiguous() or not valid.is_contiguous() or addresses.numel() != valid.numel():
            raise ValueError("Fused queue address/valid tables must be contiguous with matching capacity")
        torch = lease.torch
        if addresses.dtype not in (torch.int64, torch.uint64) or valid.dtype != torch.uint8:
            raise ValueError("Fused queue address/valid tables must be int64 or uint64 / uint8")
        queues = self.context["worker_count"] * 2
        self.core_status = torch.zeros((queues, self.abi_sizes["status"]), dtype=torch.uint8, device=self.device)
        self.descriptors = torch.zeros((4, 8192), dtype=torch.int32, device=self.device)
        self.device_args = None
        self.v2_args = None
        lease.plans.append(self)

    def build_device_args(self, library):
        """Allocate/serialize once before graph capture; retained for all replays."""
        self.lease.check_stream()
        if self.device_args is not None:
            return self.device_args
        context, sizes = self.context, self.abi_sizes
        stride = self.descriptors.stride(0) * self.descriptors.element_size()
        blobs = []
        for queue in range(context["worker_count"] * 2):
            fields = [
                self.addresses.data_ptr(),
                self.valid.data_ptr(),
                *[self.descriptors.data_ptr() + row * stride for row in range(4)],
                self.output.data_ptr(),
                self.core_status.data_ptr() + queue * sizes["status"],
                context["device_channel_entity"] + queue * sizes["entity"],
                context["device_queue_state"] + queue * sizes["queue"],
                self.addresses.numel(),
                8192,
                context["output_bytes"] // context["token_bytes"],
                context["token_bytes"],
                context["tokens_per_block"],
                1,
                1,
                0,
            ]
            blobs.append(list(self.lease.serialize(fields)))
        self.device_args = self.lease.torch.tensor(blobs, dtype=self.lease.torch.uint8, device=self.device)
        return self.device_args

    def build_v2_args(self):
        """Build one JettyBinding and WQE template per V2 post AIV."""
        self.lease.check_stream()
        if self.v2_args is not None:
            return self.v2_args
        context, sizes = self.context, self.abi_sizes
        lanes = context["worker_count"]
        if lanes <= 0 or lanes % 4:
            raise ValueError("LIFetchV2 post AIV count must be a positive multiple of four")
        entity_bytes, queue_bytes = sizes["entity"], sizes["queue"]
        snapshot = ctypes.create_string_buffer(lanes * entity_bytes)
        copy = ctypes.CDLL("libascendcl.so").aclrtMemcpy
        copy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        copy.restype = ctypes.c_int
        code = copy(
            snapshot,
            len(snapshot),
            ctypes.c_void_p(context["device_channel_entity"]),
            len(snapshot),
            2,
        )
        if code:
            raise RuntimeError(f"LIFetchV2 entity read failed ({code})")
        token_bytes = context["token_bytes"]
        jetty_fields, template_bytes = [], bytearray()
        for lane in range(lanes):
            offset = lane * entity_bytes
            entity = struct.unpack_from("<24Q", snapshot, offset)
            fields = struct.unpack_from("<48I", snapshot, offset)
            delta = entity[17] - entity[1] if entity[17] else 0
            template = bytearray(128)
            struct.pack_into(
                "<9I",
                template,
                4,
                6 << 8,
                (fields[20] & 0xFFFFFF) | 0x1000000,
                fields[6] & 0xFFFFF,
                *fields[22:26],
                fields[7],
                0,
            )
            struct.pack_into(
                "<QIIQ",
                template,
                40,
                delta & ((1 << 64) - 1),
                token_bytes,
                fields[12],
                entity[4],
            )
            struct.pack_into("<I", template, 68, fields[19])
            struct.pack_into("<Q", template, 96, entity[7])
            template_bytes.extend(template)
            jetty_fields.extend(
                [
                    context["device_channel_entity"] + offset,
                    context["device_queue_state"] + lane * queue_bytes,
                ]
            )
        torch = self.lease.torch
        jettys = torch.tensor(jetty_fields, dtype=torch.int64, device=self.device)
        templates = torch.frombuffer(template_bytes, dtype=torch.int32).to(self.device)
        self.v2_args = (jettys, templates, lanes)
        return self.v2_args


class UbmemLease(StreamLease):
    capture_scope_name = "UBmem"

    def __init__(self, torch, runtime, output, stream):
        _require_fused_runtime(runtime, "UBmem", ("get_graph_mapped_base",))
        self.torch, self.runtime, self.device, self.stream = torch, runtime, output.device, stream
        import kvaf

        execution = kvaf.GetExecutionConfig("ubmem", "aiv", "direct")
        region = runtime.remote_region
        lease_id = runtime.begin_get_graph(execution, output, 1, stream)
        try:
            self.context = {
                "abi_version": 1,
                "device_id": runtime.device_id,
                "output_address": output.data_ptr(),
                "output_bytes": self.output_key(output)[1],
                "region_base": region["base"],
                "mapped_base": runtime.get_graph_mapped_base(lease_id),
                "region_bytes": region["length"],
                "slot_bytes": region["slot_size"],
                "token_bytes": runtime.batch_get_token_bytes,
                "tokens_per_block": runtime.batch_get_tokens_per_block,
                "lease_id": lease_id,
            }
        except Exception:
            runtime.end_get_graph(lease_id, stream, discard_result=True)
            raise
        self.closed = self.capturing_startup = self.capture_fence_failed = False
        self.outputs = {self.output_key(output): (output, self.context)}
        self.bindings = []
        self.graphs = []
        self.tables = {}
        try:
            self._validate(self.context, output)
        except Exception:
            # No work has been submitted. Release the native lease even if
            # the returned descriptor is incompatible with this adapter.
            self._release_context()
            self.closed = True
            raise

    def _release_context(self):
        # Fused kernels can replay on a different stream from setup.
        self.torch.npu.synchronize(self.device)
        self.runtime.end_get_graph(self.context["lease_id"], self.stream, discard_result=True)

    def _validate(self, context, output):
        if context["abi_version"] != 1 or context["device_id"] != self.device.index:
            raise ValueError("KVAF UBmem lease ABI/device mismatch")
        if context["output_address"] != output.data_ptr() or context["output_bytes"] != self.output_key(output)[1]:
            raise ValueError("KVAF UBmem lease output differs from its retained tensor")
        if (
            context["slot_bytes"] < context["token_bytes"] * context["tokens_per_block"]
            or context["region_bytes"] % context["slot_bytes"]
        ):
            raise ValueError("KVAF UBmem lease slot geometry is inconsistent")
        for base, size in (
            (context["region_base"], context["region_bytes"]),
            (context["mapped_base"], context["region_bytes"]),
            self.output_key(output),
        ):
            if base <= 0 or size <= 0 or base + size > (1 << 64) - 1:
                raise ValueError("KVAF UBmem lease address span is invalid")
        if not context["lease_id"]:
            raise ValueError("KVAF UBmem requires a live nonzero lease")

    def check_stream(self):
        if self.closed or self.capture_fence_failed:
            raise RuntimeError("UBmem lease is released or its capture completion is unknown")
        stream = self.torch.npu.current_stream(self.device)
        if stream.npu_stream != self.stream.npu_stream and not self.capturing_startup:
            raise RuntimeError("UBmem fusion must use the lease execution stream")
        return stream

    def register_output(self, output):
        self.check_stream()
        key = self.output_key(output)
        if key not in self.outputs:
            if output.device != self.device or not output.is_contiguous():
                raise ValueError("UBmem fused output must be contiguous on the lease device")
            context = dict(self.context, output_address=key[0], output_bytes=key[1])
            self._validate(context, output)
            self.outputs[key] = output, context
        return self.outputs[key][1]

    def register_table(self, table):
        self.check_stream()
        # The caller keeps the native access-table handle open until close.
        # Retain both device tensor views used by the fused graph.
        addresses, valid = table.addresses, table.valid
        if addresses.device != self.device or valid.device != self.device:
            raise ValueError("UBmem fused table must be on the lease device")
        self.tables[id(table)] = (table, addresses, valid)

    def retain_graph(self, graph):
        self.check_stream()
        self.graphs.append(graph)

    def region(self, output):
        context = self.register_output(output)
        # Access table entries are CPU service VAs; translate by offset into
        # the same KVAF-owned NPU mapping. Both remain valid for this lease.
        base = context["region_base"]
        fields = [
            0x55424D454D563931,
            1,
            base,
            context["mapped_base"],
            context["region_bytes"],
            context["lease_id"],
            output.data_ptr(),
            context["output_bytes"],
            context["device_id"],
            1,
            0,
            0,
            0,
            0,
            0,
            0,
        ]
        return self.torch.from_numpy(np.asarray(fields, dtype="<u8").view("u1").copy()).to(self.device)

    def close(self):
        if not self.closed:
            if self.capture_fence_failed:
                raise RuntimeError("UBmem completion is unknown; retain the lease until process exit")
            self._release_context()
            self.closed = True
            self.bindings.clear()
            self.outputs.clear()
            self.graphs.clear()
            self.tables.clear()


class UbmemLeasedRuntime:
    """Keep ordinary Put/Get on KVAF; the wrapper owns fusion lifetime only."""

    def __init__(self, lease):
        self.lease = lease

    def __getattr__(self, name):
        return getattr(self.lease.runtime, name)

    def shutdown(self):
        self.lease.close()
        self.lease.runtime.shutdown()
