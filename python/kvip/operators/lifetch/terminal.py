"""Allocate immutable four-Q lease bindings before graph capture."""

import ctypes
import struct

from kvip.operators.lifetch.terminal_queues import ENTITY_BYTES, TEMPLATE_WORDS, bind_queues, terminal_queue_count


class TerminalLeaseBinding:
    """Own capture-lifetime templates and row-major copies of real KVAF args.

    This does not launch the terminal kernel. Live row-owner offsets must be
    applied by that kernel; output_address here is the base of the acquired
    output allocation, not a frozen per-request destination.
    """

    def __init__(self, rotating):
        owner, torch = rotating.owner, rotating.torch
        self.owner = owner
        self.rotating = rotating
        lease = owner.lease
        if lease is None or lease.closed or lease.capturing_startup or lease.capture_fence_failed:
            raise ValueError("Terminal binding requires a live URMA lease outside capture")
        # Setup only: complete earlier use before copying immutable entities.
        stream = lease.check_stream()
        stream.synchronize()
        batch = rotating.runtime_shape.batch
        size = owner.abi_sizes
        if size["args"] != 112 or size["entity"] != ENTITY_BYTES or size["queue"] != 64:
            raise ValueError("Unsupported KVAF argument/entity/queue ABI")
        count = terminal_queue_count(batch)
        args = owner.device_args[:count].cpu().contiguous()
        raw = args.numpy().tobytes()
        if len(raw) != count * size["args"]:
            raise ValueError("Insufficient independent terminal queue views")
        fields_by_view = [struct.unpack_from("<10Q8I", raw, i * size["args"]) for i in range(count)]
        entity_base = fields_by_view[0][8]
        if any(f[8] != entity_base + i * ENTITY_BYTES for i, f in enumerate(fields_by_view)):
            raise ValueError("Expected contiguous live entity table")
        snapshot = lease.library.kvip_transport_snapshot
        snapshot.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
        snapshot.restype = ctypes.c_uint32
        entities = torch.empty(count * ENTITY_BYTES, dtype=torch.uint8, device=owner.device)
        code = snapshot(entity_base, entities.data_ptr(), entities.numel(), stream.npu_stream)
        if code:
            raise RuntimeError(f"Terminal entity snapshot failed: {code}")
        entity_bytes = entities.cpu().numpy().tobytes()
        views = [
            dict(
                entity_address=f[8],
                queue_address=f[9],
                output_address=f[6],
                entity_bytes=entity_bytes[i * ENTITY_BYTES : (i + 1) * ENTITY_BYTES],
            )
            for i, f in enumerate(fields_by_view)
        ]
        token_bytes = rotating.runtime_shape.tokenBytes
        if any(f[13] != token_bytes for f in fields_by_view):
            raise ValueError("Queue token size differs from LIFetch geometry")
        self.bindings = bind_queues(batch, views, token_bytes)
        templates = b"".join(struct.pack("<32I", *binding.template) for binding in self.bindings)
        self.query_status = torch.zeros((batch * 4, size["status"]), dtype=torch.uint8, device=owner.device)
        selected_args = bytearray()
        for query, binding in enumerate(self.bindings):
            fields = list(fields_by_view[binding.view])
            fields[7] = self.query_status.data_ptr() + query * size["status"]
            selected_args.extend(struct.pack("<10Q8I", *fields))
        # Allocation, host transfer and snapshot happen once, outside measured
        # graphs. SQ/CQ consumer/producer indices are never copied into templates.
        self.templates = (
            torch.tensor(list(templates), dtype=torch.uint8, device=owner.device)
            .view(torch.int32)
            .reshape(batch, 4, TEMPLATE_WORDS)
        )
        self.args = torch.tensor(list(selected_args), dtype=torch.uint8, device=owner.device).reshape(
            batch, 4, size["args"]
        )
        self.entity_base = entity_base

    def attach_workspace(self, forward):
        """Allocate private request-local publication state before capture.

        This method does not replace forward.function or change LI bindings.
        Launch integration must explicitly consume the returned binding.
        """
        if forward.rotating is not self.rotating:
            raise ValueError("Terminal workspace and forward must share a binding")
        if hasattr(self, "workspace"):
            raise ValueError("Terminal workspace is already attached")
        shape = self.rotating.runtime_shape
        torch, device = self.rotating.torch, self.rotating.device
        self.flags = torch.zeros((shape.batch, 32, 32), dtype=torch.int32, device=device)
        self.times = torch.zeros((shape.batch, 4, 32), dtype=torch.int64, device=device)
        self.logical = torch.empty((shape.batch, 4, 2048), dtype=torch.int32, device=device)
        # Private extension list and four per-Q protection masks. Lifetime
        # matches the captured binding; allocation is outside the graph.
        self.capacity = torch.zeros(
            (shape.batch, 10240 + 4 * ((shape.resident + 31) // 32)), dtype=torch.int32, device=device
        )
        groups_fn = self.rotating.library.kvip_fixed_q4_reassign_cold_groups
        groups_fn.argtypes = [ctypes.POINTER(type(shape))]
        groups_fn.restype = ctypes.c_uint32
        groups = groups_fn(ctypes.byref(shape))
        ready_lines = (64 + 5 * shape.batch) if shape.batch > 16 and shape.rounds else 2 * groups
        self.fixed_score_ready = torch.empty((ready_lines, 32), dtype=torch.int32, device=device) if ready_lines else None
        self.window_q1_scratch = (
            torch.empty((shape.batch, 5, 32), dtype=torch.int32, device=device) if groups else None
        )
        blob = struct.pack(
            "<6Q2I9Q",
            forward.workspace.data_ptr(),
            self.args.data_ptr(),
            self.templates.data_ptr(),
            self.flags.data_ptr(),
            self.times.data_ptr(),
            self.logical.data_ptr(),
            1,
            0,
            self.capacity.data_ptr(),
            0, 0,
            0 if self.fixed_score_ready is None else self.fixed_score_ready.data_ptr(),
            0,
            0 if self.window_q1_scratch is None else self.window_q1_scratch.data_ptr(),
            0, 0, 0,
        )
        if len(blob) != 128:
            raise AssertionError("Terminal runtime ABI packing changed")
        self.workspace = torch.tensor(list(blob), dtype=torch.uint8, device=device)
        self.forward = forward
        return self.workspace
