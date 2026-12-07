# SPDX-License-Identifier: Apache-2.0
"""Stream-ordered service binding for KVIP's URMA LIFetchV2 bridge."""

import ctypes
import logging
import struct
from pathlib import Path

from .inputs import QueryInputs
from .selector import VllmIndexSelector
from kvip.runtime.build import build_libraries

QUERIES = 4
BATCH_PER_ROUND = 4
TOPK = 2048
ENTITY_BYTES = 192
QUEUE_BYTES = 64
POST_STATE_LINES = 29
STATUS_WORDS = 32


def graph_row_owners(request_owners, batch, owner_count):
    """Use distinct backing rows even for padding. Owner zero is reserved."""
    owners = tuple(request_owners)
    active = set(owners)
    if (
        not len(owners) <= batch < owner_count
        or len(active) != len(owners)
        or any(type(owner) is not int or not 0 < owner < owner_count for owner in owners)
    ):
        raise ValueError("Invalid LIFetchV2 graph-row owners")
    unused = (owner for owner in range(1, owner_count) if owner not in active)
    return owners + tuple(next(unused) for _ in range(batch - len(owners)))


def queue_bindings(torch, context, lanes, token_bytes, device):
    jettys_per_core = context["jettys_per_core"]
    leaders = (lanes + QUERIES - 1) // QUERIES
    if context["worker_count"] * jettys_per_core < leaders:
        raise RuntimeError("LIFetchV2 requires one exclusive Jetty per request leader")
    entities, queues = context["device_channel_entity"], context["device_queue_state"]
    snapshot = ctypes.create_string_buffer(leaders * ENTITY_BYTES)
    copy = ctypes.CDLL("libascendcl.so").aclrtMemcpy
    copy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    copy.restype = ctypes.c_int
    code = copy(snapshot, len(snapshot), entities, len(snapshot), 2)
    if code:
        raise RuntimeError(f"LIFetchV2 could not read KVAF channel entities ({code})")

    jettys = []
    templates = bytearray(lanes * 128)
    for lane in range(lanes):
        queue = lane // QUERIES
        offset = queue * ENTITY_BYTES
        jettys.extend((entities + offset, queues + queue * QUEUE_BYTES))
        entity = struct.unpack_from("<24Q", snapshot, offset)
        fields = struct.unpack_from("<48I", snapshot, offset)
        delta = entity[17] - entity[1] if entity[17] else 0
        base = lane * 128
        struct.pack_into(
            "<9I", templates, base + 4, 6 << 8, (fields[20] & 0xFFFFFF) | 0x1000000,
            fields[6] & 0xFFFFF, *fields[22:26], fields[7], 0,
        )
        struct.pack_into("<QIIQ", templates, base + 40, delta % (1 << 64), token_bytes, fields[12], entity[4])
        struct.pack_into("<I", templates, base + 68, fields[19])
        struct.pack_into("<Q", templates, base + 96, entity[7])
    return (
        torch.tensor(jettys, dtype=torch.int64, device=device),
        torch.frombuffer(templates, dtype=torch.int32).to(device),
    )


class V2Workspace:
    def __init__(self, torch, policy, setup, index_heads):
        if index_heads != 32:
            raise ValueError("LIFetchV2 requires 32 index heads")
        batch, aics = setup.batch, setup.aics
        history = policy.fused_history
        resident = policy.history_capacity
        if (
            not 1 <= batch <= 32 or history % 128 or resident % 32
            or not TOPK <= resident <= 65536 or aics <= 2
        ):
            raise ValueError("Unsupported LIFetchV2 service geometry")
        self.device = policy.pool.device
        self.lanes = min(16, 4 * batch, 4 * ((aics - 1) // 2), QUERIES * setup.workers * 2)
        self.inputs_by_batch = {
            batch: QueryInputs(torch, batch, self.device, index_heads=index_heads, model_layout=True),
        }
        self.queues = {}
        self.launch = None

        def empty(*shape, dtype=torch.int32):
            return torch.empty(shape, dtype=dtype, device=self.device)

        self.scores = empty(batch, QUERIES, history, dtype=torch.int16)
        self.ready = empty(batch, 2 * aics, 16, dtype=torch.int64)
        self.post_state = empty(batch, POST_STATE_LINES, STATUS_WORDS)
        self.pending = empty(batch, history)
        self.tokens = empty(batch, QUERIES, TOPK)
        self.destinations = empty(batch, QUERIES, TOPK)
        self.status = empty(batch, STATUS_WORDS)
        self.misses = empty(batch, STATUS_WORDS)

    @property
    def nbytes(self):
        return sum(
            value.numel() * value.element_size()
            for value in vars(self).values() if hasattr(value, "element_size")
        ) + sum(inputs.nbytes for inputs in self.inputs_by_batch.values())


class FollowerPlan:
    """Fixed graph buffers for the owner kernel's follower Gather output."""

    def __init__(self, torch, policy, group, batch):
        capacity = batch * QUERIES * TOPK
        device = policy.pool.device
        self.count = torch.empty(1, dtype=torch.int32, device=device)
        self.descriptors = torch.empty((3, capacity), dtype=torch.int32, device=device)
        self.indices, self.offsets, self.destinations = self.descriptors.unbind(0)
        self.binding = torch.tensor(
            [self.indices.data_ptr(), self.offsets.data_ptr(), self.destinations.data_ptr(),
             self.count.data_ptr(), capacity | (policy.group_count << 32),
             group | (policy.qcap << 32)],
            dtype=torch.int64, device=device,
        )


class V2Selector(VllmIndexSelector):
    def __init__(self, torch, policy, workspace, inputs, group, lease, queues):
        self.torch, self.inputs = torch, inputs
        self.paged_target = bool(policy.resident_threshold)
        self.storage = None  # The model's indexer owns and fills the paged cache.
        self.history = policy.fused_history
        self.keys, self.scales = policy.fused_index_caches[group]
        if (
            not self.keys.is_contiguous() or not self.scales.is_contiguous()
            or self.keys.dtype != torch.float8_e4m3fn or self.keys.shape[1:] != (128, 1, 128)
            or self.scales.dtype != torch.float32
            or self.scales.shape != (*self.keys.shape[:-1], 1)
        ):
            raise ValueError("LIFetchV2 requires contiguous block-128 FP8 Index keys and FP32 scales")
        self.row_owners = inputs.row_owners
        self.positions = None
        self.plans = None
        self.attention_indices = None
        self.lease = lease
        self.workspace = workspace
        self.plan = FollowerPlan(torch, policy, group, inputs.batch) if len(policy.plan_members[group]) > 1 else None
        self.owner_count = policy.pool.max_requests
        self.output_stride = policy.slot_capacity
        self.aics = policy.fused_setup.aics
        batch, history = inputs.batch, self.history
        resident = policy.history_capacity
        self.lanes = min(workspace.lanes, batch * QUERIES)
        self.tail_bounds = policy.abc_descriptors[policy.plan_rows[group], :batch, 2:4]
        self.lru = policy.spare_slots[policy.plan_rows[group], :batch]
        self.lru_bitmap = policy.fused_candidate_bitmap[policy.plan_rows[group], :batch]
        maps = policy.pool.views[policy.pool.names[policy.map_groups[group]]]
        forward, inverse = maps.token_to_slot, maps.slot_to_token
        addresses = policy.addresses[:, group]
        packed_width = len(policy.writer.packed_members.get(group, ())) or 1
        if (any(t.ndim != 2 or t.shape[0] < self.owner_count or t.stride(1) != 1
                for t in (forward, inverse, addresses))
                or inverse.shape[1] < resident or addresses.shape[1] * 128 < history
                or addresses.dtype != torch.int64 or addresses.stride(0) >= 1 << 30):
            raise ValueError("Invalid LIFetchV2 persistent owner table geometry")
        compact_map = forward.dtype == torch.int16
        if (forward.dtype not in (torch.int16, torch.int32) or inverse.dtype != torch.int32
                or forward.stride(0) >= 1 << 31
                or (compact_map and (forward.stride(0) % 2 or forward.data_ptr() % 4
                                     or self.output_stride > 1 << 15))):
            raise ValueError("Invalid LIFetchV2 token/slot map dtype, stride or capacity")
        token_stride = forward.stride(0) | ((1 << 31) if compact_map else 0)
        self.logical, self.sfa = policy.fused_outputs[group, :, :batch * QUERIES].unbind(0)
        self.physical = policy.destinations[group, :batch * QUERIES]
        self.errors = policy.fused_errors[group, :batch]
        width, lane = policy.hbm.widths[group], policy.hbm.offsets[group]
        if width == 1:
            self.sfa = self.physical
        address_stride = addresses.stride(0) | (1 << 30)
        page_words = (0, 0, 0)
        if self.paged_target:
            pages, entries = policy.resident_tables, policy.inputs["entries"]
            if (pages.dtype != torch.int32 or entries.dtype != torch.int32 or pages.stride(1) != 1
                    or not entries.is_contiguous() or pages.shape[0] < batch or entries.numel() < batch
                    or pages.shape[1] * 128 < self.output_stride):
                raise ValueError("Invalid LIFetchV2 graph-row Target page table")
            address_stride |= 1 << 31
            page_words = (pages.data_ptr(), entries.data_ptr(), pages.stride(0))
        self.owner_state = torch.tensor(
            [token_stride | (inverse.stride(0) << 32),
             address_stride | (min(history, forward.shape[1]) << 32),
             inputs.model_output_rows.data_ptr(), self.logical.data_ptr(), self.physical.data_ptr(),
             self.sfa.data_ptr() if width != 1 else 0, self.errors.data_ptr(), width | (lane << 32),
             *page_words, packed_width * lease.runtime.batch_get_token_bytes],
            dtype=torch.int64, device=workspace.device,
        )
        jettys, templates = queues
        fields = (
            None, self.keys, None, None, self.scales,
            inputs.query_lengths, inputs.key_lengths, None,
            workspace.scores, workspace.ready, None, inputs.query_ends,
            forward, self.lru, workspace.pending, workspace.tokens,
            workspace.destinations, None, workspace.status, workspace.misses,
            addresses, inverse, jettys, None, workspace.post_state, templates,
        )
        words = [tensor.data_ptr() if tensor is not None else 0 for tensor in fields]
        words.extend((
            lease.runtime.batch_get_token_bytes | (self.output_stride << 32),
            resident | (self.lru.shape[1] << 32),
            self.lru_bitmap.data_ptr(), self.row_owners.data_ptr(), self.tail_bounds.data_ptr(), policy.hbm.strides[group],
        ))
        if len(words) != 32:
            raise RuntimeError("LIFetchV2 requires 32 binding words")
        self.bindings = torch.tensor(words, dtype=torch.int64, device=workspace.device)

    def prepare(self, plans, *, prepare_inputs=True):
        self.plans = tuple(plans)
        self.decodes = tuple(plan for plan in self.plans if plan.decode)
        if prepare_inputs:
            rows = []
            output_start = 0
            for source_row, plan in enumerate(self.plans):
                if not plan.decode:
                    continue
                count = int(plan.stop - plan.begin)
                rows.append((plan, count, source_row, output_start, len(rows)))
                output_start += count
            if self.paged_target:
                # Stable partition only the operator's work. Model input rows,
                # compact output rows and the Target page-table rows stay put.
                rows.sort(key=lambda row: row[0].resident)
            counts = [count for _, count, _, _, _ in rows]
            starts = [int(plan.begin) for plan, _, _, _, _ in rows]
            owners = graph_row_owners([int(plan.owner) for plan, _, _, _, _ in rows],
                                      self.inputs.batch, self.owner_count)
            padding = [0] * (self.inputs.batch - len(rows))
            source_rows = [source for _, _, source, _, _ in rows]
            output_starts = None
            if self.paged_target:
                source_rows = [source | ((decode_row + 1) << 16) for _, _, source, _, decode_row in rows]
                output_starts = [start for _, _, _, start, _ in rows] + padding
            self.inputs.prepare(counts + padding, query_starts=starts + padding, query_owners=owners,
                                source_rows=source_rows + padding, output_starts=output_starts)

    tail_source = None

    @property
    def update(self):
        return self

    @property
    def logical_output(self):
        return self.logical

    @property
    def slot_output(self):
        return self.physical

    def select_decode(self, query, weights, metadata, query_scale):
        inputs, ws = self.inputs, self.workspace
        batch = inputs.batch
        stream = self.lease.check_stream()
        geometry = (batch, BATCH_PER_ROUND, self.history, self.aics, self.lanes)
        gather = self.plan.binding.data_ptr() if self.plan is not None else None
        pages = metadata.block_table
        if not (query_scale is not None and query.dtype == self.keys.dtype
                and weights.dtype == self.torch.bfloat16 and query_scale.dtype == self.scales.dtype
                and query.numel() == weights.numel() * 128 and query_scale.numel() == weights.numel()
                and weights.ndim == 2 and weights.shape[1] == self.inputs.index_heads
                and query.is_contiguous() and weights.stride(1) == 1 and query_scale.is_contiguous()
                and pages.ndim == 2 and pages.stride(1) == 1 and pages.dtype == self.torch.int32):
            raise ValueError("LIFetchV2 requires contiguous Q and scales, and row-strided weights and int32 Index pages")
        code = ws.launch(stream.npu_stream, self.bindings.data_ptr(), gather,
                         self.owner_state.data_ptr(), query.data_ptr(), weights.data_ptr(),
                         query_scale.data_ptr(), pages.data_ptr(), inputs.row_sources.data_ptr(),
                         weights.stride(0), pages.stride(0), self.tail_bounds.stride(0), *geometry)
        if code:
            raise RuntimeError(
                f"LIFetchV2 launch failed: native={code} batch={batch} history={self.history} "
                f"query_rows={weights.shape[0]} post_aivs={self.lanes} follower_descriptors={gather is not None}"
            )

    def attention_slots(self, token_count):
        return self.sfa[:token_count]


def bind_v2_selectors(torch, policy, config, batch, *, bind_runtime):
    setup, ws = policy.fused_setup, policy.fused_workspace
    cache_dir = Path(config.build_dir) / "lifetch"
    if ws.launch is None:
        (v1_library,) = build_libraries(cache_dir=cache_dir, cann=setup.cann, headers=setup.headers, soc=setup.soc)
        (library,) = build_libraries(cache_dir=cache_dir, cann=setup.cann, soc=setup.soc, operator="lifetchv2")
        bridge = ctypes.CDLL(str(library))
        binding_words = getattr(bridge, "lifetch_v2_binding_words", None)
        launch_service = getattr(bridge, "lifetch_v2_launch_model", None)
        if binding_words is None or launch_service is None:
            raise RuntimeError("Reinstall KVIP with the LIFetchV2 model input ABI")
        binding_words.restype = ctypes.c_uint32
        if binding_words() != 32:
            raise RuntimeError("LIFetchV2 requires the 32-word KVIP binding ABI")
        ws.launch = launch_service
        ws.launch.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_uint32] * 8
        ws.launch.restype = ctypes.c_int
        for group in policy.plan_layers:
            layer = policy.writer.groups[group]
            output = policy.bytes_outputs[group]
            lease = bind_runtime(policy.writer, layer.runtime_key, v1_library, output)
            context = lease.register_output(output)
            ws.queues[group] = queue_bindings(torch, context, ws.lanes, layer.geometry[0], ws.device)
        logging.getLogger("vllm").info(
            "KVAF decode backend=LIFetchV2 transport=urma groups=%d batch_capacity=%d post_aivs=%d",
            len(ws.queues), setup.batch, ws.lanes,
        )
    if batch not in ws.inputs_by_batch:
        ws.inputs_by_batch[batch] = QueryInputs(
            torch, batch, ws.device, index_heads=32, model_layout=True,
        )
    inputs = ws.inputs_by_batch[batch]
    return {
        group: V2Selector(
            torch, policy, ws, inputs, group,
            policy.writer.runtimes[policy.writer.groups[group].runtime_key].lease, ws.queues[group],
        )
        for group in policy.plan_layers
    }
