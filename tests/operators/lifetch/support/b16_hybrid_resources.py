# SPDX-License-Identifier: Apache-2.0
"""One KVAF runtime, with separate Direct AIV Fetch and Post CCU leases."""

import ctypes
import struct

from b16_ccu_pipeline import _STATUS_BYTES, _SYNC_BYTES


# KVAF batch_get_abi.h, KvafBatchGetDirectUrmaEntity v2. Read the immutable
# entities once, outside capture. Skip provider-owned credentials, EID and
# padding. Never write to or reset the persistent queues.
_ENTITY = struct.Struct("<2I2Q8x2Q8x2Q4I16x2Q4x2I4xQ48x")
_WORKERS = 4
_TOKEN = 656
_MAX = (1 << 64) - 1


def _aiv(kvaf):
    return kvaf.GetExecutionConfig("urma", "aiv", "direct")


def hybrid_get_resources(kvaf, get_kernel, get, get_budget):
    """Keep CCU as the default Get, using AIV only for the borrowed Fetch binding."""
    if (get.transport, get.executor, get.algorithm) != ("urma", "ccu", "direct"):
        raise ValueError("Hybrid Get requires a Direct URMA CCU default")
    budget = kvaf.ExecutionResources(cores=_WORKERS, jettys=1, max_inflight_total=1280,
                                     request_capacity=65536, kernel_path=str(get_kernel))
    return [(get, get_budget), (_aiv(kvaf), budget)]


def _check_span(base, size, name):
    if base <= 0 or size <= 0 or base > _MAX - size:
        raise ValueError(f"Invalid hybrid {name} address range")


def _reserve(spans, base, size, name):
    _check_span(base, size, name)
    for lo, hi, other in spans:
        if lo < base + size and base < hi:
            raise ValueError(f"Hybrid {name} overlaps {other}")
    spans.append((base, base + size, name))


class HybridFetchLease:
    """Pin the Fetch binding through both clean and diagnostic CCU captures.

    The caller closes the CCU pipeline and destroys its graphs before close().
    Only those leases use the capture stream. This AIV lease always retires on
    the stream that opened it, even when a profile creates new CCU streams.
    """

    def __init__(self, kvaf, runtime, output, stream):
        self._runtime, self._stream, self._output = runtime, stream, output
        self._execution = _aiv(kvaf)
        self._lease = None
        self._spans = None

    def open(self, copy):
        if self._lease is not None:
            raise RuntimeError("Hybrid AIV lease is already open")
        self._lease = self._runtime.begin_get_graph(self._execution, self._output, 1, self._stream)
        try:
            resources = self._runtime.get_graph_urma_resources(self._lease)
            self._audit_aiv(copy, resources)
            return resources
        except BaseException:
            self.close()
            raise

    def _audit_aiv(self, copy, resources):
        if (resources["worker_count"], resources["jettys_per_core"]) != (_WORKERS, 1):
            raise ValueError("Hybrid Fetch requires four workers with one Jetty each")
        output = self._output.data_ptr(), self._output.numel() * self._output.element_size()
        spans = []
        _reserve(spans, *output, "output")
        entities = resources["device_channel_entity"]
        length = _WORKERS * _ENTITY.size
        _reserve(spans, entities, length, "AIV entities")
        _reserve(spans, resources["device_queue_state"], _WORKERS * 64, "AIV queues")
        buffer = ctypes.create_string_buffer(length)
        rc = copy(buffer, length, entities, length, 2)  # ACL_MEMCPY_DEVICE_TO_HOST
        if rc:
            raise RuntimeError(f"Hybrid AIV entity read failed ({rc})")
        jettys, tpns, sq_dbs, cq_dbs = [], [], set(), set()
        for i, record in enumerate(_ENTITY.iter_unpack(buffer)):
            (magic, version, canonical, size, local, local_size, sq, sq_db, jetty, depth, tpn, wqe,
             cq, cq_db, cq_depth, cqe, registered) = record
            if ((magic, version) != (0x4B564155, 2) or (local, local_size) != output or size < 128 * _TOKEN or not tpn
                    or (depth, wqe) != (32768, 64) or not cq_depth or cqe < 32 or not sq_db or not cq_db):
                raise ValueError(f"Invalid hybrid AIV entity {i}")
            _check_span(canonical, size, "canonical DDR")
            _check_span(registered, size, "AIV DDR registration")
            if i == 0:
                remote = canonical, size
            elif remote != (canonical, size):
                raise ValueError(f"Hybrid AIV entity {i} has a different DDR allocation")
            # CCU data Jettys are fixed to 1024..1030. AIV uses dynamically
            # allocated USER_CTL Jettys. TPN reuse does not imply queue reuse.
            if jetty in jettys or 1024 <= jetty < 1031 or sq_db in sq_dbs or cq_db in cq_dbs:
                raise ValueError(f"Hybrid AIV Jetty or doorbell collision at worker {i}")
            _reserve(spans, sq, depth * wqe, f"SQ {i}")
            _reserve(spans, cq, cq_depth * cqe, f"CQ {i}")
            jettys.append(jetty)
            tpns.append(tpn)
            sq_dbs.add(sq_db)
            cq_dbs.add(cq_db)
        self._spans, self._domain = spans, output + remote
        print(f"HYBRID_AIV ready=1 workers=4 jettys={','.join(map(str, jettys))} "
              f"tpns={','.join(map(str, tpns))}", flush=True)

    def check_mix(self, post_leases, expanded):
        """Cross-check the already validated CcuPipeline.mix_snapshot before replay."""
        if self._spans is None:
            raise RuntimeError("Hybrid AIV lease is not open")
        if not post_leases:
            raise ValueError("Hybrid Get has no Post leases")
        spans = self._spans.copy()
        table = expanded.addresses.data_ptr(), expanded.valid.data_ptr()
        capacity = expanded.addresses.numel()
        if capacity != expanded.valid.numel():
            raise ValueError("Hybrid address and validity table capacities differ")
        _reserve(spans, table[0], capacity * 8, "address table")
        _reserve(spans, table[1], capacity, "validity table")
        for i, args in enumerate(post_leases):
            # The shared table stores canonical CPU addresses. Fetch adds its
            # own registration delta in the WQE. CCU uses the same offset
            # from its own MR, which need not have the same VA as the AIV MR.
            # BatchGetFromTensors has no host table: both capacity fields
            # therefore describe the entire expanded device table.
            if (args[:2] != table or args[6:10] != self._domain or args[11] < args[9]
                    or args[18:21] != (capacity, capacity, self._domain[1] // _TOKEN)
                    or args[21:26] != (_TOKEN, 128, 64, 7, 0) or args[27:] != (0, 1, 0)):
                raise ValueError(f"Hybrid CCU lease {i} differs from the AIV output, table or DDR domain")
            _check_span(args[10], args[11], "CCU DDR registration")
            desc, size, status, sync = args[12:16]
            if sync != status + _STATUS_BYTES or not size:
                raise ValueError(f"Invalid hybrid CCU workspace {i}")
            _reserve(spans, args[5], 4, f"CCU miss count {i}")
            _reserve(spans, desc, size + 64, f"CCU descriptors and gate {i}")
            _reserve(spans, status, _STATUS_BYTES + _SYNC_BYTES, f"CCU status {i}")

    def close(self):
        if self._lease is not None:
            self._runtime.end_get_graph(self._lease, self._stream, discard_result=True)
            self._lease = self._spans = None
