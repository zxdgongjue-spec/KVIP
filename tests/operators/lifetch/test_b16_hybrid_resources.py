# SPDX-License-Identifier: Apache-2.0
import ctypes
import struct
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from b16_ccu_pipeline import CcuPipeline, MIX_ARGS
from b16_hybrid_resources import HybridFetchLease, hybrid_get_resources


def _config(transport, executor, algorithm):
    return SimpleNamespace(transport=transport, executor=executor, algorithm=algorithm)


_KVAF = SimpleNamespace(GetExecutionConfig=_config, ExecutionResources=SimpleNamespace)
_CCU = _config("urma", "ccu", "direct")


def _tensor(address, size=1):
    return SimpleNamespace(data_ptr=lambda: address, numel=lambda: size, element_size=lambda: 1)


class Runtime:
    def __init__(self):
        self.stream = SimpleNamespace(npu_stream=1)
        self.output = _tensor(0x100000, 656 * 128)
        self.table = SimpleNamespace(addresses=_tensor(0x200000, 32), valid=_tensor(0x201000, 32))
        self.resources = dict(worker_count=4, jettys_per_core=1, device_channel_entity=0x300000,
                              device_core_status=0x301000, device_queue_state=0x303000)
        self.entities = bytearray(4 * 192)
        # Populate fields at the C ABI offsets, independent of the reader's format.
        for i in range(4):
            offset, sq = i * 192, 0x10000000 + i * 0x300000
            struct.pack_into("<IIQQII", self.entities, offset, 0x4b564155, 2, 0x90000000, 0x400000, 1, 2)
            struct.pack_into("<QQII", self.entities, offset + 32, self.output.data_ptr(), self.output.numel(), 3, 2)
            struct.pack_into("<QQIIII", self.entities, offset + 56, sq, 0x400000 + 8 * i, 9000 + i, 32768, 50 + i, 64)
            struct.pack_into("<QQIII", self.entities, offset + 104, sq + 0x200000, 0x500000 + 8 * i, i, 16384, 64)
            struct.pack_into("<Q", self.entities, offset + 136, 0x80000000)
        self.leases = {}
        self.ended = []
        self.fetch = HybridFetchLease(_KVAF, self, self.output, self.stream)

    def copy(self, dst, capacity, src, length, kind):
        assert (capacity, src, length, kind) == (768, 0x300000, 768, 2)
        ctypes.memmove(dst, bytes(self.entities), length)
        return 0

    def begin_get_graph(self, execution, output, capacity, stream, **kw):
        assert self.output is output
        lease = len(self.leases) + len(self.ended) + 1
        if execution.executor == "aiv":
            assert capacity == 1 and stream is self.stream and not kw
        else:
            assert execution == _CCU and capacity == 32768 and kw["post_ccu"]
            assert stream.npu_stream == 2 and kw["resolver_stream"].npu_stream == 3
        self.leases[lease] = stream, kw.get("mix_args")
        return lease

    def get_graph_urma_resources(self, lease):
        assert self.leases[lease] == (self.stream, None)
        return self.resources

    def end_get_graph(self, lease, stream, *, discard_result):
        assert discard_result and stream is self.leases[lease][0]
        self.ended.append(lease)
        del self.leases[lease]

    def mix(self, i=0, profiling=False):
        desc = 0x20000000 + i * 0x200000
        status = desc + 0x180000
        # Same canonical CPU allocation, distinct AIV/CCU registration VAs.
        return (self.table.addresses.data_ptr(), self.table.valid.data_ptr(), 1, 2, 3, 0x600000 + i * 4,
                self.output.data_ptr(), self.output.numel(), 0x90000000, 0x400000, 0xA0000000, 0x400000,
                desc, 0x100000, status, status + 128, 0, 32768, 32, 32, 128,
                656, 128, 64, 7, 0, int(profiling), 0, 1, 0)


def test_hybrid_keeps_ccu_default_and_separate_aiv_budget():
    budget = object()
    ccu, (execution, aiv) = hybrid_get_resources(_KVAF, "kernel.o", _CCU, budget)
    assert ccu == (_CCU, budget)
    assert execution == _config("urma", "aiv", "direct")
    assert vars(aiv) == dict(cores=4, jettys=1, max_inflight_total=1280,
                             request_capacity=65536, kernel_path="kernel.o")
    with pytest.raises(ValueError, match="CCU default"):
        hybrid_get_resources(_KVAF, "kernel.o", execution, budget)


@pytest.mark.parametrize("groups", [4, 6, 8])
def test_one_aiv_lease_across_both_ccu_graphs(groups, capsys):
    runtime = Runtime()
    assert runtime.fetch.open(runtime.copy) is runtime.resources
    with pytest.raises(RuntimeError, match="already open"):
        runtime.fetch.open(runtime.copy)
    for profiling in (False, True):
        capture = SimpleNamespace(npu_stream=2)
        pipeline = CcuPipeline(runtime, _CCU, runtime.output, capture, [32768] * groups, acl=Mock(),
                               resolver_stream=SimpleNamespace(npu_stream=3), mix_ccu=True, post_ccu=True,
                               post_stripe=True, ccu_workers=7, direct_join=True, paired=True).prepare()

        def consume(i, stream, lease):
            owner, binding = runtime.leases[lease]
            assert owner is stream
            MIX_ARGS.pack_into(binding, 0, *runtime.mix(i, profiling))

        pipeline.submit_persistent(capture, Mock(), Mock(), consume, [128 * (i + 1) for i in range(groups)])
        columns = [[_tensor(j) for j in runtime.mix(i)[2:6]] for i in range(groups)]
        snapshot = pipeline.mix_snapshot(columns, profiling=profiling)
        runtime.fetch.check_mix(list(MIX_ARGS.iter_unpack(snapshot)), runtime.table)
        pipeline.close()
        assert list(runtime.leases) == [1]
    runtime.fetch.close()
    runtime.fetch.close()
    assert not runtime.leases and runtime.ended[-1] == 1
    assert capsys.readouterr().out == "HYBRID_AIV ready=1 workers=4 jettys=9000,9001,9002,9003 tpns=50,51,52,53\n"


@pytest.mark.parametrize("field,value", [
    (0, 0), (4, 1), (8, 1), (16, 655), (32, 0x1234), (40, 1), (56, 0x10000040),
    (64, 0x400000), (72, 9000), (72, 1024), (72, 1030), (76, 64), (80, 0),
    (104, 0x10200000), (112, 0x500000), (128, 16), (136, (1 << 64) - 1),
])
def test_reject_invalid_entity_or_queue_alias_and_retire_lease(field, value):
    runtime = Runtime()
    struct.pack_into("<Q" if field in (8, 16, 32, 40, 56, 64, 104, 112, 136) else "<I",
                     runtime.entities, 192 + field, value)
    with pytest.raises(ValueError):
        runtime.fetch.open(runtime.copy)
    assert runtime.ended == [1]


@pytest.mark.parametrize("field,value", [
    (0, 123), (1, 123), (6, 10), (7, 656), (8, 0x80000000), (9, 0x401000), (10, 0),
    (11, 0x3FFFFF), (12, 0x303000), (12, 0x1ff00000), (12, 0x20000000), (5, 0x600000),
    (12, 0x10000000), (14, 0x300000), (18, 30), (19, 31), (20, 129), (24, 6), (25, 2),
])
def test_reject_misbound_ccu_domains_and_overlapping_gate(field, value):
    runtime = Runtime()
    runtime.fetch.open(runtime.copy)
    args = list(runtime.mix(1))
    args[field] = value
    if field == 14:
        args[15] = value + 128
    with pytest.raises(ValueError):
        runtime.fetch.check_mix([runtime.mix(), tuple(args)], runtime.table)
    runtime.fetch.close()


def test_independent_queues_can_reuse_transport_paths(capsys):
    runtime = Runtime()
    for i in range(4):
        struct.pack_into("<I", runtime.entities, 192 * i + 80, 8388643)
        struct.pack_into("<Q", runtime.entities, 192 * i + 136, 0x80000000 + i * 0x400000)
    runtime.fetch.open(runtime.copy)
    runtime.fetch.check_mix([runtime.mix()], runtime.table)
    runtime.fetch.close()
    assert "tpns=8388643,8388643,8388643,8388643" in capsys.readouterr().out


def test_bad_resource_geometry_or_readback_releases_only_aiv():
    runtime = Runtime()
    runtime.resources["jettys_per_core"] = 2
    with pytest.raises(ValueError, match="one Jetty"):
        runtime.fetch.open(runtime.copy)
    runtime.resources["jettys_per_core"] = 1
    with pytest.raises(RuntimeError, match="read failed"):
        runtime.fetch.open(lambda *_: 15)
    assert runtime.ended == [1, 2]


def test_close_failure_keeps_lease_for_retry():
    runtime = Runtime()
    runtime.fetch.open(runtime.copy)
    close = runtime.end_get_graph
    runtime.end_get_graph = Mock(side_effect=RuntimeError("fence failed"))
    with pytest.raises(RuntimeError, match="fence failed"):
        runtime.fetch.close()
    runtime.end_get_graph = close
    runtime.fetch.close()
    assert runtime.ended == [1]
    with pytest.raises(RuntimeError, match="not open"):
        runtime.fetch.check_mix([runtime.mix()], runtime.table)
