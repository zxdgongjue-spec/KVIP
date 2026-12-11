from types import SimpleNamespace

import pytest

from b16_ccu_pipeline import CcuPipeline


class PipelineFixture:
    def __init__(self, *, serial=False, capacities=(4, 8), fail_create=None):
        self.calls = []
        self.created = 0
        self.fail_create = fail_create
        self.consumer = self.stream(2)
        self.producer = self.consumer if serial else self.stream(1)
        self.result = object()
        self.pipeline = CcuPipeline(self, "ccu", self.result, self.consumer, capacities,
                                    serial=serial, acl=self)

    def stream(self, handle):
        return SimpleNamespace(npu_stream=handle, synchronize=lambda: self.calls.append(("sync", handle)))

    def create(self):
        self.created += 1
        if self.created == self.fail_create:
            raise RuntimeError("create failed")
        return self.created

    def record_and_wait(self, event, source, dest):
        self.calls.append(("dependency", event, source.npu_stream, dest.npu_stream))

    def destroy(self, event):
        self.calls.append(("destroy", event))

    def begin_get_graph(self, execution, output, capacity, stream):
        assert execution == "ccu" and output is self.result and stream is self.consumer
        self.calls.append(("begin", capacity))
        return capacity + 1

    def check_batch_get_status(self, stream, **kwargs):
        assert stream is self.consumer
        self.calls.append(("check", kwargs))

    def end_get_graph(self, lease, stream, *, discard_result):
        assert stream is self.consumer and discard_result
        self.calls.append(("end", lease))

    def submit(self, **kwargs):
        self.pipeline.submit(self.producer,
                             lambda i, stream: self.calls.append(("produce", i, stream.npu_stream)),
                             lambda i, stream, lease: self.calls.append(("consume", i, stream.npu_stream, lease)),
                             **kwargs)


def test_parallel_capture_uses_per_chunk_events_and_leases_then_joins():
    f = PipelineFixture()
    f.submit()  # Eager Gets use lease zero on the consumer.
    f.pipeline.check()
    assert ("consume", 1, 2, 0) in f.calls and f.calls[-1] == ("check", {"execution": "ccu"})
    f.calls.clear()
    f.pipeline.prepare()
    assert f.pipeline.leases == (5, 9)
    f.submit(capture=True)
    f.pipeline.check()
    assert f.calls == [
        ("begin", 8), ("begin", 4),
        ("produce", 0, 1), ("dependency", 1, 1, 2), ("consume", 0, 2, 5),
        ("produce", 1, 1), ("dependency", 2, 1, 2), ("consume", 1, 2, 9),
        ("dependency", 3, 2, 1), ("check", {"graph_lease": 5}), ("check", {"graph_lease": 9}),
    ]
    f.pipeline.close(SimpleNamespace(reset=lambda: f.calls.append(("reset",))))
    assert f.calls[-8:] == [("sync", 1), ("sync", 2), ("reset",), ("end", 5), ("end", 9),
                            ("destroy", 3), ("destroy", 2), ("destroy", 1)]
    f.pipeline.close()


def test_serial_control_captures_same_gets_without_cross_stream_events():
    f = PipelineFixture(serial=True)
    f.pipeline.prepare()
    f.submit(capture=True, serial=True)
    assert f.calls == [("begin", 8), ("begin", 4), ("produce", 0, 2), ("consume", 0, 2, 5),
                       ("produce", 1, 2), ("consume", 1, 2, 9)]
    assert f.created == 0
    f.pipeline.close()


def test_partial_event_and_lease_setup_releases_acquired_resources():
    f = PipelineFixture.__new__(PipelineFixture)
    with pytest.raises(RuntimeError, match="create failed"):
        f.__init__(fail_create=2)
    assert f.calls == [("destroy", 1)]

    f = PipelineFixture()
    begin = f.begin_get_graph
    def fail_second(execution, output, capacity, stream):
        if capacity == 4:
            raise RuntimeError("prepare failed")
        return begin(execution, output, capacity, stream)
    f.begin_get_graph = fail_second
    with pytest.raises(RuntimeError, match="prepare failed"):
        f.pipeline.prepare()
    assert f.calls == [("begin", 8), ("end", 9), ("destroy", 3), ("destroy", 2), ("destroy", 1)]


def test_failed_sync_and_partial_capture_hold_resources_for_retry():
    f = PipelineFixture()
    f.pipeline.prepare()
    def fail(*args):
        raise RuntimeError("device error")
    with pytest.raises(RuntimeError, match="device error"):
        f.pipeline.submit(f.producer, lambda i, s: None, fail, capture=True)
    sync = f.consumer.synchronize
    f.consumer.synchronize = fail
    graph = SimpleNamespace(reset=lambda: f.calls.append(("reset",)))
    with pytest.raises(RuntimeError, match="device error"):
        f.pipeline.close(graph)
    assert f.pipeline.leases == (5, 9) and ("reset",) not in f.calls
    assert not any(c[0] in ("end", "destroy") for c in f.calls)
    f.consumer.synchronize = sync
    f.pipeline.close()
    assert ("reset",) in f.calls and f.pipeline.leases == (None, None)


def test_discard_retries_node_waiting_for_sibling():
    f = PipelineFixture(serial=True)
    f.pipeline.prepare()
    ended = []
    def end(lease, stream, *, discard_result):
        ended.append(lease)
        if lease == 5 and 9 not in ended:
            raise RuntimeError("discard remaining Get graph leases")
    f.end_get_graph = end
    f.pipeline.close()
    assert ended == [5, 9, 5] and f.pipeline.leases == (None, None)


def test_close_can_retain_results_for_every_lease():
    f = PipelineFixture(serial=True)
    f.pipeline.prepare()
    flags = []
    f.end_get_graph = lambda lease, stream, *, discard_result: flags.append((lease, discard_result))
    f.pipeline.close(discard_result=False)
    assert flags == [(5, False), (9, False)]
