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


class PersistentFixture(PipelineFixture):
    def enable_value_wait(self):
        self.calls.append(("enable-value-wait",))

    def wait_ready(self, address, stream):
        self.calls.append(("wait-word", address, stream.npu_stream))

    def join_with_timeout(self, event, source, destination, timeout_ms):
        self.calls.append(("timed-join", event, source.npu_stream, destination.npu_stream, timeout_ms))

    def synchronize(self, stream, timeout_ms):
        self.calls.append(("timed-fence", stream.npu_stream, timeout_ms))

    def capture(self, addresses=(128, 256)):
        self.pipeline.submit_persistent(
            self.producer, lambda: self.calls.append(("clear",)),
            lambda stream: self.calls.append(("mix", stream.npu_stream)),
            lambda i, stream, lease: self.calls.append(("get", i, stream.npu_stream, lease)),
            addresses)


class DirectJoinFixture(PersistentFixture):
    words = tuple(128 * i for i in range(1, 6))

    def __init__(self, **changes):
        self.calls, self.created, self.fail_create = [], 0, None
        self.producer = self.consumer = self.stream(2)
        self.resolver = self.stream(3)
        self.result, self.bindings = object(), []
        options = dict(capacities=(32768,) * 5, resolver_stream=self.resolver, mix_ccu=True,
                       post_ccu=True, post_stripe=True, ccu_workers=7, direct_join=True)
        options.update(changes)
        self.pipeline = CcuPipeline(self, "ccu", self.result, self.consumer, acl=self, **options)

    def begin_get_graph(self, execution, output, capacity, stream, *, resolver_stream, prepared_addresses,
                        mix_args, post_ccu):
        assert execution == "ccu" and output is self.result and stream is self.consumer
        assert resolver_stream is self.resolver and not prepared_addresses
        assert capacity == 32768 and post_ccu and all(b is not mix_args for b in self.bindings)
        self.bindings.append(mix_args)
        return 100 + len(self.bindings)


def test_direct_join_forks_once_before_mix_and_joins_workers_on_capture_root():
    f = DirectJoinFixture()
    f.pipeline.prepare()
    assert f.created == 1
    f.capture(f.words)
    assert f.calls == [
        ("enable-value-wait",), ("clear",), ("dependency", 1, 2, 3), ("mix", 2),
        *(("get", i, 2, 101 + i) for i in range(5)),
    ]
    with pytest.raises(RuntimeError, match="fresh"):
        f.capture(f.words)
    f.calls.clear()
    # A graph can be replayed on a different stream from the capture root.
    f.pipeline.synchronize_replay(f.stream(4))
    f.pipeline.check()
    f.pipeline.close(SimpleNamespace(reset=lambda: f.calls.append(("reset",))))
    assert f.calls == [
        ("timed-fence", 4, 10000),
        *(("check", {"graph_lease": i}) for i in range(101, 106)),
        ("timed-fence", 2, 10000), ("timed-fence", 3, 10000), ("reset",),
        *(("end", i) for i in range(101, 106)), ("destroy", 1),
    ]


@pytest.mark.parametrize("invalid", [
    dict(mix_ccu=False), dict(post_ccu=False), dict(post_stripe=False), dict(ccu_workers=6),
    dict(capacities=(32768,) * 4), dict(capacities=(32768,) * 4 + (8192,)), dict(serial=True),
    dict(resolver_stream=None), dict(resolver_stream=SimpleNamespace(npu_stream=2)),
])
def test_direct_join_requires_the_independent_seven_worker_chain(invalid):
    with pytest.raises(ValueError, match="Direct join"):
        DirectJoinFixture(**invalid)


def test_direct_join_rejects_different_producer_or_split_launch_before_clearing():
    f = DirectJoinFixture()
    f.pipeline.prepare()
    for producer, tail in ((f.stream(1), None), (f.consumer, lambda _: None)):
        with pytest.raises(ValueError, match="Direct join"):
            f.pipeline.submit_persistent(producer, lambda: f.calls.append(("clear",)),
                                         None, None, f.words, launch_tail=tail)
    assert not f.calls
    f.pipeline.close()


@pytest.mark.parametrize("timeout_stream", (2, 3))
def test_direct_join_interrupted_worker_fork_keeps_leases_until_both_fences_succeed(timeout_stream):
    f = DirectJoinFixture()
    f.pipeline.prepare()

    def consume(index, stream, lease):
        assert stream is f.consumer and lease == 101 + index
        if index == 4:
            raise RuntimeError("partial CCU worker launch")

    with pytest.raises(RuntimeError, match="partial CCU worker"):
        f.pipeline.submit_persistent(f.producer, lambda: None, lambda _: None, consume, f.words)
    fence = f.synchronize

    def fail(stream, timeout_ms):
        if stream.npu_stream == timeout_stream:
            raise TimeoutError("device fence")
        fence(stream, timeout_ms)

    f.synchronize = fail
    with pytest.raises(TimeoutError, match="device fence"):
        f.pipeline.close(SimpleNamespace(reset=lambda: f.calls.append(("reset",))))
    assert f.pipeline.leases == tuple(range(101, 106))
    assert not any(op[0] in ("reset", "end", "destroy") for op in f.calls)
    f.synchronize = fence
    f.pipeline.close()
    assert f.pipeline.leases == (None,) * 5
    assert f.calls[-7:] == [("reset",), *(("end", i) for i in range(101, 106)), ("destroy", 1)]


def test_direct_join_retries_failed_replay_stream_fence_before_releasing_graph():
    f = DirectJoinFixture()
    f.pipeline.prepare()
    f.capture(f.words)
    replay = f.stream(4)
    fence = f.synchronize

    def timeout(stream, timeout_ms):
        if stream is replay:
            raise TimeoutError("replay fence")
        fence(stream, timeout_ms)

    f.synchronize = timeout
    with pytest.raises(TimeoutError, match="replay fence"):
        f.pipeline.synchronize_replay(replay)
    with pytest.raises(TimeoutError, match="replay fence"):
        f.pipeline.close(SimpleNamespace(reset=lambda: f.calls.append(("reset",))))
    assert not any(op[0] in ("reset", "end", "destroy") for op in f.calls)
    f.synchronize = fence
    f.calls.clear()
    f.pipeline.close()
    assert f.calls[:4] == [
        ("timed-fence", 2, 10000), ("timed-fence", 4, 10000), ("timed-fence", 3, 10000), ("reset",),
    ]


def test_single_mix_captures_per_round_waits_with_fork_and_bounded_join():
    f = PersistentFixture()
    f.pipeline.prepare()
    f.capture()
    assert f.calls == [
        ("begin", 8), ("begin", 4), ("enable-value-wait",), ("clear",), ("dependency", 1, 1, 2),
        ("mix", 1), ("wait-word", 128, 2), ("get", 0, 2, 5), ("wait-word", 256, 2),
        ("get", 1, 2, 9), ("timed-join", 3, 2, 1, 10000)]
    with pytest.raises(RuntimeError, match="fresh"):
        f.capture()
    f.pipeline.check()
    f.pipeline.close(SimpleNamespace(reset=lambda: f.calls.append(("reset",))))
    assert f.calls[-8:] == [("timed-fence", 1, 10000), ("timed-fence", 2, 10000), ("reset",),
                            ("end", 5), ("end", 9), ("destroy", 3), ("destroy", 2), ("destroy", 1)]


@pytest.mark.parametrize("addresses", [(128,), (128, 128), (8, 256), (0, 256), (128, 1 << 64)])
def test_persistent_rejects_invalid_ready_storage_before_capture(addresses):
    f = PersistentFixture()
    f.pipeline.prepare()
    with pytest.raises(ValueError, match="ready word"):
        f.capture(addresses)
    assert f.calls == [("begin", 8), ("begin", 4)]
    f.pipeline.close()


def test_persistent_requires_own_consumer_stream_and_prepared_nodes():
    f = PersistentFixture()
    with pytest.raises(RuntimeError, match="prepared"):
        f.capture()
    f.pipeline.close()
    f = PersistentFixture(serial=True)
    f.pipeline.prepare()
    with pytest.raises(ValueError, match="distinct streams"):
        f.capture()
    f.pipeline.close()


def test_persistent_keeps_leases_if_value_wait_enqueue_or_fence_fails():
    f = PersistentFixture()
    f.pipeline.prepare()
    def reject(address, stream):
        raise RuntimeError("aclrtValueWait failed with ACL error 207000")
    f.wait_ready = reject
    with pytest.raises(RuntimeError, match="207000"):
        f.capture()
    assert not any(call[0] == "get" for call in f.calls)
    fence = f.synchronize
    def timeout(stream, timeout_ms):
        raise RuntimeError("aclrtSynchronizeStreamWithTimeout failed")
    f.synchronize = timeout
    with pytest.raises(RuntimeError, match="WithTimeout"):
        f.pipeline.close(SimpleNamespace(reset=lambda: f.calls.append(("reset",))))
    assert f.pipeline.leases == (5, 9) and ("reset",) not in f.calls
    f.synchronize = fence
    f.pipeline.close()
    assert ("reset",) in f.calls


def test_consumer_first_schedule_on_replay_sees_fresh_and_empty_publications():
    f = PersistentFixture()
    f.pipeline.prepare()
    f.capture()
    operations = f.calls[3:]
    ready, counts = {128: 1, 256: 1}, [99, 99]

    def replay(new_counts, *, missing_round=None):
        streams = {1: [], 2: []}
        signals, result, trace = set(), [], []
        for op, *args in operations:
            if op == 'clear':
                streams[1].append(('clear',))
            elif op in ('dependency', 'timed-join'):
                event, src, dest = args[:3]
                streams[src].append(('record', event))
                streams[dest].append(('wait-event', event))
            elif op == 'mix':
                # Model publication at separate points within this single MIX.
                streams[args[0]].extend([('publish', 0), ('work',), ('publish', 1)])
            elif op == 'wait-word':
                streams[args[1]].append(('wait-word', args[0]))
            elif op == 'get':
                streams[args[1]].append(('get', args[0]))
        while any(streams.values()):
            moved = False
            # Try the consumer before the producer to expose stale flags.
            for commands in (streams[2], streams[1]):
                if not commands:
                    continue
                op, *args = commands[0]
                if op == 'wait-event' and args[0] not in signals:
                    continue
                if op == 'wait-word' and ready[args[0]] != 1:
                    continue
                if op == 'clear':
                    ready.update({128: 0, 256: 0})
                if op == 'record':
                    signals.add(args[0])
                if op == 'publish':
                    index = args[0]
                    counts[index] = new_counts[index]
                    if index != missing_round:
                        ready[(index + 1) * 128] = 1
                if op == 'get':
                    result.append(counts[args[0]])
                trace.append(tuple(commands.pop(0)))
                moved = True
            if not moved:
                assert missing_round is not None and len(result) == missing_round
                raise TimeoutError('unpublished round stalled the consumer')
        assert trace.index(('publish', 0)) < trace.index(('get', 0)) <= trace.index(('publish', 1))
        return result

    assert replay([2, 1]) == [2, 1]
    assert replay([0, 3]) == [0, 3]
    with pytest.raises(TimeoutError, match='unpublished'):
        replay([0, 4], missing_round=1)
    f.pipeline.close()
