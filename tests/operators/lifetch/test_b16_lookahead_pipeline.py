# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the stream dependencies emitted by the lookahead capture."""
from types import SimpleNamespace

import pytest

from b16_ccu_pipeline import CcuPipeline, MIX_ARGS


def _stream(handle):
    return SimpleNamespace(npu_stream=handle)


class Capture:
    """Record the ACL and graph-lease calls without importing a device runtime."""

    def __init__(self, capacities=(4, 12, 8, 12), *, resolver=3, prepared=False, caller=1, early=False,
                 mix_ccu=False, post_ccu=False, post_stripe=False, ccu_workers=4):
        self.caller, self.consumer = _stream(caller), _stream(2)
        self.resolver = None if resolver is None else _stream(resolver)
        self.prepared = prepared
        self.output = SimpleNamespace(data_ptr=lambda: 0x1000)
        self.words = tuple(128 * (i + 1) for i in range(len(capacities)))
        self.bound_words = {}
        self.mix_args = {}
        self.post_ccu = post_ccu
        self.ready_words = tuple(SimpleNamespace(data_ptr=lambda a=a: a) for a in self.words) if early else None
        self.ops, self.events, self.nodes = [], [], {}
        self.pipeline = CcuPipeline(self, "ccu", self.output, self.consumer, capacities, acl=self,
                                    resolver_stream=self.resolver, prepared_addresses=prepared,
                                    ready_words=self.ready_words, mix_ccu=mix_ccu, post_ccu=post_ccu,
                                    post_stripe=post_stripe, ccu_workers=ccu_workers)

    def create(self):
        event = len(self.events) + 1
        self.events.append(event)
        return event

    def destroy(self, event):
        self.ops.append(("destroy", event))

    def enable_value_wait(self):
        self.ops.append(("enable",))

    def record_and_wait(self, event, source, destination):
        self.ops.append(("fork", event, source.npu_stream, destination.npu_stream))

    def join_with_timeout(self, event, source, destination, timeout_ms):
        assert timeout_ms > 0
        self.ops.append(("join", event, source.npu_stream, destination.npu_stream))

    def wait_ready(self, address, stream):
        self.ops.append(("wait", address, stream.npu_stream))

    def synchronize(self, stream, timeout_ms):
        assert timeout_ms > 0
        self.ops.append(("sync", stream.npu_stream))

    def begin_get_graph(self, execution, output, capacity, consumer, *, resolver_stream=None,
                        prepared_addresses=False, ready_word=None, mix_args=None, post_ccu=False):
        assert post_ccu is self.post_ccu
        assert execution == "ccu" and output is self.output and consumer is self.consumer
        assert resolver_stream is self.resolver and prepared_addresses is self.prepared
        lease = 100 + len(self.nodes)
        self.nodes[lease] = capacity
        self.bound_words[lease] = ready_word
        self.mix_args[lease] = mix_args
        return lease

    def end_get_graph(self, lease, stream, *, discard_result):
        assert stream is self.consumer and discard_result
        self.ops.append(("end", lease))

    def capture(self, fail_at=None):
        def consume(index, stream, lease):
            assert stream is self.consumer
            if index == fail_at:
                raise RuntimeError("capture failed")
            self.ops.append(("get", index, stream.npu_stream, lease))

        self.pipeline.submit_persistent(
            self.caller, lambda: self.ops.append(("clear",)),
            lambda stream: self.ops.append(("mix", stream.npu_stream)), consume, self.words)


@pytest.mark.parametrize("profiling", [False, True])
@pytest.mark.parametrize("post_ccu", [False, True])
def test_mix_gates_cleared_before_fork_and_lease_args_frozen_in_row_order(profiling, post_ccu):
    f = Capture(capacities=(32768, 32768, 32768, 32768, 8192), resolver=None, mix_ccu=True, post_ccu=post_ccu)
    f.pipeline.prepare()
    try:
        f.capture()
        assert [op[0] for op in f.ops] == ["enable", "clear", "fork", "mix"] + ["get"] * 5 + ["join"]
        assert [op[3] for op in f.ops if op[0] == "get"] == list(f.pipeline.leases)
        columns = []
        for i, lease in enumerate(f.pipeline.leases):
            addresses = [0x2000 + 256 * i + j * 64 for j in range(4)]
            columns.append([SimpleNamespace(data_ptr=lambda addr=addr: addr) for addr in addresses])
            desc = 0x100000 * (i + 1)
            size = 8 * (584 + (f.nodes[lease] // 8192) * 17416)
            status = desc + size + 64
            MIX_ARGS.pack_into(f.mix_args[lease], 0, 1, 2, *addresses, f.output.data_ptr(), 65600,
                               1, 1, 1, 1, desc, size, status, status + 128, 0,
                               f.nodes[lease], 10, 10, 100, 656, 128, 64, 4, 0 if post_ccu else 2,
                               int(profiling), 0, 0, 0)
        snapshot = f.pipeline.mix_snapshot(columns, profiling=profiling)
        assert len(snapshot) == 192 * 5
        assert snapshot == b"".join(f.mix_args[lease] for lease in f.pipeline.leases)
        with pytest.raises(ValueError, match="producer list"):
            f.pipeline.mix_snapshot(columns[::-1], profiling=profiling)
        with pytest.raises(ValueError, match="producer list"):
            f.pipeline.mix_snapshot(columns, profiling=not profiling)
        # A stale descriptor MR from another group could release the wrong gate.
        first, second = [f.mix_args[lease] for lease in f.pipeline.leases[:2]]
        addr, size, status = MIX_ARGS.unpack(first)[12:15]
        before = bytes(second)
        second[168:172] = (2 if post_ccu else 0).to_bytes(4, "little")
        with pytest.raises(ValueError, match="producer list 1"):
            f.pipeline.mix_snapshot(columns, profiling=profiling)
        second[:] = before
        if post_ccu:
            second[104:112] = (size - 64).to_bytes(8, "little")
            with pytest.raises(ValueError, match="workspace too small"):
                f.pipeline.mix_snapshot(columns, profiling=profiling)
            second[:] = before
        for alias in (addr, addr + size, status + 128, (1 << 64) - 64):
            second[96:104] = alias.to_bytes(8, "little")
            with pytest.raises(ValueError, match="producer list 1"):
                f.pipeline.mix_snapshot(columns, profiling=profiling)
    finally:
        f.pipeline.close()


def test_mix_rejects_separate_resolver_stream():
    with pytest.raises(ValueError, match="MIX resolution"):
        Capture(mix_ccu=True)
    with pytest.raises(ValueError, match="complete rows"):
        Capture(mix_ccu=True, post_ccu=True, resolver=None)


@pytest.mark.parametrize("workers,fork,tail", [(4, None, 8192), (4, 3, 8192), (6, 3, 8192), (6, 3, 32768), (7, 3, 32768)])
@pytest.mark.parametrize("profile", [0, 1])
def test_striped_post_forks_from_clear_and_checks_worker_workspace(workers, fork, tail, profile):
    f = Capture(capacities=(32768, 32768, 32768, 32768, tail), resolver=fork, mix_ccu=True,
                post_ccu=True, post_stripe=True, ccu_workers=workers)
    f.pipeline.prepare()
    try:
        f.capture()
        expected = [("enable",), ("clear",), ("fork", 1, 1, 2)]
        if fork:
            expected.append(("fork", 2, 1, fork))
        expected.append(("mix", 1))
        expected.extend(("get", i, 2, lease) for i, lease in enumerate(f.pipeline.leases))
        assert f.ops[:-1] == expected and f.ops[-1][:4] == ("join", 6, 2, 1)
        columns = []
        for i, lease in enumerate(f.pipeline.leases):
            addrs = [0x10000 + 256 * i + j * 64 for j in range(4)]
            columns.append([SimpleNamespace(data_ptr=lambda addr=addr: addr) for addr in addrs])
            desc = 0x100000 * (i + 1)
            capacity = f.nodes[lease]
            # Each worker has a prologue, enough subsequent full waves for
            # its longest possible list and two fixed tail records.
            later = (capacity - 1) // (workers * 64)
            size = 8 * (workers * (144 + later * 136 + 104 + 40) + 8)
            status = desc + size + 64
            MIX_ARGS.pack_into(f.mix_args[lease], 0, 1, 2, *addrs, f.output.data_ptr(), 65600,
                               1, 1, 1, 1, desc, size, status, status + 128, 0, capacity,
                               10, 10, 100, 656, 128, 64, workers, 0, profile, 0, 1, 0)
        assert len(f.pipeline.mix_snapshot(columns, profiling=profile)) == 192 * 5
        if tail == 32768 and workers in (6, 7):
            assert len(f.pipeline.mix_snapshot(columns, profiling=profile, post_aligned=True)) == 192 * 5
            last = f.mix_args[f.pipeline.leases[-1]]
            valid = MIX_ARGS.unpack(last)
            for field in (0, 1, 7, 8, 9, 10, 11, 18, 19, 20):
                changed = list(valid)
                changed[field] += 1
                MIX_ARGS.pack_into(last, 0, *changed)
                with pytest.raises(ValueError, match="address domain changed"):
                    f.pipeline.mix_snapshot(columns, profiling=profile, post_aligned=True)
            MIX_ARGS.pack_into(last, 0, *valid)
        else:
            with pytest.raises(ValueError, match="five full"):
                f.pipeline.mix_snapshot(columns, profiling=profile, post_aligned=True)
        blob = f.mix_args[f.pipeline.leases[0]]
        original = MIX_ARGS.unpack(blob)
        for index, wrong in ((13, original[13] - 64), (24, 10 - workers), (25, 2), (28, 0)):
            fields = list(original)
            fields[index] = wrong
            MIX_ARGS.pack_into(blob, 0, *fields)
            with pytest.raises(ValueError, match="producer list 0"):
                f.pipeline.mix_snapshot(columns, profiling=profile)
    finally:
        f.pipeline.close()


def test_stripe_requires_post_and_disjoint_fork_for_six_or_seven_workers():
    for workers, resolver, post in ((6, None, True), (7, None, True), (8, 3, True), (5, 3, True), (4, None, False)):
        with pytest.raises(ValueError, match="Striped Post"):
            Capture(capacities=(32768,), resolver=resolver, mix_ccu=True, post_ccu=post,
                    post_stripe=True, ccu_workers=workers)


def test_first_mix_completion_releases_one_get_and_tail_uses_per_list_waits():
    f = Capture(capacities=(4, 3, 1))
    f.pipeline.prepare()
    try:
        f.pipeline.submit_persistent(f.caller, lambda: f.ops.append(("clear",)),
            lambda s: f.ops.append(("head_mix", s.npu_stream)),
            lambda i, s, lease: f.ops.append(("get", i, s.npu_stream, lease)), f.words,
            launch_tail=lambda s: f.ops.append(("tail_mix", s.npu_stream)))
        assert [op[0] for op in f.ops] == [
            "enable", "clear", "fork", "head_mix", "fork", "get", "tail_mix",
            "wait", "get", "wait", "get", "join"]
        assert [op[2:] for op in f.ops if op[0] == "fork"] == [(1, 2), (1, 3)]
        assert [(op[1], op[2]) for op in f.ops if op[0] == "wait"] == [(f.words[1], 3), (f.words[2], 3)]
        assert [op[3] for op in f.ops if op[0] == "get"] == list(f.pipeline.leases)
        assert f.ops[-1][2:] == (2, 1)
    finally:
        f.pipeline.close()


def test_early_resolver_uses_the_matching_lease_and_queues_before_mix():
    f = Capture(early=True)
    f.pipeline.prepare()
    assert [f.bound_words[lease].data_ptr() for lease in f.pipeline.leases] == list(f.words)
    f.capture()
    ops = [op[0] for op in f.ops]
    assert ops == ["enable", "clear", "fork", "fork", "get", "get", "get", "get", "mix", "join"]
    f.pipeline.close()


def test_early_resolver_rejects_another_producers_ready_lines_before_fork():
    f = Capture(early=True)
    f.pipeline.prepare()
    f.words = tuple(reversed(f.words))
    with pytest.raises(ValueError, match="match the prepared leases"):
        f.capture()
    assert not f.ops
    f.pipeline.close()


@pytest.mark.parametrize("resolver,prepared", [(None, False), (3, False), (3, True)])
@pytest.mark.parametrize("capacities", [(4,), (4, 12, 8, 12)])
def test_fork_and_wait_follow_the_lease_resolver(capacities, resolver, prepared):
    f = Capture(capacities, resolver=resolver, prepared=prepared)
    f.pipeline.prepare()
    f.capture()
    assert list(f.nodes.values()) == sorted(capacities, reverse=True)
    leases = f.pipeline.leases
    assert len(set(leases)) == len(capacities)
    assert tuple(f.nodes[node] for node in leases) == capacities
    forks = [op for op in f.ops if op[0] == "fork"]
    targets = {2, 3} if resolver else {2}
    assert {op[2:] for op in forks} == {(1, target) for target in targets}
    assert len(forks) == len(targets)
    for fork in forks:
        assert f.ops.index(("clear",)) < f.ops.index(fork) < f.ops.index(("mix", 1))
    join = f.ops[-1]
    assert join[0] == "join" and join[2:] == (2, 1)
    assert len({op[1] for op in [*forks, join]}) == len(forks) + 1
    assert f.ops[f.ops.index(("mix", 1)) + 1:-1] == [
        op for i, lease in enumerate(leases)
        for op in (("wait", f.words[i], resolver or 2), ("get", i, 2, lease))]
    f.pipeline.close()


@pytest.mark.parametrize("caller,resolver", [(1, 1), (1, 2), (2, 3)])
def test_stream_aliases_are_rejected_before_fork(caller, resolver):
    # Pass different Python objects even when two handles refer to the same stream.
    f = None
    with pytest.raises(ValueError, match="distinct streams"):
        f = Capture(caller=caller, resolver=resolver)
        f.pipeline.prepare()
        f.capture()
    if f is not None:
        assert not any(op[0] in ("clear", "fork", "mix") for op in f.ops)
        f.pipeline.close()


def test_lookahead_requires_persistent_parallel_capture():
    with pytest.raises(ValueError, match="resolver"):
        Capture(resolver=None, prepared=True)
    with pytest.raises(ValueError, match="resolver"):
        CcuPipeline(None, "ccu", object(), _stream(2), (4,), serial=True, resolver_stream=_stream(3))
    f = Capture()
    f.pipeline.prepare()
    with pytest.raises(ValueError, match="persistent"):
        f.pipeline.submit(f.caller, None, None, capture=True)
    assert not f.ops
    f.pipeline.close()


def test_partial_capture_keeps_all_resources_until_three_streams_are_fenced():
    f = Capture(prepared=True)
    f.pipeline.prepare()
    leases = f.pipeline.leases
    with pytest.raises(RuntimeError, match="capture failed"):
        f.capture(fail_at=1)
    fence = f.synchronize

    def fail_resolver(stream, timeout_ms):
        if stream is f.resolver:
            raise RuntimeError("resolver still active")
        fence(stream, timeout_ms)

    f.synchronize = fail_resolver
    with pytest.raises(RuntimeError, match="resolver still active"):
        f.pipeline.close(SimpleNamespace(reset=lambda: f.ops.append(("reset",))))
    assert f.pipeline.leases == leases
    assert not any(op[0] in ("reset", "end", "destroy") for op in f.ops)
    f.synchronize = fence
    f.ops.clear()
    f.pipeline.close()
    f.pipeline.close()
    assert sorted(f.ops[:3]) == [("sync", 1), ("sync", 2), ("sync", 3)]
    assert f.ops[3] == ("reset",)
    assert sorted(op[1] for op in f.ops if op[0] == "end") == sorted(leases)
    assert sorted(op[1] for op in f.ops if op[0] == "destroy") == sorted(f.events)
    assert f.pipeline.leases == (None,) * len(leases)


def _replay(f, counts):
    """Execute the recorded edges using synthetic durations, one clock per stream.

    In KVAF stage 1 unblocks the CCU workers. Stage 2 shares the lookahead
    resolver stream, or uses an internal stream for the original two-stream
    capture. Each Get joins both stage 2 and its workers on the consumer.
    """
    clock = {1: 0, 2: 0, 3: 0}
    releases, spans = {}, []
    for op, *args in f.ops:
        if op == "clear":
            clock[1] += 1
        elif op in ("fork", "join"):
            _, src, dst = args
            clock[dst] = max(clock[src], clock[dst])
        elif op == "mix":
            caller, = args
            for word, delay in zip(f.words, (2, 3, 16, 2)):
                clock[caller] += delay
                releases[word] = clock[caller]
        elif op == "wait":
            word, handle = args
            clock[handle] = max(clock[handle], releases[word])
        elif op == "get":
            i, consumer, lease = args
            assert 0 <= counts[i] <= f.nodes[lease]
            resolver = f.resolver.npu_stream if f.resolver else consumer
            start = clock[resolver]
            assert start >= releases[f.words[i]]
            stage1 = start + 2
            stage2 = stage1 + 3
            if f.resolver:
                clock[resolver] = stage2
            launch = max(stage1, clock[consumer])
            done = max(stage2, launch + (6 + counts[i] if counts[i] else 0))
            clock[consumer] = done
            spans.append(SimpleNamespace(start=start, stage1=stage1, stage2=stage2, launch=launch, done=done))
    assert clock[1] == max(max(releases.values()), spans[-1].done)
    return spans


def test_later_resolution_overlaps_earlier_transfer_but_payloads_remain_serial():
    control, ahead = Capture(resolver=None), Capture()
    for f in (control, ahead):
        f.pipeline.prepare()
        f.capture()
    try:
        counts = (4, 2, 0, 9)
        old, new = _replay(control, counts), _replay(ahead, counts)
        assert old[1].start >= old[0].done
        assert new[0].launch == new[0].stage1 < new[0].stage2
        assert new[0].stage2 <= new[1].start < new[1].stage2 < new[0].done
        assert new[1].launch == new[0].done
        assert new[2].start > new[1].stage2  # Late publication holds back the resolver.
        assert new[2].done == new[2].stage2  # Empty payload still joins stage 2.
        assert all(a.done <= b.launch for a, b in zip(new, new[1:]))
        assert new[-1].done < old[-1].done
        assert _replay(ahead, (0, 0, 0, 0))[-1].done < new[-1].done
    finally:
        control.pipeline.close()
        ahead.pipeline.close()
