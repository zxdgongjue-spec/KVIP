# SPDX-License-Identifier: Apache-2.0
"""Capture a producer stream and serial CCU Gets in one B16 graph."""
import ctypes
import struct


# KVAF's CcuResolveArgs, CcuResolveStatus and two banks of 17 sync slots.
MIX_ARGS = struct.Struct("<17Q12IQ")
_STATUS_BYTES = 128
_SYNC_BYTES = 2 * 17 * 64


class _SyncEvents:
    def __init__(self):
        self.lib = ctypes.CDLL("libascendcl.so")
        handle = ctypes.c_void_p
        for name, args in (
            ("aclrtCreateEventExWithFlag", [ctypes.POINTER(handle), ctypes.c_uint32]),
            ("aclrtRecordEvent", [handle, handle]),
            ("aclrtStreamWaitEvent", [handle, handle]),
            ("aclrtDestroyEvent", [handle]),
        ):
            function = getattr(self.lib, name)
            function.argtypes, function.restype = args, ctypes.c_int

    def call(self, name, *arguments):
        rc = getattr(self.lib, name)(*arguments)
        if rc:
            raise RuntimeError(f"{name} failed with ACL error {rc}")

    def create(self):
        event = ctypes.c_void_p()
        self.call("aclrtCreateEventExWithFlag", ctypes.byref(event), 1)  # ACL_EVENT_SYNC
        if not event.value:
            raise RuntimeError("aclrtCreateEventExWithFlag returned an empty handle")
        return event

    def record_and_wait(self, event, source, destination):
        self.call("aclrtRecordEvent", event, source.npu_stream)
        self.call("aclrtStreamWaitEvent", destination.npu_stream, event)

    def enable_value_wait(self):
        handle = ctypes.c_void_p
        for name, args in (
            ("aclrtValueWait", [handle, ctypes.c_uint64, ctypes.c_uint32, handle]),
            ("aclrtStreamWaitEventWithTimeout", [handle, handle, ctypes.c_int32]),
            ("aclrtSynchronizeStreamWithTimeout", [handle, ctypes.c_int32]),
        ):
            try:
                function = getattr(self.lib, name)
            except AttributeError as error:
                raise RuntimeError(f"Persistent CCU overlap requires CANN {name}") from error
            function.argtypes, function.restype = args, ctypes.c_int

    def wait_ready(self, address, stream):
        self.call("aclrtValueWait", address, 1, 1, stream.npu_stream)  # ACL_STREAM_WAIT_VALUE_EQ

    def join_with_timeout(self, event, source, destination, timeout_ms):
        self.call("aclrtRecordEvent", event, source.npu_stream)
        self.call("aclrtStreamWaitEventWithTimeout", destination.npu_stream, event, timeout_ms)

    def synchronize(self, stream, timeout_ms):
        self.call("aclrtSynchronizeStreamWithTimeout", stream.npu_stream, timeout_ms)

    def destroy(self, event):
        self.call("aclrtDestroyEvent", event)


# Keep the owning runtime, streams, tensors and callbacks reachable if a failed
# device fence prevents safe release. A successful close retry drops the pin.
_unreleased = set()


class CcuPipeline:
    """Pin the Get leases and order publication, CCU work and completion."""

    def __init__(self, runtime, execution, output, consumer_stream, capacities, *, serial=False, acl=None,
                 resolver_stream=None, prepared_addresses=False, ready_words=None, mix_ccu=False, post_ccu=False,
                 post_stripe=False, ccu_workers=4, direct_join=False, paired=False):
        self.capacities = tuple(capacities)
        if not self.capacities or any(not 0 < size <= 0xffffffff for size in self.capacities):
            raise ValueError("CCU chunk capacities must be positive uint32 values")
        self.runtime, self.execution, self.output = runtime, execution, output
        self.consumer = consumer_stream
        if paired and (not direct_join or len(self.capacities) not in (4, 6, 8)):
            raise ValueError("Paired Post requires direct join and four, six or eight leases")
        self._post_groups = len(self.capacities) if paired else 5
        if direct_join and (not (mix_ccu and post_ccu and post_stripe) or ccu_workers != 7
                            or self.capacities != (32768,) * self._post_groups or serial or resolver_stream is None
                            or resolver_stream.npu_stream == consumer_stream.npu_stream):
            raise ValueError("Direct join requires striped four-row MIX Post leases, seven workers "
                             "and an independent resolver stream")
        self.direct_join = direct_join
        if prepared_addresses and resolver_stream is None:
            raise ValueError("Prepared addresses require an independent resolver stream")
        if resolver_stream is not None and (serial or resolver_stream.npu_stream == consumer_stream.npu_stream):
            raise ValueError("Lookahead requires distinct streams for resolver and consumer")
        self.ready_words = None if ready_words is None else tuple(ready_words)
        if self.ready_words is not None and (resolver_stream is None or len(self.ready_words) != len(self.capacities)):
            raise ValueError("Early CCU requires a resolver stream and one publication line per lease")
        self.resolver = resolver_stream
        if mix_ccu and (serial or (resolver_stream is not None and not post_stripe)
                        or prepared_addresses or ready_words is not None):
            raise ValueError("MIX resolution requires a separate CCU stream and no external resolver")
        if post_ccu and (not mix_ccu or any(n % 8192 or n > 4 * 8192 for n in self.capacities)):
            raise ValueError("Post CCU requires one to four complete rows per MIX lease")
        self.post_ccu = post_ccu
        if post_stripe and (not post_ccu or ccu_workers not in (4, 6, 7)
                            or (ccu_workers in (6, 7) and resolver_stream is None)):
            raise ValueError("Striped Post requires 4 workers or 6/7 independently scheduled workers")
        if mix_ccu and not post_stripe and ccu_workers != 4:
            raise ValueError("Non-striped MIX requires four workers")
        self.post_stripe, self.ccu_workers = post_stripe, ccu_workers
        self._mix_args = [bytearray(MIX_ARGS.size) for _ in self.capacities] if mix_ccu else None
        self.prepared_addresses = prepared_addresses
        self._serial = serial
        self._acl = _SyncEvents() if acl is None and not serial else acl
        self._events = []
        self._leases = [None] * len(self.capacities)
        self._producers = {}
        self._callbacks = None
        self._graph = None
        self._captured = False
        self._persistent = False
        self._closing = False
        self._closed = False
        try:
            if not serial:
                count = 1 if direct_join else max(len(self.capacities), 2 if self.resolver is not None else 1) + 1
                for _ in range(count):
                    self._events.append(self._acl.create())
        except BaseException:
            self.close()
            raise

    @property
    def leases(self):
        """Graph lease IDs in chunk order, used to query each node's profile."""
        return tuple(self._leases)

    def prepare(self):
        """Pin output and allocate each chunk's graph state outside capture."""
        if self._closing or any(self._leases):
            raise RuntimeError("CCU pipeline is already prepared or closing")
        # Once the first graph lease is pinned KVAF cannot grow shared staging.
        order = sorted(range(len(self.capacities)), key=self.capacities.__getitem__, reverse=True)
        options = {} if self.resolver is None else dict(resolver_stream=self.resolver,
                                                        prepared_addresses=self.prepared_addresses)
        try:
            for index in order:
                if self.ready_words is not None:
                    options["ready_word"] = self.ready_words[index]
                if self._mix_args is not None:
                    options["mix_args"] = self._mix_args[index]
                    if self.post_ccu:
                        options["post_ccu"] = True
                self._leases[index] = self.runtime.begin_get_graph(
                    self.execution, self.output, self.capacities[index], self.consumer, **options)
        except BaseException:
            self.close()
            raise
        return self

    def mix_snapshot(self, columns, *, profiling, post_aligned=False):
        """Match the SDK's frozen lease arguments to the actual producer buffers."""
        if self._closing or not self._captured or self._mix_args is None or len(columns) != len(self._leases):
            raise ValueError("Missing captured CCU MIX bindings")
        workspaces = []
        resolver_blocks = 0 if self.post_ccu else 2
        if post_aligned and (not self.post_stripe or self.ccu_workers not in (6, 7)
                             or self.capacities != (32768,) * self._post_groups):
            raise ValueError("Aligned Post requires five full four-row leases" if self._post_groups == 5
                             else "Paired Post requires full four-row leases")
        for i, (blob, tensors) in enumerate(zip(self._mix_args, columns)):
            args = MIX_ARGS.unpack(blob)
            if post_aligned:
                # Already-resolved absolute addresses move across leases. Reject a
                # different page table, destination, registration or extent.
                domain = args[:2] + args[6:12] + args[18:21]
                if i == 0:
                    first_domain = domain
                elif domain != first_domain:
                    raise ValueError(f"Aligned Post address domain changed at producer list {i}")
            desc, size, status, sync, sequence = args[12:17]
            if self.post_ccu:
                words = 584 + (self.capacities[i] // 8192) * 17416
                if self.post_stripe:
                    width = self.ccu_workers * 64
                    waves = (self.capacities[i] + width - 1) // width
                    words = self.ccu_workers * (144 + (waves - 1) * 136 + 144) + 8
                if size < 8 * words:
                    raise ValueError(f"CCU Post workspace too small at producer list {i}")
            if (args[2:6] != tuple(value.data_ptr() for value in tensors) or args[6] != self.output.data_ptr()
                    or args[17] != self.capacities[i]
                    or args[21:] != (656, 128, 64, self.ccu_workers, resolver_blocks,
                                     int(profiling), 0, int(self.post_stripe), 0)
                    or not desc or not size or not status or (desc | size | status) % 64
                    or sync != status + _STATUS_BYTES or sequence):
                raise ValueError(f"CCU MIX graph arguments differ from producer list {i}")
            # Include the trailing gate. Even distinct base addresses can alias
            # another gate or the sequence slots used to synchronize both lanes.
            for start, end in ((desc, desc + size + 64), (status, sync + _SYNC_BYTES)):
                if end > 1 << 64 or any(start < hi and lo < end for lo, hi in workspaces):
                    raise ValueError(f"CCU MIX workspace overlap or overflow at producer list {i}")
                workspaces.append((start, end))
        return bytearray().join(self._mix_args)

    def submit(self, producer_stream, produce, consume, *, capture=False, serial=None):
        """Enqueue explicit-stream callbacks. An eager consume gets lease zero."""
        if self.resolver is not None or self._mix_args is not None:
            raise ValueError("Lookahead requires persistent publication")
        if self._closing or self._captured or capture and not all(self._leases):
            raise RuntimeError("CCU pipeline is closing, already captured, or lacks graph leases")
        serial = self._serial if serial is None else serial
        if self._serial and not serial:
            raise ValueError("A serial CCU pipeline has no cross-stream events")
        same_stream = producer_stream.npu_stream == self.consumer.npu_stream
        if bool(serial) != same_stream:
            raise ValueError("Serial CCU submission needs one stream, parallel submission needs two")
        self._producers[producer_stream.npu_stream] = producer_stream
        self._callbacks = (produce, consume)
        self._captured = capture
        try:
            for index in range(len(self.capacities)):
                produce(index, producer_stream)
                if not serial:
                    self._acl.record_and_wait(self._events[index], producer_stream, self.consumer)
                consume(index, self.consumer, self._leases[index] if capture else 0)
            if not serial:
                self._acl.record_and_wait(self._events[-1], self.consumer, producer_stream)
        except BaseException:
            # A failed enqueue can leave a partial graph or outstanding stream
            # work. Release only after the owner ends capture and fences it.
            self._closing = True
            _unreleased.add(self)
            raise

    def submit_persistent(self, producer_stream, clear_ready, launch_producer, consume, ready_addresses,
                          *, launch_tail=None):
        """Capture a persistent producer and ordered CCU Gets.

        With embedded resolution, the initial clear covers the CCU gates as
        well as the producer ready lines. The CCU prologue waits in hardware.
        With launch_tail, the first MIX produces only lease 0 and its completion
        event releases that GET. The second MIX publishes the remaining leases.

        Each ready word is private to one round. The producer publishes 1
        after its descriptor/count stores (including empty rounds). The
        fork orders the in-graph clear ahead of every consumer wait on replay.
        """
        if self._closing or self._captured or not all(self._leases):
            raise RuntimeError("Persistent CCU capture requires fresh, prepared graph leases")
        same_stream = producer_stream.npu_stream == self.consumer.npu_stream
        if self.direct_join and (not same_stream or launch_tail is not None):
            raise ValueError("Direct join requires one producer on the prepared consumer stream")
        if self._serial or (same_stream and not self.direct_join):
            raise ValueError("Persistent CCU capture requires two distinct streams")
        if self.resolver is not None and self.resolver.npu_stream == producer_stream.npu_stream:
            raise ValueError("Producer, resolver and consumer must use distinct streams")
        if launch_tail is not None and (self.resolver is None or self.ready_words is not None or len(self._leases) < 2):
            raise ValueError("Split-first requires at least two leases and an event-ordered resolver stream")
        addresses = tuple(ready_addresses)
        if (len(addresses) != len(self._leases) or len(set(addresses)) != len(addresses) or
                any(type(addr) is not int or not 0 < addr < 1 << 64 or addr % 128 for addr in addresses)):
            raise ValueError("Each CCU lease requires its own 128-byte-aligned device ready word")
        if self.ready_words is not None and addresses != tuple(word.data_ptr() for word in self.ready_words):
            raise ValueError("Graph publication addresses must match the prepared leases")
        self._acl.enable_value_wait()
        self._persistent = self._captured = True
        self._producers[producer_stream.npu_stream] = producer_stream
        self._callbacks = (clear_ready, launch_producer, consume, launch_tail)
        try:
            clear_ready()
            if self.direct_join:
                # Fork before MIX. KVAF records all seven worker-ready events on
                # this independent stream when the final lease is submitted.
                # Even worker zero has a private stream. Only their done waits
                # follow MIX on the producer, which is also the capture root.
                self._acl.record_and_wait(self._events[0], producer_stream, self.resolver)
                launch_producer(producer_stream)
                for index, lease in enumerate(self._leases):
                    consume(index, self.consumer, lease)
                return
            self._acl.record_and_wait(self._events[0], producer_stream, self.consumer)
            # Keep the waits for later batches off the stream executing CCU
            # missions. KVAF joins both resolver stages on the consumer for
            # each lease, so its final join also covers the resolver stream.
            wait_stream = self.consumer
            if launch_tail is not None:
                # The first MIX commits one complete list. Its completion event
                # orders the first resolver without a device poll or ValueWait.
                launch_producer(producer_stream)
            if self.resolver is not None:
                self._acl.record_and_wait(self._events[1], producer_stream, self.resolver)
                wait_stream = self.resolver
            first_wait = 0
            if launch_tail is not None:
                consume(0, self.consumer, self._leases[0])
                launch_tail(producer_stream)
                first_wait = 1
            elif self.ready_words is None:
                launch_producer(producer_stream)
            for i in range(first_wait, len(addresses)):
                address = addresses[i]
                if self.ready_words is None and self._mix_args is None:
                    self._acl.wait_ready(address, wait_stream)
                consume(i, self.consumer, self._leases[i])
            if self.ready_words is not None:
                # Both branches fork after clear. Queue the device wait before
                # the MIX, keeping the producer independent until the final join.
                launch_producer(producer_stream)
            self._acl.join_with_timeout(self._events[-1], self.consumer, producer_stream, self._fence_ms)
        except BaseException:
            self._closing = True
            _unreleased.add(self)
            raise

    # A 950 ValueWait task has no individual timeout. Bound the join where
    # supported and fence the replay/cleanup streams before releasing leases.
    _fence_ms = 10_000

    def synchronize_replay(self, stream):
        """Fence the actual replay stream, including any direct worker joins."""
        if self._persistent:
            try:
                self._acl.synchronize(stream, self._fence_ms)
            except BaseException:
                if self.direct_join and not self._closing:
                    # Replay can run outside the capture root. On timeout its
                    # stream must also drain before resetting the graph.
                    if stream.npu_stream != self.resolver.npu_stream:
                        self._producers.setdefault(stream.npu_stream, stream)
                    self._closing = True
                    _unreleased.add(self)
                raise
        else:
            stream.synchronize()

    def check(self):
        """Check device status per captured Get, or drain the last eager Get."""
        if self._closing:
            raise RuntimeError("CCU pipeline is closing")
        if self._captured:
            for lease in self._leases:
                self.runtime.check_batch_get_status(self.consumer, graph_lease=lease)
        else:
            self.runtime.check_batch_get_status(self.consumer, execution=self.execution)

    def close(self, graph=None, *, discard_result=True):
        """Fence both sides, reset a supplied graph, then release leases and events.

        If the caller already reset its graph, omit graph. On failure this
        method retains outstanding resources for a retry after recovery.
        """
        if self._closed:
            return
        self._closing = True
        _unreleased.add(self)
        if graph is not None:
            self._graph = graph
        if self._producers:
            for stream in self._producers.values():
                self.synchronize_replay(stream)
            if self.consumer.npu_stream not in self._producers:
                self.synchronize_replay(self.consumer)
            if self.resolver is not None:
                self.synchronize_replay(self.resolver)
        if self._graph is not None:
            self._graph.reset()
            self._graph = None
        while any(self._leases):
            remaining = sum(lease is not None for lease in self._leases)
            first_error = None
            for index, lease in enumerate(self._leases):
                if lease is None:
                    continue
                try:
                    self.runtime.end_get_graph(lease, self.consumer, discard_result=discard_result)
                except Exception as error:
                    if first_error is None:
                        first_error = error
                else:
                    self._leases[index] = None
            # KVAF recovery may need every sibling discarded before it can
            # finish the first lease. Retry only when another lease retired.
            if sum(lease is not None for lease in self._leases) == remaining:
                raise first_error
        while self._events:
            self._acl.destroy(self._events[-1])
            self._events.pop()
        self._callbacks = None
        self._closed = True
        _unreleased.discard(self)
