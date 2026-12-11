# SPDX-License-Identifier: Apache-2.0
"""Capture a producer stream and serial CCU Gets in one B16 graph."""
import ctypes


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

    def destroy(self, event):
        self.call("aclrtDestroyEvent", event)


# Keep the owning runtime, streams, tensors and callbacks reachable if a failed
# device fence prevents safe release. A successful close retry drops the pin.
_unreleased = set()


class CcuPipeline:
    """One ready event and graph lease per chunk, plus a final join event."""

    def __init__(self, runtime, execution, output, consumer_stream, capacities, *, serial=False, acl=None):
        self.capacities = tuple(capacities)
        if not self.capacities or any(not 0 < size <= 0xffffffff for size in self.capacities):
            raise ValueError("CCU chunk capacities must be positive uint32 values")
        self.runtime, self.execution, self.output = runtime, execution, output
        self.consumer = consumer_stream
        self._serial = serial
        self._acl = _SyncEvents() if acl is None and not serial else acl
        self._events = []
        self._leases = [None] * len(self.capacities)
        self._producers = {}
        self._callbacks = None
        self._graph = None
        self._captured = False
        self._closing = False
        self._closed = False
        try:
            if not serial:
                for _ in range(len(self.capacities) + 1):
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
        try:
            for index in order:
                self._leases[index] = self.runtime.begin_get_graph(
                    self.execution, self.output, self.capacities[index], self.consumer)
        except BaseException:
            self.close()
            raise
        return self

    def submit(self, producer_stream, produce, consume, *, capture=False, serial=None):
        """Enqueue explicit-stream callbacks. An eager consume gets lease zero."""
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
                stream.synchronize()
            if self.consumer.npu_stream not in self._producers:
                self.consumer.synchronize()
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
