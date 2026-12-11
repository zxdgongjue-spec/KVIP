# SPDX-License-Identifier: Apache-2.0
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from ragged_seed import upload_pages


@pytest.mark.parametrize("lost_reply", [False, True], ids=["normal", "resolve_pending_read"])
def test_fixture_reads_copy_every_key_and_release_before_reuse(lost_reply):
    """Model the SDK's frozen source and compare each DDR page with the oracle."""
    block_bytes = 12
    page_count = 129
    device = SimpleNamespace(index=0)
    events = []
    pages = {}
    source = SimpleNamespace(registered=False, frozen=False)

    class Buffer(np.ndarray):
        def copy_(self, other, non_blocking=False):
            assert not source.frozen
            events.append('write')
            np.copyto(self, other)

    def empty(shape, *, dtype, device):
        return np.empty(shape, dtype=dtype).view(Buffer)

    stream = SimpleNamespace(synchronize=lambda: events.append('sync'))
    torch = SimpleNamespace(empty=empty, uint8=np.uint8, from_numpy=lambda a: a.view(Buffer),
                            npu=SimpleNamespace(stream=lambda _: nullcontext()))

    def register(ticket, tensor, stream):
        assert events[-2:] == ['write', 'sync']
        assert ticket == 'fixture DDR' and not source.registered
        assert tensor.nbytes == 128 * block_bytes
        source.buffer = tensor
        source.registered = True
        events.append('register')

    def ready():
        assert source.registered and not source.frozen
        assert events[-1] in ('sync', 'register')
        source.frozen = True
        source.token = object()
        events.append('ready')
        return source.token

    def pull(keys, token, offsets, lengths):
        assert source.frozen and token is source.token
        assert events[-1] == 'ready'
        assert len(keys) == len(offsets) == len(lengths)
        assert list(offsets) == [i * block_bytes for i in range(len(keys))]
        assert list(lengths) == [block_bytes] * len(keys)
        flat = source.buffer.reshape(-1)
        for key, offset, length in zip(keys, offsets, lengths):
            assert key not in pages
            pages[key] = flat[offset:offset + length].tobytes()
        if lost_reply and len(pages) == 128:
            runtime.pending_offload = True
            events.append('lost_reply')
            raise RuntimeError('fixture read reply lost')
        events.append('commit')

    def resolve(**options):
        assert runtime.pending_offload and source.frozen and events[-1] == 'lost_reply'
        runtime.pending_offload = False
        events.append('commit')

    def release(token):
        assert token is source.token and source.frozen and events[-1] == 'commit'
        source.frozen = False
        events.append('release')

    def shutdown():
        assert not source.frozen and events[-1] == 'release'
        source.registered = False
        events.append('shutdown')

    source.register, source.ready = register, ready
    source.release_batch, source.shutdown = release, shutdown
    kvaf = SimpleNamespace(CpuPullHbmSource=lambda device_id: source)
    runtime = SimpleNamespace(offload_region=lambda: 'fixture DDR', batch_cpu_pull=pull,
                              device_id=0, pending_offload=False, resolve_cpu_pull=resolve)

    def fill(keys):
        return (np.asarray(keys)[:, None] + np.arange(block_bytes)).astype(np.uint8).reshape(-1, 3, 4)

    upload_pages(torch, kvaf, runtime, stream, device, page_count, block_bytes, fill)
    expected = ['write', 'sync', 'register', 'ready']
    if lost_reply:
        expected.append('lost_reply')
    assert events == expected + ['commit', 'release',
                      'write', 'sync', 'ready', 'commit', 'release', 'shutdown']
    assert pages == {key: fill([key]).tobytes() for key in range(page_count)}


def test_failed_read_is_cancelled_before_thawing_source():
    from ragged_seed import _commit

    events = []
    source = SimpleNamespace(frozen=True)
    token = object()

    def fail_read(keys, ready, offsets, lengths):
        assert ready is token
        events.append('read')
        raise RuntimeError('DDR reservation rejected')

    def cancel(ready):
        assert ready is token and source.frozen
        events.append('cancel')

    def thaw(ready):
        assert ready is token and events == ['read', 'cancel']
        source.frozen = False
        events.append('thaw')

    source.ready, source.cancel_batch = lambda: token, thaw
    runtime = SimpleNamespace(batch_cpu_pull=fail_read, pending_offload=False, cancel_cpu_pull=cancel)
    with pytest.raises(RuntimeError, match='DDR reservation rejected'):
        _commit(runtime, source, [0], [0], [12])
    assert events == ['read', 'cancel', 'thaw']
