# SPDX-License-Identifier: Apache-2.0
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from ragged_seed import upload_pages


@pytest.mark.parametrize("lost_reply", [False, True], ids=["normal", "resolve_pending_read"])
@pytest.mark.parametrize("page_count", [1, 128, 129, 256, 269], ids=["single", "exact", "one_tail", "two_full", "short_tail"])
def test_fixture_reads_copy_every_key_and_release_before_reuse(lost_reply, page_count):
    """Model the SDK's frozen source and compare each DDR page with the oracle."""
    block_bytes = 12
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
        assert tensor.nbytes == min(128, page_count) * block_bytes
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
    if lost_reply and page_count >= 128:
        expected.append('lost_reply')
    expected.extend(['commit', 'release'])
    for _ in range(128, page_count, 128):
        expected.extend(['write', 'sync', 'ready', 'commit', 'release'])
    assert events == expected + ['shutdown']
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


def test_failed_cancel_pins_source_until_peer_supervisor_ack(tmp_path):
    import os
    import select
    import subprocess
    import sys
    from pathlib import Path

    # Use the exact two inherited pipe directions of the B16 shell guard.
    ack_read, ack_write = os.pipe()
    request_read, request_write = os.pipe()
    support = Path(__file__).resolve().parent / 'support'
    marker = tmp_path / 'destructor-ran'
    script = """
from pathlib import Path
from types import SimpleNamespace
import sys
from ragged_seed import _commit

def fail_read(*args):
    raise RuntimeError('initial CPU Pull error')

def fail_cancel(*args):
    raise RuntimeError('peer cancellation unconfirmed')

try:
    _commit(SimpleNamespace(batch_cpu_pull=fail_read, pending_offload=False,
                            cancel_cpu_pull=fail_cancel),
            SimpleNamespace(ready=lambda: object()), [0], [0], [656])
finally:
    Path(sys.argv[1]).touch()
"""
    env = dict(os.environ, PYTHONPATH=str(support), RAGGED_SEED_GUARD_FD=str(ack_read),
               B16_SEED_GUARD_WRITE_FD=str(request_write))
    process = None
    try:
        process = subprocess.Popen([sys.executable, '-c', script, str(marker)], env=env, stderr=subprocess.PIPE,
                                   pass_fds=(ack_read, request_write))
        assert select.select([request_read], [], [], 5)[0]
        assert os.read(request_read, 1) == b'!' and process.poll() is None
        assert not marker.exists()
        os.write(ack_write, b'K')
        _, errors = process.communicate(timeout=5)
        assert process.returncode == 70 and not marker.exists()
        assert b'initial CPU Pull error' in errors and b'peer cancellation unconfirmed' in errors
        assert b'FIXTURE_DMA_UNCERTAIN stage=cancel_unconfirmed' in errors
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        for fd in (ack_read, ack_write, request_read, request_write):
            os.close(fd)


def test_failed_source_shutdown_quarantines_before_get_setup(monkeypatch, capsys):
    calls = []
    source = SimpleNamespace()
    def close():
        calls.append('close')
        raise RuntimeError('source handles not released')
    source.shutdown = close

    class Quarantined(RuntimeError):
        pass
    def quarantine(stage):
        calls.append(stage)
        raise Quarantined(stage)
    monkeypatch.setattr('ragged_seed._quarantine', quarantine)
    torch = SimpleNamespace(empty=lambda *a, **kw: object(), uint8=np.uint8)
    runtime = SimpleNamespace(offload_region=lambda: object())
    kvaf = SimpleNamespace(CpuPullHbmSource=lambda device_id: source)
    with pytest.raises(Quarantined) as error:
        upload_pages(torch, kvaf, runtime, object(), SimpleNamespace(index=0), 1, 12,
                     lambda keys: np.empty((14,), dtype=np.uint8))
        calls.append('get setup')
    assert calls == ['close', 'source_shutdown']
    assert 'FIXTURE_DDR_CLOSE_FAILED backend=cpu_pull committed_pages=0/1' in capsys.readouterr().err
    assert str(error.value.__context__) == 'source handles not released'
    assert 'Invalid KV payload' in str(error.value.__context__.__context__)
