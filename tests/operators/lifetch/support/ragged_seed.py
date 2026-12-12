# SPDX-License-Identifier: Apache-2.0
"""Seed replay DDR through pinned KVAF's synchronous CPU Pull before graph creation."""
import os
import sys
import traceback

import numpy as np


def _quarantine(stage):
    # The CPU peer may still be reading our registered HBM. The supervisor
    # owns this worker's dedicated peer and reaps it before acknowledging.
    traceback.print_exc()
    print(f"FIXTURE_DMA_UNCERTAIN stage={stage}", file=sys.stderr, flush=True)
    fd = int(os.environ["RAGGED_SEED_GUARD_FD"])
    os.write(int(os.environ.get("B16_SEED_GUARD_WRITE_FD", fd)), b"!")
    if os.read(fd, 1) != b"K":
        # The supervisor owns the peer lifetime. Do not run Python/native
        # destructors on resources whose close could already be partial.
        print("Fixture supervisor disconnected", file=sys.stderr, flush=True)
    os._exit(70)


def _cancel(runtime, source, ticket):
    try:
        runtime.cancel_cpu_pull(ticket)
        source.cancel_batch(ticket)
    except Exception:
        _quarantine("cancel_unconfirmed")


def _commit(runtime, source, keys, offsets, lengths):
    ticket = source.ready()
    try:
        runtime.batch_cpu_pull(keys, ticket, offsets, lengths)
    except Exception:
        # A lost reply can leave a real READ in flight. Resolve the original
        # transaction, without submitting those keys a second time.
        if not runtime.pending_offload:
            _cancel(runtime, source, ticket)
            raise
        try:
            runtime.resolve_cpu_pull()
        except Exception:
            _cancel(runtime, source, ticket)
            raise
    try:
        source.release_batch(ticket)
    except Exception:
        _quarantine("release_committed_batch")


def upload_pages(torch, kvaf, runtime, stream, device, pages, block_bytes, fill):
    capacity = min(128, pages)
    if capacity < 1 or block_bytes < 1:
        raise ValueError("Expected a nonempty KV fixture")
    staging = torch.empty((capacity, block_bytes), dtype=torch.uint8, device=device)
    source = kvaf.CpuPullHbmSource(device_id=device.index)
    region = runtime.offload_region()
    committed_pages = 0
    try:
        for first in range(0, pages, capacity):
            keys = list(range(first, min(first + capacity, pages)))
            payload = fill(keys)
            if payload.dtype != np.uint8 or payload.nbytes != len(keys) * block_bytes:
                raise ValueError(f"Invalid KV payload for pages {keys[0]}..{keys[-1]}")
            staged = torch.from_numpy(np.ascontiguousarray(payload).reshape(len(keys), block_bytes))
            with torch.npu.stream(stream):
                staging[:len(keys)].copy_(staged)
            stream.synchronize()
            if first == 0:
                source.register(region, staging, stream=stream)
            _commit(runtime, source, keys, [i * block_bytes for i in range(len(keys))],
                    [block_bytes] * len(keys))
            committed_pages += len(keys)
    finally:
        try:
            source.shutdown()
        except Exception:
            print(f"FIXTURE_DDR_CLOSE_FAILED backend=cpu_pull committed_pages={committed_pages}/{pages}",
                  file=sys.stderr, flush=True)
            _quarantine("source_shutdown")
    print(f"FIXTURE_DDR_READY backend=cpu_pull pages={pages} bytes={pages * block_bytes} source_closed=1",
          flush=True)
