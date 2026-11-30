# SPDX-License-Identifier: Apache-2.0
"""Stagger nonempty four-window doorbells and audit the actual issuing AIV."""
from pathlib import Path
import hashlib
import math

import numpy as np


TARGET = {"off": None, "w2": 1, "w3": 2}
MAGIC = 0x57504834
RECORD_WORDS = 16


def install(tree, copied):
    path = tree / "csrc/operators/lightning_indexer_with_fetch/op_kernel/prefetch.h"
    text = path.read_text()
    # The shared instrumented tail reads this mailbox before retiring prefetches.
    # These arms always leave all prefetch CQEs to that tail, including empty W4.
    entry = "        uint32_t sequence=state.GetValue(246)+1;"
    zero = """        if (epoch == 3) {
            const auto& args = reinterpret_cast<__gm__ KvafExecuteBatchGetKernelArgs*>(ctx->args)[b*2];
            auto status = reinterpret_cast<__gm__ KvafBatchGetCoreStatus*>(args.core_status);
            status->completed_batch_count = 0;
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(&status->completed_batch_count),
                                         sizeof(status->completed_batch_count));
        }
"""
    bell = "            st_dev(uint32_t(head),reinterpret_cast<__gm__ uint32_t*>(db),0);"
    if text.count(entry) != 1 or text.count(bell) != 1:
        raise ValueError("Expected the four-window batched-row SQ producer and its hardware doorbell")
    source = Path(__file__).with_name("window_post_phase.inc").read_text().rstrip()
    text = text.replace(entry, zero + entry).replace(bell, source)
    path.write_text(text)
    (copied / "window_phase_prefetch.hash").write_bytes(hashlib.sha256(text.encode()).digest())


def step_ticks(mhz):
    if not math.isfinite(mhz) or not 0.5 <= mhz <= 5000:
        raise ValueError("Invalid system-counter calibration")
    return int(round(2 * mhz))


def set_phase(state, label, mhz):
    status = state.frozen_binding[4]
    if tuple(status.shape) != (32, 4, RECORD_WORDS):
        raise ValueError("Expected BS32 four-window per-row doorbell storage")
    window = TARGET[label]
    step = step_ticks(mhz)
    # clear_evidence has run. Restore one aligned contiguous table on-device.
    records = np.zeros((32, 4, RECORD_WORDS), dtype=np.int32)
    if window is not None:
        records[:, window, 14] = np.arange(32, dtype=np.int32) % 4 * step
    status.copy_(state.torch.from_numpy(records))


def check_phase(raw, counts, label, mhz):
    epoch = TARGET[label]
    step = step_ticks(mhz)
    counts = np.asarray(counts)
    if raw.shape != (32, 4, RECORD_WORDS) or counts.shape != (32, 4) or not np.all((counts >= 0) & (counts <= 256)):
        raise ValueError("Incomplete or invalid four-window doorbell receipt")
    words = raw.view(np.uint32)
    wide = words.view(np.uint64)
    ready, post, after = (wide[:, :, i] for i in (1, 2, 3))
    active = counts != 0
    delay = np.zeros_like(counts)
    if epoch is not None:
        delay[:, epoch] = np.arange(32) % 4 * step
    owner = np.broadcast_to(2 * np.arange(32)[:, None], counts.shape)
    if (np.any(words[:, :, 14] != delay) or
            np.any(words[:, :, 1] != np.where(active, MAGIC, 0)) or
            np.any(words[:, :, 8] != counts) or np.any(words[:, :, 9][active] != owner[active]) or
            np.any(ready[active] == 0) or np.any(post[active] < ready[active]) or
            np.any(after[active] < post[active]) or np.any(post[active] - ready[active] < delay[active]) or
            np.any(ready[~active]) or np.any(post[~active]) or np.any(after[~active])):
        raise ValueError(f"Device doorbell count, owner, timing or delay mismatch: {label}")
    return dict(ready_ticks=ready.tolist(), post_ticks=post.tolist(), after_post_ticks=after.tolist(),
                step_ticks=step, counter_mhz=float(mhz))


def read_phase(state, counts, label, mhz):
    return check_phase(state.frozen_binding[4].cpu().numpy(), counts, label, mhz)
