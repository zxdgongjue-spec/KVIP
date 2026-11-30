# SPDX-License-Identifier: Apache-2.0
"""Four-window LI instrumentation; no CQ peeks on control, one pass per row on treatment."""
import hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
MAGIC = 0x51435734
FINAL_MAGIC = 0x4B5641464247444F


def install(tree, copied):
    """Patch the copied guard-enabled LI tree and include its new sources in the native cache key."""
    op = tree / "csrc/operators/lightning_indexer_with_fetch/op_kernel"
    header = op / "prefetch.h"
    text = header.read_text()
    replacements = (
        ('#include "kvaf_batch_get_device.h"', '#include "kvaf_batch_get_device.h"\n#include "window_flow_cq.h"'),
        ('        uint32_t sequence=state.GetValue(246)+1;',
         '        window_flow_cq::AtWindow(ctx,b,epoch,state,pending);\n        uint32_t sequence=state.GetValue(246)+1;'),
    )
    for old, new in replacements:
        if text.count(old) != 1:
            raise ValueError(f"Window CQ hook missing or ambiguous: {old}")
        text = text.replace(old, new)
    header.write_text(text)
    for name, source in (("window_flow_cq.h", HERE / "window_flow_cq.h"),
                         ("window_flow_ready_prefix.h", HERE / "last_window_gate_native/ready_prefix.h")):
        data = source.read_bytes()
        (op / name).write_bytes(data)
        (copied / name).write_bytes(data)
    (copied / "window_flow_prefetch.hash").write_bytes(hashlib.sha256(text.encode()).digest())


def set_mode(state, enabled):
    if type(enabled) is not bool:
        raise ValueError("CQ retirement mode must be boolean")
    status = state.frozen_binding[4]
    if tuple(status.shape) != (32, 4, 16):
        raise ValueError("Expected BS32 four-window isolated receipt storage")
    status[:, :, 15].fill_(int(enabled))


def check_records(raw, counts, finals):
    if raw.shape != (32, 4, 16) or counts.shape != (32, 4) or finals.shape != (32, 5):
        raise ValueError("Missing per-row window-flow or terminal receipts")
    enabled = int(raw[0, 0, 15])
    if enabled not in (0,1) or (counts < 0).any():
        raise ValueError("Invalid window-flow inputs")
    retired = [0]*4
    tokens = [0]*4
    probes = [0]*4
    pending_tokens = [0]*4
    after_tokens = [0]*4
    total = tail = 0
    for r in range(32):
        pending = []
        expected_cursor = None
        row_early = 0
        for w in range(4):
            rec = [int(x) for x in raw[r,w]]
            _, tag, n, remainder, k, tries, mask, size, lo, hi, newlo, newhi, ordinal, err, prior, mode = rec
            cursor, end = lo + (hi << 32), newlo + (newhi << 32)
            actual = pending[:k]
            before_tokens = sum(int(counts[r,i]) for i in pending)
            if not (tag == MAGIC and ordinal == w and not err and mode == enabled and
                    n == len(pending) and k <= n and remainder == n-k and prior == row_early+n and
                    mask == sum(1 << i for i in actual) and size == sum(int(counts[r,i]) for i in actual)):
                raise ValueError(f"Invalid CQ handoff row {r} window {w+1}: {rec}")
            if enabled and n:
                if (end != cursor+k or (expected_cursor is not None and cursor != expected_cursor)
                        or tries != min(k+1,n)):
                    raise ValueError(f"Unexpected device cursor/probes row {r} window {w+1}")
                expected_cursor = end
            elif k or cursor or end or tries:
                raise ValueError(f"Control/empty queue unexpectedly consumed on row {r} window {w+1}")
            pending = pending[k:]
            row_early += k
            retired[w] += k
            tokens[w] += size
            probes[w] += tries
            pending_tokens[w] += before_tokens
            after_tokens[w] += before_tokens - size
            if counts[r,w]:
                pending.append(w)
        processed, completed, cursor_end, error, magic = map(int, finals[r])
        posted = int(np.count_nonzero(counts[r]))
        if (error or magic != FINAL_MAGIC or processed != int(counts[r].sum()) or completed != posted
                or row_early + len(pending) != posted
                or (expected_cursor is not None and cursor_end != expected_cursor + len(pending))):
            raise ValueError(f"Unbalanced terminal queue on row {r}: {finals[r].tolist()}")
        total += posted
        tail += len(pending)
    return dict(enabled=bool(enabled), early_cqes_by_window=retired, early_tokens_by_window=tokens,
                probes_by_window=probes, pending_tokens_before_window=pending_tokens,
                pending_tokens_after_retire_before_post=after_tokens, tail_cqes=tail, total_cqes=total)


def receipts(state, counts=None):
    raw = state.frozen_binding[4].cpu().numpy().view(np.uint32)
    if counts is None:
        counts = state.frozen_binding[3].cpu().numpy()
    counts = np.asarray(counts)
    status = state.rotating.prefetch_status.cpu().numpy().view(np.uint64)
    return check_records(raw, counts, status[::2, [1,3,5,2,0]])
