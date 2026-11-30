# SPDX-License-Identifier: Apache-2.0
"""Bind the early, nonblocking CQ-prefix experiment and verify its per-row device receipts."""
from last_window_gate import attach as attach_gate

SYMBOL = "v9_ready_prefix_gate"
WORDS = 24


def decode(raw, enabled):
    if len(raw) != WORDS or any(type(v) is not int or v < 0 for v in raw):
        raise ValueError(f"Invalid ready-prefix receipt: {raw}")
    begin, end, mode, status, cursor, next_cursor, pending, remaining, ready, retired, probes, depth = raw[:12]
    words, windows = raw[12:16], raw[16:20]
    retired_tokens, completed, next_completed, retired_mask = raw[20:]
    if mode != int(enabled) or status != 1 or not 0 < begin <= end:
        raise ValueError(f"Failed ready-prefix gate mode/status={mode}/{status}, receipt={raw}")
    nonempty = [w for w, n in enumerate(windows) if n]
    if not (depth >= 2 and depth > pending and len(nonempty) == pending and 0 <= ready <= pending
            and probes == min(ready + 1, pending) and retired == (ready if enabled else 0)):
        raise ValueError(f"Invalid CQ prefix length: {raw}")
    # Only the current-owner generation is a live CQE. Stale slots may contain old error bits.
    for i, word in enumerate(words):
        if word > 0xffffffff or (i >= probes and word != 0):
            raise ValueError(f"Invalid CQ snapshot {i}: {raw}")
        if i < probes:
            visible = ((word >> 2) & 1) != (((cursor + i) // depth) & 1)
            if visible != (i < ready) or (visible and word >> 16):
                raise ValueError(f"Invalid CQ owner/status at prefix ordinal {i}: {raw}")
    retired_windows = nonempty[:retired]
    if (next_cursor != cursor + retired or next_completed != completed + retired or remaining != pending - retired
            or retired_mask != sum(1 << w for w in retired_windows)
            or retired_tokens != sum(windows[w] for w in retired_windows)):
        raise ValueError(f"Ready-prefix retirement mismatch: {raw}")
    return dict(enabled=enabled, raw=list(raw), ready_windows=[w+1 for w in nonempty[:ready]],
                retired_windows=[w+1 for w in retired_windows], remaining_for_tail=remaining,
                retired_tokens=retired_tokens)


def attach(states, timed_repo, launch=None):
    return attach_gate(states, timed_repo, launch, host_symbol="kvip_ready_prefix_forward",
                       receipt_words=WORDS, decoder=decode)
