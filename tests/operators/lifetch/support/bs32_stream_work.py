# SPDX-License-Identifier: Apache-2.0
"""Verify uninstrumented terminal admissions; ambiguous Q ownership is not a match."""
from itertools import permutations

import numpy as np


def tail_partition(positions, counts, winners):
    # Each nonempty Q atomically obtains one contiguous run of slots, but their
    # order is not Q0..Q3. No timestamp or journal writes in the measured graph.
    if len(counts) != 4 or len(winners) != 4 or min(counts) < 0 or sum(counts) != len(positions):
        raise ValueError("Invalid measured row/Q terminal counts")
    nonempty = [q for q, n in enumerate(counts) if n]
    bad = {q: np.append(0, np.cumsum(~np.isin(positions, winners[q]))) for q in nonempty}
    match = None
    for order in permutations(nonempty):
        start, at = [0] * 4, 0
        for q in order:
            end = at + counts[q]
            if bad[q][end] != bad[q][at]:
                break
            start[q], at = at, end
        else:
            if match is not None:
                return None
            match = start
    if match is None:
        raise ValueError("Measured tail contains no partition consistent with the final Q winners")
    return match


def paths_by_window(tags):
    if (tags.shape != (32, 4, 3) or not np.array_equal(tags[:, ::2], tags[:, 1::2])
            or not np.isin(tags, [1, 2, 3, 4]).all()):
        raise ValueError("Missing BS32 pair-path receipt or two Qs disagreed on fallback")
    pairs = tags[:, ::2]
    return [{name: int(np.count_nonzero(pairs[:, :, w] == code))
             for code, name in enumerate(("local", "capacity", "frontier", "spill"), 1)} for w in range(3)]
