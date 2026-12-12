# SPDX-License-Identifier: Apache-2.0
"""Select section 5.3 comparisons before timing, independent of observed latency."""
from microbatch_matrix import schedule
from section53_inputs import POLICIES, fixtures


CORE = ('arrival', 'native', 'short', 'miss', 'joint', 'ratio')
CONTINUATION = frozenset(fixtures('s53-full')[45:])


def kept_policies(key):
    """Retain the original prefix and a full mixed-miss control for each remaining BS."""
    _, seed, mix = key
    if key not in CONTINUATION or (seed == 11 and mix == 'shuffled'):
        return POLICIES
    return CORE


def planned_schedule(specs, index, key, *, fast=False):
    """Filter after rotation so existing same-card block positions and receipts stay reusable."""
    keep = kept_policies(key) if fast else POLICIES
    for block, position, arm, policy, aliases in schedule(specs, index, POLICIES):
        if arm == 'serial':
            yield block, position, arm, policy, aliases
            continue
        labels = [name for name in (policy, *aliases) if name in keep]
        if labels:
            yield block, position, arm, labels[0], labels[1:]
