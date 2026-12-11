# SPDX-License-Identifier: Apache-2.0
"""Controlled Q4 fixtures and host permutations for section 5.3."""
from itertools import product

import numpy as np

from microbatch_inputs import BS, MIXES, RESIDENT, SEEDS, UNION, _batch_layout, build_rows
from microbatch_policy import order as baseline_order

POLICIES = ('arrival', 'native', 'short', 'long', 'miss', 'joint', 'ratio', 'group_reverse', 'spread', 'spread_reverse')
CONTROL_BATCHES = (16, 32)
CONTROL_SEED = 11
CONTROL_MIXES = ('uniform05', 'uniform15', 'uniform20', 'skew_short',
                 'skew_long', 'skew_shuffled', 'equal_length_skew')
ROUND = 4


def fixtures(mode):
    if mode == 's53-figure':
        return [(12, 0, 'figure')]
    if mode not in ('s53-pilot', 's53-full'):
        raise ValueError(f'Unknown section 5.3 matrix: {mode}')
    pilot = [(12, 0, 'figure')]
    pilot.extend(product(CONTROL_BATCHES, (CONTROL_SEED,), ('uniform', *CONTROL_MIXES)))
    pilot.extend(((20, 29, 'shuffled'), (28, 29, 'shuffled'), (24, 47, 'short_high')))
    if mode == 's53-pilot':
        return pilot
    return pilot + [key for key in product(BS, SEEDS, MIXES) if key not in pilot]


def _layout(bs, seed, mix):
    if mix not in CONTROL_MIXES:
        return _batch_layout(bs, seed, mix)
    if bs not in CONTROL_BATCHES or seed != CONTROL_SEED:
        raise ValueError(f'Unsupported section 5.3 control: {(bs, seed, mix)}')
    lengths, rates, arrival = _batch_layout(bs, seed, 'uniform')
    active = np.flatnonzero(lengths > RESIDENT)
    if mix.startswith('uniform'):
        rates[active] = int(mix[-2:])
    else:
        # The number of offloaded owners is 12 or 24. With a fixed 3200-token
        # union, each profile has exactly the same READ total as uniform 10%.
        by_length = active[np.argsort(lengths[active], kind='stable')]
        targets = np.sort(np.tile((5, 5, 10, 20), len(active) // ROUND))
        if mix == 'skew_short':
            targets = targets[::-1]
        elif mix != 'skew_long':
            np.random.default_rng([bs, seed, 53]).shuffle(targets)
        rates[by_length] = targets
        if mix == 'equal_length_skew':
            # Keep the same owners, rates, arrival and resident rows as skew_shuffled.
            lengths[active] = 80 * 1024
    return lengths, rates, arrival


def rows_for(bs, seed, mix):
    return build_rows(bs, seed, *_layout(bs, seed, mix))


def scheduling_hints(bs, seed, mix):
    """Reproduce every scheduler-visible row without allocating keys or cache pages."""
    lengths, rates, arrival = _layout(bs, seed, mix)
    return [dict(owner=int(i) + 1, length=int(lengths[i]), fully_resident=bool(lengths[i] <= RESIDENT),
                 target_rate=int(rates[i]), estimated_get=UNION * int(rates[i]) // 100) for i in arrival]


def order(rows, policy):
    if policy not in POLICIES:
        raise ValueError(f'Unknown section 5.3 policy: {policy}')
    if policy == 'arrival':
        return list(rows)
    if policy in ('native', 'short', 'long', 'miss', 'joint', 'ratio'):
        return baseline_order(rows, policy)
    ranked = baseline_order(rows, 'short')
    active = sum(not r['fully_resident'] for r in ranked)
    rounds = active // ROUND
    full = rounds * ROUND
    groups = [ranked[i:i + ROUND] for i in range(0, full, ROUND)]
    if policy.startswith('spread'):
        # In E, the longest rows are dealt to successive rounds. Keep E's
        # membership, but fill each round using the same stable length order
        # as the clustered control so changing lane order is not a second policy.
        # The incomplete active round and the resident suffix stay in place.
        groups = [ranked[i:full:rounds] for i in reversed(range(rounds))]
    if policy in ('group_reverse', 'spread_reverse'):
        groups.reverse()
    return [row for group in groups for row in group] + ranked[full:]
