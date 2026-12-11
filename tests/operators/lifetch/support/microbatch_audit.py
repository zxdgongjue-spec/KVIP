# SPDX-License-Identifier: Apache-2.0
"""Check the full synthetic experiment on CPU before running device graphs."""
import json
from itertools import product

import numpy as np

from microbatch_inputs import BS, SEEDS, MIXES, rows_for
from microbatch_policy import POLICIES, order
from ragged_common import page_layout
from ragged_inputs.score_fixture import TOPK


def check_workload(bs, seed, mix):
    rows = rows_for(bs, seed, mix)
    page_layout(rows)
    checked = 0
    for row in rows:
        winners = []
        for q, end in enumerate(row['query_ends']):
            scores = row['key4'][:end, q]
            count = min(TOPK, len(scores))
            cutoff = np.partition(scores, len(scores) - count)[len(scores) - count]
            ids = np.flatnonzero(scores >= cutoff)
            np.testing.assert_array_equal(ids, row['expected_topk'][q])
            winners.append(ids)
        union = np.unique(np.concatenate(winners))
        abc = np.arange(*row['abc'])
        local = np.concatenate((row['hot_slot_to_token'], abc))
        missing = np.setdiff1d(union, local)
        np.testing.assert_array_equal(missing, row['expected_unique_get'])
        assert len(missing) == row['estimated_get']
        assert len(missing) * 100 == row['target_rate'] * len(union)
        checked += len(winners)
    rounds, first_get = {}, {}
    for name in POLICIES:
        chosen = order(rows, name)
        rounds[name] = [[r['owner'] for r in chosen[i:i+4]] for i in range(0, bs, 4)]
        first_get[name] = sum(r['estimated_get'] for r in chosen[:4])
    return dict(bs=bs, seed=seed, mix=mix, checked_queries=checked, rounds=rounds,
                first_round_get_tokens=first_get)


def audit():
    cases = [(12, 0, 'figure'), *product(BS, SEEDS, MIXES)]
    records = [check_workload(*case) for case in cases]
    def changes(a, b, cases):
        # A permutation confined to one four-row round can change core ownership,
        # but cannot send another request one microbatch earlier.
        return sum(any(set(x) != set(y) for x, y in zip(r['rounds'][a], r['rounds'][b]))
                   for r in cases)
    return dict(workloads=len(records), rows=sum(r['bs'] for r in records),
                checked_queries=sum(r['checked_queries'] for r in records),
                short_vs_joint_different_groups_by_mix={
                    m: changes('short', 'joint', [r for r in records if r['mix'] == m])
                    for m in ('figure', *MIXES)},
                records=records)


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2))
