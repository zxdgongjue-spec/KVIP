# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from ragged_fused import _verify_selection
from ragged_inputs.score_fixture import TOPK, make_row, visible_lengths


@pytest.mark.parametrize('length', [1024, 2047, 2048, 2049, 4806])
def test_score_producer_and_selection_have_different_shortcut_boundaries(length):
    key4, winners = make_row(length, seed=1)
    row = dict(length=length, expected_topk=winners, query_ends=visible_lengths(length))
    encoded = (key4.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).T ^ 0x8000
    selected = np.full((4, TOPK), -1, dtype=np.int32)
    for i, ids in enumerate(winners):
        selected[i, :len(ids)] = ids
    slots = selected.copy()
    if length <= TOPK:
        actual, reference = np.zeros_like(encoded), None
    else:
        actual, reference = encoded.copy(), encoded
    _verify_selection(row, reference, actual, selected, slots, 'fixture')

    # A 2049-token row is scored for every Q, including its 2046-token Q1.
    if length > TOPK:
        actual[0, 0] ^= 1
        with pytest.raises(AssertionError, match='Q1 visible scores'):
            _verify_selection(row, reference, actual, selected, slots, 'fixture')
        actual[0, 0] ^= 1
    if len(winners[0]) < TOPK:
        slots[0, -1] = 0
        with pytest.raises(AssertionError, match='Q1 padding'):
            _verify_selection(row, reference, actual, selected, slots, 'fixture')
        slots[0, -1] = -1
    selected[0, 1] = selected[0, 0]
    with pytest.raises(AssertionError, match='Q1 TopK IDs'):
        _verify_selection(row, reference, actual, selected, slots, 'fixture')
