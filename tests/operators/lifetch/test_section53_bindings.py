# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import numpy as np
import pytest

import ragged_common
import ragged_fused
import section53_inputs


def _cpu_view(values):
    return SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: values))


@pytest.mark.parametrize('policy, owners', [
    ('arrival', list(range(1, 13))),
    ('native', [2, 3, 5, 6, 8, 9, 11, 12, 1, 4, 7, 10]),
])
def test_mixed_figure_preserves_model_rows_and_cache_owners(monkeypatch, policy, owners):
    rows = section53_inputs.rows_for(12, 0, 'figure')
    planned = section53_inputs.order(rows, policy)
    assert [row['owner'] for row in planned] == owners
    config = SimpleNamespace(history=524288, resident=16384, scheduled_owners=owners)
    page_count = sum(len(row['page_table']) for row in rows)
    addresses = (np.arange(page_count, dtype=np.int64) + 1) * 128 * 656
    view = SimpleNamespace(addresses=_cpu_view(addresses), valid=_cpu_view(np.ones(page_count, dtype=bool)))
    # Exercise the worker's binding construction on the CPU. Score and KV bytes are
    # independently checked by replay; one byte per token suffices to identify its owner here.
    monkeypatch.setattr(ragged_fused, '_upload', lambda torch, device, array: np.asarray(array))
    monkeypatch.setattr(ragged_common, 'score_inputs', lambda *args: (None,) * 8)
    monkeypatch.setattr(ragged_fused, 'TOKEN_BYTES', 1)
    monkeypatch.setattr(ragged_common, 'kv_payload',
                        lambda source, ids: np.full((len(ids), 1), source, dtype=np.uint8))

    state = ragged_fused._prepare(config, None, None, rows, view)
    original = np.array([owner - 1 for owner in owners])
    np.testing.assert_array_equal(state.row_owners, owners)
    np.testing.assert_array_equal(state.klength, [row['length'] for row in planned])
    np.testing.assert_array_equal(state.query_ends, [row['query_ends'] for row in planned])
    np.testing.assert_array_equal(state.sources[:12], original * 4)
    np.testing.assert_array_equal(state.sources[12:], original | ((original + 1) << 16))
    np.testing.assert_array_equal(state.model_rows.reshape(12, 4), original[:, None] * 4 + np.arange(4))
    for owner, row in zip(owners, planned):
        pids = row['page_table']
        assert state.entries[owner - 1] == (-1 if row['fully_resident'] else 0)
        np.testing.assert_array_equal(state.address[owner, :len(pids)], 0 if row['fully_resident'] else addresses[pids])
        assert state.pristine[owner - 1, 0, 0] == row['source_id']
