# SPDX-License-Identifier: Apache-2.0
import pytest

from microbatch_policy import POLICIES, order


def test_whole_requests_sort_by_hints_and_keep_resident_last():
    cases = [(8000, 0, True), (32768, 64, False), (65536, 640, False),
             (32768, 256, False), (8192, 0, True), (32768, 256, False)]
    rows = [dict(length=l, estimated_get=m, fully_resident=h, owner=i)
            for i, (l, m, h) in enumerate(cases)]
    answers = {"native": [1, 2, 3, 5, 0, 4], "short": [1, 3, 5, 2, 0, 4],
               "miss": [2, 3, 5, 1, 0, 4], "joint": [3, 5, 1, 2, 0, 4],
               "ratio": [2, 3, 5, 1, 0, 4]}
    for policy in POLICIES:
        result = order(rows, policy)
        assert [r["owner"] for r in result] == answers[policy]
        assert all(row is rows[row["owner"]] for row in result)
    assert [r["owner"] for r in rows] == list(range(len(rows)))


def test_unknown_policy_is_an_error():
    with pytest.raises(ValueError, match="unknown"):
        order([], "typo")


def test_only_graph_to_input_permutation_changes():
    from ragged_fused import _schedule_indices
    rows = [dict(owner=i, fully_resident=(i == 7)) for i in (7, 3, 2)]
    assert _schedule_indices(rows, None) == [1, 2, 0]
    assert _schedule_indices(rows, [2, 3, 7]) == [2, 1, 0]
    assert _schedule_indices(rows, [2, 7, 3]) == [2, 0, 1]
    for invalid in ([3, 3, 7], [2, 3, 9], [2, 3]):
        with pytest.raises(ValueError):
            _schedule_indices(rows, invalid)
