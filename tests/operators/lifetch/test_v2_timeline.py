# SPDX-License-Identifier: Apache-2.0
from v2_bench import v2_timeline


def test_post_groups_continue_across_score_rounds():
    # The second pair can start before the first pair finishes.
    trace = []
    for start, post in [(110, 170), (110, 180), (130, 155), (130, 155), (175, 195), (185, 200)]:
        ready = start - 5
        trace.append([[ready, start, start + 5, start + 10, post, 210, 220, 100, ready]] * 4)
    result = v2_timeline(trace, [[4096] * 4] * 6, [0] * 6, batch_per_round=2, groups=4)
    assert [row["service"] for row in result["rows"]] == [1, 2, 3, 4, 1, 2]
    assert [row["round"] for row in result["rows"]] == [1, 2, 2, 3, 3, 4]
    assert [row["ready_at"] for row in result["rounds"]] == [5, 25, 70, 80]
    assert [row["queue"] for row in result["rows"]] == [0] * 6
