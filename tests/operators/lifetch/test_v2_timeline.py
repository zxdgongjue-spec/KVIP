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
    assert [row["queue"] for row in result["rows"]] == [0] * 6


def test_sfa_trace_rotates_requests_and_extends_chart(tmp_path):
    from v2_bench import decode_sfa_trace, sfa_overlap_summary, write_v2_core_timeline

    stamps = [[[125 + 3*q, 130 + 3*q, 210 + q]] * 2 for q in range(8)]
    stamps[0] = [[125, 130, 210, 115], [125, 130, 210, 116]]
    tasks = decode_sfa_trace(stamps, cores=3, origin=100)
    assert [task["core"] for task in tasks[::2]] == [0, 1, 2, 0, 1, 2, 0, 1]
    assert tasks[-1] == dict(init_at=None, core=1, subcore=1, request=2, q=4, wait=46, start=51, end=117)

    result = v2_timeline([[[105, 110, 115, 120, 125, 170, 180, 100, 105]] * 4],
                         [[4096] * 4], [0], batch_per_round=2, groups=4)
    result.update(score_aics=3, score_producers=[], sfa_tasks=tasks)
    timeline = tmp_path / "timeline.html"
    write_v2_core_timeline(timeline, result)
    html = timeline.read_text()
    assert "请求/Q 2/4 · SFA 开始到写回 · 51 → 117" in html
    assert "最后一个 CQ 完成到最后一次状态发布 · 70 → 80" in html

    overlap = sfa_overlap_summary(tasks, [{"aiv": 0, "published_at": 12}, {"aiv": 1, "published_at": 13}], cq_end=114)
    assert overlap["score_to_sfa_handoffs"] == [
        dict(core=0, subcore=0, score_to_init=3, init_to_wait=10, wait_for_kv=5, score_to_sfa=18),
        dict(core=0, subcore=1, score_to_init=3, init_to_wait=9, wait_for_kv=5, score_to_sfa=17),
    ]
    assert overlap["q_launch_interval_p50"] == 9
    assert overlap["q_launch_interval_no_wait_p50"] == 4
    assert (overlap["cores_started_before_cq"], overlap["q_started_before_cq"],
            overlap["q_finished_before_cq"], overlap["cq_to_last_sfa"]) == (3, 8, 5, 3)


def test_sfa_trace_uses_device_core_assignment():
    from v2_bench import decode_sfa_trace

    stamps = [[[110, 120, 130, 0, 2], [111, 121, 131, 0, 2]]]
    tasks = decode_sfa_trace(stamps, cores=3, origin=100)
    assert [task["core"] for task in tasks] == [1, 1]


def test_fetch_receipt_provides_cq_inside_submit_gap():
    from v2_bench import attach_fetch_timeline

    origin = (1 << 32) - 5
    detail = dict(raw=[[[0] * 7 + [origin]]], last_commit=50)
    spans = [[[2, origin + 10, origin + 15, 0], [4, origin + 15, origin + 40, 0]]]
    attach_fetch_timeline(detail, spans, [[5, 0, 1, 2, 15, 1]], first_aiv=60)
    assert detail["first_wqe_to_last_cq"] == 10
    assert detail["cq_tail"] == 5
    assert detail["commit_tail"] == 30


def test_sfa_timeline_uses_claim_order():
    from v2_bench import decode_sfa_trace, sfa_overlap_summary

    # A worker can take a higher-numbered ready row before a lower-numbered one.
    tasks = decode_sfa_trace([
        [[160, 162, 202, 0, 1, 23], [160, 162, 205, 0, 1, 0]],
        [[120, 121, 165, 0, 1, 11, 7], [120, 122, 168, 0, 1, 0]],
    ], cores=1, origin=100)
    stats = sfa_overlap_summary(tasks, [{"aiv": 0, "published_at": 10}], cq_end=70)
    assert stats["q_launch_interval_p50"] == 40
    assert stats["last_q_span_p50"] == 43
    assert stats["middle_q_span_p50"] == 47
    assert stats["claim_p50"] == 17
    assert stats["first_q_gap_max"] == 11
    assert stats["worst_q"]["next_claim"] == 7
