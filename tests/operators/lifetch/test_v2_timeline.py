# SPDX-License-Identifier: Apache-2.0
from v2_bench import bind_score_trace, v2_timeline, write_v2_core_timeline


def test_score_trace_retains_first_chunk_publication_across_later_shards(tmp_path):
    # Two short fragments fill the first chunk. Another fragment ends after
    # TopK has started. A Q with a short visible prefix keeps its own timestamp.
    queries = [
        [125, 125, 160, 170, 181, 200, 205, 125, 125, 0, 0, 0, 0, 180, 0, 0],
        [114, 114, 115, 171, 182, 200, 206, 114, 114, 0, 0, 0, 0, 0, 0, 0],
        [126, 126, 161, 172, 183, 200, 207, 126, 126, 0, 0, 0, 0, 0, 0, 0],
        [126, 126, 161, 172, 183, 200, 207, 126, 126, 0, 0, 0, 0, 0, 0, 0],
    ]
    flags = [[(64, 100, 112, 112), (128, 102, 119, 119), (192, 104, 153, 0), (0, 0, 0, 0)]]
    visible = [[24576, 2048, 24576, 24576]]
    bind_score_trace([queries], flags, visible)
    assert [q[0] for q in queries] == [119, 114, 119, 119]
    assert all(q[7:9] == [100, 153] for q in queries)
    detail = v2_timeline([queries], visible, [1], 4, 4)
    row = detail["rows"][0]
    assert row["score_end_at"] == 53
    assert row["topk_after_score"] == 8
    assert row["fifo_after_score"] == 27
    detail.update(score_aics=1, score_producers=[])
    output = tmp_path / "timeline.html"
    write_v2_core_timeline(output, detail)
    assert "FIFO 发布" in output.read_text()


def test_ready_first_timeline_allows_a_later_score_block_to_start_first():
    queries = [[110, 110, 150, 160, 170, 180, 190, 110, 110, 0, 0, 0, 0, 169, 1, 0]
               for _ in range(4)]
    visibility = [[32768] * 4]
    flags = [[(128, 100, 140, 140), (256, 100, 108, 0)]]
    bind_score_trace([queries], flags, visibility)
    row = v2_timeline([queries], visibility, [1], 4, 4)["rows"][0]
    assert row["start_at"] == 10
    assert row["score_end_at"] == 40
    assert row["topk_after_score"] == 10
    assert row["first_selected_chunks"] == [1, 1, 1, 1]
