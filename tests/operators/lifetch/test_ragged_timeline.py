# SPDX-License-Identifier: Apache-2.0
import pytest

from ragged_clocks import fetch_clocks
from ragged_fused import _stage_timeline


def _phase(start, score_begin, score_end, join):
    return [score_end, start, start+2, start+3, start+4, join, join+1, score_begin, score_end]


def _visible(length):
    return list(range(length-3,length+1))


def _mixed_trace():
    # No flags are published for the 2048-token row. Each Post lane stamps
    # its own current cycle into its reserved score fields. Depending on the
    # schedule these can precede or follow clocks from a genuine producer.
    skipped = [_phase(t, t-1, t-1, 301+i) for i,t in enumerate([90, 175, 173, 172])]
    scored = [_phase(143+i, 100, 140, 280+i) for i in range(4)]
    return [skipped,scored]


def test_mixed_timeline_uses_only_actual_score_producers_and_all_post_completions():
    raw = _mixed_trace()
    detail = _stage_timeline(raw, [_visible(2048),_visible(2049)], [0,3], 4,4,2)
    assert detail['raw'] == raw
    assert detail['origin'] == 'first_li_score_begin'
    assert detail['origin_ticks'] == 100
    assert detail['all_scores_ready_ticks'] == 140
    assert detail['post_receipts_joined_ticks'] == 305
    assert detail['LI_us'] == 20 and detail['tail_us'] == 82.5
    assert detail['rows'][0]['score_skipped'] and detail['rows'][0]['score_begin_ticks'] is None
    assert not detail['rows'][1]['score_skipped'] and detail['rounds'][0]['scored_rows'] == 1
    obs = fetch_clocks(raw, [[5, 0, 3, 0, 180, 0, 270, 0, 0x52474331]],
                       origin_ticks=detail['origin_ticks'], origin_name=detail['origin'])
    assert (obs['first_get_ticks'], obs['last_cq_ticks'], obs['get_to_cq_ticks']) == (80,170,90)


def test_entirely_short_batch_has_no_score_clocks():
    raw = [_mixed_trace()[0]]
    detail = _stage_timeline(raw, [_visible(1024)], [0], 4,4,2)
    assert detail['origin'] == 'first_post_start_no_scores'
    assert detail['all_scores_skipped'] and detail['LI_us'] == 0
    assert detail['score_begin_ticks'] is None and detail['all_scores_ready_ticks'] is None
    assert detail['origin_ticks'] == 90 and detail['tail_us'] == (305-90)/2
    obs = fetch_clocks(raw, [[5, 0, 0, 0, 0, 0, 0, 0, 0x52474331]],
                       origin_ticks=detail['origin_ticks'], origin_name=detail['origin'])
    assert obs['origin'] == 'first_post_start_no_scores' and obs['first_get_ticks'] is None


@pytest.mark.parametrize('row,field,tick', [(0,2,50),(0,6,170),(1,7,151),(1,6,150),(1,0,139)])
def test_rejects_out_of_order_real_events_on_any_lane(row,field,tick):
    raw = _mixed_trace()
    raw[row][2][field] = tick
    with pytest.raises(ValueError):
        _stage_timeline(raw, [_visible(2048),_visible(2049)], [0,3], 4,4,2)


def test_skipped_row_still_waits_for_its_previous_post_service():
    raw = _mixed_trace()[::-1]
    with pytest.raises(ValueError, match='Post group was ready'):
        _stage_timeline(raw, [_visible(2049),_visible(2048)], [3,0], 1,1,2)
