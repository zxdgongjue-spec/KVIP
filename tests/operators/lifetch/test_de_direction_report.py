# SPDX-License-Identifier: Apache-2.0
import json
import pytest

from de_direction_report import round_stages, write


def test_stages_and_paired_deltas(tmp_path):
    rows = [dict(round=i//4+1, score_skipped=False, score_ready_ticks=120+i,
                 first_post_start_ticks=125+i, last_post_done_ticks=150+i) for i in range(32)]
    call = dict(rows=rows, origin='first_li_score_begin', origin_ticks=100)
    path = tmp_path / 'stages.json'
    path.write_text(json.dumps(dict(counter_clock_mhz=2, invocations=[call]*10)))
    assert round_stages(path)[0] == (10,11.5,12.5,26.5,2.5)
    base = dict(stage_path=str(path), batch_miss_pct=15, owners=list(range(1,33)),
                row_misses=[2]*24+[0]*8, LI_mean_us=9, tail_mean_us=4)
    records = [dict(base, policy=name, block=i, graph_mean_us=g)
               for i in (1,2) for name,g in [('d_forward',20),('d_reverse',17)]]
    report = write(tmp_path,records).read_text()
    assert '| 15% | d_forward → d_reverse | 相同的集中分组，重轮提前 | +3.00 | +3.00 |' in report
    assert '| 15% | 1 | d_forward | 1 | 1,2,3,4 | 8 |' in report
    with pytest.raises(ValueError,match='Duplicate'):
        write(tmp_path,records+records)
