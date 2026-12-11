# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy

import numpy as np
import pytest

from b16_stage_diagnostics import diagnostic_report, print_diagnostic


def post_trace(export=True):
    rows = []
    for first in (100, 110, 150, 165):
        q = [first+10, first+11, first+14, first+20, first+25, 0 if export else 235,
             first+30 if export else 240, first, first+10]
        rows.append([q.copy() for _ in range(4)])
    return np.array(rows)


def ccu_profile(start, resolved, finish, reads):
    return [dict(kernel_start_cycle=start, kernel_finish_cycle=finish, active_requests=reads,
                 ccu=dict(reads=reads, resolve_cycles=resolved-start, device_ccu_cycles=finish-resolved))]


def test_ccu_chunk_observes_later_producer_and_join_bound(capsys):
    profiles = [(0, 2, ccu_profile(146, 158, 200, 9)), (2, 4, ccu_profile(205, 214, 220, 4))]
    r = diagnostic_report(post_trace(), [1, 8, 4, 0], 2, 1.1, ccu_profiles=profiles)
    first, last = r["get_nodes"]
    assert first["producer_last_stamp_tick"] == 40
    assert first["get_start_tick"] == 46 and first["resolver_stage1_ticks"] == 12
    assert first["stage1_end_to_join_stamp_ticks"] == 42
    assert first["producer_overlap"] == [dict(row_begin=2, row_end=4, envelope_intersection_ticks=40,
                                              last_post_during_get=True, score_envelope_ticks=25,
                                              post_envelope_ticks=29, stage1_with_post_ticks=0,
                                              stage1_end_to_join_with_post_ticks=29)]
    assert last["producer_overlap"] == []
    print_diagnostic("ccu-pipeline", r)
    lines = capsys.readouterr().out
    assert "max_round_post_overlap_bound=0" in lines
    assert "stage1_with_post_bound=0 stage1_end_to_join_with_post_bound=29" in lines
    assert r["last_post_tick"] == 90 and r["all_get_done_bound_tick"] == 120
    assert r["get_done_minus_last_post_ticks"] == 30

    serial = [(0, 4, ccu_profile(201, 209, 220, 13))]
    assert diagnostic_report(post_trace(), [1, 8, 4, 0], 2, 1.3, ccu_profiles=serial)["get_nodes"][0]["producer_overlap"] == []
    for field, wrong in [("kernel_start_cycle", 135), ("active_requests", 8), ("kernel_finish_cycle", 201)]:
        damaged = deepcopy(profiles)
        damaged[0][2][0][field] = wrong
        with pytest.raises(ValueError, match="Invalid CCU"):
            diagnostic_report(post_trace(), [1, 8, 4, 0], 2, 1.1, ccu_profiles=damaged)


def test_aiv_does_not_assign_shared_cq_receipts_to_individual_rows():
    lane = [[1, 102, 120, 0], [2, 120, 152, 0], [3, 152, 230, 0], [0, 0, 0, 0]]
    fetch = [[lane], [[0, 0, 13, 3]]]
    r = diagnostic_report(post_trace(export=False), [1, 8, 4, 0], 2, 1.5, fetch=fetch)
    node, = r["get_nodes"]
    assert (node["row_begin"], node["row_end"], node["reads"]) == (0, 4, 13)
    assert node["get_start_tick"] == 20 and node["get_done_tick"] == 135
    assert node["last_observed_cq_poll_end_tick"] == 130
    assert node["workers"][0]["cq_poll_ticks"] == 78
    assert node["producer_overlap"][0]["submit_with_post_ticks"] == 15
    assert node["producer_overlap"][1]["cq_poll_with_post_ticks"] == 29
    assert [x["envelope_intersection_ticks"] for x in node["producer_overlap"]] == [15, 40]
    with pytest.raises(ValueError, match="CQ and submitted"):
        diagnostic_report(post_trace(export=False), [1, 7, 4, 0], 2, 1.5, fetch=fetch)
