# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from b16_post_view import post_sample, render


def test_post_view_separates_votes_and_aligned_requests(tmp_path):
    events, groups, nodes = [], [], []
    for i in range(5):
        t = i * 100
        groups.append(dict(score_start_tick=t, score_ready_tick=t+10, reads=11))
        votes = [[t + 44 + q for q in range(4)] for _ in range(4)]
        nodes.append(dict(get_start_tick=t+47, resolver_stage1_end_tick=t+51, reads=12,
                          post_commit_q_ticks=votes, post_ub_packed_q=[[1, 0, 1, 1]] * 4))
        for row in range(i*4, i*4 + 4):
            for q in range(4):
                for stage, a, b in (("topk", 12, 20), ("lidu", 20, 31), ("plan_install", 31, 58),
                                    ("post_descriptor", 33, 43)):
                    events.append(dict(row=row, q=q, stage=stage, start_tick=t+a, end_tick=t+b))
    sample = dict(device_events=events, rounds=groups, get_nodes=nodes, all_get_done_bound_tick=530)
    group = post_sample(sample)["groups"][0]
    assert group["lanes"][1] == [12, 20, 31, 33, 43, 58, 45, 0]
    assert (group["reads"], group["issued"], group["commit"]) == (11, 12, 47)
    path = tmp_path / "arm.json"
    path.write_text(json.dumps(dict(audit_key=path.stem, identity=dict(physical_npu=1, harness_revision="1234"),
                                    timing=dict(mean_us=1, p50_us=1), diagnostic_samples=[sample]*5)))
    html = render([path])
    assert "/*DATA*/" not in html and "const data=" in html and "post_commit_q_ticks" not in html
    nodes[2]["get_start_tick"] += 1
    with pytest.raises(ValueError, match="vote"):
        post_sample(sample)
    sample["get_nodes"] = [dict(get_start_tick=80)]
    assert post_sample(sample)["initial"] == 80
