# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
import json
import sys

import numpy as np
import pytest

from bs32_stream_rank import compare
from bs32_stream_work import paths_by_window, tail_partition


@pytest.mark.parametrize("visible,selected", [("4,3", "3"), ("0", "0")])
def test_guarded_pair_uses_natural_fixed_journal_and_one_admitted_card(monkeypatch, tmp_path, visible, selected):
    import bs32_stream_rank as exp
    from support import packed_hbm as h
    monkeypatch.delenv("PEER_PHYSICAL_NPU", raising=False)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", visible)
    if visible == "0":
        monkeypatch.setenv("PEER_PHYSICAL_NPU", "0")
    monkeypatch.setenv("PEER_G2_WORK", str(tmp_path))
    monkeypatch.setattr(h, "probe", lambda card: ((30 if card == "4" else 32) * h.GIB, 92 * h.GIB))
    seen = []
    def run(env, label):
        assert env["PEER_PHYSICAL_NPU"] == env["ASCEND_RT_VISIBLE_DEVICES"] == selected
        seen.append((env["BS32_STREAM_ARM"], env.get("BS32_STREAM_FIXED_ROOT"), env.get("BS32_STREAM_PLACEMENT_ROOT")))
        return tmp_path/label
    monkeypatch.setattr(exp, "run_four_ranks", run)
    monkeypatch.setattr(exp, "paired", lambda a, b, card, guarded: [guarded])
    monkeypatch.setattr(sys, "argv", ["stream", "--guarded", "--wait-seconds", "0", "--cards", *visible.split(",")])
    exp.main()
    root = str(tmp_path/"BS32/fixed")
    assert seen == [("fixed", None, None), ("stream", None, root), ("fixed", root, root), ("stream", root, root)]
    report, = tmp_path.glob("peer-baseline/*/comparison.json")
    result = json.loads(report.read_bytes())
    assert result["physical_npu"] == int(selected) and result["cells"] == [False] and result["guarded_cells"] == [True]


def test_tail_queue_is_reconstructed_only_when_proven():
    winners = [[31, 32, 99], [11, 12, 99], [99], [99]]
    assert tail_partition([11, 12, 31, 32], [2, 2, 0, 0], winners) == [2, 0, 0, 0]
    assert tail_partition([], [0]*4, winners) == [0]*4
    assert tail_partition([98, 99], [1, 1, 0, 0], [[98, 99]]*4) is None
    with pytest.raises(ValueError, match="no partition"):
        tail_partition([11, 42], [1, 1, 0, 0], winners)


def test_diagnostic_pair_receipts_are_per_window_and_per_lane():
    tags=np.ones((32, 4, 3), dtype=np.int64)
    tags[1, 2:, 1] = 4
    assert paths_by_window(tags)[1] == dict(local=63, spill=1, capacity=0, frontier=0)
    tags[1, 3, 1] = 1
    with pytest.raises(ValueError, match="two Qs"):
        paths_by_window(tags)


@pytest.mark.parametrize("difference", ["none", "window_slot", "tail_queue", "ambiguous", "diagnostic", "counts",
                                        "guard_membership", "guard_trace", "guard_reorder_only"])
def test_fixed_work_requires_every_measured_call_and_direct_trace(difference):
    guarded = difference.startswith("guard_")
    a = dict(identity={"card": 3}, bs32_stream_arm="fixed", cold_build_fingerprint="base", bs32_guarded=guarded,
             traffic=[dict(row_window_prefetch=[5], row_query_final=[1, 1, 0, 0]) for _ in range(10)],
             bs32_work=[dict(windows="w", tail="row", tail_by_q="q", ambiguous_rows=[]) for _ in range(10)],
             bs32_direct_work=dict(w="w",q="q"), mean_us=dict(LI=30.,LI23=20.,tail=7.,graph=40.),
             window_density=dict(epochs=[dict(first_useful_post_us=None, used_by_final_topk=0, posted_tokens=0)]*4))
    if guarded:
        a["bs32_controls"] = [dict(ordered_match=True, natural_window_order_mismatches=1) for _ in range(10)]
        a["bs32_direct_control"] = dict(ordered_match=True)
    b = deepcopy(a)
    b.update(bs32_stream_arm="stream", cold_build_fingerprint="candidate", bs32_path_counts=[])
    b["mean_us"]["graph"] -= 1.
    if difference == "window_slot":
        b["bs32_work"][-1]["windows"] = "same-count-different-slot"
    elif difference == "tail_queue":
        b["bs32_work"][-1]["tail_by_q"] = "different-q"
    elif difference == "ambiguous":
        for r in (a, b): r["bs32_work"][0].update(tail_by_q=None, ambiguous_rows=[11])
    elif difference == "diagnostic":
        b["bs32_direct_work"]["w"] = "different-direct-journal"
    elif difference == "counts":
        b["traffic"][0]["row_query_final"] = [2, 0, 0, 0]
    elif difference == "guard_membership":
        b["bs32_controls"][1]["ordered_match"] = False
    elif difference == "guard_trace":
        b["bs32_direct_control"]["ordered_match"] = False
    row = compare(a, b)
    assert row["stream"]["mean_us"]["graph"] == 39
    if difference in ("none", "guard_reorder_only"):
        assert row["matched_calls"] == 10 and row["fixed_work_saved_us"]["graph"] == 1
    else:
        assert row["fixed_work_saved_us"] is None
