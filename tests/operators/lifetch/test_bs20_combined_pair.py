# SPDX-License-Identifier: Apache-2.0
"""The device switch must leave the timed graph and immutable guarded work comparable."""
from types import SimpleNamespace

import numpy as np
import pytest

from bs20_combined_pair import measure, read_receipt


def test_receipts_require_fresh_writes_and_count_only_eligible_private_queues():
    counts = np.zeros((20, 4), dtype=int)
    counts[3] = (1, 73, 90, 91)
    counts[9] = (1, 73, 91, 91)
    words = np.zeros((81, 16), dtype=np.int64)
    words[1:, 0] = 1
    assert read_receipt(words, False, counts)["disabled"] == 80
    words[0, 0] = 1
    words[1:, 0] = 2
    decisions = words[1:, 0].reshape(20, 4)
    decisions[9, 2:] = (5, 6)
    assert read_receipt(words, True, counts) == dict(disabled=0, ineligible=78, inactive=0, ready=0, cleared=1, expired=1)
    for value in (0, 1, 2, 7):
        decisions[9, 2] = value
        with pytest.raises(ValueError, match="row 9, Q3"):
            read_receipt(words, True, counts)
    decisions[9, 2] = 3
    decisions[3, 2] = 4
    with pytest.raises(ValueError, match="row 3, Q3"):
        read_receipt(words, True, counts)


@pytest.mark.parametrize("site", ["B20", "B24"])
@pytest.mark.parametrize("group", [4, 7, 10, 17, 2])
def test_compare_measures_each_arm_once_on_the_same_states(tmp_path, site, group):
    states, seen, result = [object() for _ in range(10)], [], {}

    def run(ex, torch, current, sequence, config, directory, args, oracle, control, scope, rec, *, stage_arm, flow):
        assert current is states and stage_arm == "fine_order"
        seen.append(flow)
        times = dict(graph=100 - flow, LI=52, tail=38 - flow)
        rec.update(symbol="strict", li_build_fingerprint="li", tail_build_fingerprint="tail",
                   graph_protocol={"calls_per_graph": 10}, scope=scope, mean_us=times, p50_us=times, traffic={},
                   gate_receipt={}, flow_work=list(range(10)), scheduling=[])
        return {"candidate": flow}

    args = SimpleNamespace(group=group)
    measured = measure(run, None, None, states, None, None, tmp_path, args, None, None, "guarded", result, site)
    assert len(seen) == 2 and set(seen) == {True, False}
    assert result["flow_same_work_calls"] == 10 and measured["candidate"]
    assert result["flow_saved_us"] == {"graph": 1, "LI": 0, "tail": 1}

    def changed(*args, **kw):
        ret = run(*args, **kw)
        if kw["flow"]:
            args[10]["flow_work"][-1] = -1
        return ret

    with pytest.raises(ValueError, match="Frozen flow arms changed"):
        measure(changed, None, None, states, None, None, tmp_path, args, None, None, "guarded", {}, site)
    natural = {}
    measure(changed, None, None, states, None, None, tmp_path, args, None, None, "natural", natural, site)
    assert natural["flow_same_work_calls"] == 9
