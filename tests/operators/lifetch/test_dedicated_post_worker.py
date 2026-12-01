# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent / "support"))
from dedicated_post_worker import KEYS, SCRATCH_LINES, load_plan, read_cqs, save_plan
from four_rank_tail_clocks import expected_final_prefixes


def test_roundtrip_preserves_call_row_queue_and_order(tmp_path):
    calls = []
    for ordinal in range(10):
        journal = {k: np.empty((0, 5), dtype="<i4") for k in KEYS}
        journal["r7_w2"] = np.array([[10+ordinal, 40, 15, 16, 8192], [4, 90, 20, 0, 8191]], dtype="<i4")
        calls.append(journal)
    offsets = np.zeros((10, 32, 4), dtype="<i4")
    path = tmp_path / "plan.npz"
    save_plan(path, calls, offsets)
    read, starts = load_plan(path)
    assert len(read) == 10 and np.array_equal(offsets, starts)
    for a, b in zip(calls, read, strict=True):
        assert a.keys() == b.keys()
        assert all(np.array_equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("cores", (16, 8, 4))
@pytest.mark.parametrize("has_get", (False, True))
def test_receipts_require_actual_owners_and_same_prefixes(cores, has_get):
    tails = np.zeros((32,4), dtype=np.int32)
    if has_get:
        tails[3] = (41, 87, 192, 0)
    data = np.zeros((SCRATCH_LINES,16), dtype=np.int64)
    data[0,0] = 10
    pairs = [[t,31-t] for t in range(16)]
    for t,pair in enumerate(pairs):
        for r in pair:
            for q,n in enumerate(tails[r]):
                pos = 1 + 2*(r*4+q)
                src, res = data[pos:pos+2]
                bounds = expected_final_prefixes(n, sum(tails[r]))
                src[0], src[2], src[3] = 1,n,len(bounds)
                src[4:4+len(bounds)] = bounds
                res[0] = 1
                if n:
                    res[2:8] = (20+q, 42+q, 60+q, 1+(t+q)%cores, len(bounds),len(bounds))
    route = {"pairs": pairs}
    answer = read_cqs(data,tails,route,cores,1)
    assert answer["first_post_to_first_cq_us"] == (22 if has_get else None)
    assert answer["first_post_to_last_cq_us"] == (42 if has_get else None)
    if has_get:
        pos = 1 + 2*3*4
        data[pos,4] += 1
        with pytest.raises(ValueError,match="four-prefix"):
            read_cqs(data,tails,route,cores,1)
        data[pos,4] -= 1
        data[pos+1,5] = 0
        with pytest.raises(ValueError,match="AIV"):
            read_cqs(data,tails,route,cores,1)
