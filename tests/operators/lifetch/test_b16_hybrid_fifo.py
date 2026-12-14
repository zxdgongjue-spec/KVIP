# SPDX-License-Identifier: Apache-2.0
import shutil
import subprocess
from pathlib import Path

import pytest

from b16_hybrid_audit import inspect_split
from v2_bench import _official_aiv_posted


def test_hybrid_interleavings(tmp_path):
    cc = shutil.which("c++")
    if not cc:
        pytest.skip("C++ compiler required")
    root = Path(__file__).resolve().parent
    binary = tmp_path / "hybrid_fifo_test"
    subprocess.run([cc, "-std=c++17", "-O2", "-I", str(root.parents[2] / "csrc/operators/lifetchv2/include"),
                    str(root / "support/v2_hybrid_fifo_test.cpp"), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


@pytest.mark.parametrize("quota", [1, 2, 3])
@pytest.mark.parametrize("batch", [16, 24, 32])
def test_hybrid_accounting_after_reordered_fifo(batch, quota):
    counts = [1, 0, 100, 45] * (batch // 4)
    tickets = counts[::-1]
    fifo = [sum(tickets[:i+1]) + 1 for i in range(batch)]
    fifo[-1] -= 1 << 31
    old = [1234] * (batch // 4)
    n = sum(tickets[:quota])
    prior = sum(counts[:quota])
    issued = [n] * len(old)
    stamps = [[1, 0, 0, sum(tickets[:4*i]), n] + [0]*11 + [value+n+19*prior] for i, value in enumerate(old)]

    def check():
        return inspect_split(counts, quota, fifo, stamps, old, issued, 20)

    result = check()
    assert result["ticket_counts"] == tickets
    ccu = result["ccu_posted"]
    assert ccu == (n+19*prior) * len(old)
    aiv = sum(counts)*20 - ccu
    before = [(0x4B564151, 1, 80, 3, 2, 0, 0)]
    after = [(0x4B564151, 1, 80+aiv, 23, 22, 0, 0)]
    assert _official_aiv_posted(before, after, sum(counts), 20, ccu_posted=ccu) == aiv
    for broken in (ccu-1, ccu+1):
        with pytest.raises(AssertionError):
            _official_aiv_posted(before, after, sum(counts), 20, ccu_posted=broken)
    for word in (0, 2, 3, 4, 16):
        stamps[0][word] += 1 << 32
        with pytest.raises(AssertionError):
            check()
        stamps[0][word] -= 1 << 32
    issued[-1] += 1
    with pytest.raises(AssertionError):
        check()
    issued[-1] -= 1
    for i in (0, batch-1):
        fifo[i] ^= 1 << 31
        with pytest.raises(AssertionError):
            check()
        fifo[i] ^= 1 << 31
    hit = inspect_split([0]*batch, quota, [1]*(batch-1)+[1-(1 << 31)],
                        [[1]+[0]*15+[1234] for _ in old], old, [0]*len(old), 1)
    assert hit["ccu_posted"] == 0


def test_hybrid_trace_uses_real_fetch_lanes_and_separate_worker_counts(tmp_path):
    import json
    import numpy as np
    from b16_hybrid_audit import confirm_trace
    from b16_pipeline_trace import write_hybrid_trace

    raw = np.zeros((16, 4, 16), dtype=np.int64)
    raw[:, :, :8] = [125, 130, 160, 170, 180, 720, 730, 100]
    shards = np.zeros((16, 64, 5), dtype=np.int64)
    shards[:, 1] = [1, 100, 125, 0, 256]
    lanes = np.zeros((4, 4, 4), dtype=np.int64)
    lanes[:, :3] = [[5, 181, 200, 0], [2, 201, 212, 0], [3, 213, 500, 0]]
    receipts = np.zeros((4, 32), dtype=np.int32)
    receipts[:, :4] = [5, 0, 3, 3]
    record = confirm_trace(raw, shards, lanes, receipts, 16, [1]*4)
    path = write_hybrid_trace(tmp_path, [("miss5-bs16", "ccu-hybrid-t1", record)])
    trace = json.loads(path.read_text())
    pack = [e for e in trace["traceEvents"] if e["name"] == "ccu_pack"]
    assert [e["args"]["group"] for e in pack] == [0, 1, 2, 3]
    assert all(e["args"]["ticks"] == 19 and e["args"]["reads"] == 1 for e in pack)
    assert not any("DMA" in e["name"] for e in trace["traceEvents"])
    with pytest.raises(AssertionError, match="receipt"):
        confirm_trace(raw, shards, lanes, receipts, 17, [1]*4)
    lanes[2, 0, 0] = 1
    with pytest.raises(AssertionError, match="publication"):
        confirm_trace(raw, shards, lanes, receipts, 16, [1]*4)
