# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from four_rank_controlled import GUARD
from window_flow_budget import budget_evidence, install_budget_guard, set_row_budget


class Tensor:
    def __init__(self, a):
        self.a = np.asarray(a)

    def view(self, dtype):
        return Tensor(self.a.view(dtype))

    def __getitem__(self, key):
        return Tensor(self.a[key])

    def __setitem__(self, key, value):
        self.a[key] = value

    def item(self):
        return self.a.item()

    def numel(self):
        return self.a.size

    def element_size(self):
        return self.a.itemsize

    def data_ptr(self):
        return self.a.ctypes.data

    def cpu(self):
        return self.a


def state_with_bound_limits(size):
    ctx = Tensor(np.zeros(size, dtype=np.uint8))
    ctx.a.view(np.int32)[30:32] = (1024, 256)
    bindings = np.zeros(16, dtype=np.int64)
    bindings[14] = ctx.data_ptr()
    f = SimpleNamespace(_context=ctx, bindings=Tensor(bindings), workspace=Tensor(bindings[14:]))
    return SimpleNamespace(forward=f, torch=np, batch=32, large_window_launch=SimpleNamespace(matrix_li=True),
                           rotating=SimpleNamespace(runtime_shape=SimpleNamespace(rounds=4)))


def test_set_budget_updates_only_the_active_context_field():
    # Control arms can bind the production context or append a test-only trailer.
    states = [state_with_bound_limits(n) for n in (352, 384, 416)]
    ref = [s.forward._context.a.copy() for s in states]
    set_row_budget(states, 384)
    for old, state in zip(ref, states):
        old.view(np.int32)[30] = 384
        np.testing.assert_array_equal(old, state.forward._context.a)
    set_row_budget(states, 1024)
    states[-1].forward.bindings[14] = 0
    with pytest.raises(ValueError, match="bound"):
        set_row_budget(states, 384)
    assert states[0].forward._context.a.view(np.int32)[30] == 1024


def test_truncation_publishes_only_admitted_sources_after_eligibility_check(tmp_path):
    op = Path('csrc/operators/lightning_indexer_with_fetch/op_kernel/prefetch.h')
    original = (Path(__file__).resolve().parents[3] / op).read_text()
    copy = tmp_path / op
    copy.parent.mkdir(parents=True)
    anchor = '                DataCopy(jobs,ids,((count+7)/8)*8);'
    copy.write_text(original.replace(anchor, GUARD.read_text().rstrip()))
    install_budget_guard(tmp_path, tmp_path)
    source = copy.read_text()
    section = source[source.index("const bool truncated"):source.index("slots+=count;requests+=count;")]
    assert section.index("scratch.GetValue(token / 32)") < section.index('auto jobsToCover = useFrozen ? input : ids;')
    assert section.index("VF_CALL<CoverCappedGetList>") < section.index("DataCopy(admitted,scratch.")
    assert section.index("DataCopy(admitted,scratch.") < section.index("DataCopy(jobs,input,")


def test_budget_evidence_tolerates_only_device_verified_eligible_subsets_at_row_cap():
    row = {f"r0_{tag}{k}": np.zeros((0,5), dtype="<i4") for tag in "wq" for k in range(4)}
    counts = np.array([[256,128,0,0]])
    natural = np.full((1,4,256),-1)
    for w, count in enumerate(counts[0]):
        a = np.zeros((count,5), dtype="<i4")
        a[:,0] = w*256 + np.arange(count)
        natural[0,w,:count] = a[:,0]
        row[f'r0_w{w}'] = a
    status = np.array([[1,3,0,0]])
    natural[0,1,127] = 400
    proof = budget_evidence(row,row,counts,natural,status,384)
    assert proof["ordered_match"] and proof["clipped_natural_subset_changes"] == 1
    assert not budget_evidence(row,row,counts,natural,np.array([[1,2,0,0]]),384)["ordered_match"]
    assert not budget_evidence(row,row,counts,natural,np.array([[1,1,0,0]]),384)["ordered_match"]
    with pytest.raises(ValueError, match="exhausting"):
        budget_evidence(row,row,counts,natural,np.array([[3,1,0,0]]),384)
    with pytest.raises(ValueError, match="exhausting"):
        budget_evidence(row,row,counts,natural,status,1024)
    altered = row.copy()
    altered['r0_w1'] = row['r0_w1'].copy()
    altered['r0_w1'][-1,3] = 656
    assert not budget_evidence(row,altered,counts,natural,status,384)["ordered_match"]
