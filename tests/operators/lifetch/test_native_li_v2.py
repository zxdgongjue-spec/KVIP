# SPDX-License-Identifier: Apache-2.0
"""Host checks for real Q4 geometry, native API argument order and captured storage."""
import numpy as np
import pytest

from native_li_v2 import PackedLI, smoke_fixture

torch = pytest.importorskip("torch")


class Fake:
    def __init__(self):
        self.calls = []

    def call(self, phase, batch, history, mask, args):
        self.calls.append((phase, batch, history, mask, args))


def test_packed_q4_real_mask_geometry_and_outputs():
    f, ends, history, expected = smoke_fixture(torch, "cpu")
    fake = Fake()
    li = PackedLI(torch, f, ends, history, 10, fake)
    assert len(fake.calls) == 1
    phase, batch, length, mask, (q, k, remainder, meta) = fake.calls[0]
    assert (phase, batch, length, mask) == (1, 2, history, 3)
    assert q.tolist() == [4, 4] and k.tolist() == ends[:, -1].tolist()
    assert not remainder.any() and meta.shape == (1024,)
    destinations = [li.launch(i) for i in range(10)]
    assert len(fake.calls) == 11 and len(set(t.data_ptr() for t in destinations)) == 10
    for (phase, batch, length, mask, args), dst in zip(fake.calls[1:], destinations):
        assert (phase, batch, length, mask) == (0, 2, history, 3)
        assert args[0] is f["query"] and args[1] is f["key"]
        assert args[2].dtype == torch.float32 and torch.equal(args[2], f["native_inputs"]["weights"].float())
        assert args[5] is q and args[6] is k and args[7] is f["block_table"] and args[8] is meta
        assert args[9].shape == (2, 4, 1, 2048) and args[9].data_ptr() == dst.data_ptr()
        assert dst.shape == (8, 1, 2048) and args[10].numel() == 0
    scales = args[4].numpy()[args[7].numpy()].reshape(2, -1)
    for row in range(2):
        for i in range(4):
            ids = np.argpartition(scales[row, :ends[row, i]], -2048)[-2048:]
            np.testing.assert_array_equal(np.sort(ids), expected[row, i])


def test_reject_wrong_qlength_mask_page_and_k_length():
    f, ends, history, _ = smoke_fixture(torch, "cpu")
    fake = Fake()
    for changes in (dict(li_query_lengths=torch.tensor([4, 8], dtype=torch.int32)),
                    dict(sparse_mode=0), dict(actual_key=f["actual_key"]-1),
                    dict(block_table=torch.zeros_like(f["block_table"]))):
        with pytest.raises(ValueError):
            PackedLI(torch, dict(f, **changes), ends, history, 10, fake)
    assert not fake.calls
    PackedLI(torch, dict(f, sparse_mode=0), np.repeat(ends[:, -1:], 4, axis=1), history, 10, fake)
    assert fake.calls[0][3] == 0
