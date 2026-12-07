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


def test_synthetic_shared_key_requires_opt_in_and_one_complete_history():
    f, _, _, _ = smoke_fixture(torch, "cpu")
    history = 131072
    pages = history // 128
    ends = np.full((2, 4), history, dtype=np.int32)
    f.update(key=f["key"][:pages], block_table=torch.arange(pages, dtype=torch.int32).repeat(2, 1),
             actual_key=torch.full((2,), history, dtype=torch.int32), sparse_mode=0)
    f["native_inputs"]["key_scale"] = f["native_inputs"]["key_scale"][:pages]
    fake = Fake()
    with pytest.raises(ValueError, match="LI-v2 key"):
        PackedLI(torch, f, ends, history, 10, fake)
    bad_table = f["block_table"].clone()
    bad_table[1, 0] = 1
    for changes in (dict(block_table=bad_table), dict(sparse_mode=3),
                    dict(actual_key=f["actual_key"] - 1),
                    dict(native_inputs=dict(f["native_inputs"], key_scale=f["native_inputs"]["key_scale"][:-1]))):
        with pytest.raises(ValueError):
            PackedLI(torch, dict(f, **changes), ends, history, 10, fake, shared_pages=True)
    assert not fake.calls
    li = PackedLI(torch, f, ends, history, 10, fake, shared_pages=True)
    li.launch(0)
    phase, batch, length, mask, args = fake.calls[1]
    assert (phase, batch, length, mask) == (0, 2, history, 0)
    assert args[1] is f["key"] and args[4] is f["native_inputs"]["key_scale"]
    assert args[7] is f["block_table"]


@pytest.mark.parametrize("requested", [None, 65536, 262144])
def test_shared_smoke_distinguishes_full_visibility_from_causal(requested):
    fixture, ends, history, expected = smoke_fixture(torch, "cpu", shared_pages=True, history=requested)
    assert history == (requested or 131072) and (ends == history).all() and fixture["sparse_mode"] == 0
    assert fixture["key"].shape[0] == history // 128
    assert (fixture["actual_key"] == history).all()
    fake = Fake()
    li = PackedLI(torch, fixture, ends, history, 10, fake, shared_pages=True)
    li.launch(0)
    assert [(phase, batch, length, mask) for phase, batch, length, mask, _ in fake.calls] == [
        (1, 2, history, 0), (0, 2, history, 0)]
    ids = fixture["native_inputs"]["key_scale"][fixture["block_table"].long()].reshape(2, history)
    winners = ids.topk(2048).indices.sort().values.numpy()
    for q in range(4):
        assert (winners == expected[:, q]).all()
        assert (expected[:, q, -1] == history - 1).all()


def test_smoke_cli_runs_each_shared_history_and_preserves_defaults(monkeypatch):
    import native_li_v2
    calls = []
    monkeypatch.setattr(native_li_v2, "smoke", lambda **kw: calls.append(kw))
    native_li_v2.main(["--smoke"])
    native_li_v2.main(["--smoke-shared"])
    native_li_v2.main(["--smoke-shared", "65536", "262144"])
    assert calls == [{}, dict(shared_pages=True, history=131072),
                     dict(shared_pages=True, history=65536), dict(shared_pages=True, history=262144)]
    for bad in ("0", "65537", "524416", "oops"):
        with pytest.raises(SystemExit):
            native_li_v2.main(["--smoke-shared", "65536", bad])
    assert len(calls) == 4
