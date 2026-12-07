# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import numpy as np
import pytest

from pr55_serial import CALLS, MUTABLE_FIELDS, _check_workers, _replica, _report, _verify_maps, _zero_empty_slots


def test_zero_empty_slots_preserves_occupied_bytes_with_ascend_dtype_contract(monkeypatch):
    torch = pytest.importorskip("torch")
    inverse = torch.tensor([[0, -1, 8, -1], [-1] * 4, [3, 2, 1, 0]], dtype=torch.int32)
    payload = torch.arange(inverse.numel() * 656, dtype=torch.int32).to(torch.uint8).view(-1, 656)
    expected = payload.numpy().copy().reshape(*inverse.shape, 656)
    expected[inverse.numpy() < 0] = 0
    masked_fill = torch.Tensor.masked_fill_

    def npu_masked_fill(tensor, mask, value):
        assert tensor.dtype == torch.int8 and tensor.data_ptr() == payload.data_ptr()
        return masked_fill(tensor, mask, value)

    monkeypatch.setattr(torch.Tensor, "masked_fill_", npu_masked_fill)
    _zero_empty_slots(torch, payload, inverse)
    np.testing.assert_array_equal(payload.numpy(), expected.reshape(-1, 656))


def test_ten_serial_calls_own_their_buffers_and_count_views():
    torch = pytest.importorskip("torch")
    template = SimpleNamespace(**{name: torch.zeros(4) for name in MUTABLE_FIELDS})
    template.batch = 3
    template.total = template.counts[3:]
    template.initial_payload = torch.zeros(4)
    replicas = [template] + [_replica(torch, template) for _ in range(CALLS - 1)]
    for field in MUTABLE_FIELDS:
        assert len({getattr(r, field).data_ptr() for r in replicas}) == CALLS
    for i, replica in enumerate(replicas):
        replica.total.fill_(i)
        assert replica.initial_payload is template.initial_payload
    assert [r.counts[-1].item() for r in replicas] == list(range(CALLS))


def test_serial_index_checks_seeded_free_and_changed_slots():
    fwd = np.array([[-1, 2, 0, -1, 3]], np.int32)
    rev = np.array([[2, -1, 1, 4]], np.int32)
    _verify_maps(fwd, rev)
    for wrong in ([[2, -1, 4, 1]], [[2, 0, 1, 4]], [[2, -1, 1, -1]]):
        with pytest.raises(AssertionError, match="Index"):
            _verify_maps(fwd, np.array(wrong))


def test_reject_wrong_worker_count_before_reporting():
    class Runtime:
        def get_graph_urma_resources(self, lease):
            return dict(worker_count=16 if lease == 9 else 2, jettys_per_core=1)

    with pytest.raises(RuntimeError, match="two GET"):
        _check_workers(Runtime(), SimpleNamespace(leases=range(10)))
    with pytest.raises(RuntimeError, match="one captured GET lease"):
        _check_workers(Runtime(), SimpleNamespace(leases=[0] * 10))


def test_packed_graph_math_and_separate_serial_profile():
    samples = dict(li=[12.] * 10, lidu_prepare=[3.] * 10, fetch=[5.] * 10)
    profile = dict(timing=dict(stage_samples_us=samples, p50_us=20), trace="diagnostic/trace.json")
    result = _report([250, 270], profile, [[2, 3]] * 20, 2)
    assert result["graph_mean_us"] == result["graph_p50_us"] == 26.
    assert result["LI_mean_us"] == 12. and result["tail_mean_us"] == 8.
    assert result["checked_calls"] == 20 and result["checked_rows"] == 40
    samples["li"] = [12.] * 9
    with pytest.raises(ValueError, match="missing calls"):
        _report([250], profile, [[2, 3]] * 10, 2)


def test_lidu_get_consumes_this_invocations_v2_output_in_order():
    from pr55_serial import _submit_ten
    outputs = [object() for _ in range(10)]
    sequence = []

    def li(i):
        sequence.append((i, "v2"))
        return outputs[i]

    def consumer(i, ids):
        assert ids is outputs[i]
        sequence.append((i, "lidu_get"))

    states = [SimpleNamespace(launch=lambda ids, j=i: consumer(j, ids)) for i in range(10)]
    selected = [None] * 10
    _submit_ten(SimpleNamespace(launch=li), states, selected)
    assert selected == outputs
    assert sequence == [(i, stage) for i in range(10) for stage in ("v2", "lidu_get")]
