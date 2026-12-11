# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from b16_ccu_probe import Probe, cache_row_evidence, query_output_evidence


def test_query_evidence_distinguishes_order_mapping_and_readback():
    tokens = np.array([9, 4, 1], dtype=np.int32)
    slots = np.array([26, 21, 30], dtype=np.int64)
    kv = np.array([[8, 1], [2, 5], [7, 9]], dtype=np.uint8)
    original = query_output_evidence(tokens, slots, kv)
    order = [2, 0, 1]
    reordered = query_output_evidence(tokens[order], slots[order], kv[order])
    assert {key for key in original if original[key] != reordered[key]} == {"topk_order_sha256"}
    moved = query_output_evidence(tokens, slots[order], kv)
    assert {key for key in original if original[key] != moved[key]} == {"physical_slots_sha256"}
    corrupt = kv.copy()
    corrupt[-1, -1] ^= 1
    changed = query_output_evidence(tokens, slots, corrupt)
    assert {key for key in original if original[key] != changed[key]} == {"logical_kv_sha256"}
    assert query_output_evidence(tokens + 1, slots, kv)["selected_sha256"] != original["selected_sha256"]


def test_probe_records_logical_equivalence_with_reassigned_slots():
    torch = pytest.importorskip("torch")
    picked = torch.tensor([[[2, 0], [1, 2]], [[1, 0], [2, 1]]], dtype=torch.int32)
    payload = torch.tensor([[[5, 8], [3, 9], [6, 1]], [[9, 4], [6, 2], [8, 7]]], dtype=torch.uint8)
    def run(inverse):
        inverse = torch.tensor(inverse, dtype=torch.int32)
        mapping = inverse.argsort(dim=1).int()
        output = torch.stack([payload[row, indices.long()] for row, indices in enumerate(inverse)]).reshape(-1, 2)
        placed = torch.stack([mapping[row, tokens.long()] for row, tokens in enumerate(picked)])
        probe = Probe("aiv")
        args = (payload, lambda row, indices: row * 3 + indices, torch, 3)
        probe.check_replay(0, picked, placed, mapping, inverse, output, [1, 2], *args)
        probe.check_replay(None, picked, placed, mapping, inverse, output, [0, 0], *args)
        assert probe.retained and len(probe.query_evidence) == len(probe.cache_evidence) == 1
        return probe

    first = run([[0, 1, 2], [0, 1, 2]])
    moved = run([[0, 2, 1], [0, 1, 2]])
    assert first.checks[0]["result_sha256"] != moved.checks[0]["result_sha256"]
    assert first.cache_evidence == moved.cache_evidence
    assert len(first.cache_evidence[0]) == 2
    assert first.query_evidence[0][1] == moved.query_evidence[0][1]
    for q in range(2):
        before, after = first.query_evidence[0][0][q], moved.query_evidence[0][0][q]
        assert {key for key in before if before[key] != after[key]} == {"physical_slots_sha256"}


def test_cache_evidence_covers_unselected_live_tokens_and_rejects_dangling_slots():
    torch = pytest.importorskip("torch")
    forward = np.array([2, -1, 0, -1, 3], dtype=np.int64)
    inverse = np.array([2, -1, 0, 4], dtype=np.int64)
    output = np.array([[8, 9], [0, 0], [2, 4], [7, 3]], dtype=np.uint8)
    physical = lambda row, slots: slots
    def digest():
        return cache_row_evidence(0, forward, inverse, output, physical, torch)

    original = digest()
    output[1, 1] = 99  # Unreferenced slot.
    assert digest() == original
    output[3, 1] ^= 1  # Live, even when token 4 is absent from the latest TopK.
    assert digest() != original
    output[3, 1] ^= 1
    inverse[1] = 2
    with pytest.raises(AssertionError, match="live cache membership"):
        digest()
    inverse[1] = -1
    forward[4] = 2  # Alias two live logical tokens to one physical slot.
    with pytest.raises(AssertionError, match="live cache membership"):
        digest()
    forward[:] = -1
    inverse[:] = -1
    assert len(digest()) == 64
